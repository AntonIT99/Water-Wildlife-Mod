"""Puffadder shyshark (Haploblepharus edwardsii): model, texture and animations.

    python tools/species/puffadder_shyshark.py            writes the three asset files
    python tools/species/puffadder_shyshark.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the end of
the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, taken from photographs of living animals from the side and from above. The shark rests on its flat
belly, which lies at y = 0.

When threatened it curls into a ring with the tail over its eyes. The body therefore has ten bones in a row,
and each but the first begins with a rounded end inside the one before, which fills the outside of the bend.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "puffadder_shyshark"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a pale spot is about six texels wide
UNDER_DENSITY = 50  # the plain undersides of the paired fins need less
EYE_DENSITY = 130
LENGTH = 8.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0365, 0.0190, 0.0130),
    (0.008, 0.0475, 0.0115, 0.0290),
    (0.022, 0.0565, 0.0070, 0.0410),
    (0.042, 0.0640, 0.0040, 0.0505),
    (0.068, 0.0710, 0.0020, 0.0575),
    (0.102, 0.0770, 0.0000, 0.0622),
    (0.145, 0.0825, 0.0000, 0.0630),
    (0.195, 0.0880, 0.0000, 0.0590),
    (0.280, 0.0925, 0.0000, 0.0565),
    (0.365, 0.0920, 0.0000, 0.0530),
    (0.460, 0.0865, 0.0030, 0.0455),
    (0.505, 0.0820, 0.0070, 0.0405),
    (0.550, 0.0770, 0.0110, 0.0355),
    (0.600, 0.0715, 0.0155, 0.0305),
    (0.655, 0.0665, 0.0195, 0.0255),
    (0.720, 0.0615, 0.0235, 0.0200),
    (0.785, 0.0580, 0.0270, 0.0155),
    (0.870, 0.0600, 0.0370, 0.0085),
    (0.940, 0.0680, 0.0540, 0.0045),
    (0.985, 0.0720, 0.0670, 0.0015),
])
CHAIN = ("body", "middle", "middle_2", "rear", "rear_2", "rear_3", "tail", "tail_2", "caudal_fin", "caudal_tip")
# No fin has its base across a joint, and no saddle its edge: behind each the skin is shown twice when it bends.
JOINTS = (0.195, 0.322, 0.407, 0.456, 0.540, 0.655, 0.724, 0.785, 0.870)
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.42, 0.05), (0.78, 0.18), (0.97, 0.42), (1.00, 0.64), (0.86, 0.88), (0.48, 1.00)]
HEAD_SHAPE = [(0.42, 0.025), (0.77, 0.13), (0.97, 0.39), (1.00, 0.63), (0.87, 0.87), (0.50, 1.00)]
BODY_SHAPE = [(0.39, 0.03), (0.73, 0.14), (0.94, 0.34), (1.00, 0.59), (0.87, 0.85), (0.50, 1.00)]
TAIL_SHAPE = [(0.43, 0.04), (0.79, 0.18), (0.97, 0.39), (1.00, 0.59), (0.82, 0.85), (0.42, 0.99)]
POINTS = 8
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring across the body, in units. Its shape passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.02, 0.06, 0.14, 0.26, 0.42, 0.62], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    shape = [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]
    return np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


FRONT = (0.000, 0.008, 0.022, 0.042, 0.068, 0.102, 0.145, 0.195, 0.255, 0.322, 0.407, 0.456)
BACK = (0.456, 0.540, 0.600, 0.655, 0.724, 0.785, 0.870, 0.940, 0.985)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
# The first ring of each bone but the head's.
FIRST = tuple(SPLIT + BACK.index(d) if d in BACK else FRONT.index(d) for d in JOINTS)

EYE = dict(d=0.0665, y=0.0520, long=0.116, high=0.070)  # half axes in units
EYE_RIM = 1.18
LAYOUT = {"skin": (3, 3), "skin_back": (3, 116), "pectoral": (364, 3), "pectoral_under": (442, 3), "pelvic": (364, 78), "pelvic_under": (412, 78),
          "caudal": (360, 194), "dorsal_1": (3, 215), "dorsal_2": (62, 215), "anal": (124, 218), "eye": (196, 220), "jaw": (446, 78), "flap": (240, 220)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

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


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


CAUDAL_EDGE = "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14 E15"


def fins():
    sink = 0.007
    on_back = lambda d, height, h=0.0: (d, float(top(d) + height), h)
    below = lambda d, height, h=0.0: (d, float(bot(d) - height), h)
    dorsal_1 = {"F": on_back(0.466, -sink), "M": on_back(0.497, -sink, 0.0038), "R": on_back(0.522, -sink, 0.0018),
                **{f"E{i}": on_back(*at) for i, at in enumerate([(0.482, 0.018), (0.500, 0.038), (0.516, 0.0475), (0.530, 0.0480), (0.539, 0.037), (0.540, 0.018), (0.547, 0.004)], 1)}}
    dorsal_2 = {"F": on_back(0.661, -sink), "M": on_back(0.692, -sink, 0.0030), "R": on_back(0.716, -sink, 0.0014),
                **{f"E{i}": on_back(*at) for i, at in enumerate([(0.678, 0.018), (0.696, 0.036), (0.712, 0.0445), (0.726, 0.0450), (0.735, 0.034), (0.737, 0.016), (0.746, 0.003)], 1)}}
    anal = {"F": below(0.568, -sink), "M": below(0.612, -sink, 0.0024), "R": below(0.648, -sink, 0.0010),
            **{f"E{i}": below(*at) for i, at in enumerate([(0.590, 0.014), (0.610, 0.0255), (0.624, 0.0285), (0.638, 0.0250), (0.662, 0.004)], 1)}}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.787), "A1": axis(0.870), "A2": axis(0.945)}
    edge = [(0.776, float(bot(0.776)) + 0.003), (0.806, 0.0110), (0.836, 0.0015), (0.852, 0.0025), (0.870, 0.0140), (0.906, 0.0320), (0.936, 0.0425), (0.960, 0.0375), (0.980, 0.0385),
            (0.996, 0.0570), (1.000, 0.0760), (0.988, 0.0880), (0.930, 0.0830), (0.870, 0.0735), (0.780, float(top(0.780)) - 0.003)]
    caudal.update({f"E{i}": (*at, 0.0) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.014, 0.004, 0.0022), "B1": (-0.014, -0.026, 0.0050), "B2": (-0.014, -0.056, 0.0022), "M": (0.042, -0.048, 0.0026),
                "E1": (0.030, -0.009, 0), "E2": (0.062, -0.028, 0), "E3": (0.083, -0.048, 0), "E4": (0.093, -0.068, 0), "E5": (0.090, -0.085, 0),
                "E6": (0.070, -0.096, 0), "E7": (0.032, -0.093, 0), "E8": (0.004, -0.076, 0)}
    pelvic = {"B0": (-0.010, 0.002, 0.0012), "B1": (-0.010, -0.027, 0.0030), "B2": (-0.010, -0.053, 0.0010),
              "E1": (0.025, -0.013, 0), "E2": (0.046, -0.033, 0), "E3": (0.053, -0.048, 0), "E4": (0.046, -0.060, 0), "E5": (0.018, -0.078, 0), "E6": (0.004, -0.079, 0)}
    dorsal_faces = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R"]
    return {
        "dorsal_1": Wedge(dorsal_1, dorsal_faces, ["F E3 E5 R"], "F E1 E2 E3 E4 E5 E6 E7"),
        "dorsal_2": Wedge(dorsal_2, dorsal_faces, ["F E3 E5 R"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        # the hind part of the tail fin has a bone of its own; the two meet in a straight line, on which it folds
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 E4", "A1 E4 E5", "A0 A1 E14 E15"], ["A0 E1 E3 E5", "A0 E5 E14 E15"], CAUDAL_EDGE),
        "caudal_tip": Wedge(caudal, ["A1 E5 E6", "A1 E6 E7 A2", "A2 E7 E8 E9", "A2 E9 E10 E11", "A2 E11 E12", "A1 A2 E12 E13", "A1 E13 E14"],
                            ["E5 E7 E12 E14", "E7 E9 E11 E12"], CAUDAL_EDGE),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7 E8", "B1 M E8 B2"], ["B0 E2 E4 E6", "B0 E6 E8 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 B2", "B2 E4 E5 E6"], ["B0 E2 E4 B2"], "B0 E1 E2 E3 E4 E5 E6"),
    }


PECTORAL = paired(0.163, 0.0560, 0.0250, 13.0, 3.0)
PELVIC = paired(0.405, 0.0430, 0.0170, 14.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[4:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0365, corner=0.066, half=0.042)


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 2.6


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.40, 0))
    meshes = [model.bone("body", "root", middle_of(0.14))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.09, z(0.092)))
    parts = fins()
    for name, parent, part in (("first_dorsal_fin", "rear_2", "dorsal_1"), ("anal_fin", "rear_3", "anal"), ("second_dorsal_fin", "tail", "dorsal_2")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(meshes[sum(i >= first for first in FIRST)], points, flat, attrs, side, inside)

    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]  # front of the snout
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, girth[j]) for j in corners], mirrored=side < 0)

    # The rounded front end of each bone, hidden in the one before until the joint bends: then its side comes
    # out on the outside of the bend. Reaching 45 degrees round, it covers the 42 of the curled shark.
    def sleeve(mesh, index, points):
        ring, turn = loft.rings[index], np.radians(45)
        reach = ring[WIDEST, 0] * np.sin(turn)
        ahead = section(STATIONS[index] - reach / LENGTH)
        centre = np.array([0, ahead[[0, -1], 1].mean(), 0])
        front = (ahead - centre) * (1, 0.96, 1) + centre
        front[:, 0] = ring[:, 0] * np.cos(turn)
        shown = [loft.flat[index] + (0.55 * DENSITY * reach, 0), loft.flat[index]]  # the skin close behind it, mirrored
        inside = (0, ring[[0, -1], 1].mean(), ring[0, 2])
        for a, b in zip(points, points[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[a], ring[a], ring[b], front[b])], [uv + corner for uv in (shown[0][a], shown[1][a], shown[1][b], shown[0][b])],
                         inside=inside, island="skin", mirrored=True)
    for number, (index, mesh) in enumerate(zip(FIRST, meshes[1:])):
        sleeve(mesh, index, range(POINTS if number >= 5 else POINTS - 1))  # the tail is lifted too, which shows its underside

    # Lower jaw: a low plate below the head, whose front edge is the arc of the mouth.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.019, 0.032, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 0.95, 0.100) for x in shares]
    drop = (0.011, 0.011, 0.009, 0.004)
    low = [np.array([x * LENGTH, max(0.002, underside(x * LENGTH, d) - fall), z(d)]) for (x, d), fall in zip(lips, drop)]
    high = [p + (0, 0.045, 0.012) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.020, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The large flaps of the nostrils hang down over the front of the mouth.
    def flap_uv(x, d):
        return LAYOUT["flap"][0] + x * LENGTH * DENSITY, LAYOUT["flap"][1] + (d - 0.012) * LENGTH * DENSITY
    at = {"a": (0.0, 0.0150), "b": (0.0230, 0.0170), "c": (0.0270, 0.0290), "d": (0.0150, 0.0405), "e": (0.0, 0.0400)}
    hang = dict(a=-0.004, b=-0.004, c=0.018, d=0.020, e=0.020)
    for side in (1, -1):
        for names in ("abcd", "ade"):
            points = [np.array([side * at[n][0] * LENGTH, max(0.001, underside(at[n][0] * LENGTH, at[n][1]) - hang[n]), z(at[n][1])]) for n in names]
            body.add(points, [flap_uv(*at[n]) for n in names], outward=(0, -1, 0), island="flap", attrs=[at[n] for n in names], mirrored=side < 0)

    # Eyes: long low domes on the upper side of the head, looking where that face looks.
    ring_a, ring_b = section(0.042), section(0.090)
    centre, normal, _, _ = frame_of([ring_a[2], ring_b[2], ring_b[3], ring_a[3]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.10, 1.0]) - normal * np.dot(normal, [0, 0.10, 1.0]))  # the hind corner sits a little higher
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.008) for a in angles], [eye_point(0.70, a, 0.036) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    ends = (0, *FIRST, len(loft.rings) - 1)
    model.add_far(loft, corner, {name: (a, b - (b == SPLIT)) for name, a, b in zip(CHAIN, ends, ends[1:])},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0085)
    tip = loft.rings[0]  # closes the front of the snout from afar
    model.far["body"].add([tip[0], tip[WIDEST], tip[-1], tip[WIDEST] * (-1, 1, 1)], [loft.flat[0][j] + corner + (0.6, 0) for j in (0, WIDEST, POINTS - 1, WIDEST)],
                          outward=(0, 0, -1), island="skin", mirrored=True)
    for index, name in zip(FIRST, CHAIN[1:]):
        sleeve(model.far[name], index, (0, 2, 4))

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "first_dorsal_fin"), ("dorsal_2", "second_dorsal_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin"), ("caudal_tip", "caudal_tip")):
        sides, island = ((1,), "caudal") if name.startswith("caudal") else ((1, -1), name)
        parts[name].add_to(model.mesh(bone), upright_frame, DENSITY, LAYOUT[island], island, sides=sides)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, DENSITY, LAYOUT[island], island, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, UNDER_DENSITY, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

# The brown net between the pale spots, from back to belly, and the spots themselves.
NET = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.66, 0.75, 0.82, 1.00],
       [(122, 88, 60), (128, 93, 63), (138, 100, 68), (146, 107, 74), (166, 128, 92), (204, 176, 142), (240, 229, 208), (247, 241, 228), (248, 242, 230)])
PALE = ([0.0, 0.30, 0.55, 0.75], [(206, 178, 132), (216, 190, 146), (232, 212, 174), (246, 236, 214)])
ORANGE, RUST, EDGE = (196, 119, 58), (148, 80, 46), (68, 44, 32)
# Saddles: place, half width there, how far down the girth they reach, how orange (1) or dark (0) they are.
SADDLES = [(0.082, 0.0120, 0.17, 0.60), (0.163, 0.0215, 0.60, 1.00), (0.246, 0.0080, 0.34, 0.00), (0.293, 0.0205, 0.64, 1.00), (0.385, 0.0150, 0.64, 0.15), (0.500, 0.0185, 0.70, 0.95),
           (0.584, 0.0150, 0.66, 0.50), (0.692, 0.0190, 0.74, 0.90), (0.762, 0.0120, 0.72, 0.20), (0.838, 0.0150, 0.80, 0.45), (0.920, 0.0140, 0.90, 0.20)]
GILLS = (0.1270, 0.1355, 0.1440, 0.1525, 0.1600)


def scatter(low, high, spacing, count, seed):
    """Places in a rectangle, none closer to another than `spacing` there: evenly strewn, but in no rows."""
    tries = np.arange(count)
    x = low[0] + (high[0] - low[0]) * paintkit.cell_random(tries, 0, seed)
    y = low[1] + (high[1] - low[1]) * paintkit.cell_random(tries, 1, seed)
    gaps = spacing(x, y)
    chosen = np.zeros((0, 3))
    for px, py, gap in zip(x, y, gaps):
        if np.isfinite(gap) and not (np.hypot(chosen[:, 0] - px, chosen[:, 1] - py) < (chosen[:, 2] + gap) / 2).any():
            chosen = np.vstack([chosen, (px, py, gap)])
    return chosen


def spots(x, y, places, share, seed, density, stretch=1.5):
    """Strength 0..1 of irregular round spots at the points (x, y); the radius is a share of the gap to the next."""
    result = np.zeros(np.shape(x))
    wobble = 0.30 * (paintkit.noise(x * 22, y * 22, seed + 3) - 0.5)
    for index, (px, py, gap) in enumerate(places):
        size, turn, longer = (float(paintkit.cell_random(index, n, seed)) for n in (5, 6, 7))
        radius = gap * share * (0.72 + 0.60 * size)
        near = (np.abs(x - px) < 2.2 * radius) & (np.abs(y - py) < 2.2 * radius)
        a, b = x[near] - px, y[near] - py
        c, s, longer = np.cos(np.pi * turn), np.sin(np.pi * turn), 1 + (stretch - 1) * longer
        distance = np.hypot((a * c + b * s) / longer ** 0.5, (b * c - a * s) * longer ** 0.5) * (1 + wobble[near])
        result[near] = np.maximum(result[near], np.clip((radius - distance) * density + 0.5, 0, 1))
    return result


def on_belly(t, d):
    """Where between back and belly the colour of a place comes from: the tip of the snout and the flesh in the
    tail fin have no white underside of their own."""
    return t * np.interp(d, [0.0, 0.012, 0.030, 0.780, 0.870], [0.62, 0.85, 1.0, 1.0, 0.62])


def form(t):
    """Light and shade painted along the body: a dim ridge, light on the shoulder, a turn into shadow over the belly."""
    return np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.66, 0.74, 0.84, 1.0], [0.92, 0.96, 1.03, 1.05, 1.01, 0.96, 0.94, 0.99, 1.0])[..., None]


def squiggles(a, b, seed):
    """Short dark worm lines, as they run through the orange saddles."""
    line = np.abs(paintkit.noise(a * 13, b * 13, seed) - 0.5)
    return paintkit.step(0.105, 0.040, line) * paintkit.step(0.30, 0.46, paintkit.noise(a * 9, b * 9, seed + 1))


def saddles(d, a, b, t):
    """Two shares per texel: how much it belongs to a saddle, and to the orange within; and the colour there."""
    whole, core, hue = np.zeros(d.shape), np.zeros(d.shape), np.zeros((*d.shape, 3))
    ragged = 0.0080 * (paintkit.noise(a * 4.5, b * 5.5, 4) - 0.5) * 2 + 0.0050 * (paintkit.noise(a * 12, b * 12, 5) - 0.5) * 2
    patchy = 0.40 * (paintkit.noise(a * 6, b * 6, 7) - 0.5)
    for at, half, reach, orange in SADDLES:
        off = np.abs(d + ragged - at)
        lower = np.clip(t / reach, 0, 1)
        width = half * (1.0 + 0.16 * lower) if at > 0.1 else half * np.sqrt(np.clip(1.05 - lower ** 2, 0, 1))  # a mere patch on the head
        ends = paintkit.step(reach * 1.06, reach * 0.88, t + 0.16 * (paintkit.noise(a * 5, b * 5, 6) - 0.5))
        here = paintkit.step(width * 1.04, width * 0.92, off) * ends
        rim = np.interp(lower, [0, 0.45, 1.0], [0.50, 0.62, 0.84])  # the dark border is widest on the back
        within = paintkit.step(width * (rim + 0.06), width * (rim - 0.06), off) * min(1.0, 0.45 + orange) * (orange > 0) * (1.0 if at > 0.1 else 0.7)
        tint = paintkit.mix(np.broadcast_to(np.array(RUST, float), hue.shape), ORANGE, np.clip(orange * (0.50 + 0.75 * lower) + patchy, 0, 1))
        hue = np.where((here > whole)[..., None], tint, hue)
        core = np.where(here > whole, within, core)
        whole = np.maximum(whole, here)
    return whole, core, hue


def paint_skin(mask, attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    round_ = t * np.interp(ring, np.arange(len(girths)), girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    dy, dx = y / LENGTH, x / LENGTH

    t_ = on_belly(t, d)
    net = paintkit.ramp(t_, *NET)
    fade = paintkit.step(0.74, 0.62, t_)
    # vague darker clouds, largest low on the flank where they stand in a row
    cloud = paintkit.step(0.52, 0.68, paintkit.noise(along * 2.6, round_ * 2.4, 1)) * np.interp(t_, [0, 0.35, 0.52, 0.66, 0.74], [0.25, 0.40, 0.75, 0.70, 0.0])
    net = paintkit.mix(net, (92, 62, 44), 0.62 * cloud)
    whole, core, hue = saddles(d, along, round_, t_)

    def spacing(a, s):
        place = np.interp(a, WAY, STATIONS)
        share = s / np.interp(place, STATIONS, girths)
        gap = np.interp(share, [0, 0.25, 0.45, 0.60, 0.74], [0.070, 0.074, 0.086, 0.112, 0.140])
        gap = gap * np.interp(place, [0, 0.06, 0.14, 0.22, 0.70, 1.0], [0.84, 0.84, 0.92, 1.0, 1.0, 1.10])
        eye = np.hypot((place - EYE["d"]) / 0.020, (share - 0.33) / 0.10) < 1
        # beside the middle of the back a spot would run into its own mirror image; those on it come at random, not in a row
        middle = (s < 0.036) & ((s > 0.012) | (paintkit.noise(a * 9, a * 0, 8) < 0.45))
        gills = (np.min([np.abs(place - at) for at in GILLS], axis=0) < 0.0036) & (share > 0.44) & (share < 0.70)
        return np.where((share > 0.74 - 0.07 * paintkit.noise(a * 5, s * 2, 9)) | gills | eye | middle | (place < 0.006), np.inf, gap)
    places = scatter((0.0, 0.0), (WAY[-1], 1.10), spacing, 34000, 11)
    marks = spots(along, round_, places, 0.435, 21, DENSITY)
    # The dark border of a saddle swallows most spots; in its orange only the lowest ones show.
    marks = marks * (1 - whole * np.interp(t_, [0, 0.35, 0.60], [0.93, 0.80, 0.35]))
    colour = paintkit.mix(net, EDGE, 0.86 * whole * (1 - core) * np.interp(t_, [0, 0.45, 0.75], [1.0, 0.85, 0.55]))
    colour = paintkit.mix(colour, hue, 0.94 * whole * core)
    colour = paintkit.mix(colour, EDGE, 0.62 * whole * core * squiggles(along, round_, 31))
    dim = 1 - 0.40 * cloud
    colour = paintkit.mix(colour, paintkit.ramp(t_, *PALE), 0.86 * marks * dim * np.interp(t_, [0, 0.66, 0.76], [1, 0.9, 0.5]))
    colour *= (1 + fade * 0.10 * (paintkit.noise(along * 2.2, round_ * 2.6, 2) - 0.5))[..., None]
    colour *= form(t_)

    # Head: pale lids round the eye, the spiracle close behind it, five short gill slits above the pectoral fin.
    lid = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (dy - EYE["y"] - 0.10 * (d - EYE["d"])) * LENGTH / EYE["high"] * 1.15)
    colour = paintkit.mix(colour, (222, 194, 146), 0.50 * paintkit.step(1.46, 1.26, lid) * (k > 1))
    colour *= (1 - 0.20 * (lid > 1.42) * paintkit.step(1.95, 1.46, lid) * (k > 1))[..., None]
    spiracle = np.hypot((d - 0.0885) / 0.0026, (dy - 0.0500) / 0.0036)
    colour = paintkit.mix(colour, (224, 196, 148), 0.60 * (spiracle < 1.9))
    colour = np.where((spiracle < 1.0)[..., None], (70, 48, 38), colour)
    for i, at in enumerate(GILLS):
        base, height = 0.0240 + 0.0022 * i, 0.0180 - 0.0014 * i
        up = (dy - base) / height
        line = at + 0.0035 * np.clip(up, 0, 1) ** 2 - 0.0012 * up
        inside = (up > 0) & (up < 1)
        colour = paintkit.mix(colour, (214, 184, 140), 0.50 * inside * (d < line) * (d > line - 0.0032))
        colour = paintkit.mix(colour, (70, 44, 34), 0.86 * inside * paintkit.step(0.0021, 0.0009, np.abs(d - line - 0.0010)))

    # Underside of the head: nostrils, the furrows at the corner of the mouth, its dark arc.
    below = k > 5.0
    arc = mouth_at(dx)
    nostril, _ = paintkit.polyline_distance(dx, d, [(0.0310, 0.0170), (0.0265, 0.0195), (0.0245, 0.0240)])
    colour = paintkit.mix(colour, (86, 54, 46), 0.85 * (k > 4.6) * paintkit.step(0.0030, 0.0014, nostril))
    furrow, _ = paintkit.polyline_distance(dx, d, [(0.0420, 0.0660), (0.0470, 0.0620), (0.0480, 0.0550)])
    colour = paintkit.mix(colour, (166, 122, 102), 0.6 * (k > 4.2) * paintkit.step(0.0021, 0.0006, furrow))
    gape = below & (dx < 0.030) & (d > arc - 0.0018) & (d < arc + 0.007 * paintkit.step(1.0, 0.7, dx / MOUTH["half"]))
    colour = np.where(gape[..., None], (84, 44, 42), colour)

    # soft shadow behind the root of the pectoral fin and along the foot of the fins on the back
    root = np.hypot((d - 0.196) / 0.036, (dy - 0.0230) / 0.0080)
    colour *= (1 - 0.20 * paintkit.step(1.0, 0.55, root) * (k > 3) * (k < 6))[..., None]
    on_back = ((d > 0.468) & (d < 0.524)) | ((d > 0.663) & (d < 0.718))
    colour *= (1 - 0.18 * paintkit.step(0.045, 0.015, round_) * on_back)[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(1 - x * LENGTH / np.interp(d, STATIONS, girths), *NET)
    behind = d - mouth_at(x)
    colour = paintkit.mix(colour, (228, 192, 174), 0.6 * paintkit.step(0.0060, 0.002, behind))
    colour = paintkit.mix(colour, (150, 100, 90), 0.8 * paintkit.step(0.0018, 0.0004, behind))
    colour *= (1 - 0.07 * (behind > 0.0060) * (behind < 0.0086))[..., None]
    return colour


def paint_flap(attrs):
    """Pale brown skin with a lighter fringe and a dark line where it hangs over the mouth."""
    x, d = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(d, [0.015, 0.028, 0.040], [(238, 224, 202), (222, 196, 166), (204, 170, 138)])
    edge, _ = paintkit.polyline_distance(x, d, [(0.0230, 0.0170), (0.0270, 0.0290), (0.0150, 0.0405), (0.0, 0.0400)])
    colour = paintkit.mix(colour, (134, 92, 74), 0.7 * paintkit.step(0.0022, 0.0006, edge))
    return paintkit.mix(colour, (196, 164, 136), 0.6 * paintkit.step(0.0016, 0.0004, x))


def paint_eye(attrs):
    """A cat's eye: bronze-grey iris, the pupil a level slit, pale lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, -0.1, 0.55, 1.0], [(168, 140, 100), (146, 118, 84), (112, 90, 68), (64, 50, 42)])
    pupil = np.hypot(a / (0.70 * EYE["long"]), (b + 0.06 * a) / (0.25 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (16, 13, 15), colour)
    colour = np.where((rim > 0.88)[..., None], (44, 32, 28), colour)
    colour = np.where((rim > 0.97)[..., None], (230, 210, 166), colour)
    return np.where((np.maximum(np.abs(a + 0.036), np.abs(b - 0.022)) < 0.0095)[..., None], (236, 238, 236), colour)


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    outline = [point / LENGTH for point in part.outline]
    edge, _ = paintkit.polyline_distance(p, q, outline)
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b = p * LENGTH, q * LENGTH
    if name.endswith("_under"):
        colour = np.broadcast_to(np.array((243, 233, 214), float), (*p.shape, 3)).copy()
        colour = paintkit.mix(colour, (188, 156, 124), 0.65 * paintkit.step(0.016, 0.003, edge) * (p > 0.003))
        return colour * (1 + 0.06 * (paintkit.noise(a * 6, b * 6, 5) - 0.5))[..., None]
    pale, clear = (226, 204, 164), 0.0052
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = paintkit.ramp(share, [0, 0.35, 1.0], [(146, 107, 74), (124, 88, 60), (112, 79, 55)])
        colour = paintkit.mix(colour, (84, 56, 40), 0.55 * paintkit.step(0.50, 0.66, paintkit.noise(a * 3.4, b * 3.4, 12)))
        gap, size, seed = 0.150, 0.37, 31 if name == "pectoral" else 38
    elif name == "anal":
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(150, 114, 82), (186, 152, 116)])
        colour = paintkit.mix(colour, (92, 62, 44), 0.6 * paintkit.step(0.014, 0.008, np.abs(p - 0.606)))
        gap, size, seed = 0.130, 0.33, 42
    elif name == "caudal":
        height = q - 0.5 * (top(p) + bot(p))
        colour = paintkit.ramp(height, [-0.055, -0.02, 0.0, 0.02], [(178, 144, 108), (166, 130, 94), (146, 107, 74), (124, 90, 62)])
        ragged = 0.006 * (paintkit.noise(a * 5, b * 5, 14) - 0.5) * 2
        for at, half, tint in ((0.838, 0.0150, (112, 66, 42)), (0.920, 0.0140, (84, 54, 38)), (0.988, 0.010, (84, 54, 38))):
            colour = paintkit.mix(colour, tint, 0.85 * paintkit.step(half, half * 0.7, np.abs(p + 0.25 * height + ragged - at)) * np.interp(height, [-0.045, -0.015], [0.55, 1.0]))
        gap, size, seed = 0.112, 0.36, 45
    else:
        # the saddle below climbs up the front half of the fin
        foot = SADDLES[5 if name == "dorsal_1" else 7][0]
        height = q - top(p)
        colour = paintkit.ramp(height, [0, 0.05], [(138, 100, 70), (158, 122, 88)])
        behind = p - (foot + 0.004) - 0.42 * height + 0.004 * (paintkit.noise(a * 7, b * 7, 15) - 0.5) * 2
        colour = paintkit.mix(colour, EDGE, 0.80 * paintkit.step(0.012, 0.008, behind))
        colour = paintkit.mix(colour, paintkit.mix(np.broadcast_to(np.array(ORANGE, float), colour.shape), RUST, np.clip(height / 0.06, 0, 0.55)), paintkit.step(0.003, -0.001, behind))
        colour = paintkit.mix(colour, EDGE, 0.55 * squiggles(a, b, 51) * (behind < 0))
        gap, size, seed = 0.125, 0.34, 49
    colour *= (1 + 0.10 * (paintkit.noise(a * 4, b * 4, seed) - 0.5))[..., None]
    def spacing(u, v):  # small and close at the root of the paired fins, large towards their edge
        return gap * (np.interp(u / LENGTH / high[0], [0.1, 0.7], [0.58, 1.0]) if name in ("pectoral", "pelvic") else np.ones(u.shape))
    places = scatter(low * LENGTH, high * LENGTH, spacing, 2500, seed)
    off, _ = paintkit.polyline_distance(places[:, 0] / LENGTH, places[:, 1] / LENGTH, outline)
    places = places[off > clear]  # none is cut in half by the edge
    show = 0.80 * np.ones(p.shape)
    if name.startswith("dorsal"):
        show = 0.70 * (behind > 0.010)
    colour = paintkit.mix(colour, pale, show * spots(a, b, places, size, seed, DENSITY, stretch=2.0))
    return paintkit.mix(colour, (214, 188, 146), 0.60 * paintkit.step(0.0042, 0.0018, edge))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha[mask] = True
    show("skin", lambda mask, attrs: paint_skin(mask, attrs, girths))
    show("jaw", lambda mask, attrs: paint_jaw(attrs, girths))
    show("flap", lambda mask, attrs: paint_flap(attrs))
    show("eye", lambda mask, attrs: paint_eye(attrs))
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda mask, attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations.

ENDS = (0.0, *JOINTS, 1.0)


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
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * 1 / 3 + swing(JOINTS[0], phase) * 2 / 3), 0.0, 0))


def turned(yaw, pitch, roll):
    """A direction in space: rolled about the body's length, then tilted, then turned; in degrees. Positive
    yaw turns the tail towards +X, positive pitch lifts it."""
    (cy, sy), (cx, sx), (cz, sz) = [(np.cos(a), np.sin(a)) for a in np.radians([yaw, -pitch, roll])]
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])


# The ring: for each bone of the row how far it is turned against the one before, how much it is lifted and how
# far it is rolled over. The tail climbs over the head and lies across the eyes, its fin flat on them.
RING = {"body": (0, 0, 0), "middle": (41, 0, 0), "middle_2": (42, 0, 0), "rear": (41, 0, 0), "rear_2": (38, 0, 0), "rear_3": (36, 0, 0),
        "tail": (32, 13, 10), "tail_2": (30, 19, 36), "caudal_fin": (32, 1, 76), "caudal_tip": (-10, -15, 80)}


def ring_pose():
    """Rotation of every bone for the ring as the file wants it, and the place of the root that puts the middle of the ring at x = 0, z = 0."""
    heights = lambda d: float(top(d) + bot(d)) / 2 * LENGTH
    pivots = [np.array([0, heights(d), z(d)]) for d in (0.14, *JOINTS)]
    total = sum(turn for turn, _, _ in RING.values())
    yaw, before, at, rotations, outline = -0.5 * total + 14, np.eye(3), pivots[0], {}, []
    for index, (bone, (turn, lift, roll)) in enumerate(RING.items()):
        yaw += turn
        now = turned(yaw, lift, roll)
        local = before.T @ now
        x, y, zed = np.arctan2(local[2, 1], local[2, 2]), np.arcsin(-local[2, 0]), np.arctan2(local[1, 0], local[0, 0])
        rotations[bone] = tuple(np.degrees([-x, -y, zed]))
        for d in np.linspace(ENDS[index], ENDS[index + 1], 9):
            for side in (1, -1):
                outline.append(at + now @ (np.array([side * half_width(d) * LENGTH, 0, z(d)]) - pivots[index] * (1, 0, 1)))
        if index + 1 < len(pivots):
            at = at + now @ (pivots[index + 1] - pivots[index])
        before = now
    outline = np.array(outline)
    middle = (outline.min(axis=0) + outline.max(axis=0)) / 2
    return rotations, (middle[0], 0.0, -middle[2]), float(np.ptp(outline[:, [0, 2]], axis=0).max() / LENGTH)


def animations():
    clips = {}

    # At rest: it lies on its belly and pectoral fins, slightly curved, and only pumps water over its gills.
    idle = animkit.Clip(3.0, 36)
    for bone, lift, bend, sway in (("body", 0, -5.0, 0.0), ("middle", 0, 4.0, 0.0), ("middle_2", 0, 4.0, 0.0), ("rear", 0, 5.0, 0.0), ("rear_2", 0, 5.0, 0.0), ("rear_3", 0, 5.0, 0.0),
                                   ("tail", 0, 5.0, 0.3), ("tail_2", 0, 5.0, 0.4), ("caudal_fin", 1, 5.0, 0.7), ("caudal_tip", 0, 4.0, 0.6)):
        idle.rotate(bone, lambda phase, l=lift, b=bend, s=sway: (l, b + s * animkit.sine(phase, 1), 0))
    idle.hold("anal_fin", "rotation", (0, 0, 42))  # it gives way to the side on the ground
    idle.rotate("jaw", lambda phase: (0.4 + 2.6 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * 1.0 * animkit.sine(phase, 1, 60)))
    clips["idle"] = idle

    # Cruising just above the ground: a slow wave through all of the body, the pectoral fins held out level.
    swim = animkit.Clip(1.1, 24)
    undulate(swim, ([0, 0.2, 0.5, 0.8, 1.0], [0.024, 0.018, 0.042, 0.070, 0.084]), 0.95)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (9 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 6))
    clips["swim"] = swim

    dart = animkit.Clip(0.28, 12)
    undulate(dart, ([0, 0.2, 0.5, 0.8, 1.0], [0.034, 0.025, 0.056, 0.090, 0.106]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, sign * 6))
    clips["dart"] = dart

    # On land: it stays on its belly and throws head and tail to the same side, then to the other, rolling
    # so that both ends come off the ground. After the burst it lies still for a moment, with a last twitch.
    flop = animkit.Clip(1.5, 30)

    def beat(phase):
        return np.sin(2 * np.pi * 3 * phase) * (1.0 if phase < 2 / 3 else 0.16)
    for bone, degrees in zip(CHAIN, (-24, 13, 13, 13, 13, 12, 11, 10, 8, 6)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * beat(phase), 0))
    flop.rotate("root", lambda phase: (0, 0, -14 * beat(phase)))
    flop.track("root", "position", lambda phase: (0, 0.12 * abs(beat(phase)), 0))
    flop.rotate("jaw", lambda phase: (1 + 5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 10 * max(0.0, s * beat(phase)))))
    clips["flop"] = flop

    # Threatened: curled into a ring on the ground, the tail over the eyes. It holds still and only breathes, slowly.
    curl = animkit.Clip(2.5, 30)
    rotations, place, _ = ring_pose()
    for bone, rotation in rotations.items():
        curl.hold(bone, "rotation", rotation)
    curl.hold("root", "position", place)
    curl.rotate("jaw", lambda phase: (1.2 - 1.2 * np.cos(2 * np.pi * phase), 0, 0))
    # On the inside of the bend there is no room for the fins: they lie back along the flank.
    curl.hold("pectoral_right", "rotation", (0, 52, 0))
    curl.hold("pectoral_left", "rotation", (0, -34, 0))
    curl.hold("pelvic_right", "rotation", (0, 45, 0))
    curl.hold("anal_fin", "rotation", (0, 0, 42))
    clips["curl"] = curl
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
    print(f"the ring is {ring_pose()[2]:.3f} of the length across")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(1.5, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
