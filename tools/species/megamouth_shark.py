"""Megamouth shark (Megachasma pelagios): model, texture and animations.

    python tools/species/megamouth_shark.py            writes the three asset files
    python tools/species/megamouth_shark.py --layout   writes a texture that shows the layout instead

An animal of 500 cm total length at real size: 16 units to the block, so 80 units from the lower lip to the tip
of the upper lobe of the tail. Proportions are shares of that length, `d` behind the lower lip and `y` above the
ground, measured on a photograph of a whole young one from the side; the heavier head, the longer gill slits
and the narrower pectoral fins of adults follow photographs of stranded ones.

The mouth lies at the front end. Its lower jaw is a piece of the skin on the bone `jaw`, with a thick lip that stands out
beyond the snout. What only shows when it sinks lies ready inside the head: the white band below the upper lip, palate and
gullet on the body; the floor and the skin that spans the corner of the mouth on the jaw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "megamouth_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 6.0  # texels per unit
LENGTH = 80.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.1160, 0.0570, 0.0250),
    (0.006, 0.1260, 0.0370, 0.0425),
    (0.020, 0.1375, 0.0195, 0.0580),
    (0.042, 0.1485, 0.0095, 0.0695),
    (0.072, 0.1570, 0.0055, 0.0765),
    (0.108, 0.1635, 0.0025, 0.0800),  # the hinge and the corner of the mouth
    (0.155, 0.1665, 0.0025, 0.0810),
    (0.215, 0.1655, 0.0040, 0.0785),
    (0.247, 0.1642, 0.0055, 0.0765),
    (0.279, 0.1628, 0.0072, 0.0740),
    (0.340, 0.1598, 0.0112, 0.0683),
    (0.405, 0.1565, 0.0175, 0.0608),
    (0.470, 0.1530, 0.0270, 0.0525),
    (0.545, 0.1500, 0.0375, 0.0450),
    (0.620, 0.1445, 0.0555, 0.0350),
    (0.695, 0.1395, 0.0750, 0.0255),
    (0.750, 0.1400, 0.0850, 0.0190),
    (0.795, 0.1495, 0.0960, 0.0115),
    (0.845, 0.1665, 0.1190, 0.0055),
    (0.900, 0.1890, 0.1560, 0.0008),
])
JOINTS = (0.470, 0.695, 0.750)  # body | rear | tail | tail fin
SLITS = (0.215, 0.231, 0.247, 0.263, 0.279)
# Cross-sections: for the nine points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Point 5 is the lip on the head.
HEAD_SHAPE = [(0.30, 0.022), (0.58, 0.085), (0.81, 0.190), (0.95, 0.330), (1.00, 0.490), (0.985, 0.660), (0.87, 0.810), (0.64, 0.920), (0.33, 0.982)]
BODY_SHAPE = [(0.29, 0.025), (0.55, 0.095), (0.78, 0.205), (0.94, 0.350), (1.00, 0.510), (0.955, 0.670), (0.82, 0.810), (0.59, 0.920), (0.30, 0.980)]
REAR_SHAPE = [(0.28, 0.030), (0.54, 0.110), (0.77, 0.225), (0.94, 0.365), (1.00, 0.510), (0.93, 0.655), (0.76, 0.790), (0.53, 0.905), (0.27, 0.975)]
POINTS = 11
RIDGE = 5


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from the head to the trunk and the slender tail."""
    shapes = np.array([HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, REAR_SHAPE])
    return [tuple(np.interp(d, [0, 0.110, 0.300, 0.680], shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)


def ring_at(d):
    return int(np.argmin(np.abs(STATIONS - d)))


FRONT, REAR, TAIL = (ring_at(joint) for joint in JOINTS)
HINGE = ring_at(0.108)
MOUTH_LINE = [0.0985, 0.0980, 0.0962, 0.0925, 0.0865, 0.0785]  # height at which the jaws meet, from the front to the corner
SETBACK = [0.0100, 0.0090, 0.0065, 0.0030, 0.0005, 0.0]  # how far the snout stays behind the lower lip
LIP = [1.10, 1.075, 1.055, 1.040, 1.025, 1.0]  # how far the lower lip stands out sideways
ROLL = [1.20, 1.14, 1.100, 1.075, 1.055, 1.0]  # the same for the thickest part of the lip, a little lower
ROUNDED = {0: [0.0080, 0.0075, 0.0060, 0.0035, 0.0010, 0, 0.0003, 0.0012, 0.0024, 0.0032, 0.0034],  # how far forehead and chin give way at the first rings
           1: [0.0050, 0.0045, 0.0035, 0.0020, 0.0005, 0, 0.0003, 0.0010, 0.0035, 0.0065, 0.0080], 2: [0.0020, 0.0020, 0.0015, 0.0010, 0, 0, 0, 0.0005, 0.0020, 0.0040, 0.0050]}
# A hollow behind the eye, and behind it the swelling of the jaw muscles: (ring, point) and its share of the half width.
RELIEF = {3: {4: 1.015}, 4: {3: 0.985, 4: 0.970}, 5: {3: 0.960, 4: 0.955}, 6: {3: 1.015, 4: 1.030, 5: 1.015}}


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    height = float(top(d) - bot(d))
    points = [[0.0, 0.0], *[list(p) for p in shape_at(d)], [0.0, 1.0]]
    shift = np.zeros(POINTS)
    if i <= HINGE:
        before, line = points[RIDGE][1], (float(top(d)) - MOUTH_LINE[i]) / height
        for k in range(1, RIDGE + 1):
            points[k][1] *= line / before
        for k in range(RIDGE + 1, POINTS - 1):
            points[k][1] = 1 - (1 - points[k][1]) * (1 - line) / (1 - before)
        shift[:RIDGE + 1] = SETBACK[i]
        shift += np.array(ROUNDED.get(i, [0] * POINTS))
    for k, factor in RELIEF.get(i, {}).items():
        points[k][0] *= factor
    return np.array([(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * height) * LENGTH, z(d + s)) for (fx, fy), s in zip(points, shift)], float)


# On the blunt head the skin runs outwards as much as backwards: the texture advances with the way along the flank.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
RINGS = [section(i) for i in range(len(STATIONS))]
SHARES = np.array([Loft.share(ring) for ring in RINGS])
GIRTHS = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])


def jaw_point(i, k):
    """The lower jaw follows the rings, but its lip is a thick roll that lies ahead of the snout. The point `RIDGE + 0.4`
    is the one where that roll stands out most."""
    ring, setback = RINGS[i], SETBACK[i] * LENGTH
    if k == RIDGE:
        return ring[k] * (LIP[i], 1, 1) - (0, 0, 0.72 * setback)
    if k == RIDGE + 0.4:
        middle = ring[RIDGE] * 0.6 + ring[RIDGE + 1] * 0.4
        return np.array([ring[RIDGE][0] * ROLL[i], middle[1], z(STATIONS[i])])
    return ring[k].copy()


EYE = dict(d=0.0610, y=0.1115, long=0.0066, high=0.0056)  # half axes
EYE_DENSITY = 9

LAYOUT = {"skin": (3, 3), "caudal": (3, 142), "pectoral": (150, 142), "pectoral_under": (254, 142), "pelvic": (360, 142), "pelvic_under": (400, 142), "dorsal_1": (350, 190), "dorsal_2": (400, 190), "anal": (440, 190),
          "eye": (450, 142), "snout_tip": (470, 142), "chin_tip": (470, 160), "band": (150, 262), "palate": (230, 262), "floor": (310, 262), "gullet": (400, 262), "web": (445, 262)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, density=DENSITY):
        self.points = {name: np.array(point, float) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        self.density = density
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.points[name][:2]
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
    dorsal_1 = {"F": (0.374, 0.1570, 0), "M": (0.415, 0.1510, 0.0065), "R": (0.450, 0.1500, 0.0022), "C": (0.427, 0.1715, 0.0035),
                **edge_points([(0.405, 0.1715), (0.426, 0.1850), (0.4400, 0.1910), (0.4480, 0.1895), (0.4510, 0.1805), (0.4520, 0.1640), (0.4680, 0.1560)])}
    dorsal_2 = {"F": (0.594, 0.1435, 0), "M": (0.611, 0.1400, 0.0030), "R": (0.626, 0.1385, 0.0012),
                **edge_points([(0.6090, 0.1560), (0.6180, 0.1625), (0.6250, 0.1620), (0.6280, 0.1550), (0.6290, 0.1470), (0.6400, 0.1440)])}
    anal = {"F": (0.653, 0.0670, 0), "M": (0.668, 0.0720, 0.0026), "R": (0.682, 0.0750, 0.0010),
            **edge_points([(0.6680, 0.0540), (0.6780, 0.0475), (0.6850, 0.0485), (0.6870, 0.0570), (0.6870, 0.0660), (0.6960, 0.0690)])}
    caudal = {"A0": (0.752, 0.1125, 0.0065), "A1": (0.800, 0.1200, 0.0050), "A2": (0.860, 0.1450, 0.0036), "A3": (0.920, 0.1790, 0.0022), "T": (0.966, 0.2110, 0.0008), "L1": (0.805, 0.0800, 0.0040), "L2": (0.850, 0.0480, 0.0020),
              **edge_points([(0.745, 0.1370), (0.795, 0.1515), (0.850, 0.1735), (0.905, 0.1995), (0.955, 0.2240), (0.987, 0.2390), (1.000, 0.2420), (0.9930, 0.2280), (0.9790, 0.2090), (0.9680, 0.2060), (0.9300, 0.1660),
                             (0.8920, 0.1290), (0.8700, 0.1040), (0.8660, 0.0860), (0.8720, 0.0580), (0.8830, 0.0310), (0.8820, 0.0200), (0.8730, 0.0195), (0.8380, 0.0400), (0.7900, 0.0690), (0.745, 0.0880)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.003, 0.0025), "B1": (-0.022, -0.027, 0.0080), "B2": (-0.022, -0.057, 0.0020), "M": (0.050, -0.036, 0.0055), "N": (0.115, -0.060, 0.0030),
                **edge_points([(0.045, -0.006), (0.095, -0.023), (0.135, -0.043), (0.1650, -0.0640), (0.1830, -0.0830), (0.1870, -0.0930), (0.1810, -0.1000), (0.1650, -0.1000), (0.125, -0.0900), (0.075, -0.0780), (0.040, -0.0720), (0.012, -0.0730)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0015), "B1": (-0.012, -0.018, 0.0032), "B2": (-0.012, -0.038, 0.0010),
              **edge_points([(0.018, -0.012), (0.036, -0.030), (0.0420, -0.0420), (0.0370, -0.0480), (0.017, -0.0440), (0.003, -0.0520)])}
    small = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6"]
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 C M", "E1 E2 C", "C E2 E3 E4", "C E4 E5", "M C E5 E6", "M E6 R", "R E6 E7"], ["F E3 E4 R", "R E4 E6 E7"], "F " + edges(7)),
        "dorsal_2": Wedge(dorsal_2, small, ["F E2 E3 R", "R E3 E5 E6"], "F " + edges(6)),
        "anal": Wedge(anal, small, ["F E2 E3 R", "R E3 E5 E6"], "F " + edges(6)),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 A3", "A3 E4 E5 T", "T E5 E6", "T E6 E7 E8", "T E8 E9", "T E9 E10", "A3 T E10 E11", "A2 A3 E11 E12", "A1 A2 E12 E13", "A1 E13 E14 L1", "L1 E14 E15 L2", "L2 E15 E16",
                                 "L2 E16 E17 E18", "L2 E18 E19", "L1 L2 E19 E20", "A0 A1 L1", "A0 L1 E20 E21"],
                        ["E1 E3 E12 E21", "E3 E5 E11 E12", "E5 E7 E9 E11", "E21 E12 E14 E20", "E20 E14 E16 E18"], edges(21)),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 N M", "E2 E3 N", "N E3 E4", "N E4 E5", "N E5 E6", "N E6 E7", "N E7 E8", "N E8 E9", "M N E9 E10", "M E10 E11", "B1 M E11 B2", "B2 E11 E12"],
                          ["B0 E1 E11 B2", "E1 E3 E9 E11", "E3 E5 E7 E9"], "B0 " + edges(12)),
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


PECTORAL = paired(0.284, 0.0680, 0.0550, 13.0, 4.0)
PELVIC = paired(0.553, 0.0310, 0.0560, 42.0, -4.0)

# ---- the mouth

JAW_DOWN, JAW_SHIFT, JAW_WIDE = 35.0, np.array([0.0, -0.5, -1.3]), 1.03
PIVOT = np.array([0.0, MOUTH_LINE[HINGE] * LENGTH, z(STATIONS[HINGE])])


def closed(point):
    """Where a point that belongs at this place when the mouth is open lies while it is closed, as a part of the jaw."""
    angle, moved = np.radians(JAW_DOWN), np.asarray(point, float) - JAW_SHIFT - PIVOT
    c, s = np.cos(angle), np.sin(angle)
    return PIVOT + np.array([moved[0] / JAW_WIDE, c * moved[1] - s * moved[2], s * moved[1] + c * moved[2]])


def inset(point, share, rise=0.0):
    """Towards the middle between the corners of the mouth."""
    return np.array([point[0] * share, point[1] + rise, PIVOT[2] + (point[2] - PIVOT[2]) * share])


def lips(upper):
    """The edge of a jaw from the middle of its front to the corner of the mouth."""
    line = [RINGS[i][RIDGE] if upper else jaw_point(i, RIDGE) for i in range(HINGE + 1)]
    return [line[0] * (0, 1, 1), *line]


def add_mouth(model):
    body, jaw = model.mesh("body"), model.mesh("jaw")
    fade = np.array([1, 1, 1, 1, 0.9, 0.65, 0.15])  # everything flattens towards the corner

    def lay(mesh, island, rows, way, look, scale):
        """Strips of skin between rows of points; the picture is a fan seen from above or, for the band, a strip."""
        ox, oy = LAYOUT[island]
        for side in (1, -1):
            for r in range(len(rows) - 1):
                for i in range(len(rows[0]) - 1):
                    at = [(r, i), (r, i + 1), (r + 1, i + 1), (r + 1, i)]
                    points = [rows[a][b] for a, b in at]
                    spots = [way(a, b, rows[a][b]) for a, b in at]
                    mesh.add([p * (side, 1, 1) for p in points], [(ox + u * scale, oy + v * scale) for u, v in spots], outward=np.array(look(np.mean(points, axis=0))) * (side, 1, 1), island=island,
                             attrs=[(*spot, a) for spot, (a, _) in zip(spots, at)], mirrored=side < 0)

    upper, lower = lips(True), lips(False)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(upper, axis=0), axis=1))])
    below = [inset(p, 0.925, -1.45 * f) for p, f in zip(upper, fade)]
    lay(body, "band", [[inset(p, 0.975, 0.06) for p in upper], below], lambda a, b, p: (a * 1.5, along[b]), lambda p: (p[0], 0, p[2] - PIVOT[2]), DENSITY)
    flat = lambda a, b, p: (p[0], p[2] - z(0))
    vault = [below, [inset(p, 0.80, -0.5 * f) for p, f in zip(upper, fade)], [inset(p, 0.45, 0.9 * f + 0.3) for p, f in zip(upper, fade)], [np.array([0, PIVOT[1] + 1.4, PIVOT[2]])] * 7]
    lay(body, "palate", vault, flat, lambda p: (0, -1, 0), 5.0)
    basin = [lower, [inset(p, 0.93, 0.12 * f) for p, f in zip(lower, fade)], [inset(p, 0.84, -max(1.0 * f, 0.7)) for p, f in zip(lower, fade)], [inset(p, 0.45, -max(1.9 * f, 1.7)) for p, f in zip(lower, fade)], [np.array([0, PIVOT[1] - 1.8, PIVOT[2]])] * 7]
    lay(jaw, "floor", basin, flat, lambda p: (0, 1, 0), 5.0)

    # The gullet, a dark sack behind the jaws.
    w, y0, low = RINGS[HINGE][RIDGE, 0], PIVOT[1], RINGS[HINGE][-1, 1]
    mouth = np.array([(0, y0 + 1.4, 0), (0.45 * w, y0 + 0.45, 0), (0.925 * w, y0 - 0.22, 0), (0.90 * w, y0 - 2.6, 0), (0.58 * w, low + 1.0, 0), (0, low + 0.7, 0)])
    centre = np.array([0, y0 - 1.6, 0])
    sack = [mouth + (0, 0, PIVOT[2]), (mouth - centre) * (0.62, 0.62, 1) + centre + (0, 0, PIVOT[2] + 4.5)]
    gx, gy = LAYOUT["gullet"]
    shares = Loft.share(mouth)
    for side in (1, -1):
        for k in range(5):
            at = [(0, k), (1, k), (1, k + 1), (0, k + 1)]
            points = [sack[a][b] for a, b in at]
            mean = np.mean(points, axis=0)
            body.add([p * (side, 1, 1) for p in points], [(gx + a * 24, gy + shares[b] * 74) for a, b in at], outward=((centre - mean) * (1, 1, 0)) * (side, 1, 1), island="gullet", attrs=[(float(a), shares[b]) for a, b in at], mirrored=side < 0)
        for names in ((0, 1, 2, 3), (0, 3, 4, 5)):
            body.add([sack[1][k] * (side, 1, 1) for k in names], [(gx + 26 + sack[1][k][0] * 4, gy + (sack[1][0][1] - sack[1][k][1]) * 4) for k in names], outward=(0, 0, -1), island="gullet", attrs=[(1.4, 0.5)] * 4, mirrored=side < 0)

    # The skin that spans the corner of the open mouth: it hangs on the jaw and slips up inside the cheek when that closes.
    wx, wy = LAYOUT["web"]
    behind = np.array([upper[6][0] * 0.90, PIVOT[1], PIVOT[2] + 1.8])  # it begins behind the hinge, as the jaw slides forwards
    head = [closed(p + (0, rise, 0)) for p, rise in ((behind, 0.8), (inset(upper[6], 0.90), 0.6), (inset(upper[5], 0.90), 0.5), (inset(upper[4], 0.90), 0.5))]
    foot = [closed(behind * (0.80, 1, 1) - (0, 2.6, 0)), *(inset(lower[i], 0.90, -0.1) for i in (6, 5, 4, 3))]
    head[3] = foot[3] + (head[3] - foot[3]) * 0.62
    for side in (1, -1):
        for i in range(4):
            names = [foot[i], foot[i + 1], head[i + 1] if i < 3 else foot[4], head[i]]
            spots = [((PIVOT[2] - p[2]) * 5.0, (p[1] - foot[4][1]) * -5.0) for p in names]
            jaw.add([p * (side, 1, 1) for p in names], [(wx + 20 + u, wy + 32 + v) for u, v in spots], outward=(side, 0, 0), island="web", attrs=[(u / 5, -v / 5) for u, v in spots], mirrored=side < 0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    i = int(np.searchsorted(STATIONS, EYE["d"])) - 1
    a, b = RINGS[i], RINGS[i + 1]
    share = (EYE["d"] - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    line = a + (b - a) * share
    k = int(np.sum(line[:, 1] > EYE["y"] * LENGTH)) - 1
    _, normal, _, _ = frame_of([a[k], b[k], b[k + 1], a[k + 1]])
    normal = normal if normal[0] > 0 else -normal
    t = (line[k, 1] - EYE["y"] * LENGTH) / (line[k, 1] - line[k + 1, 1])
    spot = line[k] + (line[k + 1] - line[k]) * t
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
    body, jaw = meshes[0], model.bone("jaw", "body", PIVOT)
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
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in RINGS[i:i + 2]]), np.mean([p[2] for p in points]))
        if i >= HINGE or k < RIDGE:
            skin(meshes[sum(i >= first for first in (FRONT, REAR, TAIL))], points, flat, attrs, side, inside)
            continue
        flat, attrs = np.array(flat), np.array(attrs)
        if k == RIDGE:
            flat[[0, 1], 1] += 0.8  # clear of the shadow under the snout
        for upper, lower in ((RIDGE, RIDGE + 0.4), (RIDGE + 0.4, RIDGE + 1)) if k == RIDGE else ((k, k + 1),):
            between = lambda table: [table[0] + (table[3] - table[0]) * (upper - k), table[1] + (table[2] - table[1]) * (upper - k), table[1] + (table[2] - table[1]) * (lower - k), table[0] + (table[3] - table[0]) * (lower - k)]
            points = [jaw_point(a, b) * (side, 1, 1) for a, b in ((i, upper), (i + 1, upper), (i + 1, lower), (i, lower))]
            skin(jaw, points, between(flat), [tuple(row) for row in between(attrs)], side, inside)

    # The blunt front ends of snout and lower jaw.
    for mesh, island, points in ((body, "snout_tip", RINGS[0][:RIDGE + 1]), (jaw, "chin_tip", [jaw_point(0, k) for k in (RIDGE, RIDGE + 0.4, *range(RIDGE + 1, POINTS))])):
        nx, ny = LAYOUT[island]
        for upper, lower in zip(points, points[1:]):
            corners = [upper, lower, lower * (-1, 1, 1), upper * (-1, 1, 1)]
            mesh.add(corners, [(nx + 19 + p[0] * DENSITY, ny + (points[0][1] - p[1]) * DENSITY) for p in corners], outward=(0, 0, -1), island=island, attrs=[(p[0], p[1]) for p in corners])
    add_mouth(model)

    # Each piece between two gill slits is a flap whose hind edge stands off the next.
    for before, slit in zip((0.199, *SLITS), SLITS):
        for side in (1, -1):
            for k in range(4, 7):
                corners = []
                bow = lambda m: {4: 0.0035, 5: 0.0004, 6: 0.0004, 7: 0.0050}[m]
                for d, m, lift in ((before + 0.0022, k, 0.02), (slit + 0.0004, k, 0.34), (slit + 0.0004, k + 1, 0.34), (before + 0.0022, k + 1, 0.02)):
                    d += bow(m)
                    i = min(int(np.searchsorted(STATIONS, d, side="right")) - 1, len(RINGS) - 2)
                    share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
                    edge = {4: 0.65, 7: -0.45}.get(m, 0.0)  # the slits begin and end within a sector
                    at = lambda table: (table[i][m] + (table[i][int(m + np.sign(edge))] - table[i][m]) * abs(edge)) * (1 - share) + (table[i + 1][m] + (table[i + 1][int(m + np.sign(edge))] - table[i + 1][m]) * abs(edge)) * share
                    point = at(RINGS)
                    away = unit((point - (0, 0.085 * LENGTH, point[2])))
                    corners.append((point + lift * (0.75 if edge else 1.0) * away, at(loft.flat)))
                body.add([p * (side, 1, 1) for p, _ in corners], [uv + corner for _, uv in corners], outward=(side, 0, 0), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip((FRONT, REAR, TAIL), meshes[1:]):
        ring = RINGS[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.88, 0.95, 1) + centre - (0, 0, 0.42 * ring[4, 0]), ring], DENSITY, anchor=RIDGE)
        sleeve.flat = [loft.flat[index] - (1.6, 0), loft.flat[index]]
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)
    # The same behind the lower jaw, which moves forwards when it opens.
    ring = RINGS[HINGE]
    centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
    behind = (ring - centre) * (0.93, 0.97, 1) + centre + (0, 0, 2.4)
    behind[RIDGE, 1] -= 1.8  # it rises when the jaw sinks
    sleeve = Loft([ring * np.where(np.arange(POINTS) == RIDGE, 0.985, 0.99)[:, None] ** (1, 0, 0), behind], DENSITY, anchor=RIDGE)
    sleeve.flat = [loft.flat[HINGE], loft.flat[HINGE] + (2.4 * DENSITY, 0)]
    for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(RIDGE, POINTS - 1)):
        skin(jaw, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(6) * 60)
    outer, inner = [eye_point(1.0, a, -0.05) for a in angles], [eye_point(0.68, a, 0.16) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FRONT), "rear": (FRONT, REAR), "tail": (REAR, TAIL), "caudal_fin": (TAIL, len(RINGS) - 1)},
                  mouth=0, lip=RIDGE, eye=[eye_point(1.0, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0058)
    for island, names in (("snout_tip", (0, 2, 5)), ("chin_tip", (5, 6, 8, 10))):
        nx, ny = LAYOUT[island]
        for a, b in zip(names, names[1:]):
            corners = [RINGS[0][a], RINGS[0][b], RINGS[0][b] * (-1, 1, 1), RINGS[0][a] * (-1, 1, 1)]
            model.far["body"].add(corners, [(nx + 19 + p[0] * DENSITY, ny + (RINGS[0][names[0]][1] - p[1]) * DENSITY) for p in corners], outward=(0, 0, -1), island=island, mirrored=True)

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

SPOTS = 17  # which of the many possible sets of blotches
BACK, WHITE, INK = (82, 77, 76), (228, 225, 219), (32, 29, 31)


def hide(colour, a, b, seed, strength=1.0):
    """Broad soft patches, and finer ones that are hardly seen. `a`, `b` in units."""
    warp = noise(a * 0.14, b * 0.14, seed + 1) * 2
    large = 0.6 * noise(a * 0.16 + warp, b * 0.20, seed) + 0.4 * noise(a * 0.45, b * 0.55 + warp, seed + 2)
    return colour * (1 + strength * (0.26 * (large - 0.5) + 0.08 * (noise(a * 1.7, b * 1.7, seed + 3) - 0.5)))[..., None]


def torn(a, b, seed):
    """A field 0..1 whose level lines are ragged like the edges of the patches on the hide."""
    return 0.50 * noise(a * 0.22, b * 0.34, seed) + 0.32 * noise(a * 0.62, b * 0.85, seed + 1) + 0.18 * noise(a * 1.5, b * 1.8, seed + 2)


def blots(places, seed, size=1.0):
    """Round blotches of unequal size, 1 in the middle of one, 0 between them: balls in space, one to a cell of `size` units,
    that show where the skin cuts them. So none is drawn out where the picture of the blunt chin is."""
    best, cells = np.zeros(places.shape[:-1]), np.floor(places / size)
    for step_ in np.ndindex(3, 3, 3):
        cell = cells + np.array(step_) - 1
        random = lambda n: paintkit.cell_random(cell[..., 0] + 57 * cell[..., 2], cell[..., 1] - 31 * cell[..., 2], seed + n)
        centre = (cell + 0.2 + 0.6 * np.stack([random(0), random(1), random(2)], axis=-1)) * size
        best = np.maximum(best, step(1.25, 0.70, np.linalg.norm(places - centre, axis=-1) / (size * (0.24 + 0.22 * random(3)))))
    return best


def paint_skin(attrs):
    y, d, k, ring, t = attrs[..., 1] / LENGTH, attrs[..., 2] / LENGTH + 0.5, attrs[..., 3], attrs[..., 4], attrs[..., 5]
    along, round_ = np.interp(d, STATIONS, WAY), t * np.interp(d, STATIONS, GIRTHS)
    colour = ramp(t, [0, 0.20, 0.42, 0.62, 0.80, 1.0], [(74, 69, 69), BACK, (102, 97, 97), (122, 117, 116), (136, 131, 130), (142, 138, 136)])
    colour = hide(colour, along, round_, 11, 1.1)
    # Paler clouds on back and flank.
    cloud = torn(along * 1.1 + 40, round_ * 1.2, 53)
    colour = mix(colour, (138, 132, 130), 0.30 * step(0.56, 0.66, cloud) * step(0.02, 0.10, d))

    # The white belly: a ragged edge low on the flank, higher behind the mouth, gone under the jaw, narrow towards the tail.
    field = torn(along, round_, 31)
    limit = np.interp(d, [0.075, 0.100, 0.130, 0.170, 0.220, 0.300, 0.420, 0.560, 0.680, 0.750, 0.800], [1.10, 0.84, 0.65, 0.60, 0.665, 0.68, 0.625, 0.61, 0.64, 0.76, 1.1])
    edge = t + 0.20 * (field - 0.5) - limit
    colour = mix(colour, (160, 155, 153), 0.60 * step(-0.12, 0.0, edge))
    pale = hide(np.broadcast_to(np.array(WHITE, float), colour.shape), along, round_, 23, 0.45)
    colour = mix(colour, pale, 0.92 * step(-0.015, 0.045, edge))
    speck = torn(along * 2.2 + 9, round_ * 2.2, 61)
    colour = mix(colour, (134, 130, 129), 0.40 * step(0.60, 0.68, speck) * step(0.0, 0.03, edge) * step(0.16, 0.08, edge))

    # The lower jaw: grey, with dark blotches; its lip nearly black.
    jaw = (k >= RIDGE) * step(0.118, 0.092, d)
    ground = hide(ramp(np.minimum(k, 6.6 + 1.1 * ring), [5, 6.2, 7.5, 10], [(94, 90, 92), (116, 112, 113), (146, 142, 141), (172, 168, 165)]), along, round_, 43, 0.6)
    colour = mix(colour, ground, jaw)
    colour = mix(colour, (70, 66, 69), 0.62 * blots(attrs[..., :3], SPOTS, 1.7) * step(0.128, 0.100, d) * step(5.7, 6.2, k))
    lip = (k >= RIDGE) * (ring <= HINGE)
    colour = mix(colour, (60, 56, 59), 0.80 * lip * step(5.75, 5.40, k) * step(0.112, 0.098, d))

    # Fine creases round the corner of the mouth and over the gills, seen as soft shading.
    crease = np.sin(along * 3.0 + 0.9 * np.abs(round_ - 10) + 2.0 * noise(along * 0.3, round_ * 0.35, 141))
    colour *= (1 + 0.030 * crease * np.interp(d, [0.085, 0.115, 0.17, 0.21, 0.30, 0.34], [0, 1, 0.5, 1, 1, 0]) * step(0.0, -0.08, edge))[..., None]
    # Form: brow and cheek catch light, the hollow between them does not.
    cheek = np.hypot((d - 0.128) / 0.034, (y - 0.099) / 0.020)
    colour *= (1 + 0.10 * step(1.1, 0.3, cheek) - 0.10 * np.exp(-((d - 0.092) / 0.012) ** 2) * step(0.075, 0.095, y) * step(0.150, 0.125, y))[..., None]
    colour *= (1 - 0.08 * step(0.05, 0.0, t) * (d > 0.08))[..., None]

    # Eye socket, spiracle and nostril.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (116, 110, 109), 0.40 * step(2.1, 1.5, lid))
    colour = mix(colour, (50, 46, 48), 0.75 * step(1.45, 1.05, lid))
    spiracle = np.hypot((d - 0.098) / 0.0022, (y - 0.1130) / 0.0018)
    colour = mix(colour, INK, 0.75 * step(1.2, 0.7, spiracle))
    nostril = np.hypot((d - 0.0190) / 0.0058, (y - 0.1050 + 0.25 * (d - 0.0190)) / 0.0020)
    colour = mix(colour, INK, 0.85 * step(1.25, 0.75, nostril))

    # The snout lies in shadow over the lip; a fold runs down behind the corner of the mouth.
    front = ring <= HINGE
    colour = mix(colour, INK, 0.80 * front * (k < RIDGE) * step(4.72, 4.92, k))
    fold, _ = paintkit.polyline_distance(d, y, [(0.106, 0.0800), (0.1150, 0.0735), (0.1190, 0.0640), (0.1170, 0.0520)])
    colour = mix(colour, (44, 40, 42), 0.70 * step(0.0036, 0.0012, fold))

    # Five gill slits: a paler flap, the dark gap behind its edge.
    for i, at in enumerate(SLITS):
        inside = step(4.30, 4.45, k) * step(7 - 0.40, 7 - 0.58, k)
        ahead = d - at - np.interp(k, [4.35, 5, 6, 6.55], [0.0035, 0.0004, 0.0004, 0.0050])
        colour = mix(colour, (128, 123, 122), 0.50 * inside * step(-0.0105, -0.0010, ahead) * (ahead < 0.0004))
        colour = mix(colour, INK, 0.88 * inside * (ahead >= 0.0004) * step(0.0048, 0.0030, ahead))
        colour *= (1 - 0.18 * inside * (ahead > 0.0030) * step(0.0085, 0.0040, ahead))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.312) / 0.040, (y - 0.0500) / 0.0100)
    pelvic = np.hypot((d - 0.573) / 0.028, (y - 0.0560) / 0.0070)
    on_back = np.interp(d, [0.365, 0.395, 0.450, 0.470, 0.592, 0.605, 0.628, 0.640], [0, 1, 1, 0, 0, 1, 1, 0])
    colour *= (1 - 0.24 * step(1.3, 0.6, pectoral) - 0.18 * step(1.3, 0.6, pelvic) - 0.18 * step(1.8, 0.5, round_) * on_back)[..., None]
    return mix(colour, tail_ground(d, y), step(0.735, 0.790, d))


def tail_ground(p, q):
    """The tail fin: dark, a little paler near its root."""
    colour = ramp(q, [0.02, 0.08, 0.13, 0.24], [(78, 73, 74), (98, 93, 93), (94, 89, 89), (74, 70, 71)])
    return hide(colour, p * LENGTH, q * LENGTH, 71, 1.2)


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = np.broadcast_to(np.array((22, 20, 22), float), (*a.shape, 3)).copy()
    colour = mix(colour, (84, 77, 71), 0.8 * step(0.56, 0.66, rim))
    colour = mix(colour, (48, 44, 46), step(0.76, 0.86, rim))
    return mix(colour, (206, 208, 206), 0.9 * (np.hypot(a + 0.20, b - 0.24) < 0.17))


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    line = [point / LENGTH for point in part.outline]
    ground = lambda colour: np.broadcast_to(np.array(colour, float), (*p.shape, 3)).copy()
    patches = torn(a * 1.1 + 13, b * 0.9, sum(map(ord, name)))
    pale = (158, 153, 151)
    if name == "caudal":
        colour = mix(tail_ground(p, q), (124, 118, 117), 0.35 * step(0.57, 0.64, patches))
        hind, _ = paintkit.polyline_distance(p, q, line[8:16])
        return mix(colour, (128, 124, 123), 0.55 * step(0.0045, 0.0020, hind))
    if name.startswith(("pectoral", "pelvic")):
        long = name.startswith("pectoral")
        hind, _ = paintkit.polyline_distance(p, q, line[5 if long else 3:])
        edge, _ = paintkit.polyline_distance(p, q, line)
        if name.endswith("_under"):
            colour = hide(ground((196, 192, 188)), a, b, 83, 0.6)
            colour = mix(colour, (92, 88, 89), 0.85 * step(0.0190, 0.0090, edge + 0.010 * (patches - 0.5)) * (p > 0.0))
            colour = mix(colour, (92, 88, 89), 0.70 * step(0.115, 0.150, p + 0.03 * (patches - 0.5)))
        else:
            colour = hide(ground((72, 68, 68)), a, b, 79, 1.0)
            colour = mix(colour, (98, 93, 92), 0.40 * step(0.55, 0.62, patches))
            colour *= (1 - 0.18 * step(0.02, -0.005, p))[..., None]
        colour = mix(colour, pale, 0.62 * step(0.0042, 0.0022, hind) * (p > 0.012))
        return mix(colour, (196, 192, 189), 0.80 * step(0.1755, 0.1800, p + 0.012 * (patches - 0.5))) if long else colour
    colour = hide(ground((80, 75, 75)), a, b, 61, 1.2)
    colour = mix(colour, (116, 110, 109), 0.35 * step(0.56, 0.63, patches))
    hind, _ = paintkit.polyline_distance(p, q, line[4 if name == "dorsal_1" else 3:])
    return mix(colour, (138, 133, 132), 0.70 * step(0.0036, 0.0018, hind))


def paint_snout_tip(attrs):
    colour = ramp(attrs[..., 1] / LENGTH, [0.0985, 0.1010, 0.1035, 0.117], [INK, (70, 66, 67), (78, 73, 73), (74, 69, 69)])
    return hide(colour, attrs[..., 0] * 2, attrs[..., 1] * 2, 151)


def paint_chin_tip(attrs):
    y = attrs[..., 1]
    colour = ramp(y / LENGTH, [0.057, 0.071, 0.084, 0.091, 0.0985], [(126, 122, 122), (120, 116, 116), (108, 104, 105), (66, 62, 65), (60, 56, 59)])
    return hide(colour, attrs[..., 0] * 2, y * 2, 153, 0.4)


def paint_band(attrs):
    """The upper lip, seen only when the mouth is open: a white band, below it the narrow rows of tiny teeth."""
    down, way = attrs[..., 0] / 1.5, attrs[..., 1]
    colour = ramp(down, [0, 0.10, 0.20, 0.72, 0.80, 1], [(92, 86, 88), (150, 145, 144), (236, 233, 228), (240, 238, 233), (150, 120, 122), (164, 134, 136)])
    return hide(colour, way, down, 161, 0.25)


def paint_palate(attrs):
    """Silvery, with a dusky tint of purple and orange."""
    x, way, row = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = ramp(row, [0, 0.6, 1.4, 2.2, 3], [(168, 134, 134), (190, 160, 156), (206, 186, 184), (184, 160, 168), (150, 122, 134)])
    ridge = np.sin(way * 4.2 + 1.5 * noise(x * 0.6, way * 0.6, 163))
    return hide(colour * (1 + 0.04 * ridge * (row > 1))[..., None], x, way, 165, 0.6)


def paint_floor(attrs):
    """The black lower lip rolled inwards, tiny teeth behind it, then the silvery floor with the broad tongue."""
    x, way, row = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = ramp(row, [0, 0.8, 1.4, 2.0, 3.0, 4.0], [(62, 58, 61), (74, 69, 72), (122, 104, 107), (168, 148, 146), (190, 176, 179), (178, 158, 166)])
    deep = way - (PIVOT[2] - z(0))  # towards the gullet it gets dark
    colour = mix(colour, (112, 84, 96), 0.75 * step(-5.0, -0.5, deep) * step(1.2, 2.2, row))
    colour *= (1 - 0.14 * step(2.2, 3.4, x) * step(-6.0, -4.4, deep))[..., None]  # beside the broad tongue
    return hide(colour, x, way, 171, 0.6)


def paint_gullet(attrs):
    a, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(a, [0, 0.35, 1.0, 1.4], [(142, 114, 124), (98, 74, 84), (48, 35, 42), (32, 23, 29)])
    return hide(colour, a * 5, t * 14, 181, 0.5)


def paint_web(attrs):
    """Folded skin at the corner of the mouth: dark outside like the lips, dusky towards its free edge."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(u, [0, 2.0, 3.6, 6.0], [(66, 61, 64), (88, 80, 83), (122, 100, 104), (150, 120, 122)])
    return hide(colour * (1 + 0.07 * np.sin(4.0 * u + 1.3 * v))[..., None], u, v, 191, 0.6)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    for island, painter in (("skin", paint_skin), ("eye", paint_eye), ("snout_tip", paint_snout_tip), ("chin_tip", paint_chin_tip), ("band", paint_band), ("palate", paint_palate), ("floor", paint_floor), ("gullet", paint_gullet), ("web", paint_web)):
        show(island, painter)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. A sluggish swimmer: half a metre per second, one soft sweep of the tail in three to four seconds.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
PLACES = [0, 0.22, 0.47, 0.695, 0.750, 1.0]
CALM = (PLACES, [0.013, 0.006, 0.020, 0.052, 0.064, 0.122])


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

    idle = animkit.Clip(4.0, 40)
    undulate(idle, CALM, 1.25, 0.60)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * 2.5 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(3.2, 40)
    undulate(swim, CALM, 1.25)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (1 + 2.0 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 2))
    clips["swim"] = swim

    dart = animkit.Clip(1.3, 32)
    undulate(dart, (PLACES, [0.022, 0.010, 0.030, 0.076, 0.092, 0.165]), 1.20)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: a few heavy beats that lift the tail and let it fall, then a pause.
    flop = animkit.Clip(4.0, 60)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.25) + 0.08 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    ground = LENGTH * (OUTLINE("w", 0.15) - float(top(0.35) + bot(0.35)) / 2)  # from the axis of the roll down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 1.0 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -11), ("tail", -11), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 10 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Straining krill: the lower jaw sinks and slides forwards. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (JAW_DOWN, 0, 0))
    gape.hold("jaw", "position", tuple(JAW_SHIFT))
    gape.hold("jaw", "scale", (JAW_WIDE, 1, 1))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(7, 4, 0.7)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
