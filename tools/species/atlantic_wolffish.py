"""Atlantic wolffish (Anarhichas lupus): model, texture and animations.

    python tools/species/atlantic_wolffish.py            writes the three asset files
    python tools/species/atlantic_wolffish.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the ground the fish lies on. Proportions are estimated from photographs of living fish: head 22 %
of the total length, greatest depth 18 %, dorsal fin of even height, 7 to 8 %, from the nape to the tail
stalk, anal fin along the hind half, no pelvic fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_wolffish"
WIDTH, HEIGHT = 512, 256
DENSITY = 34        # texels per unit on trunk and fins: a texel is about 1.8 mm of fish
HEAD_DENSITY = 52   # the head has the fine shapes, so it gets more
JAW_DENSITY = 46
EYE_DENSITY = 66
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.40, 2.250, 0.005, 1.000),
    (3.20, 2.300, 0.000, 0.980),
    (4.00, 2.290, 0.000, 0.930),
    (4.80, 2.240, 0.000, 0.885),
    (5.70, 2.140, 0.000, 0.810),
    (6.40, 2.045, 0.000, 0.735),
    (7.20, 1.910, 0.050, 0.635),
    (8.00, 1.760, 0.140, 0.530),
    (8.80, 1.610, 0.240, 0.430),
    (9.60, 1.460, 0.340, 0.335),
    (10.40, 1.320, 0.440, 0.245),
    (11.20, 1.200, 0.535, 0.160),
    (11.80, 1.135, 0.590, 0.100),
])
JOINTS = (4.80, 7.20, 9.60, 11.80)   # body | middle | rear | tail | caudal fin
AXIS = 0.862                         # height of the middle of the tail fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. A high back, full flanks, and a
# belly that is pressed flat where the fish lies on it.
BODY_SHAPE = [(0.27, 0.022), (0.60, 0.115), (0.87, 0.280), (1.000, 0.50), (0.985, 0.71), (0.80, 0.895), (0.44, 0.990)]
TAIL_SHAPE = [(0.34, 0.030), (0.66, 0.130), (0.90, 0.300), (1.000, 0.50), (0.930, 0.69), (0.70, 0.860), (0.37, 0.968)]
POINTS = 10     # of a half ring, after `rounded`
WIDEST = 5      # index at which the texture is anchored
LIP = 7         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate


def rounded(points):
    """Splits the corner at the fourth point of a half ring in two, so that the upper flank turns from the light in three steps instead of one."""
    points = [np.array(p, float) for p in points]
    above, corner, below = points[2:5]
    return [*points[:3], above + (corner - above) * SPLIT[0][-len(corner):], corner + (below - corner) * SPLIT[1][-len(corner):], *points[4:]]


SPLIT = np.array([[0.54, 0.68, 0.54], [0.28, 0.38, 0.28]])  # shares for d, x and y

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a
# thick rolled lip (5) and the lip's lower edge (6), behind which lies the palate.
HEAD = [
    [(0.400, 0.000, 1.890), (0.280, 0.000, 1.795), (0.205, 0.000, 1.685), (0.165, 0.000, 1.585), (0.165, 0.000, 1.510),
     (0.090, 0.000, 1.440), (0.135, 0.000, 1.330), (0.250, 0.000, 1.290), (0.350, 0.000, 1.260)],
    [(0.560, 0.000, 2.010), (0.500, 0.200, 1.955), (0.420, 0.345, 1.810), (0.350, 0.430, 1.600), (0.345, 0.460, 1.470),
     (0.250, 0.510, 1.385), (0.300, 0.470, 1.265), (0.380, 0.230, 1.150), (0.420, 0.000, 1.130)],
    [(0.840, 0.000, 2.140), (0.800, 0.250, 2.090), (0.730, 0.470, 1.920), (0.670, 0.630, 1.600), (0.640, 0.680, 1.330),
     (0.540, 0.740, 1.225), (0.590, 0.690, 1.090), (0.620, 0.300, 1.010), (0.640, 0.000, 0.990)],
    [(1.180, 0.000, 2.215), (1.160, 0.280, 2.170), (1.110, 0.560, 1.990), (1.040, 0.800, 1.590), (1.000, 0.855, 1.150),
     (0.880, 0.900, 0.985), (0.920, 0.850, 0.840), (0.920, 0.400, 0.820), (0.920, 0.000, 0.810)],
    # through the corner of the mouth, which is turned down: the last points are the throat
    [(1.480, 0.000, 2.245), (1.470, 0.310, 2.200), (1.440, 0.640, 2.010), (1.400, 0.940, 1.580), (1.370, 1.000, 1.080),
     (1.300, 0.990, 0.740), (1.290, 0.880, 0.500), (1.200, 0.500, 0.260), (1.120, 0.000, 0.240)],
    # the swollen muscles of the jaw
    [(1.850, 0.000, 2.260), (1.840, 0.345, 2.205), (1.810, 0.710, 1.990), (1.790, 1.060, 1.580), (1.780, 1.150, 1.080),
     (1.720, 1.100, 0.640), (1.620, 0.890, 0.290), (1.480, 0.480, 0.095), (1.400, 0.000, 0.080)],
    [(2.250, 0.000, 2.270), (2.240, 0.350, 2.210), (2.230, 0.720, 1.990), (2.260, 1.050, 1.580), (2.300, 1.140, 1.080),
     (2.200, 1.090, 0.590), (2.020, 0.860, 0.230), (1.820, 0.470, 0.045), (1.720, 0.000, 0.030)],
    # the edge of the gill cover
    [(2.600, 0.000, 2.285), (2.600, 0.350, 2.220), (2.620, 0.710, 2.000), (2.740, 1.000, 1.580), (2.860, 1.070, 1.080),
     (2.720, 1.040, 0.580), (2.420, 0.820, 0.200), (2.120, 0.450, 0.022), (2.000, 0.000, 0.010)],
]
STEP = (0.0, 0.0, 0.030, 0.050, 0.070, 0.080, 0.080, 0.060, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, rounded([(0.0, 0.0), *shape, (0.0, 1.0)]))])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in rounded(ring)]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.90
    end[:, 2] += (0.04, 0.07, 0.13, 0.17, 0.20, 0.21, 0.19, 0.13, 0.07, 0.04)
    return [
        *head,
        shoulder,
        section([3.20, 3.20, 3.22, 3.26, 3.32, 3.36, 3.28, 3.08, 2.86, 2.76], BODY_SHAPE),
        section([3.96, 3.96, 3.97, 3.99, 4.01, 4.02, 3.99, 3.90, 3.80, 3.76], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.60, BODY_SHAPE),
        section(6.40, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(8.40, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(10.70, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING = 4, 7
FIRST = {"body": 0, "middle": 11, "rear": 14, "tail": 16, "caudal_fin": 18}  # the ring at which the skin of each bone begins
EYE = dict(d=1.090, y=1.760, radius=0.205)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"head": (2, 2), "trunk": (170, 1), "dorsal": (170, 120), "anal": (170, 170), "caudal": (170, 212), "pectoral": (352, 170),
          "jaw": (424, 168.7), "eye": (222, 208), "mouth": (268, 208), "gills": (280, 208), "tooth": (292, 208)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, heights, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright, each `height` high, not long."""
    rays = []
    for d, height, slant in zip(bases, heights, np.tan(np.radians(angles))):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + height * slant, y + height * (-1 if down else 1))))
    return rays


DORSAL_RAYS, ANAL_RAYS = 64, 32
DORSAL_FROM, ANAL_FROM = 2.36, 6.55


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    share = np.linspace(0, 1, DORSAL_RAYS)
    height = np.interp(share, [0, 0.016, 0.04, 0.08, 0.14, 0.60, 0.90, 0.96, 1], [0.42, 0.66, 0.83, 0.93, 0.98, 0.94, 0.74, 0.58, 0.34])
    dorsal = lean(DORSAL_FROM + (11.45 - DORSAL_FROM) * share, height, np.interp(share, [0, 0.06, 0.9, 1], [12, 34, 44, 40]))
    share = np.linspace(0, 1, ANAL_RAYS)
    height = np.interp(share, [0, 0.05, 0.14, 0.60, 0.88, 1], [0.18, 0.34, 0.47, 0.50, 0.42, 0.22])
    anal = lean(ANAL_FROM + (11.42 - ANAL_FROM) * share, height, np.interp(share, [0, 1], [48, 50]), down=True)

    # Tail fin: a small rounded fan.
    spread = np.linspace(-1, 1, 15)
    angle = np.radians(40 * spread)
    reach = np.interp(np.abs(spread), [0, 0.5, 0.8, 1.0], [1.00, 0.985, 0.90, 0.74])
    caudal = [((11.84, AXIS + 0.235 * s), (11.80 + r * np.cos(a), AXIS + 0.80 * r * np.sin(a))) for s, r, a in zip(spread, reach, angle)]

    # The pectoral is spread out flat here, p along the fin and q across it; `place` tells how it stands on the fish.
    share = np.linspace(0, 1, 19)
    turn = np.radians(np.interp(share, [0, 1], [52, -62]))
    length = np.interp(share, [0.0, 0.12, 0.30, 0.50, 0.70, 0.86, 1.0], [1.18, 1.46, 1.66, 1.70, 1.56, 1.30, 0.92])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.30, -0.30, 19), turn, length)]
    return {
        "dorsal": Strip(dorsal, [DORSAL_FROM - 0.06, 2.75, 3.6, JOINTS[0], 6.0, JOINTS[1], 8.4, JOINTS[2], 10.9, 11.45, 11.88]),
        "anal": Strip(anal, [ANAL_FROM - 0.06, JOINTS[1], 8.4, JOINTS[2], 11.0, 11.80], down=True),
        "caudal": Fin(caudal, [0, 4, 7, 10, 14], embed=0.16, pad=0.03),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.10, pad=0.03),
    }


class Strip:
    """A long fin on the midline, cut into upright quads. The cuts between two bones then lie on the axis about
    which the body bends there, so the fin stays whole however far it does."""

    def __init__(self, rays, cuts, down=False, pad=0.04, embed=0.20):
        self.rays, self.cuts, self.down = np.asarray(rays, float), cuts, down
        way = -1 if down else 1
        base, tip = self.rays[:, 0], self.rays[:, 1]
        edge = np.concatenate([[base[0]], tip, [base[-1]]])
        at = np.unique(np.concatenate([np.linspace(cuts[0], cuts[-1], 300), cuts]))
        outline = np.max([way * np.interp(at, tip[:, 0], tip[:, 1], left=-9 * way, right=-9 * way),
                          *[np.where((at - a[0]) * (at - b[0]) <= 0, way * (a[1] + (b[1] - a[1]) * (at - a[0]) / (b[0] - a[0] + 1e-9)), -9) for a, b in zip(edge, edge[1:])]], axis=0)
        inner = np.array([(bot(d) if down else top(d)) - way * embed for d in cuts])
        outer = np.array([max(way * inner[i], outline[np.argmin(np.abs(at - d))] + pad) for i, d in enumerate(cuts)])
        for _ in range(12):  # push the outer edge out until the whole outline lies inside
            for i in range(len(cuts) - 1):
                here = (at >= cuts[i]) & (at <= cuts[i + 1])
                over = np.max(outline[here] + pad - np.interp(at[here], cuts, outer))
                if over > 0:
                    outer[i:i + 2] += over
        self.inner, self.outer = inner, way * outer
        # On the texture the foot of the fin runs level, although the back slopes: that saves half the room.
        self.foot = np.array([float(bot(d) if down else top(d)) for d in cuts])
        self.high = float(np.max([self.inner - self.foot, self.outer - self.foot]))

    def quads(self):
        for i in range(len(self.cuts) - 1):
            a, b = self.cuts[i:i + 2]
            lap = a - 0.06 if a in JOINTS else a  # reaches a little into the part before it, which hides the seam when the fin is lowered
            back = lambda line: line[i] + (line[i + 1] - line[i]) * (lap - a) / (b - a)
            yield a, [(lap, back(self.inner)), (b, self.inner[i + 1]), (b, self.outer[i + 1]), (lap, back(self.outer))]

    def pixel(self, d, y, corner):
        return corner[0] + (d - self.cuts[0]) * DENSITY, corner[1] + (self.high - y + np.interp(d, self.cuts, self.foot)) * DENSITY


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs down behind the gill cover, its middle ray points `ALONG`, and the
# upper rays lie towards `ACROSS`. Rays that would reach below the ground are laid flat on it.
PECTORAL_ORIGIN = np.array([0.900, 0.470, z(2.900)])
PECTORAL_BASE = unit([0.16, 1.0, 0.20])
PECTORAL_ALONG = unit([0.78, -0.12, 0.62])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.05, 0.72, 0.62]), PECTORAL_ALONG))
GROUND = 0.015

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.200, 0.000, 1.170), (0.075, 0.000, 1.265), (0.000, 0.000, 1.165), (0.045, 0.000, 1.020), (0.110, 0.000, 0.860), (0.230, 0.000, 0.700)],
    [(0.280, 0.000, 1.150), (0.215, 0.370, 1.240), (0.115, 0.470, 1.135), (0.165, 0.445, 0.970), (0.240, 0.350, 0.750), (0.340, 0.000, 0.560)],
    [(0.560, 0.000, 1.060), (0.500, 0.590, 1.120), (0.410, 0.695, 1.015), (0.470, 0.665, 0.820), (0.560, 0.510, 0.500), (0.660, 0.000, 0.340)],
    [(0.880, 0.000, 0.860), (0.840, 0.760, 0.890), (0.760, 0.865, 0.780), (0.820, 0.835, 0.580), (0.900, 0.620, 0.280), (1.000, 0.000, 0.175)],
    [(1.250, 0.000, 0.600), (1.260, 0.820, 0.730), (1.240, 0.930, 0.630), (1.300, 0.930, 0.450), (1.370, 0.700, 0.190), (1.420, 0.000, 0.070)],
]
JAW_PIVOT = np.array([0.0, 0.720, z(1.280)])

# The canine teeth: bone, foot, tip, half thickness at the foot.
TEETH = [
    ("body", (0.190, 0.110, 1.400), (0.015, 0.125, 1.195), 0.054),
    ("body", (0.290, 0.360, 1.360), (0.080, 0.415, 1.165), 0.054),
    ("jaw", (0.150, 0.240, 1.190), (0.020, 0.260, 1.385), 0.052),
]


def front_of(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length. The front of the
    texture gets the width it has on the animal, and its rows keep the order of ring 1, so that nothing folds."""
    one, zero = loft.flat[1], loft.flat[0]
    for k in range(len(one)):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        zero[k] = one[k][0] - np.hypot(dx, dz) * loft.density, one[WIDEST][1] + 0.82 * (one[k][1] - one[WIDEST][1])


def whole_skin():
    """Head and trunk as one loft; the head has a part of the texture of its own, with more texels to the unit."""
    every = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    head, trunk = Loft(every[:GILL_RING + 1], HEAD_DENSITY, anchor=WIDEST), Loft(every[GILL_RING + 1:], DENSITY, anchor=WIDEST)
    front_of(head)
    loft.flat = []
    for part, name in ((head, "head"), (trunk, "trunk")):
        corner = np.array(LAYOUT[name]) - part.bounds()[0]
        loft.flat += [flat + corner for flat in part.flat]
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.0, 0))
    model.bone("body", "root", (0, 1.0, z(3.6)))
    for name, parent, joint in zip(("middle", "rear", "tail", "caudal_fin"), ("body", "middle", "rear", "tail"), JOINTS):
        model.bone(name, parent, middle_of(joint))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"gill_{side}", "body", (sign * 1.03, 1.0, z(2.26)))
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
    for name, parent, d in DORSAL_BONES:
        model.bone(name, parent, (0, float(top(d)), z(d)))
    for name, parent, d in ANAL_BONES:
        model.bone(name, parent, (0, float(bot(d)), z(d)))

    loft = whole_skin()

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.0)

    bone_at = lambda i: [name for name, first in FIRST.items() if first <= i][-1]
    for i, k, side, points, flat, attrs in loft.quads():
        gill = model.mesh("gill_left" if side < 0 else "gill_right")
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            body.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:              # the edge of the gill cover, deep enough to stay closed when it lifts
            if 2 <= k <= 6:
                outer = [loft.rings[i][k] * (side, 1, 1), loft.rings[i][k + 1] * (side, 1, 1)]
                inner = [p * (0.80, 1, 1) + (0, 0, 0.008) for p in outer]
                gill.add([outer[0], outer[1], inner[1], inner[0]], patch("gills"), outward=(0, 0, 1), island="gills")
            else:
                body.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        elif i == GILL_RING - 1 and 2 <= k <= 6:
            under = [axis(i, points) + (p - axis(i, points)) * (0.96, 0.985, 1) for p in points]
            skin(body, under, flat, attrs, side, axis(i, points), borrowed=True)  # shows in the slit that opens when the gill cover lifts
            skin(gill, points, flat, attrs, side, axis(i, points))
        else:
            skin(model.mesh(bone_at(i)), points, flat, attrs, side, axis(i, points))

    # The end of the hind part at each joint is rounded like a ball inside the part before it, so the long body bends
    # without a gap or a kink: turned by 20 degrees, the ball comes up exactly where the skin parts.
    for name in list(FIRST)[1:]:
        ring = loft.rings[FIRST[name]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.975, 1) + centre - (0, 0, 0.02 + 0.36 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        shift = loft.flat[FIRST[name]][WIDEST] - sleeve.flat[1][WIDEST]
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(model.mesh(name), points, [uv + shift for uv in flat], attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], JAW_DENSITY, anchor=1)
    front_of(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.min([flat[1:].min(axis=0) for flat in chin.flat], axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Teeth: blunt pegs with three sides.
    tooth = np.array(LAYOUT["tooth"], float)
    for bone, foot, tip, thick in TEETH:
        foot, tip = (np.array([x, y, z(d)]) for d, x, y in (foot, tip))
        way = unit(tip - foot)
        across = unit(np.cross(way, [0, 0, 1.0]))
        other = np.cross(way, across)
        ring = lambda at, size: [at + size * (np.cos(a) * across + np.sin(a) * other) for a in np.radians([90, 210, 330])]
        low, high = ring(foot, thick), ring(tip, thick * 0.50)
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            uvs = [tooth + uv for uv in ((1, 9), (5, 9), (5, 1), (1, 1))]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                model.mesh(bone).add([p * flip for p in (low[a], low[b], high[b], high[a])], uvs, inside=(foot + tip) / 2 * flip, island="tooth")
            model.mesh(bone).add([p * flip for p in high], [tooth + uv for uv in ((1, 1), (5, 1), (3, 3))], outward=way * flip, island="tooth")

    # Eyes: an eight-sided dome high on the head, looking sideways, a little forwards and up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (4, 2), (4, 4), (2, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.085) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    for island, bones in (("dorsal", DORSAL_BONES), ("anal", ANAL_BONES)):
        for start, quad in parts[island].quads():
            bone = [name for name, _, d in bones if d <= start + 0.1][-1]
            model.mesh(bone).add([(0, y, z(d)) for d, y in quad], [parts[island].pixel(d, y, LAYOUT[island]) for d, y in quad], outward=(-1, 0, 0),
                                 island=island, attrs=quad)
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for side in ("right", "left"):
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    add_far(model, loft, [eye_point(EYE["radius"] * 1.02, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], chin, chin_corner)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


# Name, parent and front end of the parts of the long fins. Each pivot lies on the outline of the body there.
DORSAL_BONES = [("dorsal_fin_1", "body", DORSAL_FROM), ("dorsal_fin_2", "middle", JOINTS[0]), ("dorsal_fin_3", "rear", JOINTS[1]), ("dorsal_fin_4", "tail", JOINTS[2])]
ANAL_BONES = [("anal_fin", "middle", ANAL_FROM), ("anal_fin_2", "rear", JOINTS[1]), ("anal_fin_3", "tail", JOINTS[2])]


def add_far(model, loft, eye, chin, chin_corner):
    """The simple skin. Head and trunk lie apart on the texture, so each is simplified by itself, and the edge of the gill cover is closed."""
    simple = Loft(loft.rings, DENSITY, anchor=WIDEST)
    simple.flat = loft.flat
    simple.rings[GILL_RING + 1] = loft.rings[GILL_RING]
    model.bone("shoulder", "body", (0, 0, 0))
    first = list(FIRST.values())
    model.add_far(simple, np.zeros(2), {"body": (0, GILL_RING), "shoulder": (GILL_RING + 1, first[1]), "middle": (first[1], first[2]), "rear": (first[2], first[3]),
                                        "tail": (first[3], first[4]), "caudal_fin": (first[4], len(simple.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=eye, keep=("caudal",), without=("jaw", "gill_left", "gill_right"), tolerance=0.0112)
    model.far["body"].faces += model.far.pop("shoulder").faces
    # The heavy lower jaw makes the profile of the head, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    del model.bones["shoulder"]


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_pectoral(mesh, fin, left):
    """The big pectoral stands out from the body like a fan, and where it meets the ground its rays bend outwards along it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = PECTORAL_ORIGIN + base[1] * PECTORAL_BASE
        way = np.asarray(pq) - base
        reach = np.linalg.norm(way)
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            flat = unit(direction * (1, 0, 1))
            direction = flat * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach * (-1 if inward else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.12, 0.28, 0.46, 0.62, 0.76, 0.88, 1.00],
                 [(104, 116, 140), (112, 126, 152), (134, 148, 175), (156, 170, 197), (168, 181, 207), (174, 188, 217), (184, 197, 223), (192, 202, 223)])
DARK = (46, 54, 74)
DARKER = (30, 36, 50)
PALE = (188, 197, 212)
# The bars: where they cross the back, half width there, how far down the girth they reach, how far they
# lean towards the tail on the way down, where they are broken (share of the girth, 0 for not at all), strength.
# None lies on a joint of the body, where a part of it would show twice when the fish bends.
BARS = [(2.98, 0.155, 0.66, 0.10, 0.30, 0.86), (3.60, 0.170, 0.80, 0.14, 0.0, 1.00), (4.34, 0.150, 0.76, 0.06, 0.44, 0.96), (5.18, 0.180, 0.82, 0.14, 0.0, 1.00),
        (5.92, 0.165, 0.76, 0.14, 0.36, 0.96), (6.68, 0.165, 0.80, 0.04, 0.0, 0.94), (7.54, 0.160, 0.76, 0.10, 0.50, 0.92), (8.26, 0.155, 0.78, 0.08, 0.0, 0.88),
        (9.02, 0.145, 0.76, 0.02, 0.40, 0.84), (9.94, 0.135, 0.78, 0.06, 0.0, 0.76), (10.56, 0.120, 0.76, 0.05, 0.0, 0.68), (11.12, 0.105, 0.78, 0.04, 0.0, 0.58)]


def clouds(a, b, seed):
    """Two layers of noise turned against each other: soft patches without the square grain of a single layer."""
    return 0.6 * noise(0.8 * a + 0.6 * b, 0.8 * b - 0.6 * a, seed) + 0.4 * noise(1.9 * (0.6 * a - 0.8 * b), 1.9 * (0.8 * a + 0.6 * b), seed + 50)


def bars(d, t):
    """Strength 0..1 of the ragged dark bars at a place on the flank."""
    ragged = 0.11 * (noise(d * 4.2, t * 17, 3) - 0.5) + 0.07 * (noise(d * 9, t * 38, 4) - 0.5)
    sway = 0.16 * (noise(d * 0.9, t * 5, 5) - 0.5)
    result = np.zeros(np.shape(d))
    for i, (at, half, reach, slant, gap, strength) in enumerate(BARS):
        width = half * np.interp(t / reach, [0, 0.18, 0.55, 0.85, 1.0], [0.98, 0.90, 0.72, 0.50, 0.15])
        if gap:  # two pieces, set off against each other
            broken = np.clip(1 - np.abs(t - gap) / 0.055, 0, 1)
            width = width * (1 - 1.05 * broken)
            slip = 0.10 * step(gap - 0.03, gap + 0.03, t)
        else:
            slip = 0.0
        offset = np.abs(d + sway - (at + slant * t + slip))
        edge = np.clip((width + ragged - offset) / 0.035 + 0.5, 0, 1) * step(reach + 0.02, reach - 0.05, t + 0.08 * (noise(d * 5, t * 3, 40 + i) - 0.5)) * (width > 0.02)
        result = np.maximum(result, edge * strength)
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t, *BACK_TO_BELLY)
    # broad clouds, then the fine upright wrinkles of the loose skin
    cloud = clouds(d * 1.6, t * 6, 1)
    colour = mix(colour, (110, 120, 142), 0.40 * step(0.52, 0.80, cloud) * step(0.95, 0.70, t))
    colour = mix(colour, PALE, 0.30 * step(0.46, 0.20, cloud) * step(0.06, 0.2, t))
    wrinkle = noise(d * 13 + 1.5 * noise(d * 2, t * 12, 6), t * 11, 7)
    colour *= (1 + 0.15 * (wrinkle - 0.5) * step(0.98, 0.80, t) + 0.05 * (paintkit.cell_random(xs, ys // 2, 8) - 0.5))[..., None]
    speck = (paintkit.cell_random(xs, ys, 41) > 0.975) * step(0.97, 0.85, t)
    colour = mix(colour, (204, 212, 226), 0.28 * speck)
    dark = bars(d, t)
    fray = 0.80 + 0.20 * step(0.30, 0.55, noise(d * 11, t * 30, 9))
    colour = mix(colour, DARK, 0.90 * dark * fray)
    # dusky flecks between the bars, thickest on the back
    fleck = step(0.60, 0.70, clouds(d * 5.0, t * 20, 10)) * step(0.60, 0.10, t)
    colour = mix(colour, (72, 82, 104), 0.45 * fleck * (1 - dark))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.32, 0.50, 0.68, 0.80, 0.92, 1.0], [0.80, 0.90, 1.00, 1.05, 1.04, 1.00, 0.93, 0.96, 1.0])[..., None]
    # the skin sinks in along the foot of the fins
    colour *= (1 - 0.26 * step(0.045, 0.01, t) * (d < 11.6) - 0.20 * step(0.95, 0.99, t) * step(ANAL_FROM - 0.1, ANAL_FROM + 0.5, d))[..., None]
    # folds behind the gill cover and round the foot of the pectoral
    colour *= (1 - 0.42 * step(GILL_RING + 1.42, GILL_RING + 1.02, ring) * (k > 1.6) * (k < 8.2))[..., None]
    fold = np.abs(d - 3.08 - 0.09 * np.sin(t * 14))
    colour *= (1 - 0.16 * step(0.05, 0.02, fold) * step(0.20, 0.28, t) * step(0.56, 0.48, t))[..., None]
    foot = np.hypot((d - 2.98) / 0.20, (y - 0.47) / 0.42)
    colour *= (1 - 0.34 * step(1.25, 0.85, foot) * step(0.35, 0.80, x))[..., None]
    # the stalk darkens a little into the fin
    colour = mix(colour, (104, 114, 134), 0.7 * step(FIRST["caudal_fin"] - 0.4, FIRST["caudal_fin"] + 0.8, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, xs, ys), colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(y, d, k, ring, t, xs, ys):
    """Plain, wrinkled and mottled: thick lips, folds round the eye and on the cheek, rows of pores."""
    head = ramp(t, [0.00, 0.12, 0.30, 0.50, 0.70, 0.86, 1.00],
                [(110, 122, 146), (118, 131, 157), (136, 150, 176), (156, 170, 196), (168, 182, 210), (178, 192, 219), (190, 201, 222)])
    socket_x, socket_y = d - EYE["d"], y - EYE["y"]
    socket = np.hypot(socket_x, socket_y) / EYE["radius"]
    side = step(0.10, 0.16, t)

    # the forehead and the snout are duskier, the muscles of the jaw swell pale out of the cheek
    head = mix(head, (100, 110, 130), 0.45 * step(1.1, 0.3, d) * step(0.75, 0.4, t))
    bulge = np.clip(1 - np.hypot((d - 1.92) / 0.72, (y - 1.10) / 0.74), 0, 1)
    head = mix(head, (176, 186, 202), 0.55 * bulge ** 0.7 * side)
    head *= (1 - 0.13 * step(0.10, 0.0, np.abs(np.hypot((d - 1.92) / 0.72, (y - 1.10) / 0.74) - 1.02)) * side)[..., None]
    # mottling in clusters of 2 x 2 texels, which keeps it crisp
    bd, bt = np.round(d * 26) / 26, np.round(t * 80) / 80
    head *= (1 + 0.17 * (clouds(bd * 6, bt * 17, 2) - 0.5) + 0.045 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head = mix(head, (84, 94, 116), 0.34 * step(0.55, 0.70, clouds(bd * 4.0, bt * 11, 12)) * step(0.66, 0.34, t))

    head = mix(head, (208, 216, 228), 0.22 * (paintkit.cell_random(xs, ys, 42) > 0.955) * (noise(d * 3.1, t * 10, 43) > 0.55) * step(0.9, 0.7, t))
    # wrinkles: round the eye, across the nape, along the cheek
    angle = np.arctan2(socket_y, socket_x)
    ripple = np.cos(2 * np.pi * (socket * 2.1 + 0.25 * np.sin(angle * 5)))
    head *= (1 - 0.12 * step(0.40, 1.0, ripple) * step(0.35, 0.6, noise(d * 5, y * 5, 17)) * step(2.9, 1.9, socket) * (socket > 1.2) * step(-0.25, 0.1, socket_y + 0.4 * socket_x))[..., None]
    nape = np.cos(2 * np.pi * (d * 5.2 + 0.5 * noise(d * 2, t * 14, 15)))
    head *= (1 - 0.09 * step(0.5, 1.0, nape) * step(0.40, 0.60, noise(d * 4, t * 16, 18)) * step(1.45, 1.7, d) * step(0.34, 0.24, t))[..., None]
    skin_fold = np.cos(2 * np.pi * (d * 5.0 - y * 2.6 + 1.1 * noise(d * 1.7, y * 2.5, 16)))
    head *= (1 - 0.08 * step(0.6, 1.0, skin_fold) * step(0.42, 0.62, noise(d * 4, y * 4, 19)) * step(1.35, 1.6, d) * step(0.28, 0.36, t) * step(0.86, 0.74, t))[..., None]
    # deep folds: from the eye back over the muscle, and the crease under the cheek
    for points, half, strength in (([(1.34, 1.84), (1.62, 1.92), (1.94, 1.86), (2.20, 1.70)], 0.010, 0.20),
                                   ([(1.42, 0.60), (1.70, 0.42), (2.10, 0.34), (2.50, 0.44)], 0.012, 0.20),
                                   ([(2.42, 1.70), (2.56, 1.30), (2.54, 0.86), (2.36, 0.52)], 0.012, 0.18)):
        head *= (1 - strength * line(d, y, points, half, 0.03) * side)[..., None]
    # pores under the eye and along the cheek, each with a pale rim
    for at in ((0.80, 1.46), (0.95, 1.40), (1.12, 1.37), (1.30, 1.42), (1.44, 1.54), (1.58, 1.68), (0.66, 1.60)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, PALE, 0.40 * (away < 0.050) * side)
        head = mix(head, (60, 68, 88), 0.75 * (away < 0.022) * side)
    head = mix(head, DARKER, 0.85 * (np.hypot(d - 0.60, y - 1.72) < 0.026) * side)  # nostril

    head *= np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.58, 0.76, 0.90, 1.0], [0.86, 0.94, 1.04, 1.06, 1.0, 0.92, 0.95, 1.0])[..., None]
    head = mix(head, (62, 70, 90), 0.72 * step(1.36, 1.16, socket) * side)

    # The upper lip: a thick pale roll under a dark crease; it runs down past the corner of the mouth, where a fold holds it.
    upper = step(MOUTH_RINGS + 0.5, MOUTH_RINGS - 0.3, ring)  # the lip runs out softly behind the corner
    lip = upper * (k > 5.12) * (k < 7.3)
    head = mix(head, (158, 170, 194), 0.62 * lip)
    head *= (1 - lip * (0.13 * step(0.35, 0.65, noise(xs * 0.45, k * 2.5, 24)) - 0.03))[..., None]
    head *= (1 - 0.46 * upper * step(0.26, 0.10, np.abs(k - 5.05)) * step(0.3, 1.2, ring))[..., None]
    head *= (1 - 0.40 * upper * step(6.55, 6.95, k))[..., None]
    head = mix(head, DARKER, 0.70 * line(d, y, [(1.22, 0.80), (1.33, 0.67), (1.35, 0.52)], 0.020, 0.025))
    head = mix(head, (170, 180, 196), 0.35 * line(d, y, [(1.38, 0.96), (1.46, 0.76), (1.45, 0.54)], 0.030, 0.03))
    # the edge of the gill cover
    head = mix(head, PALE, 0.30 * step(GILL_RING - 0.16, GILL_RING - 0.04, ring) * (k > 1.8) * (k < 7.6))
    return head


def paint_jaw(attrs):
    """The lower lip as pale as the upper one, a crease under it, then the chin with fine folds along the jaw."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.3, 3.0, 4.0, 5.0], [(138, 149, 173), (148, 161, 186), (152, 165, 191), (158, 171, 197), (178, 190, 211), (194, 202, 217)])
    colour *= (1 + 0.14 * (clouds(d * 7, k * 3, 21) - 0.5))[..., None]
    colour *= (1 - 0.34 * step(0.26, 0.08, np.abs(k - 3.0)) * step(0.2, 1.0, ring))[..., None]
    colour *= (1 - 0.13 * step(0.35, 0.65, noise(np.hypot(d, x * 1.5) * 13, k * 2.5, 25)) * (k < 2.8))[..., None]
    folds = np.cos(2 * np.pi * (k * 2.4 + 0.5 * noise(d * 3, k * 2, 22)))
    colour *= (1 - 0.10 * step(0.6, 0.95, folds) * (k > 3.2))[..., None]
    return mix(colour, (92, 88, 100), 0.55 * step(1.22, 1.06, k))


def paint_eye(attrs):
    """Dark slate iris with a pale ring round the black pupil, in a dusky rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.8, 0.0, 0.8], [(92, 104, 128), (74, 86, 110), (60, 70, 92)])
    colour = mix(colour, (124, 136, 156), 0.55 * (np.abs(radius - 0.72) < 0.07))
    colour = np.where((radius < 0.47)[..., None], (190, 192, 182), colour)
    colour = np.where((radius < 0.36)[..., None], (12, 14, 22), colour)
    colour = mix(colour, (52, 60, 80), step(0.90, 0.98, radius))
    colour = np.where((np.maximum(np.abs(a + 0.040), np.abs(b - 0.045)) < 0.016)[..., None], (232, 238, 244), colour)
    return colour, radius <= 1.12


def paint_long_fin(m, rays, back):
    """Dusky membrane between dark slanting rays; the bars of the body run up into it along the rays."""
    foot = np.interp(m.position, np.linspace(0, 1, len(rays)), rays[:, 0, 0])
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(134, 147, 172), (122, 135, 161), (106, 118, 144), (84, 95, 121)])
    colour *= (1 + 0.14 * (noise(foot * 3, m.along * 3, 31) - 0.5))[..., None]
    if back:
        ragged = np.clip(0.5 + 1.2 * (noise(foot * 7, m.along * 2.5, 32) - 0.35), 0, 1)
        dark = bars(foot + 0.05, np.full(foot.shape, 0.02)) * ragged
        colour = mix(colour, DARK, 0.85 * dark * step(1.15, 0.8, m.along))
    ray = m.ray < 0.018
    colour = np.where(ray[..., None], colour * 0.66, colour)
    colour *= (1 - 0.28 * step(0.14, 0.0, m.along))[..., None]
    limit = 1 - 0.04 * np.sin(np.pi * m.across) - 0.05 * noise(foot * 2.5, foot * 0, 33)
    return colour, m.inside & (m.along <= limit)


def paint_fan(m, base, tip):
    """Pectoral and tail fin: thick dark rays, a paler membrane, the edge a little ragged."""
    colour = ramp(m.along, [0.0, 0.18, 0.6, 1.0], [base, (126, 139, 166), (110, 122, 149), tip])
    colour *= (1 + 0.14 * (noise(m.position * 14, m.along * 5, 34) - 0.5))[..., None]
    rays = (m.ray < 0.026) & (m.along > 0.10)
    colour = np.where(rays[..., None], colour * 0.76, colour)
    colour *= (1 - 0.24 * step(0.16, 0.0, m.along))[..., None]
    limit = 1 - 0.07 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


FIN_PAINTERS = {"dorsal": lambda m, rays: paint_long_fin(m, rays, True), "anal": lambda m, rays: paint_long_fin(m, rays, False),
                "caudal": lambda m, rays: paint_fan(m, (130, 143, 169), (100, 112, 139)), "pectoral": lambda m, rays: paint_fan(m, (136, 150, 177), (78, 89, 115))}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (58, 34, 44)), ("gills", (52, 50, 62))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["tooth"]
    rows = np.linspace(0, 1, 10)
    colour[y:y + 10, x:x + 6], alpha[y:y + 10, x:x + 6] = ramp(rows, [0, 0.6, 1], [(255, 254, 246), (255, 251, 236), (226, 216, 196)])[:, None], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), parts[name].rays)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, bones, end, outline, share):
    """Lowers a long fin to a share of its height. Its foot follows the slope of the back, so each part is also
    turned a little, which keeps the foot on the body and the parts together."""
    share = share if callable(share) else (lambda phase, value=share: value)
    for (name, _, front), (_, _, back) in zip(bones, [*bones[1:], (None, None, end)]):
        slope = float((outline(back) - outline(front)) / (back - front))
        clip.track(name, "scale", lambda phase: (1, share(phase), 1))
        clip.rotate(name, lambda phase, m=slope: (np.degrees(np.arctan(m) - np.arctan(m * share(phase))), 0, 0))


def animations():
    clips = {}

    # Lying on the bottom, propped on its pectoral fins, the hind body curled a little to one side. It breathes slowly.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    for bone, still, sway, lag in (("body", -4.0, 0.0, 0), ("middle", 7.0, 0.5, 0), ("rear", 11.0, 1.0, 40), ("tail", 13.0, 1.8, 80), ("caudal_fin", 9.0, 3.0, 120)):
        idle.rotate(bone, lambda phase, s=still, a=sway, l=lag: (0, s + a * animkit.sine(phase, 1, l), 0))
    idle.rotate("jaw", lambda phase: (4.0 * breath(phase, 0), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        idle.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * 4.0 * breath(phase, 90), 0))
    fold(idle, DORSAL_BONES, 11.6, top, lambda phase: 0.66 + 0.04 * animkit.sine(phase, 1, 200))
    fold(idle, ANAL_BONES, 11.6, bot, 0.35)  # laid down between the fish and the ground
    clips["idle"] = idle

    # Swimming slowly like an eel: one wave wanders down the long body and grows on the way.
    swim = animkit.Clip(1.25, 24)
    animkit.yaw_wave(swim, [("body", -4.0, 0), ("middle", 8.0, 35), ("rear", 14.0, 95), ("tail", 19.0, 155), ("caudal_fin", 20.0, 215)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 9 * animkit.sine(phase, 1, l)), s * (4 + 8 * animkit.sine(phase, 1, l + 90))))
    fold(swim, DORSAL_BONES, 11.6, top, 0.86)
    clips["swim"] = swim

    # Fleeing: three hard beats a second, the long fin laid down, the pectorals folded back.
    dart = animkit.Clip(0.333, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("middle", 12.0, 35), ("rear", 19.0, 95), ("tail", 24.0, 155), ("caudal_fin", 24.0, 215)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.40, 0.80, 1))
    fold(dart, DORSAL_BONES, 11.6, top, 0.42)
    fold(dart, ANAL_BONES, 11.6, bot, 0.55)
    clips["dart"] = dart

    # Out of the water: too heavy to jump. Half on its side it throws head and tail about, then lies still, gasping.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.55) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.rotate("root", lambda phase: (0, 0, 62 + 8 * curl(phase)))
    flop.track("root", "position", lambda phase: (0, 0.12 + 0.75 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("middle", -11), ("rear", -17), ("tail", -21), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, animkit.sine(phase, 3, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"gill_{side}", lambda phase, s=sign: (0, s * (1 + 5 * max(0.0, animkit.sine(phase, 3, 130))), 0))
    flop.hold("pectoral_left", "scale", (0.30, 0.6, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 14 - 12 * curl(phase), 0))
    fold(flop, DORSAL_BONES, 11.6, top, 0.50)
    fold(flop, ANAL_BONES, 11.6, bot, 0.60)
    clips["flop"] = flop
    # Held open to crack an urchin or a crab.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        print("head", [np.ptp(np.concatenate(whole_skin().flat[a:b]), axis=0) for a, b in ((0, GILL_RING + 1), (GILL_RING + 1, None))])
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 0.5, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
