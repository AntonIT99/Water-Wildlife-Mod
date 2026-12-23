"""Swallowtail seaperch (Anthias anthias): model, textures and animations.

    python tools/species/swallowtail_seaperch.py            writes the four asset files
    python tools/species/swallowtail_seaperch.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to
the tips of the male's tail. The outline is measured from a living fish exactly from the side, in
percent of a length `u` behind the tip of the snout and `v` above the axis of the body; the scales
end at 77.5. `place` turns both into units: `d` behind the snout, `y` above the entity's origin.
The male's pelvic fins hang far below the belly, so their tips are at 0 and the belly is above 0.3.

One model carries two textures: the female's is paler and leaves the long ends of the male's fins,
which are the third spine of the dorsal fin, the pelvic fins and the lobes of the tail, transparent.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "swallowtail_seaperch"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 160       # texels per unit: a texel is 0.4 mm of fish, and a scale of the flank 6 x 7 texels
EYE_DENSITY = 210
LENGTH = 2.56
LONG = 1.792 / 77.5     # units per percent along the body
AXIS = 0.600            # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


def tall(u):
    """Units per percent across the body. Adults are deeper than the slender one that was measured."""
    return np.interp(u, [0, 14, 52, 72], [0.0245, 0.0272, 0.0272, 0.0258])


def place(points):
    points = np.asarray(points, float)
    return np.stack([points[..., 0] * LONG, AXIS + points[..., 1] * tall(points[..., 0])], axis=-1)


# Outline of head and trunk: height of back and belly in percent, half width in units.
STATIONS = np.array([
    (0.0, 1.3, -1.9, 0.034),
    (1.5, 3.1, -3.1, 0.057),
    (3.5, 4.8, -4.4, 0.078),
    (6.0, 6.9, -5.9, 0.099),
    (10.0, 9.8, -7.8, 0.123),
    (15.0, 12.5, -9.3, 0.143),
    (20.0, 14.1, -10.1, 0.156),
    (25.0, 15.0, -10.5, 0.164),
    (30.0, 15.3, -10.5, 0.166),
    (35.0, 15.2, -10.3, 0.165),
    (40.0, 14.8, -10.1, 0.160),
    (45.0, 14.0, -9.8, 0.151),
    (50.0, 12.6, -9.2, 0.138),
    (55.0, 10.6, -7.9, 0.120),
    (60.0, 8.3, -6.4, 0.100),
    (65.0, 6.3, -5.2, 0.081),
    (70.0, 5.1, -4.6, 0.065),
    (74.0, 4.7, -4.4, 0.053),
    (77.5, 4.9, -4.6, 0.040),
])
OUTLINE = Profile(("top", "bot", "w"), [(u * LONG, AXIS + t * tall(u), AXIS + b * tall(u), w) for u, t, b, w in STATIONS])
MOUTH = (0.592, 5.6 * LONG, 0.522)      # height of the cleft at the tip, then length and height of its corner
JOINTS = (52 * LONG, 66 * LONG, 77.5 * LONG)      # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.120), (0.93, 0.275), (1.00, 0.48), (0.90, 0.73), (0.58, 0.945)]
REAR_SHAPE = [(0.38, 0.040), (0.72, 0.140), (0.94, 0.290), (1.00, 0.48), (0.90, 0.72), (0.57, 0.94)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.007, 0.014, 0.017, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, sloping down steeply."""
    return MOUTH[0] - d * (MOUTH[0] - MOUTH[2]) / MOUTH[1]


def section(us, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(us, float) * LONG, (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides, back):
    """Half ring of the upper jaw. It ends at the mouth: its last three points are one, in the middle
    of the palate. `sides` gives three points as shares of the half width and of the height above the
    mouth, `back` how far the sides sweep back, which makes the lips round when seen from above."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[(0, m - 0.001, z(d))] * 3])
    ring[:, 2] += back * ring[:, 0] / w
    return ring


def rings():
    corner = section(5.6, [(0.42, 0.018), (0.78, 0.075), (0.95, 0.180), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH[1])
    cheek = section([15.5, 15.5, 15.5, 15.4, 15.2, 14.6, 12.6, 10.6], [(0.38, 0.025), (0.72, 0.09), (0.95, 0.225), (1.0, 0.66), (0.87, 0.84), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([10.2, 10.2, 10.2, 10.2, 10.2, 9.8, 8.8, 7.8], [(0.40, 0.02), (0.75, 0.080), (0.96, 0.2), (1.0, 0.66), (0.89, 0.84), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (10.2 - 5.6) / (cheek[k][2] + LENGTH / 2 - MOUTH[1]) * LONG
    gill = section([22.6, 22.6, 22.8, 23.6, 24.6, 23.6, 19.0, 15.0], [(0.36, 0.03), (0.70, 0.115), (0.93, 0.27), (1.0, 0.48), (0.91, 0.72), (0.58, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(77.5, TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.055, 0.065, 0.080, 0.090, 0.090, 0.080, 0.065, 0.055)
    return [
        snout(0.4 * LONG, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)], 0.016),
        snout(2.2 * LONG, [(0.44, 0.035), (0.80, 0.14), (0.97, 0.38)], 0.010),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34, 34, 34, 34, 34, 34, 33.5, 32.5], BODY_SHAPE),
        section(43.5, BODY_SHAPE),
        section(52, BODY_SHAPE),
        section(59, REAR_SHAPE),
        section(66, TAIL_SHAPE),
        section(77.5, TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=9.3 * LONG, y=0.644, radius=0.075)
EYE_FOOT, EYE_TOP = 1.12, 0.74      # the dome stands on a slope between these shares of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_FOOT * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (374, 2), "dorsal": (2, 138), "filament": (2, 222), "anal": (212, 138), "pectoral": (212, 188),
          "pelvic": (300, 206), "eye": (316, 2), "jaw": (316, 48), "mouth": (355, 48), "gills": (355, 58)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 10, 15           # rays of the dorsal fin


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for u, length, angle in zip(bases, lengths, np.radians(angles)):
        d = u * LONG
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Ten spines of slowly growing height, then soft rays that form a high rounded lobe. These are the
    male's; the female shows a part of the soft ones."""
    spines = [0.085, 0.135, 0.180, 0.190, 0.196, 0.202, 0.209, 0.217, 0.226, 0.236]
    soft = [0.252, 0.274, 0.297, 0.318, 0.336, 0.350, 0.360, 0.364, 0.358, 0.342, 0.316, 0.280, 0.234, 0.182, 0.128]
    bases = np.concatenate([np.linspace(20.5, 44.5, SPINES), np.linspace(46.8, 66.8, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 9, 16, 24], [38, 42, 46, 53, 66]))


def anal_rays():
    """Three spines and seven soft rays; the middle ones run out into a point."""
    lengths = [0.056, 0.120, 0.170, 0.225, 0.290, 0.350, 0.385, 0.325, 0.225, 0.130]
    return lean([48.8, 50.6, 52.4, 54.3, 56.2, 58.1, 59.9, 61.6, 63.2, 64.7], lengths, np.interp(np.arange(10), [0, 2, 6, 9], [46, 52, 59, 72]), down=True)


# The tail: outer and inner edge of each lobe in percent, from the stalk or the fork to the tip.
FORK = (89.6, 0.4)
LOBES = {
    "male": (([(75.5, 4.8), (80, 7.3), (85, 10.3), (90, 13.1), (95, 15.5), (100, 17.3), (105, 18.4), (110.7, 18.7)],
              [FORK, (90.6, 4.0), (93.0, 7.6), (96.5, 11.2), (100.5, 14.2), (105, 16.7), (110.7, 18.3)]),
             ([(75.5, -4.5), (80, -6.6), (85, -9.3), (90, -11.9), (95, -14.0), (100, -15.5), (107, -16.4)],
              [FORK, (90.6, -3.4), (93.0, -7.0), (96.5, -10.4), (101, -13.6), (107, -16.0)])),
    "female": (([(75.5, 4.8), (80, 7.3), (85, 10.2), (90, 12.8), (95, 14.8), (100.5, 16.2)],
                [FORK, (90.4, 3.6), (92.4, 7.0), (95.2, 10.8), (98, 13.8), (100.5, 15.7)]),
               ([(75.5, -4.5), (80, -6.6), (85, -9.1), (90, -11.4), (97.5, -13.6)],
                [FORK, (90.4, -3.0), (92.2, -6.4), (94.6, -10.0), (97.5, -13.1)])),
}
# Faces of the tail, a little larger than the male's lobes.
CAUDAL_FACES = [[(75.4, 5.5), (89, 13.4), (90.4, 0.4), (75.4, 0.4)], [(89, 13.4), (100, 18.2), (101.2, 13.6), (90.4, 0.4)],
                [(100, 18.2), (111.2, 19.7), (111.2, 17.7), (101.2, 13.6)],
                [(75.4, -5.2), (89, -12.4), (90.4, 0.4), (75.4, 0.4)], [(89, -12.4), (99, -16.2), (101, -12.8), (90.4, 0.4)],
                [(99, -16.2), (107.6, -17.4), (107.6, -15.4), (101, -12.8)]]

# The pelvic fins lie in sheets of their own: p runs along the fin, q across it, up and inwards.
# Edges as (p, q): the leading one with the spine, then the trailing one.
PELVIC = {
    "male": ([(0.0, -0.016), (0.15, -0.036), (0.35, -0.050), (0.60, -0.050), (0.84, -0.026)],
             [(0.0, 0.030), (0.10, 0.062), (0.24, 0.078), (0.42, 0.066), (0.60, 0.034), (0.74, 0.000), (0.84, -0.018)]),
    "female": ([(0.0, -0.016), (0.15, -0.036), (0.35, -0.048), (0.53, -0.036)],
               [(0.0, 0.030), (0.10, 0.058), (0.22, 0.066), (0.34, 0.044), (0.45, 0.004), (0.53, -0.026)]),
}
PELVIC_CUTS = [(-0.04, -0.030, 0.045), (0.24, -0.056, 0.086), (0.55, -0.060, 0.056), (0.852, -0.036, -0.008)]     # p and the reach of q
PELVIC_BEND = [(-33, 0.30), (-25, 0.10), (-16, -0.02)]      # each piece: how far it points down, and how far outwards
PELVIC_ORIGIN = np.array([0.050, 0.366, z(24.0 * LONG)])

PECTORAL_ORIGIN = np.array([0.150, 0.468, z(25.6 * LONG)])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


PECTORAL_ALONG = unit([0.36, -0.34, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))


def pectoral_fin():
    rays = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.130, 0.195, 0.275, 0.345, 0.385, 0.375, 0.325])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -8, 12]))
        base = np.array([0.008 * t, 0.044 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return Fin(rays, [0, 4, 8, 13], pad=0.014, embed=0.03)


# The male's third dorsal spine runs on as a thread with a flag of skin: its middle line, seen from the tip of the spine.
FILAMENT = [(-0.030, -0.032), (0.070, 0.062), (0.175, 0.092), (0.290, 0.070)]
FILAMENT_HALF = 0.026


def filament_line():
    tip = np.array(dorsal_rays()[2][1])
    line = tip + np.array(FILAMENT)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return line, way


def envelope(points, cuts, room):
    """Heights of a line of straight pieces between `cuts` that passes above every point."""
    points = np.asarray(points, float)
    heights = np.interp(cuts, points[:, 0], points[:, 1]) + room
    for _ in range(40):
        over = points[:, 1] + room - np.interp(points[:, 0], cuts, heights)
        worst = int(np.argmax(np.where((points[:, 0] >= cuts[0]) & (points[:, 0] <= cuts[-1]), over, -1)))
        if over[worst] <= 1e-4:
            break
        i = int(np.clip(np.searchsorted(cuts, points[worst, 0]), 1, len(cuts) - 1))
        share = (points[worst, 0] - cuts[i - 1]) / (cuts[i] - cuts[i - 1])
        heights[i - 1] += over[worst] * (1 - share)
        heights[i] += over[worst] * share
    return heights


def dorsal_faces():
    """Slabs between upright cuts, one of them at the joint of body and rear, about which they turn: so
    no gap opens there. The front part reaches a little beyond it, for when the fin is folded."""
    tips = np.array([tip for _, tip in dorsal_rays()])
    last = tips[:, 0].max()
    dense = np.stack([np.linspace(tips[0, 0], last, 200)] * 2, axis=1)
    order = np.argsort(tips[:, 0])
    dense[:, 1] = np.interp(dense[:, 0], tips[order, 0], tips[order, 1])
    joint = JOINTS[0]
    cuts = np.array([19.0 * LONG, 25.5 * LONG, 37 * LONG, joint, 60 * LONG, 68 * LONG, last + 0.012])
    high = envelope(np.concatenate([tips[tips[:, 0] <= last - 1e-6], dense]), cuts, 0.012)
    low = np.array([top(d) - 0.045 for d in cuts])
    low[5], low[6] = top(68 * LONG) - 0.03, tips[-1, 1] + 0.015
    faces = [[(cuts[i], low[i]), (cuts[i + 1], low[i + 1]), (cuts[i + 1], high[i + 1]), (cuts[i], high[i])] for i in range(6)]
    beyond = joint + 0.02
    edge = [np.interp(beyond, cuts, low), np.interp(beyond, cuts, high)]
    return faces[:3], faces[3:], [[(joint, low[3]), (beyond, edge[0]), (beyond, edge[1]), (joint, high[3])]]


def pelvic_places():
    """Where the cuts across the right pelvic fin lie in space: the middle of each and its direction q."""
    places, spot, before = [], PELVIC_ORIGIN.copy(), None
    for i, (p, low, high) in enumerate(PELVIC_CUTS):
        down, out = PELVIC_BEND[min(i, 2)]
        along = unit([out, np.tan(np.radians(down)), 1.0])
        if i == 0:
            spot = PELVIC_ORIGIN + along * p
        else:
            spot = spot + before * (p - PELVIC_CUTS[i - 1][0])
        before = along
        places.append(spot)
    across = unit([-0.42, 0.90, 0.10])
    return places, across


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS + 0.04, 0))
    body = model.bone("body", "root", (0, AXIS + 0.04, z(0.80)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.505, z(6.4 * LONG)))
    model.bone("dorsal_fin_1", "body", (0, float(top(20.5 * LONG)), z(20.5 * LONG)))
    third = dorsal_rays()[2][1]
    model.bone("dorsal_filament", "dorsal_fin_1", (0, third[1], z(third[0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(48.8 * LONG)), z(48.8 * LONG)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH[1])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), inside=(0, 0.80, z(0.08)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the flank
    # when the joint bends. Back and belly lie on the hinge, where none opens.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        some = [1, 3, 4, 6]
        ring, flat = loft.rings[index][some], loft.flat[index][some]
        centre = np.array([0, loft.rings[index][:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.055)
        for k in range(len(some) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [uv + corner for uv in (flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0))], inside=centre, island="skin", mirrored=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 5), (5, 7)):
        caudal.add([ring[j] * (side, 1, 1) for j, side in ((a, 1), (b, 1), (b, -1), (a, -1))], [flat[j] + corner for j in (a, b, b, a)], outward=(0, 0, 1),
                   island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It reaches a little beyond the upper one.
    def jaw_ring(d, scale=1.0, back=0.0):
        ring = np.array(chin_points(d, scale))
        ring[0, 1] -= 0.001
        ring[:, 2] += back * ring[:, 0] / ring[0, 0]
        return ring
    chin = Loft([jaw_ring(0.0, 0.96, 0.016), jaw_ring(2.2 * LONG, 1.0, 0.010), jaw_ring(6.2 * LONG, 1.015) - (0, 0.0015, 0)], DENSITY, anchor=0)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH[1])) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(0.05), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in ((0, 1), (1, 2)):
        jaw.add([chin.rings[i][0] * (side, 1, 1) - (0, 0.004, 0) for i, side in ((a, 1), (b, 1), (b, -1), (a, -1))], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 3)] , [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=side < 0)
    jaw.add([chin.rings[0][j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (0, -1))], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins on the midline.
    def flat_part(mesh, name, faces, start, borrowed=False):
        for face in faces:
            mesh.add([(0, y, z(d)) for d, y in face], [start + (d * DENSITY, -y * DENSITY) for d, y in face], outward=(-1, 0, 0), island=name, attrs=face, mirrored=borrowed)

    def start_of(name, faces):
        every = np.concatenate([np.asarray(face) for face in faces])
        return np.array(LAYOUT[name]) - np.floor([every[:, 0].min() * DENSITY, -every[:, 1].max() * DENSITY])
    front, hind, lap = dorsal_faces()
    start = start_of("dorsal", front + hind)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", front, start)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", lap, start, borrowed=True)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", hind, start)
    faces = [place(face) for face in CAUDAL_FACES]
    flat_part(caudal, "caudal", faces, start_of("caudal", faces))
    anal, pectoral = Fin(anal_rays(), [0, 3, 6, 7, 9], pad=0.012, embed=0.035), pectoral_fin()
    x, y = LAYOUT["anal"]
    anal.add_to(model.mesh("anal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, (x + anal.low[0] * DENSITY % 1, y + 1 - anal.high[1] * DENSITY % 1), "anal", outward=(-1, 0, 0))

    # it stands a hair beside the fin, so that the two do not flicker where they overlap
    line, way = filament_line()
    slope = np.gradient(line, axis=0)
    normal = np.stack([-slope[:, 1], slope[:, 0]], axis=1) / np.linalg.norm(slope, axis=1)[:, None]
    x, y = LAYOUT["filament"]
    for i in range(len(line) - 1):
        ends = [(i, 1), (i + 1, 1), (i + 1, -1), (i, -1)]
        points = [line[j] + s * FILAMENT_HALF * normal[j] for j, s in ends]
        model.mesh("dorsal_filament").add([(0.006, h, z(d)) for d, h in points], [(x + way[j] * DENSITY, y + 1 + (1 - s) * FILAMENT_HALF * DENSITY) for j, s in ends],
                                          outward=(-1, 0, 0), island="filament", attrs=[(way[j], s * FILAMENT_HALF) for j, s in ends])

    # Paired fins.
    places, across = pelvic_places()
    x, y = LAYOUT["pelvic"]
    for side in (1, -1):
        name = "right" if side > 0 else "left"
        pectoral.add_to(model.mesh(f"pectoral_{name}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                        mirror=side < 0, mirrored=side < 0)
        for a in range(3):
            ends = [(a, PELVIC_CUTS[a][2]), (a + 1, PELVIC_CUTS[a + 1][2]), (a + 1, PELVIC_CUTS[a + 1][1]), (a, PELVIC_CUTS[a][1])]
            model.mesh(f"pelvic_{name}").add([(places[i] + across * q) * (side, 1, 1) for i, q in ends],
                                             [(x + (PELVIC_CUTS[i][0] - PELVIC_CUTS[0][0]) * DENSITY, y + 1 + (0.086 - q) * DENSITY) for i, q in ends],
                                             outward=(side, 0.3, 0), island="pelvic", attrs=[(PELVIC_CUTS[i][0], q) for i, q in ends], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0145)
    return model, {"anal": anal, "pectoral": pectoral}


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns
    a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_FOOT, -0.004), circle(EYE_TOP, 0.017)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    reach = 0.90 * EYE["radius"]
    return [(spot + a * back + b * up + 0.012 * normal, eye_corner + EYE_DENSITY * np.array([a, -b]))
            for a, b in ((reach, reach), (-reach, reach), (-reach, -reach), (reach, -reach))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the pinks are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

VIOLET = (134, 104, 255)
YELLOW = (255, 188, 20)
LILAC = (255, 150, 206)
GIRTH = [0.00, 0.08, 0.20, 0.36, 0.54, 0.72, 0.87, 1.00]
# The net between the scales, and the pale middle of every scale, from the back to the belly.
NET = {"male": [(146, 84, 30), (168, 88, 32), (208, 84, 38), (234, 72, 48), (244, 70, 58), (250, 86, 74), (252, 116, 98), (255, 158, 138)],
       "female": [(184, 122, 60), (204, 128, 66), (232, 124, 76), (252, 110, 92), (255, 110, 102), (255, 124, 118), (255, 158, 148), (255, 198, 186)]}
SCALE = {"male": [(206, 108, 54), (232, 116, 68), (252, 120, 88), (255, 116, 100), (255, 118, 112), (255, 132, 126), (255, 154, 142), (255, 176, 160)],
         "female": [(228, 160, 104), (244, 170, 120), (255, 170, 138), (255, 162, 150), (255, 164, 164), (255, 172, 174), (255, 192, 188), (255, 212, 204)]}
HEAD = {"male": [(158, 78, 48), (182, 86, 46), (212, 98, 50), (238, 96, 58), (248, 102, 78), (252, 120, 98), (255, 146, 126), (255, 168, 150)],
        "female": [(202, 126, 88), (218, 136, 88), (236, 148, 96), (255, 136, 110), (255, 138, 124), (255, 152, 142), (255, 176, 166), (255, 200, 190)]}

ROW_ZERO = ([0.55, 1.20, 1.79], [0.592, 0.592, 0.600])
ROW_WIDTH = ([0.55, 1.05, 1.50, 1.80], [0.04375, 0.04375, 0.0350, 0.0310])
SCALE_LENGTH = ([0.0, 1.10, 1.80], [0.0400, 0.0400, 0.0330])
_AT = np.linspace(0, 2.0, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def scale_shape(across, cx, high, long):
    """Below 1 inside the pale middle of a scale, an upright oval that leans a little."""
    return (np.abs(across) / high) ** 2.2 + (np.abs(cx - 0.50 + 0.10 * across) / long) ** 2.2


def percent(d, y):
    u = d / LONG
    return u, (y - AXIS) / tall(u)


def paint_skin(form, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)

    colour = ramp(t, GIRTH, NET[form])
    # the gold of the back reaches deepest below the front of the dorsal fin and fades towards the tail
    colour = mix(colour, ramp(t, GIRTH, NET[form])[..., :] * (1.0, 0.94, 1.06), 0.7 * step(1.15, 1.6, d))
    spot = scale_shape(across, cx, 0.86, 0.39)
    fill = ramp(t, GIRTH, SCALE[form])
    fill = mix(fill, (255, 150, 196), 0.34 * step(0.34, 0.50, t) * step(0.86, 0.66, t) * (0.4 + 0.6 * chance))      # a breath of lilac on the flank
    shown = step(0.0, 0.025, t) * np.interp(d, [0.52, 0.66, 1.62, 1.80], [0.55, 1.0, 0.95, 0.45])
    colour = mix(colour, fill, shown * (0.62 * (spot < 1.0) + 0.38 * (spot < 0.45)))
    colour = mix(colour, (222, 158, 52), 0.30 * (spot >= 1.0) * step(0.46, 0.20, t) * step(1.70, 1.35, d))      # golden edges on the upper flank
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.92, 1.00, 1.05, 1.03, 0.98, 0.95, 0.97, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 8, t * 6, 1) - 0.5))[..., None]
    # the lateral line runs high along the back and drops under the end of the dorsal fin
    lateral = np.interp(d, [0.56, 0.75, 1.10, 1.35, 1.52, 1.79], [0.885, 0.915, 0.870, 0.770, 0.690, 0.625])
    colour *= (1 - 0.13 * (np.abs(y - lateral) < 0.0042) * (d > 0.58) * (d < 1.74))[..., None]
    # stalk of the tail: into the colour of the fin
    colour = mix(colour, CAUDAL[form][0], 0.85 * step(1.66, 1.82, d))
    # which narrows there and so catches more light than the fin
    colour *= (1 - 0.20 * step(0.40, 0.10, t) * step(1.55, 1.79, d))[..., None]
    # a dark line where the fins stand on the body, and a shadow behind the gill cover
    colour *= (1 - 0.16 * (t < 0.03) * step(0.46, 0.60, d) * step(1.58, 1.48, d) - 0.08 * (t > 0.98) * step(1.12, 1.22, d) * step(1.52, 1.46, d))[..., None]
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6))[..., None]
    # the root of the pectoral fin
    root = np.hypot((d - 0.590) / 0.050, (y - 0.468) / 0.062)
    colour = mix(colour, (240, 92, 78) if form == "male" else (255, 164, 140), 0.55 * step(1.15, 0.80, root))
    head = paint_head(form, y, d, k, ring, t, h)
    nape = step(12.5, 21.0, d / LONG) * step(0.54, 0.18, t)      # the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def stroke(colour, tone, u, v, line, half, strength):
    """A line whose edges are blended over a texel; `half` may change along it."""
    distance, along = paintkit.polyline_distance(u, v, line)
    wide = np.interp(along, np.linspace(0, 1, len(half)), half)
    return mix(colour, tone, strength * step(wide + 0.16, wide - 0.16, distance))


def paint_head(form, y, d, k, ring, t, h):
    """Rosy, olive gold on the crown; lilac pink and three yellow lines across the cheek."""
    head = ramp(t, GIRTH, HEAD[form])
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.95, 1.02, 1.02, 1.00, 0.97, 1.0])[..., None]
    head *= (1 + 0.09 * (noise(d * 22, h * 20, 2) - 0.5))[..., None]
    u, v = percent(d, y)
    sides = step(0.90, 0.80, t)     # on the level throat a height says nothing about the place
    male = form == "male"

    # scales on the nape and the gill cover
    number, column, across, cx = scales(d, h)
    rim = scale_shape(across, cx, 0.84, 0.44) > 1
    away = np.hypot(d - EYE["d"], y - EYE["y"]) > EYE["radius"] * 1.5
    scaled = step(11, 17, u) * step(0.93, 0.84, t) * away
    head *= (1 + scaled * (0.05 - 0.13 * rim) * np.interp(u, [11, 22], [0.4, 1.0]))[..., None]

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(16.6, 5.5), (17.2, 1.5), (17.2, -3.0), (16.4, -6.2), (14.0, -8.0), (10.5, -8.2)]
    line, _ = paintkit.polyline_distance(u, v, edge)
    behind = (u > np.interp(v, [-8.0, -6.2, -3.0, 1.5, 5.5], [14.0, 16.4, 17.2, 17.2, 16.6])) & (v < 6)
    head *= (1 - sides * (0.13 * ~behind * step(1.5, 0.2, line) * (v < 5.5) - 0.07 * behind * step(1.6, 0.4, line)))[..., None]

    # the lilac pink between the yellow lines, brightest under the eye
    pink = (255, 150, 206) if male else LILAC
    head = stroke(head, pink, u, v, [(4.0, -0.4), (8.0, -1.4), (13.0, -2.3), (17.5, -3.5)], [0.6, 0.7, 1.0, 0.7], 0.70 * sides)
    head = stroke(head, pink, u, v, [(3.0, -2.2), (7.0, -4.0), (12.0, -5.7), (17.0, -6.7)], [0.4, 0.8, 0.9, 0.6], 0.62 * sides)
    head = stroke(head, pink, u, v, [(13.4, 3.4), (16.6, 3.8)], [0.7, 0.7], 0.62)
    head = stroke(head, pink, u, v, [(19.4, 1.0), (21.6, -1.6)], [1.0, 0.8], 0.40)
    gold = YELLOW if male else (252, 206, 74)
    firm = 0.95 if male else 0.80
    head = stroke(head, gold, u, v, [(2.0, -0.9), (6.0, -2.4), (11.0, -3.9), (16.0, -5.1), (21.0, -5.6), (23.8, -5.4)], [0.35, 0.60, 0.95, 1.05, 0.95, 0.8], firm * sides)
    head = stroke(head, gold, u, v, [(12.8, 1.3), (16.0, 0.6), (20.0, -0.9), (23.4, -2.6)], [0.75, 0.75, 0.65, 0.5], firm * 0.88)
    head = stroke(head, gold, u, v, [(8.4, -5.9), (12.5, -7.3), (17.0, -8.1)], [0.35, 0.60, 0.65], firm * 0.80 * step(0.98, 0.90, t))
    # and the olive bar from the eye over the snout
    head = stroke(head, (214, 142, 40), u, v, [(1.6, 1.6), (5.4, 3.0)], [0.5, 0.8], 0.55)

    # edge of the gill cover
    head = mix(head, (178, 62, 60) if male else (220, 118, 104), 0.45 * (ring > GILL_RING - 0.065) * (k > 2.6) * (k < 6.3))

    # Lips around a small mouth, a groove behind them, two nostrils.
    cleft = mouth(d)
    height = np.interp(d, [0.03, 0.07, 0.11, 0.14], [0.026, 0.021, 0.017, 0.008])
    front = (y > cleft - 0.008) & (d < 0.142)
    lip = front & ((ring < 0.5) | (y < cleft + height))
    fold = front & ~lip & (y < cleft + height + 0.008)
    head = mix(head, (255, 108, 138) if male else (255, 156, 166), 0.75 * lip)
    head = mix(head, (188, 66, 74) if male else (222, 120, 116), 0.50 * fold)
    head = mix(head, (126, 34, 52), 0.75 * step(0.124, 0.100, d) * (y > cleft - 0.010) * (y < cleft + 0.0050))
    # the upper jaw's bone runs on behind the corner of the mouth, to below the middle of the eye
    head = stroke(head, (206, 78, 84) if male else (232, 134, 128), u, v, [(5.8, -4.2), (8.9, -5.4)], [0.22, 0.22], 0.65)
    head = mix(head, (120, 44, 40), 0.75 * (np.hypot(d - 0.108, y - 0.668) < 0.0075))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    male = form == "male"
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0, 3.0], [(252, 110, 140), (250, 136, 128), (252, 150, 134), (255, 178, 160), (255, 194, 176)] if male else
                  [(255, 160, 170), (255, 176, 166), (255, 188, 172), (255, 206, 194), (255, 220, 210)])
    colour = mix(colour, (206, 76, 88) if male else (232, 138, 132), 0.40 * (np.abs(k - 0.62) < 0.14) * step(0.012, 0.03, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 28, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (232, 92, 116) if male else (236, 134, 140), 0.85 * step(0.9, 0.3, ring))      # the foremost facet is the lip, and catches the most light
    return mix(colour, (150, 44, 62), 0.45 * (k < 0.10))


def paint_eye(attrs):
    """Large black pupil in a golden ring with a thin orange edge, and around it the blue ring that
    turns violet above; one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-1.0, -0.2, 0.5, 1.0], [(126, 190, 255), (96, 138, 255), (98, 100, 246), (122, 82, 214)])
    colour = np.where((radius > 1.02)[..., None], ramp(high, [-1.1, 0.0, 1.1], [(214, 112, 160), (196, 96, 130), (160, 76, 96)]), colour)
    colour = np.where((radius < 0.79)[..., None], (238, 98, 48), colour)
    colour = np.where((radius < 0.665)[..., None], ramp(high, [-0.6, 0.6], [(255, 226, 92), (250, 194, 50)]), colour)
    colour = np.where((radius < 0.50)[..., None], (16, 14, 26), colour)
    return np.where((np.maximum(np.abs(a + 0.0145), np.abs(b - 0.0145)) < 0.0070)[..., None], (246, 246, 250), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


THIN = 0.0034   # half a ray, a little more than half a texel


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


# Base, middle and edge of each fin.
DORSAL = {"male": [(228, 92, 62), (246, 98, 76), (250, 122, 98)], "female": [(240, 134, 106), (255, 148, 130), (255, 164, 148)]}
ANAL = {"male": [(248, 124, 108), (244, 134, 156), (226, 142, 206)], "female": [(255, 160, 144), (255, 158, 164), (248, 160, 196)]}
CAUDAL = {"male": [(244, 98, 74), (246, 112, 98), (238, 134, 138)], "female": [(255, 140, 114), (255, 146, 134), (248, 156, 162)]}
PELVIC_TONES = {"male": [(255, 176, 168), (214, 196, 236), (184, 208, 244), (216, 226, 172), (232, 226, 128)],
                "female": [(255, 206, 196), (250, 204, 208), (238, 206, 226), (240, 214, 214), (246, 222, 200)]}


def paint_dorsal(form, m, _):
    """Pink membranes between deeper rays, a golden base and a yellow edge that turns violet on the lobe."""
    male, position = form == "male", m.cell + m.across
    colour = ramp(m.along, [0.0, 0.45, 1.0], DORSAL[form])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.12 * step(0.18, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    ray = (214, 66, 58) if male else (232, 130, 120)
    colour = np.where(soft[..., None], rays_of(m, colour, ray, THIN, 0.55, first=SPINES), colour)
    colour = np.where(((m.ray < 0.0044) & ~soft)[..., None], (255, 158, 120) if male else (255, 208, 184), colour)
    # behind each spine the membrane falls away from its tip: the jagged edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 2], [0.30, 0.24, 0.14])
    limit = np.where(soft, 1 - 0.035 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    shorter = 0.0 if male else np.interp(position, [SPINES - 3, SPINES + 5, SPINES + SOFT - 5, SPINES + SOFT - 1], [0.0, 0.13, 0.13, 0.05])
    limit = limit - shorter
    border = from_edge(m, dorsal_rays()) - (1 - limit) * np.interp(position, np.arange(SPINES + SOFT), np.linalg.norm(np.diff(np.array(dorsal_rays()), axis=1)[:, 0], axis=1))
    edge = np.where((position < SPINES + 3)[..., None], YELLOW, mix(np.broadcast_to(np.array(YELLOW, float), colour.shape), (178, 118, 236), step(SPINES + 3, SPINES + 8, position)))
    colour = mix(colour, edge, (0.85 if male else 0.65) * step(0.018, 0.012, border))
    return colour, m.inside & ((m.along <= limit) | (m.ray < 0.0044) & ~soft & (m.along <= 1.02 - shorter))


def paint_anal(form, m, rays):
    """Pink running out into lilac, with a violet edge in front."""
    position = m.cell + m.across
    colour = ramp(m.along, [0.0, 0.5, 1.0], ANAL[form])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (218, 92, 124) if form == "male" else (232, 148, 160), THIN, 0.50, first=2)
    limit = 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)) - (0 if form == "male" else np.interp(position, [2, 6, 9], [0.0, 0.16, 0.0]))
    border = from_edge(m, rays) - (1 - limit) * 0.33
    colour = mix(colour, VIOLET, (0.80 if form == "male" else 0.50) * step(0.016, 0.010, border) * step(7.0, 5.8, position))
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(form, m, _):
    """Clear in life: here close to the tone of the flank behind it, with paler rays, so that it reads
    as a veil and not as a plate."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.15, 0.5, 1.0], [(238, 96, 80), (252, 138, 118), (255, 138, 120), (255, 160, 142)] if male else
                  [(255, 142, 126), (255, 146, 134), (255, 158, 150), (255, 178, 170)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (232, 98, 82) if male else (240, 150, 130), THIN, 0.50, branch=0.62)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


def paint_caudal(form, d, y):
    """Two slender lobes. Their rays bend with the outer edges, which are violet."""
    colour, alpha = np.zeros((*d.shape, 3)), np.zeros(d.shape, bool)
    u, _ = percent(d, y)
    for sign, (outer, inner) in zip((1, -1), LOBES[form]):
        outer, inner = place(outer), place(inner)
        rim, hollow = (np.interp(d, line[:, 0], line[:, 1]) for line in (outer, inner))
        half = sign * (y - AXIS) >= 0 if sign > 0 else y < AXIS
        fork = place(FORK)[0]
        within = half & (sign * (rim - y) >= 0) & (d <= outer[-1, 0]) & ((d < fork) | (sign * (y - hollow) >= 0))
        share = np.clip((y - AXIS) / (rim - AXIS), 0, 1)
        far = np.clip((u - 76) / (outer[-1, 0] / LONG - 76), 0, 1)
        tone = ramp(far, [0.0, 0.45, 1.0], CAUDAL[form])
        tone = mix(tone, (255, 176, 160) if form == "male" else (246, 206, 210), 0.40 * step(0.55, 0.10, share) * step(0.12, 0.42, far))     # clearer in the middle
        # rays, doubled where they have split; none where they would stand closer than the texels
        count = np.where(u < 85, 6, 12)
        gap = np.abs(rim - AXIS) / count
        ray = np.abs(share * count - np.round(share * count)) * gap < THIN
        tone = mix(tone, (216, 74, 66) if form == "male" else (232, 142, 132), 0.42 * ray * step(0.018, 0.026, gap) * step(77.5, 82, u))
        tone = tone * (1 + 0.07 * (noise(u * 0.25, share * 6, 13) - 0.5))[..., None]
        violet = step(0.0165, 0.0095, sign * (rim - y)) * step(77, 82, u)
        tone = mix(tone, VIOLET, (0.80 if form == "male" else 0.55) * violet)
        colour[within], alpha[within] = tone[within], True
    return colour, alpha


def paint_pelvic(form, p, q):
    """Long and pale: pink at the root, bluish white, yellow green towards the tip, with a bright blue
    spine in front. The female's are shorter and plain."""
    lead, trail = (np.array(line) for line in PELVIC[form])
    low, high = (np.interp(p, line[:, 0], line[:, 1]) for line in (lead, trail))
    share = np.clip((q - low) / np.maximum(high - low, 1e-6), 0, 1)
    end = lead[-1, 0]
    far = np.clip(p / end, 0, 1)
    colour = ramp(far, [0.0, 0.18, 0.45, 0.78, 1.0], PELVIC_TONES[form])
    gap = (high - low) / 6
    ray = np.abs(share * 6 - np.round(share * 6)) * gap < THIN
    colour = mix(colour, (150, 160, 226) if form == "male" else (236, 172, 186), 0.42 * ray * step(0.008, 0.014, gap))
    colour *= (1 + 0.06 * (noise(p * 14, share * 5, 12) - 0.5))[..., None]
    colour = mix(colour, (92, 108, 255) if form == "male" else (196, 164, 244), (0.92 if form == "male" else 0.70) * step(0.0155, 0.0090, q - low) * step(0.0, 0.06, p))
    # the ends of the rays stand free
    fringe = end - 0.05 * share * (np.round(share * 6) % 2 == 0)
    return colour, (q >= low) & (q <= high) & (p <= fringe)


def paint_filament(form, s, q):
    """The thread, red like the spine, and its yellow flag of skin. The female has only a stub of it."""
    end = filament_line()[1][-1]
    if form == "female":
        return np.broadcast_to(np.array((252, 206, 110), float), (*s.shape, 3)), (np.abs(q) < np.interp(s, [0.04, 0.075], [0.0085, 0.002])) & (s < 0.075)
    half = np.interp(s, [0.0, 0.13, 0.17, 0.225, 0.29, end], [0.0100, 0.0095, 0.0150, 0.0235, 0.0190, 0.005])
    colour = ramp(s, [0.0, 0.10, 0.18, end], [(250, 140, 96), (255, 170, 84), (255, 214, 70), (255, 226, 104)])
    colour = mix(colour, (240, 142, 56), 0.6 * (np.abs(q - 0.003) < 0.0035) * step(0.14, 0.17, s))
    return colour, (np.abs(q) < half) & (s < end)


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(form, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_jaw(form, attrs)[mask], True
    for name, plain in (("mouth", (176, 74, 84)), ("gills", (132, 42, 36) if form == "male" else (172, 84, 70))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    # what the square eye of the far version shows beside the round one
    x, y = LAYOUT["eye"]
    box = np.zeros_like(mask)
    box[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    colour[box & ~mask], alpha[box & ~mask] = ramp(0.45, GIRTH, HEAD[form]), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:HEIGHT // 2 - 10, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["eye"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    painters = {"dorsal": (paint_dorsal, dorsal_rays()), "anal": (paint_anal, anal_rays()), "pectoral": (paint_pectoral, parts["pectoral"].rays),
                "caudal": (paint_caudal, None), "pelvic": (paint_pelvic, None), "filament": (paint_filament, None)}
    for name, (painter, rays) in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, p, q) if rays is None else painter(form, paintkit.FinMap(p, q, rays), rays)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, amount):
    """Lays the dorsal fin down: its height shrinks by `amount`. Behind the joint its base slopes down
    with the back, so that part is turned until the flattened base lies on the back again."""
    height = 1 - amount
    slope = float((top(JOINTS[0]) - top(JOINTS[1])) / (JOINTS[1] - JOINTS[0]))
    turn = np.degrees(np.arctan(slope) - np.arctan(slope * height))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "position", (0, -0.060 * amount, 0))
    clip.hold("dorsal_fin_2", "scale", (1, height, 1)).hold("dorsal_fin_2", "rotation", (-float(turn), 0, 0))


def animations():
    clips = {}

    # Hovering in the shoal above a drop-off, head into the current: the pectoral fins scull, the body
    # hangs almost still, and the long fins wave a little after it.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * animkit.sine(phase, 6, l)), s * 11 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 + 2.5 * animkit.sine(phase, 1, l + 40), s * 3 * animkit.sine(phase, 1, l), s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_filament", lambda phase: (3 * animkit.sine(phase, 1, 60), 11 * animkit.sine(phase, 2, 200), 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 150), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.4 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the front stays stiff, two lively beats a second come from the tail, and the long
    # pelvic fins trail behind.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.8, 50), ("tail", 10.0, 105), ("caudal_fin", 16.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 12 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (9, 2.5 * animkit.sine(phase, 2, 60), s * 3))
    swim.rotate("dorsal_filament", lambda phase: (-5, 9 * animkit.sine(phase, 2, 100), 0))
    fold_dorsal(swim, 0.18)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 6, sign * 4))
    dart.rotate("dorsal_filament", lambda phase: (-34, 6 * animkit.sine(phase, 1, 100), 0))
    fold_dorsal(dart, 0.58)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.172 - AXIS - 0.04 + 0.13 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (14, 0, 0))
    fold_dorsal(flop, 0.40)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        every = np.concatenate([face.points for face in fish.faces()])
        print("space", every.min(axis=0).round(3), every.max(axis=0).round(3))
    check_layout(fish)
