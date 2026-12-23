"""Common bluestripe snapper (Lutjanus kasmira): model, texture and animations.

    python tools/species/common_bluestripe_snapper.py            writes the three asset files
    python tools/species/common_bluestripe_snapper.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions are the middle of four photographs of living fish from
the side: the scales end at 82 % of the total length, the tail is forked to 95 %, and the body is 32 %
of the total length deep. The two sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_bluestripe_snapper"
WIDTH, HEIGHT = 512, 256
DENSITY = 104       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.0
AXIS = 0.725        # height of the middle of the tail; the tip of the snout lies level with it


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly above the axis, half width.
OUTLINE = Profile(("top", "bot", "w"), [(d, AXIS + t, AXIS + b, w) for d, t, b, w in [
    (0.00, 0.045, -0.055, 0.055),
    (0.05, 0.090, -0.095, 0.092),
    (0.15, 0.163, -0.165, 0.134),
    (0.33, 0.300, -0.258, 0.184),
    (0.47, 0.400, -0.315, 0.212),
    (0.60, 0.484, -0.360, 0.232),
    (0.76, 0.565, -0.408, 0.250),
    (0.90, 0.622, -0.443, 0.261),
    (1.05, 0.673, -0.476, 0.268),
    (1.22, 0.716, -0.503, 0.273),
    (1.42, 0.745, -0.522, 0.274),
    (1.60, 0.752, -0.525, 0.270),
    (1.78, 0.744, -0.520, 0.262),
    (1.95, 0.718, -0.504, 0.250),
    (2.12, 0.678, -0.480, 0.233),
    (2.30, 0.622, -0.447, 0.208),
    (2.50, 0.535, -0.395, 0.175),
    (2.70, 0.413, -0.325, 0.137),
    (2.84, 0.318, -0.272, 0.110),
    (3.04, 0.214, -0.212, 0.080),
    (3.28, 0.188, -0.188, 0.046),
]])
MOUTH_CORNER = 0.33
JOINTS = (2.12, 2.84, 3.28)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The back is
# a little keeled and the belly broad.
BODY_SHAPE = [(0.34, 0.030), (0.69, 0.125), (0.92, 0.285), (1.00, 0.49), (0.89, 0.72), (0.58, 0.935)]
REAR_SHAPE = [(0.37, 0.040), (0.72, 0.145), (0.93, 0.300), (1.00, 0.49), (0.89, 0.71), (0.56, 0.925)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.330), (1.00, 0.50), (0.94, 0.67), (0.62, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.008, 0.020, 0.030, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet, sloping down to a corner below the front of the eye."""
    return AXIS - 0.012 - 0.133 * np.asarray(d) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, float(mouth(d)), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.028, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.76, 0.060), (0.96, 0.135), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.80, 0.80, 0.79, 0.76, 0.75, 0.72, 0.64, 0.56], [(0.36, 0.025), (0.70, 0.085), (0.94, 0.195), (1.0, 0.68), (0.87, 0.84), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.50, 0.50, 0.50, 0.50, 0.50, 0.48, 0.45, 0.42], [(0.40, 0.02), (0.74, 0.070), (0.95, 0.17), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.50 - MOUTH_CORNER) / (0.755 - MOUTH_CORNER)
    gill = section([1.02, 1.02, 1.035, 1.055, 1.075, 1.045, 0.90, 0.72], [(0.35, 0.028), (0.69, 0.115), (0.92, 0.27), (1.0, 0.50), (0.90, 0.72), (0.56, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.10, 0.12, 0.15, 0.18, 0.18, 0.15, 0.12, 0.10)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, top(0.020), z(0.020)), (0.044, top(0.020) - 0.004, z(0.023)), (0.074, top(0.020) - 0.014, z(0.033)), (0.090, mouth(0.05) + 0.048, z(0.050))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.16, [(0.44, 0.035), (0.79, 0.125), (0.97, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.40, 1.40, 1.40, 1.40, 1.41, 1.42, 1.38, 1.30], BODY_SHAPE),
        section(1.78, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.50, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.04, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.482, y=AXIS + 0.158, radius=0.141)
SOCKET = 1.20    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (459, 2), "jaw": (466, 54), "mouth": (466, 96), "gills": (476, 96),
          "pectoral": (340, 206), "pelvic": (420, 150), "dorsal_1": (2, 186), "dorsal_2": (130, 170), "anal": (246, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 10, 14           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.115, 0.190, 0.240, 0.260, 0.262, 0.258, 0.250, 0.242, 0.236, 0.233]
    soft = [0.236, 0.242, 0.248, 0.254, 0.259, 0.262, 0.264, 0.263, 0.260, 0.254, 0.244, 0.230, 0.210, 0.182]
    bases = np.concatenate([np.linspace(1.21, 2.06, SPINES), np.linspace(2.14, 2.83, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 10, 18, 23], [24, 40, 47, 52, 66, 82]))


def anal_rays():
    lengths = [0.10, 0.18, 0.235, 0.285, 0.305, 0.310, 0.305, 0.295, 0.280, 0.255, 0.215]
    bases = np.concatenate([[2.36, 2.405, 2.45], np.linspace(2.50, 2.82, 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [38, 47, 80]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.95, 1.0], [3.795, 3.800, 3.835, 3.905, 3.975, LENGTH + 0.02, 4.01])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.95, 1.0], [0, 0.060, 0.175, 0.335, 0.455, 0.518, 0.548])
    caudal = [((3.27 + 0.03 * (1 - abs(t)), AXIS + 0.170 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.18, 0.32, 0.50, 0.68, 0.85, 0.95, 0.90])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -10, 1]))
        base = np.array([0.015 * t, 0.060 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.48, 0.160), (0.575, 0.110), (0.565, 0.035), (0.51, -0.035), (0.44, -0.090), (0.35, -0.125)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.05, -0.05, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES]),
        "dorsal_2": Fin(second, [0, 6, 11, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 7, 10]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.246, AXIS - 0.125, z(1.115)])
PECTORAL_ALONG = unit([0.29, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.090, 0.236, z(1.27)])
PELVIC_ALONG = unit([0.28, -0.27, 0.91])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(1.5)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(0.35)) - 0.03, z(0.35)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.21)), z(1.21)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(2.36)), z(2.36)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low[1] = min(low[1], loft.bounds()[0][1])
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 0.95, z(0.22)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.10), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if index == FIRST_CAUDAL else None):  # back and belly of the slender stalk do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(1, POINTS - 2):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    # The front edge reaches up behind the upper lip, or one could look through the closed mouth.
    chin = Loft([jaw_ring(0.008, 0.96, tongue=0.002) + (0, 0.008, 0), jaw_ring(0.07) + (0, 0.004, 0), jaw_ring(0.18), jaw_ring(0.352, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            middle_d = float(np.mean([p[2] for p in points])) + LENGTH / 2
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(middle_d)) - 0.02, z(middle_d)), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome whose slope is the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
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

    foot, dome = circle(SOCKET, -0.008), circle(0.84, 0.028)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.06, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# `h` is the height above the axis of the body.

YELLOW = (255, 212, 26)
DEEP = (240, 176, 14)       # the same yellow in the shade: between scales, on the ridge of the back
BLUE = (182, 228, 255)
EDGE = (122, 92, 78)        # the thin dark seam of the blue stripes
WHITE = (255, 247, 242)

# The four stripes: height above the axis along the body, half width along the body.
STRIPES = [
    ([0.55, 0.65, 0.80, 1.00, 1.20, 1.50, 1.80, 2.06], [0.372, 0.420, 0.482, 0.545, 0.588, 0.622, 0.628, 0.612],
     [0.54, 0.66, 1.90, 2.08], [0.010, 0.024, 0.026, 0.012]),
    ([0.62, 0.80, 1.00, 1.25, 1.50, 1.80, 2.10, 2.35, 2.58], [0.252, 0.288, 0.334, 0.386, 0.424, 0.452, 0.462, 0.450, 0.420],
     [0.61, 0.72, 2.42, 2.60], [0.012, 0.028, 0.028, 0.012]),
    ([0.84, 1.00, 1.25, 1.50, 1.80, 2.10, 2.50, 2.92], [0.112, 0.138, 0.172, 0.198, 0.214, 0.218, 0.212, 0.190],
     [0.82, 0.92, 2.72, 2.95], [0.012, 0.030, 0.029, 0.010]),
    ([0.10, 0.30, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.60, 3.26], [-0.034, -0.052, -0.058, -0.050, -0.040, -0.030, -0.022, -0.016, -0.016, -0.018],
     [0.10, 0.30, 0.70, 1.00, 2.90, 3.27], [0.008, 0.018, 0.028, 0.031, 0.028, 0.010]),
]
SCALE = 0.052           # length of a scale; the stripes step up and down with them


def stripes(d, h):
    """Strength 0..1 of the blue and of its dark seam."""
    blue, seam = np.zeros(d.shape), np.zeros(d.shape)
    for number, (at, height, places, widths) in enumerate(STRIPES):
        column = np.floor(d / SCALE)
        tooth = np.abs(d / SCALE - column - 0.5) * 2                # 1 between two scales, 0 in the middle of one
        jitter = 0.007 * (paintkit.cell_random(column, number, 41) - 0.5)
        away = np.abs(h - np.interp(d, at, height) - jitter)
        half = 1.08 * np.interp(d, places, widths) + 0.0035 - 0.008 * tooth
        inside = (d >= places[0]) & (d <= places[-1])
        blue = np.maximum(blue, inside * step(half + 0.004, half - 0.004, away))
        seam = np.maximum(seam, inside * step(half + 0.017, half + 0.009, away))
    return blue, seam


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: luminous yellow, below the fourth stripe turning into the white of the belly.
    fourth = np.interp(d, STRIPES[3][0], STRIPES[3][1])
    below = fourth - h
    colour = ramp(t, [0.0, 0.05, 0.14, 0.30, 0.60], [(234, 172, 20), (244, 186, 18), (253, 200, 20), YELLOW, YELLOW])
    # scales: rows that follow the stripes, each scale a little darker at its hind edge
    row = np.floor(h / SCALE + 0.35 * (d - 1.5) * step(0.2, 0.5, h))
    across = np.abs(h / SCALE + 0.35 * (d - 1.5) * step(0.2, 0.5, h) - row - 0.5) * 2
    along = d / SCALE + 0.5 * (row % 2)
    cx = along - np.floor(along)
    chance = paintkit.cell_random(np.floor(along), row + 40, 5)
    scaled = step(0.93, 0.82, t) * step(3.30, 3.10, d)
    rim = step(0.70, 0.95, cx + 0.25 * across ** 2)
    pale = step(0.085, 0.27, below)
    colour = mix(colour, DEEP, scaled * (0.26 * rim + 0.14 * (chance - 0.5)))
    # the lines on the belly: thin, greyish blue, with yellow left between the upper ones
    belly = mix(np.broadcast_to(np.array(WHITE, float), colour.shape), (254, 232, 226), step(0.62, 0.80, t) * step(1.0, 0.88, t) * 0.55)
    belly = mix(belly, (232, 220, 220), scaled * 0.28 * rim)
    belly = mix(belly, (252, 214, 74), 0.62 * step(0.33, 0.14, below) * step(3.2, 2.7, d))
    spacing = 0.068 * np.interp(d, [1.1, 2.1, 2.8, 3.2], [1.0, 1.0, 0.72, 0.55])
    line = below / spacing - 0.10
    number = np.round(line)
    thin = (np.abs(line - number) * spacing < 0.0125 - 0.005 * (cx > 0.75)) & (number >= 2) & (number <= 6)
    shown = np.interp(number, [2, 3, 4, 5, 6], [0.90, 0.80, 0.66, 0.50, 0.34]) * step(1.10, 1.30, d) * step(2.85, 2.35, d + 0.10 * number) * step(0.95, 0.85, t)
    colour = mix(colour, belly, pale)
    colour = mix(colour, (164, 178, 206), shown * thin)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.55, 0.70, 0.82, 0.92, 1.0], [0.88, 0.94, 1.0, 1.0, 1.0, 0.99, 0.95, 0.97, 1.0])[..., None]
    colour *= (1 + 0.035 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    colour *= (1 - 0.10 * (t < 0.020) * (d > 1.20) * (d < 2.86) - 0.05 * (t > 0.985) * (d > 2.36) * (d < 2.84))[..., None]     # where the fins stand on the body
    colour = mix(colour, (255, 206, 20), step(3.04, 3.34, d) * step(0.0, 0.10, below + 0.02) * 0.95)     # the stalk's pale underside ends at the fin
    # shadow behind the gill cover, pale skin with a dusky upper edge around the root of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    root = np.hypot((d - 1.125) / 0.085, (h + 0.130) / 0.095)
    colour = mix(colour, (250, 226, 150), 0.6 * step(1.05, 0.85, root))
    colour = mix(colour, (150, 112, 44), 0.75 * step(1.15, 0.85, np.hypot((d - 1.125) / 0.055, (h + 0.078) / 0.020)))

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    blue, seam = stripes(d, h)
    soft = np.interp(d, [0.35, 0.80], [0.0, 1.0])       # on the scaleless front of the head the stripe has no seam
    colour = mix(colour, EDGE, 0.54 * seam * soft)
    colour = mix(colour, BLUE, blue * np.interp(d, [0.1, 0.45, 0.75], [0.45, 0.72, 1.0]))
    return paint_lips(colour, d, y, ring)


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dusky violet forehead, a dark band from the snout to the eye, pale lilac below, and yellow from
    behind the eye on. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 14, block(t) * 13, 2)
    head = ramp(h, [-0.36, -0.20, -0.08, 0.02, 0.20, 0.40], [(250, 240, 238), (240, 226, 232), (214, 202, 222), (170, 158, 188), (130, 121, 154), (116, 109, 138)])
    # the dark band on the snout, between two lines from the tip to the eye
    upper = np.interp(d, [0.0, 0.10, 0.36], [0.030, 0.075, 0.180])
    lower = np.interp(d, [0.0, 0.10, 0.36], [-0.05, -0.012, 0.005])
    band = step(-0.012, 0.018, upper - h) * step(-0.010, 0.014, h - lower) * step(0.50, 0.38, d)
    head = mix(head, (92, 68, 96), 0.88 * band)
    head = mix(head, (176, 190, 226), 0.40 * step(0.020, 0.006, np.abs(h - upper - 0.026)) * step(0.10, 0.18, d) * step(0.42, 0.34, d))
    # yellow, rising from the cheek behind the eye over the nape
    front = np.interp(h, [-0.30, -0.18, -0.05, 0.10, 0.30, 0.48, 0.60], [1.02, 0.86, 0.72, 0.66, 0.66, 0.66, 0.70])
    gold = ramp(t, [0.0, 0.06, 0.16, 0.34], [(214, 160, 40), (232, 178, 32), (246, 196, 26), (254, 210, 34)])
    head = mix(head, gold, step(-0.09, 0.09, d - front + 0.05 * (fleck - 0.5)) * step(-0.27, -0.15, h))
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.84, 0.92, 1.0], [0.90, 0.96, 1.0, 1.0, 0.98, 1.0])[..., None]

    # The preopercle with the notch in its edge, into which a knob of the bone behind it fits.
    edge = [(0.800, 0.24), (0.812, 0.06), (0.806, -0.075), (0.766, -0.112), (0.806, -0.155), (0.772, -0.250), (0.680, -0.322), (0.54, -0.300)]
    line, _ = paintkit.polyline_distance(d, h, edge)
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    reach = np.interp(h, [-0.33, -0.25, -0.155, -0.112, -0.075, 0.24], [0.66, 0.772, 0.806, 0.766, 0.806, 0.80])
    cheek = (d < reach) & (d > 0.36) & (h < 0.10) & (h > -0.31)
    head *= (1 - 0.13 * cheek * sides * step(0.060, 0.008, line))[..., None]
    behind = (d > reach) & (h < 0.26)
    head = mix(head, (255, 246, 214), 0.34 * behind * sides * step(0.008, 0.02, line) * step(0.07, 0.03, line))
    head = mix(head, (138, 108, 92), 0.62 * sides * (line < 0.0070) * step(0.24, 0.12, h))
    # scales on cheek, gill cover and nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(0.66, 0.78, d) * step(0.90, 0.80, t) * (0.02 - 0.065 * rim))[..., None]
    # a short pale blue streak on the lower gill cover, the white skin along its edge, folds of the throat
    streak, _ = paintkit.segment_distance(d, h, (0.83, -0.172), (0.99, -0.182))
    head = mix(head, BLUE, 0.75 * step(0.018, 0.010, streak))
    head = mix(head, (252, 238, 232), 0.65 * (ring > GILL_RING - 0.08) * (k > 4.4) * (k < 6.6))
    head *= (1 - 0.05 * step(0.88, 0.92, t) * step(0.42, 0.52, d) * ((t * 26) % 1 < 0.3))[..., None]
    for at in ((0.262, 0.185), (0.300, 0.212)):     # two nostrils in front of the eye
        head = mix(head, (48, 40, 58), 0.85 * (np.hypot(d - at[0], h - at[1]) < 0.0115))
    return head


def paint_lips(colour, d, y, ring):
    """Pale lips that narrow towards the corner of the mouth, and the fold above them."""
    cleft = mouth(d)
    height = np.interp(d, [0.05, 0.16, 0.27, 0.35], [0.032, 0.032, 0.026, 0.012])
    front = (y > cleft - 0.012) & (d < 0.350) & (ring < CORNER_RING + 0.15)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.0105)
    colour = mix(colour, (226, 204, 212), 0.90 * lip)
    colour = mix(colour, (96, 74, 98), 0.45 * fold)
    return mix(colour, (112, 82, 92), 0.80 * step(0.362, 0.325, d) * (y > cleft - 0.020) * (y < cleft + 0.0088) * (d < 0.362))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(244, 230, 230), (242, 228, 230), (234, 222, 230), (246, 238, 238), (250, 242, 240)])
    colour = mix(colour, (178, 158, 172), 0.42 * (np.abs(k - 1.62) < 0.11) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (140, 108, 114), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """A big dark eye: wide black pupil, a thin silvery ring around it, a brownish violet iris."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.3, 0.9], [(118, 104, 116), (96, 82, 96), (76, 62, 76), (60, 48, 62)])
    colour = np.where(((radius > 0.60) & (radius < 0.68))[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(196, 184, 176), (138, 122, 120)]), colour)
    colour = np.where((radius <= 0.60)[..., None], (14, 14, 22), colour)
    colour = np.where((radius > 0.93)[..., None], (48, 40, 54), colour)
    rim = ramp(b / EYE["radius"], [-1.2, -0.4, 0.5, 1.2], [(204, 196, 214), (188, 174, 188), (154, 142, 162), (132, 124, 150)])
    rim = mix(rim, (226, 190, 92), 0.45 * step(0.25, 0.8, a / EYE["radius"]))
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.034), np.abs(b - 0.034)) < 0.0105)[..., None], (244, 246, 250), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


RAY = (232, 160, 10)


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: yellow, with pale
    spines and a narrow dusky orange edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(238, 178, 18), (250, 200, 24), (255, 212, 36), (255, 206, 30)])
    colour *= (1 + 0.05 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, RAY, 0.0052, 0.42, first=SPINES), colour)
    spine = (m.ray < 0.0092) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(255, 224, 96), (255, 228, 116), (250, 214, 90)]), colour)
    colour = np.where((~spine & ~soft & (np.abs(m.across - 0.92) < 0.10))[..., None], colour * 0.93, colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 6, SPINES], [0.24, 0.14, 0.04])
    limit = np.where(soft, 1 - 0.015 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (214, 132, 26), 0.55 * (m.along > limit - 0.055) * ~spine)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.0048, 0.0088)) & (m.along <= 1.0))


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(250, 222, 110), (255, 214, 40), (255, 206, 18)])
    colour *= (1 + 0.05 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, 0.0052, 0.42, 0.6, first=3)
    front = (m.ray < 0.0088) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (255, 232, 140), colour)
    limit = 1 - np.where(m.cell < 3, 0.14, 0.015) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(252, 232, 170), (255, 220, 70), (255, 210, 24), (255, 204, 20)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, 0.0055, 0.42, 0.6, first=1)
    colour = np.where(((m.ray < 0.0098) & (m.cell == 0) & (m.across < 0.5))[..., None], (255, 238, 172), colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m):
    """Yellow, a little deeper along the outer rays."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(255, 204, 20), (255, 206, 20), (255, 210, 26), (250, 194, 18)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (238, 172, 14), 0.40 * step(0.82, 1.0, outer))
    colour *= (1 + 0.05 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = m.ray < 0.0052
    colour = mix(colour, RAY, 0.45 * lines * step(0.12, 0.40, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Pale and close to the colour of the flank, so that it reads as translucent."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(248, 204, 70), (254, 220, 92), (255, 228, 124), (255, 234, 152)])
    colour *= (1 + 0.04 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (244, 202, 76), 0.0050, 0.40, branch=2)
    colour = np.where(((m.ray < 0.0105) & (m.cell + m.across < 0.45))[..., None], (236, 180, 40), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 100, 102)), ("gills", (168, 122, 62))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(mask)
    beyond[:, int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    beyond[LAYOUT["pelvic"][1] - 2:] = False
    alpha &= ~(beyond & ~mask)
    alpha &= ~(attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 1.21
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hanging in the shoal, nearly still: the pectoral fins scull in turn, the tail sways slowly.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.8, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 3 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    fold_dorsal(idle, 0.03, 0.015)
    clips["idle"] = idle

    # Cruising at about one length a second, two tail beats a second: the front stays stiff, the drive
    # comes from the tail, the spines lie half folded and the pectoral fins rest near the body.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.0, 50), ("tail", 11.0, 105), ("caudal_fin", 15.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 5))
    fold_dorsal(swim, 0.11, 0.045)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.18, 0.09)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.52 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 4 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
