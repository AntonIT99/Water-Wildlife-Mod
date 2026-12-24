"""Mado (Atypichthys strigatus): model, texture and animations.

    python tools/species/mado.py            writes the asset files
    python tools/species/mado.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline, fins and both edges of every stripe are measured from a
photograph of a living fish seen exactly from the side; the rays are the usual count of the species
(D XI,17; A III,16).
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mado"
WIDTH, HEIGHT = 512, 256
DENSITY = 130       # texels per unit: a texel is just under half a millimetre of fish
EYE_DENSITY = 180
LENGTH = 2.88
LEVEL = 0.675       # height of the line from which the photograph was measured


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly from the measuring line, half width. An even oval,
# 36 % of the length deep, with a straight forehead running down to a small pointed snout.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.006, -0.058, 0.042),
    (0.040, 0.046, -0.082, 0.066),
    (0.100, 0.108, -0.122, 0.094),
    (0.200, 0.195, -0.190, 0.126),
    (0.300, 0.265, -0.246, 0.149),
    (0.400, 0.334, -0.290, 0.166),
    (0.500, 0.404, -0.338, 0.179),
    (0.600, 0.460, -0.384, 0.189),
    (0.700, 0.500, -0.422, 0.196),
    (0.850, 0.536, -0.459, 0.202),
    (1.000, 0.550, -0.473, 0.204),
    (1.150, 0.551, -0.475, 0.202),
    (1.300, 0.540, -0.471, 0.197),
    (1.500, 0.505, -0.452, 0.183),
    (1.650, 0.458, -0.416, 0.165),
    (1.800, 0.390, -0.342, 0.141),
    (1.950, 0.302, -0.226, 0.115),
    (2.080, 0.226, -0.126, 0.093),
    (2.200, 0.194, -0.080, 0.074),
    (2.300, 0.196, -0.080, 0.058),
    (2.380, 0.206, -0.090, 0.045),
    (2.500, 0.226, -0.106, 0.030),
])
MOUTH_CORNER = 0.100
JOINTS = (1.50, 2.08, 2.38)       # body | rear | tail | caudal fin
AXIS = LEVEL + 0.060              # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way; the back is narrow, the flank full, the belly rounded.
BODY_SHAPE = [(0.46, 0.045), (0.86, 0.200), (1.00, 0.45), (0.88, 0.73), (0.50, 0.935)]
REAR_SHAPE = [(0.50, 0.060), (0.88, 0.220), (1.00, 0.47), (0.86, 0.73), (0.48, 0.930)]
TAIL_SHAPE = [(0.58, 0.080), (0.92, 0.250), (1.00, 0.50), (0.90, 0.75), (0.54, 0.920)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.014, 0.019, 0.013, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return LEVEL + OUTLINE("top", d)


def bot(d):
    return LEVEL + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a very small mouth, sloping down to a corner well before the eye."""
    return LEVEL - 0.022 - d * 0.40


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate.
    `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.0015, z(d)), (0.3 * w, m - 0.002, z(d)), (0, m - 0.002, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.07], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.52, 0.035), (0.92, 0.16), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    cheek = section([0.41, 0.41, 0.41, 0.41, 0.39, 0.34, 0.29], [(0.46, 0.040), (0.90, 0.235), (1.0, 0.74), (0.80, 0.90), (0.42, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.25, 0.25, 0.25, 0.25, 0.24, 0.215, 0.19], [(0.50, 0.035), (0.90, 0.20), (1.0, 0.70), (0.82, 0.88), (0.45, 0.965)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.25 - MOUTH_CORNER) / (0.41 - MOUTH_CORNER)
    gill = section([0.560, 0.560, 0.570, 0.605, 0.625, 0.54, 0.42], [(0.46, 0.045), (0.87, 0.195), (1.0, 0.46), (0.88, 0.73), (0.50, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.02
    fork[:, 2] += (0.050, 0.065, 0.085, 0.095, 0.085, 0.065, 0.050)
    return [
        snout(0.00, [(0.62, 0.14), (0.95, 0.48)]),
        snout(0.040, [(0.60, 0.10), (0.94, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.86, 0.86, 0.86, 0.87, 0.88, 0.85, 0.80], BODY_SHAPE),
        section(1.18, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.79, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.22, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.250, y=LEVEL + 0.004, radius=0.098)
EYE_RIM = 1.04   # the ball reaches this far beyond the iris itself
SOCKET = 1.20    # and the rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (338, 2), "pectoral": (420, 60), "pelvic": (420, 110), "eye": (420, 2), "jaw": (470, 2),
          "mouth": (470, 40), "gills": (480, 40), "dorsal_1": (2, 184), "dorsal_2": (128, 184), "anal": (236, 184)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 17           # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def edged(bases, tips, edge, down=False):
    """Rays from the outline of the body to the edge of the fin, given as heights over the measuring line."""
    return [((d, float(bot(d) if down else top(d))), (t, LEVEL + float(np.interp(t, *edge)))) for d, t in zip(bases, tips)]


def dorsal_rays():
    """One fin: low spines leaning far back, then soft rays that fall away with the back."""
    edge = ([0.84, 0.90, 1.00, 1.12, 1.35, 1.50, 1.62, 1.72, 1.82, 1.92, 2.01, 2.08, 2.13],
            [0.580, 0.612, 0.638, 0.650, 0.644, 0.626, 0.598, 0.560, 0.508, 0.443, 0.368, 0.296, 0.232])
    first = 0.80
    bases = np.concatenate([np.linspace(first, first + (JOINTS[0] - first) / SPLIT * (SPINES - 1), SPINES), np.linspace(1.535, 2.075, SOFT)])
    tips = np.concatenate([[0.845, 0.945], np.linspace(1.03, 1.640, SPINES - 2), np.linspace(1.685, 2.130, SOFT)])
    return edged(bases, tips, edge)


def anal_rays():
    """Three short spines, then the fin is deepest at once and falls away towards the stalk."""
    edge = ([1.50, 1.56, 1.63, 1.72, 1.80, 1.88, 1.97, 2.06, 2.12, 2.15], [-0.492, -0.520, -0.535, -0.532, -0.505, -0.450, -0.360, -0.250, -0.160, -0.098])
    bases = np.concatenate([[1.450, 1.485, 1.520], np.linspace(1.555, 2.085, 16)])
    tips = np.concatenate([[1.505, 1.565, 1.625], np.linspace(1.680, 2.150, 16)])
    return edged(bases, tips, edge, down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [2.612, 2.620, 2.664, 2.728, 2.808, 2.850, LENGTH + 0.001])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.040, 0.142, 0.270, 0.408, 0.482, 0.535])
    caudal = [((2.37 + 0.04 * (1 - abs(t)), AXIS + 0.146 * t), (d, AXIS + 0.012 + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # the upper rays are the longest, which gives a point
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.13, 0.20, 0.28, 0.35, 0.415, 0.435, 0.405])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 2]))
        base = np.array([0.012 * t, 0.046 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.330, 0.052), (0.385, 0.030), (0.345, -0.018), (0.295, -0.056), (0.235, -0.082), (0.170, -0.094)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 6), pelvic_tips)]
    more = dict(pad=0.016, embed=0.040)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 3, 6, SPLIT], **{**more, "embed": 0.065}),
        "dorsal_2": Fin(second, [0, 4, 9, 14, len(second) - 1], **{**more, "embed": 0.065}),
        "anal": Fin(anal, [0, 3, 7, 12, 18], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.016, embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.172, LEVEL - 0.145, z(0.655)])
PECTORAL_ALONG = unit([0.30, 0.16, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.062, LEVEL - 0.428, z(0.830)])
PELVIC_ALONG = unit([0.20, -0.17, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.05)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(0.115)) - 0.015, z(0.115)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.80)), z(0.80)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(1.45)), z(1.45)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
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
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.05, z(0.04)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 6]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.075), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.016):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0015, z(d)), *below], d)
    chin = Loft([jaw_ring(0.004, 0.97, tongue=0.0015), jaw_ring(0.040), jaw_ring(0.114, 1.015) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided ball inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))]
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

    foot, ball = circle(SOCKET, -0.006), circle(EYE_RIM * 0.94, 0.017)
    faces = [[foot[j], foot[(j + 1) % 8], ball[(j + 1) % 8], ball[j]] for j in range(8)]
    faces += [[ball[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.020)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

WHITE = (250, 252, 255)
BROWN = (70, 48, 34)
YELLOW = (255, 226, 40)
GIRTH = [0.00, 0.10, 0.30, 0.50, 0.70, 0.88, 1.00]
SILVER = [(242, 246, 250), (250, 252, 255), (246, 251, 255), (236, 247, 255), (242, 249, 255), (250, 252, 255), (255, 254, 252)]

# The stripes: upper and lower edge along the fish, as heights over the measuring line, and how strong
# they are along it. Drawing both edges keeps the white between them as even as it is on the fish.
STRIPES = [
    # along the base of the dorsal fin; it runs off the back onto the soft part of the fin
    (([0.10, 2.00], [0.60, 0.60]),
     ([0.10, 0.25, 0.37, 0.45, 0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 1.75, 1.90, 2.00], [0.096, 0.217, 0.301, 0.342, 0.392, 0.417, 0.425, 0.421, 0.410, 0.384, 0.354, 0.312, 0.280]),
     ([0.10, 0.18, 1.90, 2.00], [0, 1, 1, 0.5])),
    # from the forehead to the upper edge of the tail stalk
    (([0.10, 0.25, 0.35, 0.45, 0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.10, 2.40], [0.090, 0.204, 0.271, 0.310, 0.346, 0.368, 0.375, 0.372, 0.360, 0.334, 0.290, 0.242, 0.230, 0.230]),
     ([0.10, 0.15, 0.25, 0.35, 0.50, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.15, 2.40], [0.070, 0.113, 0.170, 0.213, 0.240, 0.258, 0.262, 0.260, 0.254, 0.240, 0.218, 0.190, 0.172, 0.172]),
     ([0.07, 0.14, 2.38, 2.46], [0, 1, 1, 0])),
    # from the snout over the upper half of the eye to the tail fin
    (([0.10, 0.20, 0.30, 0.40, 0.60, 1.00, 1.30, 1.60, 1.80, 2.00, 2.20, 2.45], [0.080, 0.138, 0.168, 0.183, 0.187, 0.188, 0.185, 0.170, 0.148, 0.128, 0.112, 0.100]),
     ([0.10, 0.20, 0.30, 0.40, 0.60, 1.00, 1.50, 1.80, 2.00, 2.20, 2.45], [0.055, 0.090, 0.104, 0.100, 0.096, 0.092, 0.088, 0.074, 0.060, 0.050, 0.044]),
     ([0.09, 0.15, 2.38, 2.46], [0, 1, 1, 0])),
    # from behind the eye, thinning out before the stalk
    (([0.36, 0.50, 0.70, 1.00, 1.40, 1.70, 2.00, 2.20], [0.040, 0.022, 0.006, -0.012, -0.022, -0.020, -0.014, -0.006]),
     ([0.36, 0.50, 0.70, 1.00, 1.40, 1.70, 2.00, 2.20], [-0.022, -0.036, -0.048, -0.068, -0.070, -0.054, -0.030, -0.018]),
     ([0.36, 0.39, 1.65, 1.90, 2.12], [0, 0.92, 0.95, 0.7, 0])),
    # the lowest: a short piece on the gill cover, then a narrow line on the flank
    (([0.44, 0.60, 0.75, 1.00, 1.40, 1.80], [-0.100, -0.128, -0.148, -0.160, -0.158, -0.140]),
     ([0.44, 0.60, 0.75, 1.00, 1.40, 1.80], [-0.142, -0.160, -0.172, -0.194, -0.190, -0.160]),
     ([0.44, 0.48, 0.56, 0.60, 0.72, 0.84, 1.45, 1.82], [0, 0.65, 0.65, 0, 0, 0.80, 0.80, 0])),
    # a mere breath of a sixth
    (([0.80, 1.60], [-0.268, -0.268]), ([0.80, 1.60], [-0.298, -0.298]), ([0.80, 0.95, 1.25, 1.55], [0, 0.16, 0.16, 0])),
]


SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def scales(d, h):
    """Row and column of the small scale at a place, and where on it the place lies: across the row
    -1..1, and 0..1 from its front to its free rear edge."""
    row = h / 0.0385
    number = np.round(row)
    along = d / 0.0385 + 0.5 * (number % 2)
    column = np.floor(along)
    return number, column, (row - number) * 2, along - column


def form(t):
    """Form, painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.92, 0.96, 1.0, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]


def paint_stripes(colour, y, d, chance):
    """The stripes over the ground. Towards the tail their brown turns to gold."""
    gold = step(1.65, 2.35, d)
    tone = ramp(gold, [0.0, 0.45, 1.0], [BROWN, (120, 80, 26), (212, 150, 24)])
    tone = tone * (1 + 0.16 * (chance - 0.5))[..., None]
    for index, (upper, lower, strength) in enumerate(STRIPES):
        high, low = np.interp(d, *upper) + LEVEL, np.interp(d, *lower) + LEVEL
        inside = np.minimum(high - y, y - low)
        # half a texel of transition at the edge: crisp, but no staircase
        colour = mix(colour, tone, np.interp(d, *strength) * step(-0.0035, 0.0035, inside))
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)
    edge = (cx > 0.72 - 0.30 * across ** 2) & (cx < 1.0 - 0.30 * across ** 2)
    colour = ramp(t, GIRTH, SILVER)
    # a cool blue sheen along the middle of the flank, a warm one on the belly, in large soft patches
    colour = mix(colour, (206, 232, 255), 0.45 * step(0.36, 0.48, t) * step(0.80, 0.62, t) * step(0.30, 0.75, noise(d * 2.6, t * 5, 9)))
    colour = mix(colour, (255, 248, 240), 0.45 * step(0.70, 0.86, t) * step(0.35, 0.75, noise(d * 2.2 + 7, t * 4, 4)))
    colour *= (1 - 0.045 * edge * step(0.97, 0.90, t) * step(0.30, 0.45, t))[..., None]
    colour *= form(t)
    # the dark ridge of the back, seen from above between the first white bands
    colour = mix(colour, (112, 84, 54), 0.85 * step(0.020, 0.012, t) * (d > 0.60) * (d < 2.10))
    colour = paint_stripes(colour, y, d, chance)
    # The first white band lies on the back beside the dorsal fin. Its width is counted round the girth, because
    # a height tells little where the back is nearly level.
    away = t * np.interp(d, [0.60, 1.00, 1.30, 1.50, 1.65, 1.80, 1.95, 2.08], [0.97, 1.17, 1.15, 1.08, 1.00, 0.82, 0.60, 0.43])
    band = np.interp(d, [0.78, 0.88, 1.02, 1.50, 1.68, 1.92], [0.0, 0.052, 0.074, 0.072, 0.046, 0.022])
    colour = mix(colour, (222, 227, 232), step(0.0035, -0.0035, away - band) * (away > 0.016) * (d > 0.79) * (d < 1.95))
    # white runs out into the yellow of the tail fin
    into = step(2.22, 2.47, d)
    streak = 0.75 + 0.25 * (noise(y * 40, d * 8, 23) > 0.5)
    colour = mix(colour, (255, 222, 80), 0.90 * into * streak)
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = ring > FIRST_CAUDAL + 0.35 + 0.65 * paintkit.cell_random(np.floor(y * 36), 0, 24)
    # where the soft fins stand on the body
    colour = mix(colour, (252, 214, 70), 0.55 * step(0.030, 0.008, t) * step(1.62, 1.80, d) * step(2.15, 2.05, d))
    colour = mix(colour, (252, 220, 70), 0.70 * step(0.975, 0.992, t) * step(1.46, 1.60, d) * step(2.15, 2.05, d))
    # shadow behind the gill cover, and the pale root of the pectoral fin
    colour *= (1 - 0.20 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 5.5))[..., None]
    root = np.hypot((d - 0.672) / 0.045, (y - LEVEL + 0.140) / 0.060)
    colour = mix(colour, (252, 240, 226), 0.85 * step(1.1, 0.8, root) * (ring > GILL_RING + 1))
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, chance, edge), colour)


def paint_head(y, d, k, ring, t, h, chance, edge):
    """Silver plates with a sheen of blue and lilac, a dusky snout, and the stripes running onto it."""
    u = y - LEVEL
    head = ramp(t, GIRTH, [(214, 212, 210), (240, 244, 248), (238, 246, 252), (226, 238, 250), (230, 236, 246), (238, 238, 242), (244, 240, 238)])
    head = mix(head, (188, 210, 240), 0.45 * step(0.45, 0.8, noise(d * 9, u * 9 + 3, 4)) * step(0.32, 0.45, t) * step(0.9, 0.8, t))
    head *= form(t)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # the bony snout: warm grey, freckled
    snout_ = step(0.20, 0.06, d) * step(0.75, 0.45, t)
    head = mix(head, (172, 162, 156), 0.60 * snout_)
    head = mix(head, (112, 98, 92), 0.40 * step(0.24, 0.12, d) * (noise(d * 52, u * 52, 31) > 0.62) * (t > 0.1) * (u > -0.09) * (socket > 1.15))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, u, [(0.440, 0.040), (0.452, -0.080), (0.440, -0.190), (0.400, -0.236)])
    behind = (d > np.interp(u, [-0.24, -0.19, -0.08, 0.04], [0.395, 0.440, 0.452, 0.440])) & (u < 0.10)
    cheek = ~behind & (d > 0.13) & (u < -0.03)
    sides = step(0.96, 0.88, t)
    head *= (1 + sides * cheek * (0.03 - 0.10 * step(0.040, 0.004, line)))[..., None]
    head *= (1 - 0.07 * behind * edge * sides)[..., None]
    head = paint_stripes(head, y, d, chance)
    head = mix(head, (142, 146, 162), 0.62 * sides * (line < 0.0050) * step(0.03, -0.02, u))
    head = mix(head, WHITE, 0.6 * sides * (line >= 0.0050) * (line < 0.0135) * behind * step(0.02, -0.03, u))
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, WHITE, 0.55 * (ring > GILL_RING - 0.17) * step(2.7, 3.2, k) * (k < 5.7))
    head = mix(head, (92, 84, 90), 0.62 * (ring > GILL_RING - 0.065) * step(2.7, 3.2, k) * (k < 5.7))

    # Pale lips around a small mouth, a fold behind them, one nostril a side.
    cleft = mouth(d)
    height = np.interp(d, [0.02, 0.06, 0.11], [0.034, 0.030, 0.012])
    front = (y > cleft - 0.012) & (d < 0.112)
    lip = front & ((ring < 0.02) | (y < cleft + height))
    head = mix(head, (226, 212, 206), 0.85 * lip)
    head = mix(head, (120, 108, 106), 0.50 * (front & ~lip & (ring > 0.5) & (y < cleft + height + 0.009)))
    head = mix(head, (92, 70, 68), 0.80 * (d < 0.112) * (y > cleft - 0.018) * (y < cleft + 0.0065))
    head = mix(head, (50, 42, 42), 0.85 * (np.hypot(d - 0.112, (u - 0.046) * 1.2) < 0.0085))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(230, 216, 210), (226, 212, 206), (222, 220, 222), (236, 236, 240), (242, 238, 236)])
    colour = mix(colour, (150, 138, 136), 0.40 * (np.abs(k - 1.80) < 0.13) * step(0.02, 0.05, d))      # fold under the lower lip
    return mix(colour, (110, 88, 86), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A large black pupil, a little drawn out forwards, in a silvery white ring that is dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, 0.0, 0.55, 0.95], [(255, 255, 255), (252, 254, 255), (240, 243, 246), (164, 156, 148)])
    colour = mix(colour, (204, 218, 232), 0.7 * (np.abs(radius - 0.74) < 0.055))
    pupil = np.hypot((a + 0.004) / np.where(a < 0, 1.10, 1.0), b) / EYE["radius"]
    colour = np.where((pupil <= 0.56)[..., None], (10, 12, 22), colour)
    colour = np.where((radius > 0.95)[..., None], ramp(up, [-1, 0.2, 1], [(150, 158, 172), (120, 122, 130), (74, 58, 48)]), colour)
    rim = ramp(up, [-1.1, 0.0, 0.7, 1.1], [(226, 232, 242), (222, 232, 244), (190, 190, 194), (92, 72, 56)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.020), np.abs(b - 0.022)) < 0.0085)[..., None], (244, 250, 255), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


THIN = 0.0044   # half a ray, a little more than half a texel


def paint_dorsal(m, d, y, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky white with an orange
    brown margin between the spines, golden yellow behind, over a white base that carries the uppermost stripe."""
    place = m.cell + m.across
    turned = step(SPINES - 3, SPINES + 2, place)
    front = ramp(m.along, [0.0, 0.35, 0.60, 0.85, 1.0], [(226, 228, 226), (196, 192, 180), (190, 150, 74), (206, 128, 30), (150, 82, 26)])
    behind = ramp(m.along, [0.0, 0.22, 0.42, 1.0], [(248, 248, 240), (250, 240, 196), (255, 220, 48), (252, 200, 24)])
    colour = mix(front, behind, turned)
    colour *= (1 + 0.07 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, (222, 156, 14), THIN, 0.45, first=SPINES), colour)
    colour = mix(colour, ramp(m.along, [0, 0.6, 1.0], [(248, 246, 240), (240, 214, 150), (188, 112, 34)]), 0.85 * ((m.ray < 0.0055) & ~soft))
    # behind each spine the membrane falls away from its tip: the serrated edge of the front part
    notch = np.interp(m.cell, [0, 5, SPINES - 2], [0.30, 0.24, 0.12])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    shown = (m.cell >= first) & (m.cell <= last)
    # The part sunk into the back is filled, because the simpler back seen from afar lies a little lower.
    start, end = (0.80, JOINTS[0]) if first == 0 else (JOINTS[0], 2.075)
    root = (y < top(d) + 0.004) & (d > start) & (d < end)
    return colour, root | shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0055)) & (m.along <= 1.02))


def paint_anal(m):
    """Bright lemon yellow, white along the scaly base."""
    colour = ramp(m.along, [0.0, 0.16, 0.36, 1.0], [(248, 246, 232), (252, 238, 160), YELLOW, (255, 216, 28)])
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (234, 184, 18), THIN, 0.50, first=2)
    colour = mix(colour, (255, 246, 196), 0.6 * ((m.ray < 0.0055) & (m.cell + m.across < 2.4)))
    limit = np.where(m.cell < 3, 1 - 0.20 * np.clip(m.across, 0, 1), 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0)


def paint_pelvic(m):
    """Yellow between white rays, with a white spine in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(222, 218, 204), (216, 194, 100), (206, 168, 32), (196, 154, 22)])
    colour = rays_of(m, colour, (222, 208, 150), THIN, 0.55, first=1)
    colour = mix(colour, (226, 228, 230), 0.92 * (m.inside & (m.cell == 0) & (m.across < 0.45)))      # the spine
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Lemon to golden yellow with fine rays, pale at the root, a shade deeper along the outer edges."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.14, 0.34, 0.75, 1.0], [(255, 238, 168), (255, 234, 124), YELLOW, (255, 220, 34), (248, 208, 30)])
    colour *= (1 + 0.06 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (236, 188, 18), 0.50 * ((m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))) * step(0.15, 0.40, m.along))
    colour = mix(colour, (236, 180, 20), 0.55 * (outer > 0.93) * step(0.06, 0.20, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: only the root and three broad strips of rays are drawn, so that the
    stripes of the flank show through. Finer gaps would shimmer at a distance."""
    colour = ramp(m.along, [0.0, 0.15, 0.5, 1.0], [(248, 236, 216), (238, 236, 230), (228, 234, 240), (232, 238, 244)])
    colour = rays_of(m, colour, (190, 192, 194), THIN, 0.45, branch=2)
    colour = mix(colour, (150, 140, 128), 0.55 * ((m.ray < 0.008) & (m.cell + m.across < 0.6)))
    slit = (m.along > 0.34) & (m.cell % 4 >= 2)
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1))) & ~slit


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 108, 108)), ("gills", (96, 86, 88))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, d, y: paint_dorsal(m, d, y, 0, SHARED), "dorsal_2": lambda m, d, y: paint_dorsal(m, d, y, SHARED, len(whole)),
                "anal": lambda m, d, y: paint_anal(m), "pelvic": lambda m, d, y: paint_pelvic(m),
                "caudal": lambda m, d, y: paint_caudal(m), "pectoral": lambda m, d, y: paint_pectoral(m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(*place, whole if name.startswith("dorsal") else parts[name].rays), *place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.80
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering in the shoal, never quite still: quick strokes of the pectoral fins, the tail trailing after.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.9, 50), ("tail", 3.6, 100), ("caudal_fin", 5.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-17 + 19 * animkit.sine(phase, 5, l)), s * 11 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second behind a stiff front; the pectoral fins trail and give a stroke now and then.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.4, 50), ("tail", 10.5, 105), ("caudal_fin", 15.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 6 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.028, 0.018)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 12, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 10, sign * 8))
    fold_dorsal(dart, 0.078, 0.060)
    dart.hold("anal_fin", "position", (0, 0.030, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.475 + 0.17 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 6 * max(0.0, curl(phase))), 0))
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
