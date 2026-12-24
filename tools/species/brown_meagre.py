"""Brown meagre, corb (Sciaena umbra): model, texture and animations.

    python tools/species/brown_meagre.py            writes the three asset files
    python tools/species/brown_meagre.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to
the hind edge of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the tips of the spread pelvic fins just above 0. Proportions are measured from
photographs of living fish taken from the side: the back is arched, highest where the spiny dorsal fin
begins at 30 % of the total length, the belly is almost straight, the body 28 % deep and the tail stalk 9 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "brown_meagre"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 millimetres of fish
EYE_DENSITY = 100
LENGTH = 5.60


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.080, 0.835, 0.100),
    (0.08, 1.205, 0.800, 0.160),
    (0.20, 1.360, 0.760, 0.215),
    (0.44, 1.590, 0.705, 0.280),
    (0.80, 1.850, 0.640, 0.345),
    (1.24, 2.070, 0.594, 0.392),
    (1.66, 2.158, 0.580, 0.408),
    (2.08, 2.150, 0.578, 0.402),
    (2.58, 2.064, 0.580, 0.370),
    (3.10, 1.880, 0.592, 0.308),
    (3.60, 1.622, 0.690, 0.225),
    (4.08, 1.375, 0.782, 0.150),
    (4.38, 1.290, 0.800, 0.108),
    (4.66, 1.280, 0.790, 0.074),
])
MOUTH_CORNER = 0.44
JOINTS = (2.58, 4.08, 4.66)       # body | rear | tail | caudal fin
AXIS = 1.035                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a narrow ridge, the belly
# flat and broad, as in all croakers. Each of the seven facets looks another way.
BODY_SHAPE = [(0.30, 0.030), (0.64, 0.125), (0.90, 0.285), (1.00, 0.49), (0.93, 0.74), (0.62, 0.95)]
REAR_SHAPE = [(0.34, 0.035), (0.69, 0.135), (0.92, 0.29), (1.00, 0.48), (0.90, 0.72), (0.56, 0.93)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.026, 0.034, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low under the snout and nearly level."""
    return 0.862 - d * (0.862 - 0.825) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def upper_jaw(points, lip, front):
    """Half ring of the snout: four points of skin, the edge of the lip at (x, d), and the palate behind it."""
    x, d = lip
    m = mouth(d)
    return np.array([*((px, py, z(pd)) for px, py, pd in points), (x, m, z(d)),
                     (0.6 * x, m - 0.004, z(front + 0.6 * (d - front))), (0.3 * x, m - 0.005, z(front + 0.2 * (d - front))), (0, m - 0.005, z(front))])


def rings():
    corner = section([0.40, 0.38, 0.34, 0.30, 0.44, 0.44, 0.44, 0.44], [(0.40, 0.020), (0.76, 0.060), (0.97, 0.190), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.84, 0.84, 0.84, 0.82, 0.84, 0.82, 0.74, 0.66], [(0.34, 0.026), (0.68, 0.090), (0.94, 0.215), (1.0, 0.70), (0.89, 0.87), (0.54, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.58, 0.58, 0.58, 0.58, 0.58, 0.58, 0.55, 0.53], [(0.37, 0.022), (0.72, 0.075), (0.96, 0.2), (1.0, 0.7), (0.90, 0.86), (0.53, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (z(0.58) - corner[k, 2]) / (cheek[k, 2] - corner[k, 2])
    gill = section([1.14, 1.14, 1.14, 1.17, 1.265, 1.22, 1.00, 0.80], [(0.31, 0.030), (0.65, 0.122), (0.90, 0.285), (1.0, 0.56), (0.92, 0.78), (0.58, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.007, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.10, 0.14, 0.20, 0.24, 0.24, 0.20, 0.14, 0.10)
    return [
        # The blunt snout leans out over the mouth: its foremost point lies well above the lip.
        upper_jaw([(0, 1.085, 0.004), (0.050, 1.066, 0.010), (0.092, 1.005, 0.026), (0.112, 0.925, 0.056)], (0.108, 0.082), 0.060),
        upper_jaw([(0, 1.215, 0.070), (0.078, 1.190, 0.078), (0.146, 1.110, 0.092), (0.178, 0.970, 0.116)], (0.172, 0.140), 0.095),
        upper_jaw([(0, 1.385, 0.200), (0.102, 1.352, 0.200), (0.182, 1.250, 0.200), (0.228, 1.050, 0.215)], (0.226, 0.260), 0.230),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.66, 1.66, 1.66, 1.67, 1.70, 1.70, 1.62, 1.52], BODY_SHAPE),
        section(2.10, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.10, REAR_SHAPE),
        section(3.60, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.38, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=0.470, y=1.195, radius=0.118)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (414, 2), "eye": (472, 160), "jaw": (424, 150), "mouth": (472, 198), "gills": (482, 198),
          "dorsal_1": (2, 184), "dorsal_2": (112, 196), "anal": (275, 172), "pectoral": (344, 210), "pelvic": (428, 210)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 10, 25                       # the second fin begins with one more spine
SLOPE = np.radians(-22.5)                   # the second dorsal fin lies on the texture along the falling back


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return np.array(rays)


def dorsal_rays():
    """The short triangular spiny fin and the long, even soft one, parted by a notch down to the back."""
    first = lean(np.linspace(1.47, 2.40, SPINES), [0.22, 0.47, 0.60, 0.62, 0.575, 0.50, 0.41, 0.32, 0.23, 0.14], np.linspace(22, 56, SPINES))
    lengths = np.interp(np.arange(SOFT), [0, 1, 3, 7, 13, 18, 22, 24], [0.17, 0.29, 0.38, 0.425, 0.44, 0.43, 0.37, 0.27])
    second = lean(np.linspace(2.50, 4.06, SOFT), lengths, np.interp(np.arange(SOFT), [0, 4, 14, 24], [32, 42, 54, 72]))
    turn = np.array([[np.cos(SLOPE), -np.sin(SLOPE)], [np.sin(SLOPE), np.cos(SLOPE)]])
    return first, (second - (2.50, top(2.50))) @ turn


def anal_rays():
    """Two spines, the second long and strong, and seven rays: short in the base, deep, cut off straight behind."""
    rays = lean(np.linspace(3.10, 3.62, 9), [0.15, 0.60, 0.755, 0.745, 0.70, 0.64, 0.56, 0.47, 0.36], [40, 37, 38, 36, 34, 33, 34, 38, 46], down=True)
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    first, second = dorsal_rays()
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.85, 1.0], [LENGTH - 0.005, 5.590, 5.545, 5.475, 5.395])
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.5, 1.0], [0, 0.425, 0.835])
    caudal = [((4.64 + 0.05 * (1 - abs(t)), AXIS + 0.235 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [0.34, 0.50, 0.66, 0.77, 0.80, 0.74])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -7, 9]))
        base = np.array([0.02 * t, 0.085 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.74, 0.150), (0.83, 0.095), (0.81, -0.005), (0.73, -0.110), (0.61, -0.200), (0.45, -0.250)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.075, -0.085, 6), pelvic_tips)]
    more = dict(pad=0.03)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 4, SPINES - 1], embed=0.09, **more),
        "dorsal_2": Fin(second, [0, 3, 10, 19, SOFT - 1], embed=0.09, **more),
        "anal": Fin(anal_rays(), [0, 1, 2, 5, 8], embed=0.09, **more),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], embed=0.18, **more),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.07, **more),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.09, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.362, 0.905, z(1.31)])
PECTORAL_ALONG = unit([0.40, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.170, 0.620, z(1.45)])
PELVIC_ALONG = unit([0.34, -0.66, 0.68])
# The front edge of the pelvic fin, its white spine, looks forward and outward, the rest of the fin trails behind it.
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.25, -0.35, -1.0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that the fins of the midline share one grid."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.30, 0))
    body = model.bone("body", "root", (0, 1.30, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.77, z(0.46)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.47)), z(1.47)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(3.10)), z(3.10)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.1)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.3, z(0.27)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.16), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the ridge of the back and the keel of the belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.040):
        lip, *below = chin_points(d, scale)
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below])
        ring[:, 2] += np.interp(d, [0.115, 0.20], [0.35, 0.0]) * ring[:, 0]     # the chin is round when seen from above
        return ring
    chin = Loft([jaw_ring(0.115, 0.80, tongue=0.004), jaw_ring(0.20, 0.95), jaw_ring(0.45, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.80, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    along_back = {**midline, "origin": (0, top(2.50), z(2.50)), "p_axis": (0, np.sin(SLOPE), np.cos(SLOPE)), "q_axis": (0, np.cos(SLOPE), -np.sin(SLOPE))}
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **(along_back if name == "dorsal_2" else midline))
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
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

    foot, rim, dome = circle(SOCKET, -0.012), circle(EYE_RIM, 0.022), circle(0.66, 0.050)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# Flanks get only half the light in the game, so everything is painted lighter than the fish is.

BACK_TO_BELLY = ([0.00, 0.07, 0.20, 0.36, 0.54, 0.70, 0.82, 0.92, 1.00],
                 [(74, 62, 50), (88, 72, 56), (114, 90, 70), (146, 114, 88), (170, 137, 110), (192, 166, 142), (212, 198, 180), (222, 214, 201), (222, 216, 205)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.45, 0.62, 0.78, 0.90, 1.00],
                  [(66, 58, 60), (74, 66, 67), (91, 79, 77), (118, 101, 92), (144, 126, 110), (178, 164, 147), (209, 200, 186), (214, 207, 195)])
LATERAL_LINE = ([1.24, 1.50, 1.90, 2.30, 2.70, 3.10, 3.50, 3.90, 4.30, 4.66],
                [1.600, 1.655, 1.655, 1.585, 1.455, 1.310, 1.180, 1.095, 1.050, 1.035])
GOLD, COPPER = (255, 222, 146), (246, 186, 138)
ROWS_ABOVE = 7      # rows of scales between the lateral line and the back
ROW = 0.090         # height of those below it at the shoulder
SCALE_LENGTH = 0.070


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [2.2, 3.1, 4.1], [1.0, 0.90, 0.66])
    below = (t - line) * girth
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / narrow / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: dark bronze back, coppery brown flank, silver-grey belly.
    colour = ramp(t + 0.03 * (noise(d * 2.2, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.88, t) * step(4.68, 4.45, d) * (t > 0.02)
    edge = np.minimum(step(0.22, 0.05, np.abs(cx - 0.95 + 0.42 * across ** 2)) + 0.5 * step(0.80, 0.98, across), 1)
    colour = mix(colour, (74, 56, 42), scaled * np.interp(t, [0.0, 0.35, 0.70, 0.90], [0.24, 0.27, 0.22, 0.09]) * edge)
    # Metal: whole scales catch the light, in drifts that follow the flank instead of an even sprinkle.
    drift = step(0.34, 0.72, noise(d * 1.5 + 3, t * 4.5, 21)) * np.interp(t, [0.03, 0.14, 0.45, 0.66, 0.80], [0.20, 0.65, 1.0, 0.85, 0.15])
    drift = np.maximum(drift, step(2.5, 3.9, d) * step(0.88, 0.62, t) * step(0.04, 0.2, t))
    glint = (across < 0.62) & (cx > 0.28) & (cx < 0.78)
    warm = np.where((paintkit.cell_random(column, number, 23) > 0.5)[..., None], GOLD, COPPER)
    colour = mix(colour, warm, scaled * glint * drift * np.interp(chance, [0.25, 0.60, 1.0], [0.08, 0.36, 0.66]))
    # lateral line: pale dashes, one to a scale, running on into the tail
    height = y - np.interp(d, *LATERAL_LINE)
    on_line = (d > 1.30) & (d < 4.80)
    colour = mix(colour, (250, 218, 168), 0.62 * on_line * (np.abs(height) < 0.0095) * (cx < 0.68))
    colour = mix(colour, (70, 52, 40), 0.28 * on_line * (height < -0.0095) * (height > -0.024))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.0, 1.05, 1.03, 0.98, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(d * 2.8, t * 7, 1) - 0.5))[..., None]
    # an olive golden band along the foot of the second dorsal fin and over the tail stalk
    colour = mix(colour, (190, 156, 74), 0.38 * step(0.085, 0.0, t) * step(2.5, 2.9, d))
    colour = mix(colour, (176, 134, 70), 0.42 * step(4.25, 4.75, d) * step(1.0, 0.6, t))
    colour = mix(colour, (70, 52, 44), 0.60 * step(4.42, 4.72, d) * step(0.70, 0.86, t))    # into the black lower edge of the tail
    colour *= (1 - 0.18 * (t < 0.0095) * (d > 1.47) * (d < 4.06))[..., None]
    # shadow behind the gill cover, the dark axil over the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    axil = np.hypot((d - 1.345) / 0.075, (y - 1.005 - 0.3 * (d - 1.345)) / 0.045)
    colour = mix(colour, (44, 34, 32), 0.75 * step(1.25, 0.70, axil))
    # the shoulder is darker, as if the hood of the head faded out over it
    colour = mix(colour, (88, 74, 70), 0.42 * step(1.95, 1.25, d) * step(0.60, 0.30, t))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 0.9, GILL_RING - 0.1, ring) * step(0.36, 0.26, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A dark hood with a faint violet gloss, paler cheeks, and a throat as light as the belly. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (88, 78, 78), 0.70 * step(0.52, 0.12, d) * step(0.96, 0.80, y))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.86, 0.95, 1.05, 1.0, 0.98, 0.96, 1.0])[..., None]
    head *= (1 + 0.10 * (noise(block(d) * 8, block(t) * 13, 2) - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    gloss = np.round(3 * step(0.45, 0.80, noise(block(d) * 11, block(t) * 24, 24))) / 3
    head = mix(head, (132, 108, 132), 0.24 * gloss * step(0.42, 0.25, t) * step(0.35, 0.6, d))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.16 * step(1.75, 1.25, away))[..., None]
    edge = [(0.905, 1.50), (0.915, 1.30), (0.890, 1.08), (0.825, 0.90), (0.715, 0.795), (0.58, 0.765)]
    line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.765, 0.795, 0.90, 1.08, 1.30, 1.50], [0.58, 0.715, 0.825, 0.890, 0.915, 0.905])) & (y < 1.52)
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.40) & (y < 1.20) & (y > 0.78)
    head = mix(head, (196, 156, 122), 0.24 * cheek * sides * step(1.3, 1.8, away))
    head *= (1 + cheek * sides * (0.08 * step(0.30, 0.05, np.hypot(d - 0.70, y - 1.02)) - 0.10 * step(0.08, 0.012, line)))[..., None]
    head = mix(head, (206, 176, 146), 0.22 * behind * sides * step(1.52, 1.35, y))
    sheen = np.round(3 * step(0.45, 0.78, noise(block(d) * 5.5, block(y) * 6, 4))) / 3
    head = mix(head, (240, 200, 154), 0.26 * sheen * sides * (behind | cheek) * step(1.52, 1.30, y) * step(1.3, 1.6, away))
    head = mix(head, (54, 44, 44), 0.55 * sides * (line < 0.0105) * step(1.50, 1.32, y))
    # the hind edge of the gill cover shines like copper: the brightest place of the fish
    band = step(GILL_RING - 0.30, GILL_RING - 0.20, ring) * (k > 3.05) * (k < 6.4)
    head = mix(head, (250, 208, 174), 0.72 * band * np.interp(k, [3.05, 3.5, 5.0, 6.4], [0.45, 1.0, 0.85, 0.35]))
    head = mix(head, (64, 48, 46), 0.45 * (ring > GILL_RING - 0.38) * (ring < GILL_RING - 0.30) * (k > 3.2) * (k < 6.2))

    # The pale lip under the dark snout, the fold above it, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.05, 0.16, 0.34, 0.45], [0.036, 0.050, 0.046, 0.016])
    front = (y > cleft - 0.022) & (d < 0.47)
    lip = front & (y < cleft + height)
    head = mix(head, (222, 206, 192), 0.86 * lip)
    head = mix(head, (56, 46, 48), 0.50 * front * ~lip * (y < cleft + height + 0.014))
    head = mix(head, (70, 50, 48), 0.80 * (d < 0.437) * (y > cleft - 0.034) * (y < cleft + 0.007))
    for at, size in (((0.262, 1.175), 0.0145), ((0.303, 1.188), 0.0195)):
        head = mix(head, (34, 28, 32), 0.85 * (np.hypot(d - at[0], y - at[1]) < size))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(214, 198, 184), (208, 194, 180), (204, 194, 180), (210, 203, 190), (214, 208, 196)])
    colour = mix(colour, (138, 116, 106), 0.40 * (np.abs(k - 1.75) < 0.16) * step(0.12, 0.18, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 8, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (96, 72, 68), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """Dark bronze iris with a thin bright ring around the large pupil, one highlight; around it the
    raised dark rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(172, 146, 112), (150, 122, 92), (112, 90, 74), (76, 62, 58)])
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (226, 200, 152), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 12, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 42, 44), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.3], [(130, 112, 100), (108, 93, 86), (90, 78, 78), (84, 72, 76)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0125)[..., None], (250, 250, 248), colour)
    return colour, radius <= SOCKET


RAY = 0.0068        # half the width of a fin ray, just over a texel in all
BLACK, WHITE = (26, 22, 24), (252, 250, 244)


def lengths_of(m, rays):
    """Length of the ray through each texel."""
    rays = np.asarray(rays, float)
    return np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))


def paint_first_dorsal(m):
    """Yellow-olive skin between golden spines, dark towards the pointed edge."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(196, 160, 72), (210, 176, 70), (184, 150, 62)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 4, 7) - 0.5) - 0.22 * step(0.16, 0.0, m.along))[..., None]
    colour = mix(colour, (84, 68, 42), 0.35 * (np.abs(m.across - 0.62) < 0.20) * step(0.15, 0.4, m.along))
    left = 1 - np.interp(m.cell, [0, 1, 3, 8], [0.03, 0.10, 0.22, 0.26]) * np.clip(m.across, 0, 1) ** 0.8          # behind each spine the membrane falls away
    colour = mix(colour, BLACK, 0.88 * (m.along > left - 0.13))
    spine = m.ray < np.interp(m.along, [0, 1], [0.0135, 0.0080])
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(222, 186, 104), (202, 164, 80), (66, 52, 38)]), colour)
    return colour, m.inside & (m.along <= left)


def paint_second_dorsal(m, rays):
    """Clear yellow, a dark line along every second gap between the rays, and a black edge."""
    left = (1 - m.along) * lengths_of(m, rays)
    colour = ramp(m.along, [0.0, 0.30, 1.0], [(196, 158, 66), (228, 192, 62), (234, 200, 66)])
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 4, 15) - 0.5) - 0.20 * step(0.14, 0.0, m.along))[..., None]
    colour = mix(colour, (118, 94, 40), 0.62 * (m.ray < RAY * 1.25) * step(0.04, 0.2, m.along))
    colour = mix(colour, BLACK, 0.94 * (left < 0.036))
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_black(m, front, rays):
    """Pelvic and anal fin: velvet black, with a brilliant white front edge along the ray `front`."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(84, 70, 62), (44, 37, 38), (34, 29, 32), (27, 23, 26)])
    colour = mix(colour, (66, 57, 58), 0.45 * (m.ray < RAY) * step(1.0, 0.6, m.along))
    white = (m.cell + m.across < front) & (m.along < 0.985)
    colour = np.where(white[..., None], ramp(m.along, [0.0, 0.10, 1.0], [(224, 214, 200), WHITE, WHITE]), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, rays):
    """Yellow with dark lines between the rays; the hind margin and, broader, the lower edge are black.
    The first ray is the lowest."""
    left = (1 - m.along) * lengths_of(m, rays)
    colour = ramp(m.along, [0.0, 0.20, 0.45, 1.0], [(178, 138, 72), (214, 174, 62), (236, 200, 58), (238, 204, 62)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 13) - 0.5))[..., None]
    middle = np.abs(m.across - 0.5) * m.gap
    colour = mix(colour, (112, 88, 40), 0.60 * (middle < 0.0125) * step(0.20, 0.35, m.along) * step(0.97, 0.75, m.along))
    ragged = 0.014 * (paintkit.cell_random(np.floor(m.position * 60), 0, 33) - 0.5)
    lower = m.position * (len(rays) - 1) * m.gap         # distance from the lower edge
    upper = (1 - m.position) * (len(rays) - 1) * m.gap
    colour = mix(colour, BLACK, 0.94 * (left < 0.058 + ragged))
    colour = mix(colour, BLACK, 0.94 * (lower < np.interp(m.along, [0, 0.25, 1], [0.16, 0.13, 0.115])))
    colour = mix(colour, (70, 54, 34), 0.70 * (upper < 0.020))
    limit = 1 - 0.015 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY) & (m.along <= 1.0)


def paint_pectoral(m):
    """Short, brownish, seeming translucent, with a dark root."""
    colour = ramp(m.along, [0.0, 0.14, 0.5, 1.0], [(96, 78, 62), (142, 118, 94), (164, 142, 116), (176, 156, 130)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.62)
    colour = mix(colour, (98, 80, 64), 0.26 * ((m.ray < RAY) | twig))
    colour = np.where(((m.cell == 0) & (m.across < 0.35))[..., None], (126, 105, 86), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY) & (m.along <= 1.0)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (178, 140, 130)), ("gills", (70, 38, 38))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 4, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & (xs < LAYOUT["caudal"][0] - 1) & (ys < 150)
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    rays = {name: fin.rays for name, fin in parts.items()}
    painters = {"dorsal_1": paint_first_dorsal, "dorsal_2": lambda m: paint_second_dorsal(m, rays["dorsal_2"]),
                "anal": lambda m: paint_black(m, 1.30, rays["anal"]), "pelvic": lambda m: paint_black(m, 0.62, rays["pelvic"]),
                "caudal": lambda m: paint_caudal(m, rays["caudal"]), "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays[name]))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the fish hardly moves. The pectoral fins scull in turn, the spread pelvic fins hang and give a little.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 12 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (2 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 4 * animkit.sine(phase, 1, 40), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second with 1.2 calm tail beats: spiny fin half folded, soft fin and pelvic fins spread.
    swim = animkit.Clip(0.84, 20)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.2, 50), ("tail", 8.5, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 + 2 * animkit.sine(phase, 1, l), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-16, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, spiny fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, 0))
        dart.hold(f"pelvic_{side}", "rotation", (34, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-32, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.16, 0))
    dart.hold("anal_fin", "position", (0, 0.12, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.89 + 0.36 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 4 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (24, 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
