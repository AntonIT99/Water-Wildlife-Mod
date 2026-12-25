"""Shi drum (Umbrina cirrosa): model, texture and animations.

    python tools/species/shi_drum.py            writes the three asset files
    python tools/species/shi_drum.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to
the hind edge of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin. Proportions are measured from photographs of living fish taken from the side: the back
rises in one clear arch from the snout to the spiny dorsal fin at 28 % of the total length, the belly is almost
straight, the body 27 % deep and the tail stalk 9 %; the blunt snout overhangs a small, low mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "shi_drum"
WIDTH, HEIGHT = 512, 256
DENSITY = 66        # texels per unit: a texel is about 0.95 millimetres of fish
EYE_DENSITY = 80
LENGTH = 7.20


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.130, 0.715, 0.130),
    (0.10, 1.275, 0.690, 0.215),
    (0.30, 1.500, 0.635, 0.310),
    (0.58, 1.755, 0.575, 0.385),
    (0.86, 1.940, 0.525, 0.435),
    (1.22, 2.110, 0.460, 0.475),
    (1.62, 2.225, 0.375, 0.500),
    (2.09, 2.280, 0.315, 0.512),
    (2.65, 2.245, 0.300, 0.496),
    (3.15, 2.155, 0.302, 0.458),
    (3.80, 1.980, 0.320, 0.382),
    (4.50, 1.745, 0.430, 0.284),
    (5.25, 1.490, 0.665, 0.182),
    (5.60, 1.415, 0.735, 0.136),
    (5.98, 1.415, 0.745, 0.096),
])
MOUTH_CORNER = 0.50
JOINTS = (3.15, 5.25, 5.98)       # body | rear | tail | caudal fin
AXIS = 1.080                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a narrow ridge, the belly
# flat and broad, as in all croakers. Each of the seven facets looks another way.
BODY_SHAPE = [(0.30, 0.030), (0.64, 0.125), (0.90, 0.285), (1.00, 0.49), (0.93, 0.74), (0.62, 0.95)]
REAR_SHAPE = [(0.34, 0.035), (0.69, 0.135), (0.92, 0.29), (1.00, 0.48), (0.90, 0.72), (0.56, 0.93)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.034, 0.042, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low under the snout and nearly level."""
    return 0.800 - d * (0.800 - 0.765) / MOUTH_CORNER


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
    corner = section([0.50, 0.48, 0.43, 0.38, 0.50, 0.50, 0.50, 0.50], [(0.40, 0.020), (0.76, 0.065), (0.97, 0.195), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([1.10, 1.10, 1.10, 1.07, 1.10, 1.07, 0.97, 0.86], [(0.32, 0.024), (0.67, 0.088), (0.94, 0.225), (1.0, 0.68), (0.88, 0.86), (0.53, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.70, 0.66], [(0.35, 0.021), (0.71, 0.075), (0.96, 0.2), (1.0, 0.7), (0.89, 0.86), (0.52, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (z(0.75) - corner[k, 2]) / (cheek[k, 2] - corner[k, 2])
    gill = section([1.46, 1.46, 1.46, 1.50, 1.62, 1.57, 1.30, 1.04], [(0.30, 0.028), (0.65, 0.115), (0.91, 0.275), (1.0, 0.54), (0.92, 0.77), (0.58, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.009, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.10, 0.16, 0.24, 0.29, 0.29, 0.24, 0.16, 0.10)
    return [
        # The blunt, rounded snout leans out far over the mouth: its foremost point lies well above the lip.
        upper_jaw([(0, 1.135, 0.012), (0.080, 1.104, 0.014), (0.142, 1.010, 0.024), (0.168, 0.885, 0.062)], (0.156, 0.120), 0.088),
        upper_jaw([(0, 1.282, 0.100), (0.118, 1.244, 0.104), (0.212, 1.122, 0.118), (0.250, 0.940, 0.150)], (0.234, 0.205), 0.145),
        upper_jaw([(0, 1.482, 0.275), (0.145, 1.436, 0.275), (0.256, 1.298, 0.275), (0.312, 1.010, 0.290)], (0.308, 0.340), 0.310),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([2.12, 2.12, 2.12, 2.13, 2.16, 2.16, 2.06, 1.94], BODY_SHAPE),
        section(2.65, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.80, REAR_SHAPE),
        section(4.50, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(5.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=0.635, y=1.335, radius=0.128)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (415, 2), "eye": (472, 160), "jaw": (424, 150), "mouth": (472, 198), "gills": (482, 198), "barbel": (492, 198),
          "dorsal_1": (2, 184), "dorsal_2": (78, 198), "anal": (279, 178), "pectoral": (355, 206), "pelvic": (436, 212)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 10, 25                       # the second fin begins with one more spine
SLOPE = np.radians(-17.5)                   # the second dorsal fin lies on the texture along the falling back


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return np.array(rays)


FIRST_DORSAL, SECOND_DORSAL = (2.00, 2.86), (2.96, 5.52)


def dorsal_rays():
    """The high triangular spiny fin and the long, low soft one, parted by a deep notch."""
    first = lean(np.linspace(*FIRST_DORSAL, SPINES), [0.24, 0.55, 0.76, 0.78, 0.70, 0.58, 0.45, 0.33, 0.22, 0.13], np.linspace(20, 58, SPINES))
    lengths = np.interp(np.arange(SOFT), [0, 1, 3, 7, 13, 18, 22, 24], [0.20, 0.36, 0.46, 0.50, 0.50, 0.49, 0.45, 0.35])
    second = lean(np.linspace(*SECOND_DORSAL, SOFT), lengths, np.interp(np.arange(SOFT), [0, 4, 14, 24], [34, 44, 54, 70]))
    turn = np.array([[np.cos(SLOPE), -np.sin(SLOPE)], [np.sin(SLOPE), np.cos(SLOPE)]])
    return first, (second - (SECOND_DORSAL[0], top(SECOND_DORSAL[0]))) @ turn


ANAL = (4.16, 4.86)


def anal_rays():
    """Two spines and seven rays: short in the base, the hind edge nearly straight."""
    return lean(np.linspace(*ANAL, 9), [0.16, 0.52, 0.76, 0.77, 0.73, 0.67, 0.60, 0.52, 0.42], [44, 44, 44, 42, 40, 38, 37, 39, 44], down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    first, second = dorsal_rays()
    spread = np.linspace(-1, 1, 17)
    # nearly straight behind, the upper corner pointed, the lower one a little rounded
    far = np.interp(spread, [-1.0, -0.85, -0.5, 0.0, 0.4, 0.8, 1.0], [7.040, 7.110, 7.135, 7.105, 7.115, 7.165, LENGTH - 0.004])
    wide = np.interp(spread, [-1.0, -0.5, 0.0, 0.5, 1.0], [-0.98, -0.51, 0, 0.51, 1.03])
    caudal = [((5.96 + 0.06 * (1 - abs(t)), AXIS + 0.27 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [0.40, 0.60, 0.80, 0.96, 1.02, 0.95])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -7, 9]))
        base = np.array([0.02 * t, 0.105 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.98, 0.150), (0.99, 0.080), (0.93, -0.030), (0.82, -0.135), (0.67, -0.215), (0.48, -0.265)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.09, -0.10, 6), pelvic_tips)]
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
PECTORAL_ORIGIN = np.array([0.455, 0.840, z(1.69)])
PECTORAL_ALONG = unit([0.42, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.205, 0.365, z(1.90)])
PELVIC_ALONG = unit([0.26, -0.36, 0.90])
# The front edge of the pelvic fin, its white spine, looks forward and outward, the rest of the fin trails behind it.
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.25, -0.35, -1.0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that the fins of the midline share one grid."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.29, 0))
    body = model.bone("body", "root", (0, 1.29, z(2.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.71, z(0.52)))
    model.bone("dorsal_fin_1", "body", (0, float(top(FIRST_DORSAL[0])), z(FIRST_DORSAL[0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[0])), z(ANAL[0])))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 1.4, z(0.30)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.20), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the ridge of the back and the keel of the belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.045):
        lip, *below = chin_points(d, scale)
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below])
        ring[:, 2] += np.interp(d, [0.17, 0.27], [0.35, 0.0]) * ring[:, 0]     # the chin is round when seen from above
        return ring
    chin = Loft([jaw_ring(0.17, 0.72, tongue=0.004), jaw_ring(0.27, 0.93), jaw_ring(0.51, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.73, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # The mark of the genus: one very short, thick barbel right behind the tip of the chin.
    root, end = np.array([0, float(bot(0.250)) + 0.02, z(0.250)]), np.array([0, float(bot(0.250)) - 0.080, z(0.285)])
    def barbel(centre, r):
        return [centre + (0, 0, -r), centre + (r, 0, 0), centre + (0, 0, r), centre + (-r, 0, 0)]
    thick, thin = barbel(root, 0.046), barbel(end, 0.034)
    for j in range(4):
        n = (j + 1) % 4
        jaw.add([thick[j], thick[n], thin[n], thin[j]], patch("barbel", 4), inside=(root + end) / 2, island="barbel")
    jaw.add(thin, patch("barbel", 4), outward=(0, -1, 0), island="barbel")

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    along_back = {**midline, "origin": (0, top(SECOND_DORSAL[0]), z(SECOND_DORSAL[0])), "p_axis": (0, np.sin(SLOPE), np.cos(SLOPE)), "q_axis": (0, np.cos(SLOPE), -np.sin(SLOPE))}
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

BACK_TO_BELLY = ([0.00, 0.08, 0.22, 0.38, 0.54, 0.68, 0.80, 0.90, 1.00],
                 [(112, 97, 84), (134, 115, 96), (170, 150, 122), (196, 176, 146), (222, 206, 180), (243, 226, 200), (250, 236, 215), (250, 243, 231), (244, 242, 236)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.45, 0.62, 0.78, 0.90, 1.00],
                  [(118, 100, 94), (136, 118, 109), (164, 148, 137), (204, 192, 180), (226, 214, 201), (242, 232, 220), (246, 241, 232), (244, 241, 234)])
LATERAL_LINE = ([1.55, 1.95, 2.45, 3.00, 3.60, 4.20, 4.80, 5.30, 5.98],
                [1.660, 1.735, 1.735, 1.645, 1.480, 1.320, 1.185, 1.105, 1.080])
SCALE_LENGTH = 0.105
LINE_GAP = 0.142     # from one oblique line to the next, square to them
# Where a line forks or ends: place on the flank (length, height on the texture) and which way.
FORKS = [(2.35, 1.72, 1), (2.75, 1.25, -1), (3.25, 1.62, -1), (3.72, 1.20, 1), (4.15, 1.45, 1), (4.62, 1.12, -1), (1.98, 1.20, 1), (3.05, 1.95, 1), (3.95, 1.75, -1)]


def wavy_lines(d, h):
    """0 in the middle of a pale line, 1 in the middle of the golden band between two. The lines climb
    obliquely backwards from the belly; neighbours undulate together, and here and there one forks."""
    angle = np.radians(np.interp(d, [1.4, 3.2, 4.6, 5.6], [40, 38, 31, 22]))
    h = h - 1.2
    across = (d - 3.2) * np.sin(np.radians(37)) - h * np.cos(angle)
    along = (d - 3.2) * np.cos(np.radians(37)) + h * np.sin(angle)
    drift = 13.0 * noise(across * 0.9 + 9, along * 0.8, 41)
    swing = 0.012 + 0.030 * noise(across * 1.3, along * 1.2 + 3, 46)     # nearly straight here, winding there
    wave = swing * np.sin(2 * np.pi * along / 0.56 + drift) + 0.15 * (noise(d * 1.9, h * 2.3 + 5, 42) - 0.5) + 0.05 * (noise(d * 4.5, h * 5 + 5, 47) - 0.5)
    phase = (across + wave) / LINE_GAP
    for at, height, turn in FORKS:
        phase = phase + turn * np.arctan2(h + 1.2 - height, d - at) / (2 * np.pi)
    return np.abs((phase % 1) - 0.5) * 2


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # Height on the unrolled skin: that of a side view on the flank, and still even on the back.
    shown = mask & (ring > GILL_RING) & (np.abs(k - WIDEST) < 0.05)
    h = np.median((y + ys / DENSITY)[shown]) - ys / DENSITY

    # Trunk: brownish back, golden silver flank, white belly.
    colour = ramp(t + 0.03 * (noise(d * 1.8, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    # the oblique lines: silver blue with a dusky rim, on a ground of old gold
    place = wavy_lines(d, h)
    end = 0.10 * (noise(d * 4, 3, 43) - 0.5)
    strong = step(0.80 + end, 0.44 + end, t) * step(5.85, 5.0, d) * step(1.02, 1.5, d + 0.5 * step(0.35, 0.0, t))
    gold = ramp(t, [0.0, 0.15, 0.35, 0.55, 0.75], [(122, 99, 76), (150, 122, 86), (182, 150, 104), (208, 177, 129), (228, 210, 178)])
    blue = ramp(t, [0.0, 0.15, 0.35, 0.55, 0.75], [(158, 160, 166), (188, 194, 203), (214, 222, 231), (228, 234, 239), (236, 238, 238)])
    rim = ramp(t, [0.0, 0.30, 0.60, 0.8], [(96, 84, 80), (130, 114, 106), (174, 156, 142), (222, 210, 196)])
    lined = mix(gold, blue, step(0.52, 0.36, place))
    lined = mix(lined, rim, 0.60 * step(0.20, 0.06, np.abs(place - 0.55)))
    colour = mix(colour, lined, 0.94 * strong)
    # scales: fine and quiet, so that the lines stay what one sees
    row = h / 0.098
    number = np.floor(row)
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.85, t) * step(5.98, 5.75, d) * (t > 0.02)
    colour *= (1 + scaled * 0.085 * (chance - 0.5))[..., None]
    colour *= (1 - 0.075 * scaled * (along - column < 0.17))[..., None]
    # lateral line: a thin pale dash on every scale
    height = y - np.interp(d, *LATERAL_LINE)
    colour = mix(colour, (240, 232, 212), 0.42 * (d > 1.72) * (d < 6.15) * (np.abs(height) < 0.009) * (along - column < 0.62))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.86, 0.94, 1.0, 1.05, 1.04, 1.0, 0.96, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 2.2, t * 7, 1) - 0.5))[..., None]
    colour = mix(colour, (186, 156, 132), 0.45 * step(5.45, 6.05, d) * step(1.0, 0.7, t))       # the warm root of the tail
    colour = mix(colour, (214, 178, 136), 0.40 * (t < 0.014) * (d > SECOND_DORSAL[0]) * (d < SECOND_DORSAL[1]))
    # The black hind edge of the gill cover: its skin reaches over the opening onto the shoulder.
    ragged = 0.35 * (noise(h * 14, 2, 44) - 0.5)
    reach = GILL_RING + 1 + np.interp(k, [3.0, 3.8, 4.6, 5.4], [0.10, 0.15, 0.08, 0.03]) + 0.12 * ragged
    black = step(reach + 0.05, reach, ring) * step(3.05, 3.25, k) * step(6.0, 5.5, k)
    colour = mix(colour, (30, 25, 27), 0.94 * black)
    colour *= (1 - 0.16 * step(GILL_RING + 1.45, GILL_RING + 1.15, ring) * (k > 3.4) * (k < 6.5))[..., None]
    axil = np.hypot((d - 1.76) / 0.10, (y - 0.90) / 0.085)
    colour = mix(colour, (120, 88, 74), 0.6 * step(1.25, 0.70, axil))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    nape = step(GILL_RING - 0.95, GILL_RING - 0.15, ring) * step(0.40, 0.28, t)     # no seam: the lines run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Plain silvery head, dusky rose brown over snout and forehead, bluish on the cheek, white below.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (160, 132, 124), 0.72 * step(0.62, 0.12, d) * step(0.84, 0.98, y))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.05, 1.02, 1.0, 0.98, 1.0])[..., None]
    head *= (1 + 0.08 * (noise(block(d) * 6, block(t) * 13, 2) - 0.5) + 0.025 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.15 * step(1.80, 1.25, away))[..., None]
    edge = [(1.165, 1.66), (1.180, 1.42), (1.150, 1.12), (1.070, 0.86), (0.930, 0.715), (0.76, 0.665)]
    line, _ = paintkit.polyline_distance(d, y, edge)
    ends = np.array(edge[::-1])
    behind = (d > np.interp(y, ends[:, 1], ends[:, 0])) & (y < 1.66)
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.50) & (y < 1.30) & (y > 0.70)
    head = mix(head, (226, 233, 236), 0.50 * cheek * sides * step(1.3, 1.9, away) * step(0.45, 0.85, d))
    head *= (1 + cheek * sides * (0.07 * step(0.40, 0.05, np.hypot(d - 0.90, y - 1.00)) - 0.09 * step(0.10, 0.015, line)))[..., None]
    head = mix(head, (232, 234, 232), 0.50 * behind * sides * step(1.66, 1.45, y))
    sheen = np.round(3 * step(0.45, 0.78, noise(block(d) * 4.3, block(y) * 4.7, 4))) / 3
    head = mix(head, (246, 240, 226), 0.34 * sheen * sides * (behind | cheek) * step(1.62, 1.35, y) * step(1.3, 1.6, away))
    head = mix(head, (128, 112, 108), 0.50 * sides * (line < 0.0130) * step(1.64, 1.40, y))
    # the black edge of the gill cover, broadest above the middle
    broad = np.interp(k, [2.80, 3.1, 3.5, 4.2, 5.0, 5.8, 6.2], [0.0, 0.10, 0.20, 0.17, 0.09, 0.06, 0.0]) + 0.05 * (noise(k * 6, 1, 45) - 0.5)
    band = step(GILL_RING - broad - 0.035, GILL_RING - broad + 0.01, ring) * (k > 2.8) * (k < 6.2)
    head *= (1 - 0.12 * step(GILL_RING - broad - 0.18, GILL_RING - broad, ring) * (k > 2.9) * (k < 6.2))[..., None]
    head = mix(head, (30, 25, 27), 0.95 * band)

    # The pale lip under the dusky snout, the fold above it, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.08, 0.20, 0.40, 0.51], [0.034, 0.048, 0.046, 0.018])
    front = (y > cleft - 0.03) & (d < 0.53)
    lip = front & (y < cleft + height)
    head = mix(head, (232, 216, 206), 0.86 * lip)
    head = mix(head, (118, 94, 92), 0.55 * front * ~lip * (y < cleft + height + 0.017))
    head = mix(head, (112, 80, 76), 0.80 * (d < 0.497) * (y > cleft - 0.045) * (y < cleft + 0.008))
    for at, size in (((0.365, 1.275), 0.0165), ((0.418, 1.292), 0.0230)):
        head = mix(head, (58, 46, 48), 0.85 * (np.hypot(d - at[0], y - at[1]) < size))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 222, 212), (233, 224, 214), (232, 226, 217), (236, 231, 223), (238, 235, 228)])
    colour = mix(colour, (180, 158, 148), 0.38 * (np.abs(k - 1.75) < 0.16) * step(0.17, 0.24, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 6, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (196, 168, 156), 0.75 * step(0.30, 0.20, d) * step(3.2, 2.0, k))      # the tip of the chin looks into the light
    return mix(colour, (140, 108, 102), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """Silvery white iris with a breath of gold around a large pupil, one highlight; around it the
    raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(240, 234, 220), (232, 222, 200), (214, 198, 168), (168, 148, 126)])
    colour = np.where(((radius > 0.56) & (radius < 0.68))[..., None], (246, 236, 206), colour)
    colour = np.where((radius <= 0.56)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.95)[..., None], (92, 78, 78), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.3], [(206, 200, 192), (190, 180, 172), (166, 150, 142), (146, 128, 122)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.034), np.abs(b - 0.034)) < 0.0150)[..., None], (250, 250, 248), colour)
    return colour, radius <= SOCKET


RAY = 0.0086        # half the width of a fin ray, just over a texel in all
DUSKY, WHITE = (88, 78, 76), (236, 228, 216)


def lengths_of(m, rays):
    """Length of the ray through each texel."""
    rays = np.asarray(rays, float)
    return np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))


def paint_first_dorsal(m):
    """Greyish brown skin, paler towards the root, between pale spines, dusky at the edge."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(206, 188, 164), (190, 172, 154), (152, 137, 129)])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 4, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    left = 1 - np.interp(m.cell, [0, 1, 3, 8], [0.02, 0.07, 0.14, 0.18]) * np.clip(m.across, 0, 1) ** 0.8          # behind each spine the membrane falls away
    colour = mix(colour, DUSKY, 0.65 * (m.along > left - 0.10))
    spine = m.ray < np.interp(m.along, [0, 1], [0.0170, 0.0100])
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(236, 224, 204), (226, 214, 196), (158, 143, 134)]), colour)
    return colour, m.inside & (m.along <= left)


def paint_second_dorsal(m, rays):
    """Dusky skin crossed by the pale rays, a clear band along the lower third and a dark edge."""
    left = (1 - m.along) * lengths_of(m, rays)
    colour = ramp(m.along, [0.0, 0.15, 0.30, 0.42, 0.65, 1.0], [(214, 188, 158), (172, 154, 139), (220, 210, 196), (168, 152, 141), (156, 142, 134), (160, 146, 139)])
    colour *= (1 + 0.06 * (noise(m.position * 34, m.along * 4, 15) - 0.5))[..., None]
    colour = mix(colour, (232, 224, 212), 0.55 * (m.ray < RAY * 1.15))
    colour = mix(colour, DUSKY, 0.65 * (left < 0.035))
    limit = 1 - 0.03 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_lower(m, front):
    """Pelvic and anal fin: greyish brown, darker outwards, with a white front edge along the ray `front`."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(222, 206, 186), (190, 169, 150), (158, 138, 125), (132, 116, 108)])
    colour = mix(colour, (222, 210, 194), 0.50 * (m.ray < RAY) * step(1.0, 0.75, m.along))
    white = (m.cell + m.across < front) & (m.along < 0.985)
    colour = np.where(white[..., None], ramp(m.along, [0.0, 0.10, 1.0], [(230, 222, 210), WHITE, WHITE]), colour)
    limit = 1 - 0.04 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, rays):
    """Greyish brown with paler rays that branch, dusky towards the hind edge. The first ray is the lowest."""
    left = (1 - m.along) * lengths_of(m, rays)
    colour = ramp(m.along, [0.0, 0.20, 0.45, 1.0], [(212, 182, 158), (198, 176, 158), (178, 162, 150), (150, 137, 131)])
    colour *= (1 + 0.06 * (noise(m.position * 24, m.along * 5, 13) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY * 0.8) & (m.along > 0.52)
    colour = mix(colour, (230, 220, 206), np.where(m.ray < RAY, 0.60, 0.40 * twig) * step(1.0, 0.70, m.along))
    ragged = 0.014 * (paintkit.cell_random(np.floor(m.position * 50), 0, 33) - 0.5)
    lower = m.position * (len(rays) - 1) * m.gap         # distance from the lower edge
    upper = (1 - m.position) * (len(rays) - 1) * m.gap
    colour = mix(colour, DUSKY, 0.70 * (left < 0.050 + ragged))
    colour = mix(colour, (206, 196, 184), 0.60 * (lower < 0.030))
    colour = mix(colour, DUSKY, 0.60 * (upper < 0.030))
    limit = 1 - 0.015 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY) & (m.along <= 1.0)


def paint_pectoral(m):
    """Pale and seeming translucent, with a darker root."""
    colour = ramp(m.along, [0.0, 0.14, 0.5, 1.0], [(184, 154, 134), (222, 206, 188), (236, 224, 208), (240, 232, 220)])
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 5, 14) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.62)
    colour = mix(colour, (180, 160, 144), 0.34 * ((m.ray < RAY) | twig))
    colour = np.where(((m.cell == 0) & (m.across < 0.35))[..., None], (168, 152, 138), colour)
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
    for name, plain in (("mouth", (206, 164, 154)), ("gills", (34, 26, 28)), ("barbel", (226, 206, 192))):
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
                "anal": lambda m: paint_lower(m, 1.30), "pelvic": lambda m: paint_lower(m, 0.62),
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
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second with 1.8 tail beats: spiny fin half folded, soft fin and pelvic fins spread.
    swim = animkit.Clip(0.56, 16)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.4, 50), ("tail", 8.5, 105), ("caudal_fin", 12.5, 165)])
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
    dart.hold("dorsal_fin_1", "rotation", (-32, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.15, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.78 + 0.46 * max(0.0, -curl(phase)), 0))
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
