"""Australasian snapper, tamure (Chrysophrys auratus): model, texture and animations.

    python tools/species/australasian_snapper.py            writes the three asset files
    python tools/species/australasian_snapper.py --layout   writes a texture that shows the layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to
the tips of the tail. Proportions are measured from photographs of living fish from the side, turned
level, and are given in hundredths of the total length: `p` behind the tip of the snout, `v` above
the tip of the snout. The body is 38 % deep, deepest just behind the nape, the scales end at 84 %
and the tail is forked to 92 %. The forehead is steep and the nape begins to swell, as it does in
fish of this size; the great hump belongs to much older ones.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "australasian_snapper"
WIDTH, HEIGHT = 512, 256
DENSITY = 64        # texels per unit: a texel is about one millimetre of fish
EYE_DENSITY = 78
LENGTH = 7.20
U = LENGTH / 100    # one hundredth of the length
SNOUT = 0.2 + 9.5 * U    # height of the tip of the snout: the lowest point of the belly lies at 0.2


def z(p):
    return p * U - LENGTH / 2


def h(v):
    return SNOUT + v * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.8, 1.6),
    (1.2, 3.9, -2.9, 2.7),
    (3.0, 7.2, -3.8, 3.5),
    (5.0, 10.7, -4.5, 4.1),
    (7.4, 14.3, -5.1, 4.7),
    (10.0, 17.6, -5.7, 5.3),
    (12.6, 20.3, -6.2, 5.8),
    (15.5, 22.8, -6.8, 6.3),
    (19.0, 25.0, -7.5, 6.9),
    (22.5, 26.6, -8.1, 7.4),
    (26.5, 27.7, -8.7, 7.8),
    (33.0, 28.5, -9.4, 8.1),
    (38.0, 28.4, -9.5, 8.1),
    (43.0, 27.9, -9.3, 7.9),
    (53.0, 25.4, -8.1, 7.0),
    (61.0, 21.1, -5.9, 5.6),
    (67.5, 16.3, -2.7, 4.1),
    (72.5, 12.7, -0.5, 2.8),
    (77.5, 10.7, 1.1, 1.8),
    (83.5, 10.7, 1.3, 1.1),
])
MOUTH_CORNER = 7.4
JOINTS = (53.0, 72.5, 83.5)       # body | rear | tail | caudal fin
AXIS = 6.0                        # height of the middle of the tail

# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge, the widest
# point lies above half height, and the belly is broad. Each of the seven facets looks another way.
BODY_SHAPE = [(0.31, 0.026), (0.65, 0.110), (0.90, 0.260), (1.00, 0.46), (0.92, 0.71), (0.60, 0.94)]
REAR_SHAPE = [(0.36, 0.035), (0.70, 0.13), (0.92, 0.28), (1.00, 0.46), (0.89, 0.70), (0.54, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.034, 0.058, 0.043, 0.0)  # how far the gill cover stands out from the shoulder


def top(p):
    return h(OUTLINE("top", p))


def bot(p):
    return h(OUTLINE("bot", p))


def half_width(p):
    return OUTLINE("w", p) * U


def mouth(p):
    """Height of the line where the jaws meet: low on the head, sloping down to the corner."""
    return h(-0.6 - 2.3 * p / MOUTH_CORNER)


def section(ps, shape):
    """Half ring. Each point may sit at its own length `p`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ps = np.broadcast_to(np.asarray(ps, float), (POINTS,))
    return np.array([(fx * half_width(p), top(p) - fy * (top(p) - bot(p)), z(p)) for p, (fx, fy) in zip(ps, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(p, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(p) * scale, mouth(p), bot(p)
    return [(w, m, z(p)), (0.92 * w, b + 0.42 * (m - b), z(p)), (0.56 * w, b + 0.10 * (m - b), z(p)), (0, b, z(p))]


def snout(p, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(p), mouth(p), top(p)
    ring = np.array([(0, t, z(p)), *((fx * w, t - fy * (t - m), z(p)) for fx, fy in sides), (w * 0.98, m, z(p)),
                     (0.6 * w, m - 0.004, z(p)), (0.3 * w, m - 0.005, z(p)), (0, m - 0.005, z(p))])
    return rounded(ring, p)


def rounded(ring, p):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(p, [0.0, 2.0], [0.060, 0.0]) * ring[:, 0] / half_width(p)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.022), (0.78, 0.065), (0.97, 0.135), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([19.2, 19.2, 19.1, 18.8, 19.0, 18.7, 16.2, 13.6], [(0.34, 0.024), (0.69, 0.075), (0.94, 0.175), (1.0, 0.68), (0.88, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([12.8, 12.8, 12.8, 12.8, 12.8, 12.4, 11.3, 10.2], [(0.38, 0.022), (0.74, 0.072), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (12.8 - MOUTH_CORNER) / (18.9 - MOUTH_CORNER)
    gill = section([26.6, 26.6, 26.6, 26.8, 27.9, 27.7, 22.9, 17.6], [(0.32, 0.028), (0.66, 0.110), (0.91, 0.255), (1.0, 0.46), (0.92, 0.70), (0.56, 0.92)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.008, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = h(AXIS) + (fork[:, 1] - h(AXIS)) * 0.94
    fork[:, 2] += (0.19, 0.22, 0.28, 0.33, 0.33, 0.28, 0.22, 0.19)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(1.2, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    rise = mouth(1.2)
    lip[:4] = [(0, rise + 0.200, z(0.65)), (0.088, rise + 0.190, z(0.72)), (0.152, rise + 0.162, z(0.92)), (0.190, rise + 0.095, z(1.25))]
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(3.0, [(0.45, 0.045), (0.80, 0.14), (0.97, 0.35)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.0, 34.0, 34.3, 34.6, 33.4, 31.4], BODY_SHAPE),
        section(43.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(67.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(p=12.8, v=8.3, radius=0.196)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.30    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 1), "dorsal_1": (215, 194), "dorsal_2": (374, 157), "anal": (298, 153), "pectoral": (2, 211),
          "pelvic": (334, 54), "jaw": (149, 204), "eye": (395, 215), "mouth": (1, 249), "gills": (9, 249)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SHARED = 8                      # the bones part behind this spine; both show its membrane, so no slit opens between them
DORSAL = (29.5, 73.0)           # first and last ray of the dorsal fin
ANAL = (57.0, 71.0)


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright. In (d, y), d in units."""
    rays = []
    for p, length, angle in zip(bases, lengths, np.radians(angles)):
        d, length, y = p * U, length * U, bot(p) if down else top(p)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [3.8, 6.8, 9.2, 9.8, 9.7, 9.4, 9.0, 8.6, 8.2, 7.8, 7.4, 7.2]
    soft = [7.3, 7.5, 7.6, 7.6, 7.5, 7.3, 6.9, 6.3, 5.6, 4.6]
    bases = np.concatenate([np.linspace(DORSAL[0], 58.0, SPINES), np.linspace(60.0, DORSAL[1], SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 21], [14, 31, 41, 50, 68]))


def anal_rays():
    lengths = [2.4, 4.8, 6.0, 7.0, 7.2, 7.1, 6.9, 6.6, 6.2, 5.6, 4.7]
    bases = np.concatenate([[ANAL[0], 58.3, 59.7], np.linspace(61.2, ANAL[1], 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [38, 48, 72]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    at = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), at, [92.0, 92.2, 93.3, 95.9, 98.4, 100.3, 99.9])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), at, [0, 2.0, 6.0, 11.7, 15.9, 18.0, 19.1])
    caudal = [(((83.2 + 0.8 * (1 - abs(t))) * U, h(AXIS + 4.4 * t)), (p * U, h(AXIS + v))) for t, p, v in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long, pointed and curved: the upper rays reach four times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.36, 0.58, 0.86, 1.20, 1.64, 2.02, 2.10])
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-34, -11, -0.5, 2]))
        base = np.array([0.030 * t, 0.130 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.98, 0.25), (1.17, 0.17), (1.12, 0.04), (0.99, -0.08), (0.81, -0.19), (0.60, -0.25)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.09, -0.09, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.035)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, SHARED + 1], embed=0.10, **more),
        "dorsal_2": Fin(second, [0, 4, 9, len(second) - 1], embed=0.10, **more),
        "anal": Fin(anal, [0, 2, 5, 10], embed=0.10, **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.16, **more),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.09, **more),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.09, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.475, h(-1.3), z(30.2)])
PECTORAL_ALONG = unit([0.24, 0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.19, h(-8.5), z(32.0)])
PELVIC_ALONG = unit([0.27, -0.10, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, -0.60, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda p: (0.0, float((top(p) + bot(p)) / 2), z(p))
    model.bone("root", None, (0, 1.55, 0))
    body = model.bone("body", "root", (0, 1.55, z(36.7)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, h(-3.6), z(7.9)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL[0])), z(DORSAL[0])))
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
        p = (float(np.mean([q[2] for q in points])) + LENGTH / 2) / U
        return 0.0, float(top(p) + min(bot(p), top(p) - 0.1)) / 2, z(p)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, h(10), z(4.2)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.18), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the ridge of the back and the keel of the belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(p, scale=1.0, tongue=0.045):
        lip, *below = chin_points(p, scale)
        return rounded([(0, lip[1] - tongue, z(p)), (lip[0], lip[1] - 0.004, z(p)), *below], p)
    chin = Loft([jaw_ring(0.2, 0.98, tongue=0.004), jaw_ring(1.5), jaw_ring(3.8), jaw_ring(7.8, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, h(-2.2), np.mean([q[2] for q in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.015)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, h(EYE["v"]), z(EYE["p"])])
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

    foot, rim, dome = circle(SOCKET, -0.014), circle(EYE_RIM, 0.026), circle(0.66, 0.056)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([q * (side, 1, 1) for q, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.040)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it;
# places are again hundredths of the length, of which a texel is about 0.22.

DOT_BLUE, DOT_LIGHT = (116, 208, 250), (156, 230, 255)
BACK_TO_BELLY = ([0.00, 0.07, 0.18, 0.32, 0.48, 0.66, 0.84, 1.00],
                 [(148, 92, 84), (172, 111, 101), (201, 139, 127), (224, 169, 158), (235, 194, 186), (238, 213, 208), (240, 227, 224), (246, 241, 239)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(146, 92, 84), (170, 111, 101), (199, 141, 131), (221, 171, 162), (232, 196, 189), (238, 215, 211), (244, 236, 233)])
LATERAL_LINE = ([25.5, 28.0, 31.0, 36.0, 42.0, 50.0, 56.0, 62.0, 68.0, 74.0, 80.0, 85.0],
                [12.2, 13.9, 15.2, 16.4, 16.4, 15.3, 13.9, 12.0, 9.8, 7.8, 6.5, 6.1])
ROWS_ABOVE = 8      # rows of scales between the lateral line and the back
ROW = 1.62          # height of those below it at the shoulder
SCALE_LENGTH = 1.24


def rows(p, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = h(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(p, [34, 52, 72], [1.0, 0.92, 0.70])
    below = (t - line) * girth
    level = below - np.interp(p, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(1.4, 18, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    p, v = (d + LENGTH / 2) / U, (y - SNOUT) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: coppery back, rosy silver flank, white belly.
    colour = ramp(t + 0.03 * (noise(p * 0.32, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    row = rows(p, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = p / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.86, t) * step(83.5, 79.0, p) * (t > 0.02)
    # each scale: a bright silvery middle and a darker, coppery hind edge
    colour *= (1 + scaled * (0.04 * step(0.80, 0.25, np.hypot((cx - 0.48) * 1.6, across)) + 0.035 * (chance - 0.5)))[..., None]
    edge = np.maximum(step(0.26, 0.08, np.abs(cx - 0.95 + 0.42 * across ** 2)), 0.45 * step(0.72, 0.96, across))
    colour = mix(colour, (156, 92, 86), scaled * np.interp(t, [0.0, 0.35, 0.62, 0.86], [0.25, 0.22, 0.12, 0.05]) * edge)
    colour = mix(colour, (255, 244, 238), scaled * 0.12 * (chance > 0.76) * (across < 0.6) * (cx < 0.8) * step(0.14, 0.32, t))    # single scales catch the light
    # below the lateral line faint mauve lines run along the rows of scales
    lines = step(0.45, 0.85, across) * (row > 0.4) * step(29, 36, p) * step(79, 70, p) * step(0.90, 0.74, t)
    colour = mix(colour, (158, 124, 146), 0.25 * scaled * lines)
    # broad, soft and darker coppery bars, which come and go on the living fish
    bar = np.interp(p, [30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78], [0, 1, 0, 0, 1, 0.1, 0, 1, 0.1, 0, 1, 0.1, 0])
    colour = mix(colour, (164, 92, 82), 0.15 * bar * step(0.70, 0.40, t))
    # a silvery patch behind the shoulder, strongest just below the lateral line
    colour = mix(colour, (252, 232, 226), 0.38 * step(1.15, 0.45, np.hypot((p - 35.5) / 6.5, (v - 9.6) / 5.6)) * (0.75 + 0.5 * (chance - 0.5)))
    # lateral line: pale, one dash to a scale, with a dark seam under it
    height = v - np.interp(p, *LATERAL_LINE)
    on_line = (p > 26) & (p < 84)
    colour = mix(colour, (138, 72, 66), 0.24 * on_line * (height < -0.13) * (height > -0.40))
    colour = mix(colour, (253, 232, 222), 0.74 * on_line * (np.abs(height) < 0.135) * (cx < 0.78))
    # Form, painted softly and the same on both sides, because the game lights each facet flat: dark
    # along the ridge of the back, bright on the upper flank, a gentle turn before the pale belly.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.82, 0.92, 1.0, 1.05, 1.03, 0.99, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(p * 0.4, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: coppery rose all round, turning into the colour of the fin
    colour = mix(colour, (204, 146, 140), 0.70 * step(72, 85, p) * step(1.0, 0.70, t) + 0.30 * step(77, 85, p) * step(0.70, 1.0, t))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.16 * (t < 0.012) * (p > DORSAL[0]) * (p < DORSAL[1] + 1))[..., None]
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with the dark red axil above it
    colour *= (1 - 0.30 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    colour = mix(colour, (242, 222, 216), 0.60 * step(1.05, 0.75, np.hypot((p - 30.0) / 2.0, (v + 1.6) / 2.6)))
    axil = np.hypot((p - 30.6) / 1.25, (v - 1.15 - 0.25 * (p - 30.6)) / 0.62)
    colour = mix(colour, (104, 36, 36), 0.80 * step(1.25, 0.70, axil))
    colour = blue_dots(colour, mask & (ring > GILL_RING + 1.1), p, t, column, number, xs, ys)
    head = paint_head(mask, v, p, k, ring, t, xs, ys)
    nape = step(GILL_RING - 0.9, GILL_RING - 0.1, ring) * step(0.36, 0.28, t)     # no seam: the scales of the back run on over the nape
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def blue_dots(colour, where, p, t, column, number, xs, ys):
    """Bright blue dots in the middle of single scales, in loose rows along the body: many from the dorsal
    fin down to some rows below the lateral line, none on the belly. Never two close together."""
    where = where & (t > 0.05) & (t < 0.60) & (p > 28.5) & (p < 80)
    cells = np.unique(np.stack([number[where], column[where]], axis=1), axis=0)
    order = np.argsort(paintkit.cell_random(cells[:, 1], cells[:, 0] + 90, 17))
    taken = []
    for n, c in cells[order]:
        here = where & (number == n) & (column == c)
        cx, cy, share, at = xs[here].mean(), ys[here].mean(), float(t[here].mean()), float(p[here].mean())
        # the lower rows carry dots only in the middle and hind part, as on the living fish
        lowest = np.interp(at, [28, 40, 50, 72], [0.27, 0.36, 0.50, 0.58])
        if n == 0 or here.sum() < 9 or share > lowest or paintkit.cell_random(c, n + 70, 18) > np.interp(share, [0.05, 0.30, 0.55], [1.0, 0.85, 0.60]):
            continue
        apart = 6.5 + 6.0 * paintkit.cell_random(c, n + 30, 21)      # uneven gaps, in texels
        if any(np.hypot((cx - a) / 1.15, cy - b) < apart for a, b in taken):
            continue
        taken.append((cx, cy))
        px, py = int(cx), int(cy)
        # solid spots of two by two up to three by three texels, a little lighter in the first row
        size = paintkit.cell_random(c, n, 19)
        wide, high = 3 if size > 0.35 else 2, 3 if size > 0.65 else 2
        colour[py - 1:py - 1 + high, px - 1:px - 1 + wide] = DOT_BLUE
        colour[py - 1, px - 1:px - 1 + wide] = DOT_LIGHT
    return colour


def paint_head(mask, v, p, k, ring, t, xs, ys):
    """Coppery rose with a bare, smooth, purplish snout; its shapes are the bones under the skin."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(p) * 0.9, block(t) * 11, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    snout_part = step(12.5, 7.0, p) * step(0.80, 0.50, t)
    head = mix(head, (196, 132, 132), 0.50 * snout_part)     # the darker, bare snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.04, 1.0, 0.98, 0.95, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # the blue tint above the eye, a pale silvery patch below it
    radius = EYE["radius"] / U
    away = np.hypot(p - EYE["p"], v - EYE["v"]) / radius
    above = (v - EYE["v"]) / radius / np.maximum(away, 0.1)
    head = mix(head, (234, 206, 198), 0.40 * step(2.3, 1.5, away) * step(0.1, -0.7, above))
    head = mix(head, (92, 138, 214), 0.62 * step(1.62, 1.30, away) * step(0.35, 0.80, above))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(18.7, 11.5), (19.1, 7.5), (19.0, 3.0), (18.2, -0.8), (16.0, -3.6), (12.6, -4.4)]
    cheek_line, _ = paintkit.polyline_distance(p, v, edge)
    behind = (p > np.interp(v, [-4.4, -3.6, -0.8, 3.0, 7.5, 11.5], [12.8, 16.0, 18.2, 19.0, 19.1, 18.7])) & (v < 11.5)
    sides = step(0.94, 0.82, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (p > 8.0) & (v < 6.5) & (v > -4.6)
    head = mix(head, (226, 176, 162), 0.30 * cheek * sides * step(10.0, 13.0, p))
    head *= (1 + cheek * sides * (0.07 * step(5.0, 0.8, np.hypot(p - 14.6, (v - 0.6) * 0.9)) - 0.12 * step(1.5, 0.25, cheek_line)))[..., None]
    head = mix(head, (250, 232, 228), 0.45 * behind * sides * step(0.20, 0.45, cheek_line) * step(2.0, 0.9, cheek_line) * step(11.0, 8.0, v))
    sheen = np.round(step(0.42, 0.78, noise(block(p) * 0.35, block(v) * 0.4, 4)) * 3) / 3
    head = mix(head, (248, 222, 214), 0.28 * behind * sheen)
    head = mix(head, (140, 74, 70), 0.50 * sides * (cheek_line < 0.17) * step(11.5, 7.5, v))
    # scales on cheek, gill cover and nape; snout and the flange of the preopercle are bare
    scale_row = np.floor(ys / 5.0)
    in_row = np.abs(ys / 5.0 - scale_row - 0.4) * 2
    scale_along = (xs + 0.5) / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.26, 0.08, np.abs(scale_along - np.floor(scale_along) - 0.88 + 0.42 * in_row ** 2))
    scaly = step(0.92, 0.80, t) * np.maximum(step(15.0, 17.0, p) * (v > EYE["v"] - 3), (cheek & (away > 1.7) & (p > 13.0) & (cheek_line > 1.4)) | (behind & (cheek_line > 1.7)))
    head = mix(head, (160, 90, 82), 0.22 * scaly * rim)
    # upper hind corner of the gill cover: a dark edge; below it the pale membrane
    head = mix(head, (120, 52, 48), 0.50 * step(GILL_RING - 0.18, GILL_RING - 0.05, ring) * (k > 3.1) * (k < 4.7))
    head = mix(head, (244, 228, 222), 0.55 * (ring > GILL_RING - 0.12) * (k > 4.7) * (k < 6.6))

    # Thick pale lips, a fold behind them, two nostrils in front of the eye.
    cleft = (mouth(p) - SNOUT) / U
    height = np.interp(p, [1.2, 3.0, 5.0, 7.6], [1.60, 1.45, 1.05, 0.45])   # the whole first ring, then a strip that narrows to the corner
    front = (v > cleft - 0.3) & (p < 7.6)
    lip = front & ((ring < 1) | (v < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (v < cleft + height + 0.26))
    head = mix(head, (214, 158, 154), 0.80 * lip)
    head = mix(head, (246, 212, 204), 0.32 * lip * (v > cleft + 0.55 * height))
    head = mix(head, (132, 66, 66), 0.50 * fold)
    head = mix(head, (112, 52, 54), 0.78 * step(7.9, 6.8, p) * (v > cleft - 0.4) * (v < cleft + 0.20))
    for at in ((7.55, 8.3), (8.55, 8.75)):
        head = mix(head, (84, 38, 40), 0.80 * (np.hypot(p - at[0], v - at[1]) < 0.27))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    p = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 202, 196), (238, 212, 206), (234, 214, 209), (240, 228, 225), (244, 237, 234)])
    colour = mix(colour, (180, 120, 116), 0.42 * (np.abs(k - 1.72) < 0.17) * step(0.7, 1.4, p))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(p * 0.8, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (150, 86, 84), 0.40 * (k < 1.12))


def paint_eye(attrs):
    """Silvery golden iris, coppery above, a bright ring around the large dark pupil, one highlight;
    around it the raised rim of the socket, bright blue on top."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.3, 0.3, 0.85], [(226, 212, 190), (232, 216, 186), (212, 176, 132), (160, 100, 78)])
    colour = mix(colour, (140, 84, 72), 0.45 * step(0.72, 0.94, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.63))[..., None], (250, 232, 178), colour)
    colour = np.where((radius <= 0.50)[..., None], (14, 13, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (96, 58, 62), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.35, 0.8, 1.3], [(230, 196, 188), (210, 164, 156), (150, 124, 156), (66, 132, 230), (74, 130, 222)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.045)) < 0.0135)[..., None], (252, 250, 246), colour)
    return colour, radius <= SOCKET


RAY = 0.0088        # half the width of a fin ray, about a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky rose skin
    between strong spines, with an iridescent blue edge."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(190, 130, 122), (204, 152, 146), (208, 168, 168)])
    colour *= (1 + 0.08 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.18 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell + m.across >= SPINES - 0.5
    colour = np.where(soft[..., None], rays_of(m, colour, (164, 92, 86), RAY, 0.55, first=SPINES - 1), colour)
    thick = np.interp(m.along, [0, 1], [0.0185, 0.0110])
    spine = (m.ray < thick) & ~soft
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.36, 0.26, 0.12])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    colour = mix(colour, (142, 186, 226), 0.72 * step(0.13, 0.06, limit - m.along))
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(178, 112, 102), (166, 98, 92), (164, 112, 116)]), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m):
    """Rose at the base, pale blue towards the edge; three stout spines in front."""
    colour = ramp(m.along, [0.0, 0.40, 0.80, 1.0], [(226, 184, 178), (208, 182, 194), (170, 184, 230), (138, 176, 240)])
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 11) - 0.5) - 0.12 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (178, 124, 136), RAY, 0.50, first=3)
    front = (m.ray < 0.0150) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (238, 218, 218), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Bluish white with a rosy root and a pale blue front edge along the spine."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(232, 206, 202), (214, 202, 216), (180, 194, 236), (146, 180, 242)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (170, 140, 164), RAY, 0.50, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.42))[..., None], (198, 222, 246), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays):
    """Dusky rose, purplish towards a dark hind margin; the lower lobe turns blue and ends in a white
    lower edge, the mark of the species. The first ray is the lowest."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(202, 142, 136), (196, 134, 134), (176, 120, 130), (150, 104, 124)])
    lobe = step(0.42, 0.10, m.position) * step(0.10, 0.60, m.along)
    colour = mix(colour, (142, 160, 234), 0.90 * lobe)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.45))
    colour = mix(colour, (138, 78, 86), 0.34 * lines * step(0.10, 0.40, m.along))
    ragged = 0.018 * (paintkit.cell_random(np.floor(m.position * 40), 0, 33) - 0.5)
    colour = mix(colour, (112, 62, 78), 0.60 * (left < 0.105 + ragged) * step(0.05, 0.14, m.position))
    colour = mix(colour, (70, 42, 58), 0.80 * (left < 0.050 + ragged) * step(0.05, 0.14, m.position))
    lower = m.position * (len(rays) - 1) * m.gap         # distance from the lower edge
    colour = mix(colour, (206, 218, 248), 0.70 * (lower < 0.125) * step(0.05, 0.25, m.along))
    colour = np.where(((lower < 0.070) & (m.along > 0.06))[..., None], (246, 248, 253), colour)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & ((m.along <= limit) | (m.ray < RAY) & (m.along <= 1.01))


def paint_pectoral(m):
    """Pale translucent rose, darker along the upper edge and at the root."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(218, 160, 150), (230, 186, 177), (238, 206, 199), (242, 220, 216)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (200, 146, 138), RAY, 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.018) & (m.cell + m.across < 0.45))[..., None], (204, 146, 138), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * paintkit.cell_random(ys // 3, 0, 31))
    end = np.where(mask, attrs[..., 4], 0) > FIRST_CAUDAL
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (176, 96, 94)), ("gills", (96, 40, 38))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    alpha &= painted | ~paintkit.grow(end, 1)       # no rim around the tongues
    alpha &= ~tongues
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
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
    reach = (JOINTS[0] - DORSAL[0]) * U
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.7 tail beats a second. The deep front stays stiff and the drive comes from the
    # rear; the pectoral fins, half spread, give a little with every beat.
    swim = animkit.Clip(0.60, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.20, 0.10)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 6, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 0.46, 0.27)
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
    flop.track("root", "position", lambda phase: (0, -0.96 + 0.45 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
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
