"""Common rudd (Scardinius erythrophthalmus): model, texture and animations.

    python tools/species/common_rudd.py            writes the three asset files
    python tools/species/common_rudd.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the lower jaw to
the tips of the tail. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured in percent of the length on six
photographs exactly from the side: the scales end at 81 %, the tail is forked to 91 %, the body is 29 %
deep, the pelvic fins stand at 38 % and the dorsal fin begins well behind them, at 47 %. That, the mouth
that opens upwards, the golden flank and the red fins tell the rudd from the roach.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_rudd"
WIDTH, HEIGHT = 512, 256
DENSITY = 116       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 174
LENGTH = 4.0
PERCENT = LENGTH / 100
SNOUT = 0.76        # height of the tip of the snout


def z(d):
    return d - LENGTH / 2


def outline(rows):
    """Heights are measured in percent of the length above the tip of the snout, half widths in units."""
    return [(d * PERCENT, SNOUT + high * PERCENT, SNOUT + low * PERCENT, w) for d, high, low, w in rows]


OUTLINE = Profile(("top", "bot", "w"), outline([
    (0.0, 0.7, -1.2, 0.058),
    (1.5, 2.2, -2.9, 0.094),
    (3.0, 3.5, -4.1, 0.122),
    (6.8, 5.9, -6.3, 0.162),
    (12.0, 8.7, -9.0, 0.194),
    (18.0, 11.4, -11.2, 0.218),
    (27.0, 13.9, -13.3, 0.235),
    (36.0, 15.1, -14.0, 0.238),
    (44.0, 15.1, -13.5, 0.231),
    (50.5, 13.7, -12.5, 0.214),
    (57.5, 11.1, -10.7, 0.186),
    (63.5, 8.7, -7.8, 0.152),
    (68.5, 6.9, -5.5, 0.122),
    (73.5, 5.7, -4.0, 0.092),
    (78.0, 5.4, -3.6, 0.062),
    (86.0, 5.4, -3.6, 0.030),
]))
MOUTH_CORNER = 0.12
UPPER_LIP = 0.022                 # the lower jaw reaches this far beyond it
JOINTS = (2.02, 2.74, 3.12)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT + 0.9 * PERCENT      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The body is flat-sided and deep; behind
# the pelvic fins the belly runs out into a keel.
BODY_SHAPE = [(0.30, 0.028), (0.62, 0.105), (0.86, 0.255), (1.00, 0.50), (0.89, 0.73), (0.52, 0.935)]
KEEL_SHAPE = [(0.32, 0.032), (0.64, 0.120), (0.87, 0.270), (1.00, 0.49), (0.80, 0.73), (0.36, 0.930)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.008, 0.019, 0.026, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it falls steeply from the tip of the snout, as the mouth opens upwards."""
    return 0.764 - 0.76 * d


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.52 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.030, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.015), (0.77, 0.055), (0.97, 0.140), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.48, 0.48, 0.48, 0.475, 0.465, 0.455, 0.40, 0.34], [(0.36, 0.022), (0.70, 0.075), (0.92, 0.175), (1.0, 0.61), (0.85, 0.80), (0.48, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.272, 0.272, 0.272, 0.272, 0.272, 0.265, 0.24, 0.22], [(0.39, 0.018), (0.74, 0.065), (0.95, 0.155), (1.0, 0.66), (0.87, 0.82), (0.49, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.272 - MOUTH_CORNER) / (0.47 - MOUTH_CORNER)
    gill = section([0.650, 0.650, 0.654, 0.690, 0.745, 0.735, 0.640, 0.54], [(0.33, 0.026), (0.66, 0.100), (0.88, 0.235), (1.0, 0.49), (0.88, 0.72), (0.52, 0.93)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.03, 0.07, 0.12, 0.155, 0.16, 0.125, 0.07, 0.03)
    return [
        snout(UPPER_LIP, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(0.060, [(0.45, 0.05), (0.80, 0.18), (0.97, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.06, 1.06, 1.06, 1.07, 1.08, 1.08, 1.04, 0.98], BODY_SHAPE),
        section(1.42, BODY_SHAPE),
        section(1.74, BODY_SHAPE),
        section(JOINTS[0], KEEL_SHAPE),
        section(2.30, KEEL_SHAPE),
        section(2.54, KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 10, 13, 14
EYE = dict(d=0.275, y=0.800, radius=0.100)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.22    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 1

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (386, 2), "eye": (462, 150), "jaw": (440, 150), "mouth": (410, 170), "gills": (410, 182),
          "dorsal": (2, 164), "anal": (102, 164), "pectoral": (200, 164), "pelvic": (290, 164)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 1.89, 2.39
ANAL_START, ANAL_END = 2.31, 2.80
BULGE = 0.085   # height of the room for the curved front edge of the tail lobes at their tips


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front, the last of them the longest of the fin.
    dorsal = lean([DORSAL_START, DORSAL_START + 0.05, *np.linspace(DORSAL_START + 0.12, DORSAL_END, 10)],
                  [0.22, 0.45, *np.interp(np.linspace(0, 6, 10), np.arange(7), [0.50, 0.460, 0.395, 0.330, 0.275, 0.230, 0.195])],
                  [42, 43, *np.linspace(44, 62, 10)])
    anal = lean([ANAL_START, ANAL_START + 0.045, *np.linspace(ANAL_START + 0.10, ANAL_END, 11)],
                [0.18, 0.37, *np.interp(np.linspace(0, 6, 11), np.arange(7), [0.435, 0.40, 0.34, 0.285, 0.24, 0.20, 0.17])],
                [46, 47, *np.linspace(48, 74, 11)], down=True)

    # Tail fin: forked to a good half, both lobes broad and with blunt tips, the lower one a little longer. One more
    # ray on either side makes room for the front edge, which is curved: `paint_caudal` cuts it out.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0], [3.64, 3.67, 3.745, 3.835, 3.925, 3.985, LENGTH + 0.010, 3.985])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0], [0, 0.034, 0.100, 0.192, 0.290, 0.378, 0.436, 0.474]) * np.where(spread < 0, 1.10, 1.0)
    caudal = [((3.13 + 0.03 * (1 - s), AXIS + 0.168 * t), (d - 0.02 * (t > 0), AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]
    room = lambda ray, side: ((ray[0][0], ray[0][1] + side * 0.004), (ray[1][0] - 0.03, ray[1][1] + side * BULGE))
    caudal = [room(caudal[0], -1), *caudal, room(caudal[-1], 1)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.20, 0.28, 0.37, 0.45, 0.52, 0.55, 0.52])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 3]))
        base = np.array([0.01 * t, 0.046 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    tips = np.array([(0.37, 0.140), (0.485, 0.142), (0.500, 0.070), (0.475, -0.005), (0.425, -0.072), (0.350, -0.125), (0.250, -0.155)])
    places = np.array([0, 1, 1.7, 2.4, 3.1, 3.8, 4.5, 5.2, 6])
    pelvic = [((0.0, q), tuple(float(np.interp(at, np.arange(7), tips[:, c])) for c in (0, 1))) for q, at in zip(np.linspace(0.045, -0.045, 9), places)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 11]),
        "anal": Fin(anal, [0, 2, 5, 12]),
        "caudal": Fin(caudal, [0, 4, 7, 13, 16, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 4, 8, 13], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 8], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.180, 0.485, z(0.765)])
PECTORAL_ALONG = unit([0.33, -0.12, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.080, 0.232, z(1.540)])
PELVIC_ALONG = unit([0.27, -0.46, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.92, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.78, 0))
    body = model.bone("body", "root", (0, 0.78, z(1.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(0.13), z(0.13)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can open. It reaches in front of the upper lip.
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.96, tongue=0.002), jaw_ring(0.050, 1.03), jaw_ring(0.130, 1.05) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            level = float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, level, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 3, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar: the texture is
    empty in its corners, so it looks round and keeps the ring."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.007), circle(EYE_RIM, 0.011), circle(0.66, 0.027)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    side = EYE["radius"] * EYE_RIM
    return [(spot + a * back + b * up + 0.024 * normal, eye_corner + EYE_DENSITY * np.array([a, -b])) for a, b in ((side, side), (-side, side), (-side, -side), (side, -side))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The gold is painted very light: a flank that faces east or west shows only half of it.
BACK_TO_BELLY = ([0.00, 0.08, 0.15, 0.22, 0.31, 0.42, 0.56, 0.76, 1.00],
                 [(76, 68, 42), (88, 78, 46), (120, 102, 56), (180, 150, 78), (234, 196, 100), (252, 216, 118), (254, 222, 128), (255, 223, 122), (254, 233, 168)])
NET = ([0.00, 0.08, 0.15, 0.22, 0.31, 0.42, 0.56, 0.76, 1.00],
       [(44, 38, 24), (48, 42, 26), (62, 50, 28), (88, 70, 36), (122, 94, 44), (146, 112, 52), (166, 130, 66), (206, 172, 100), (240, 214, 152)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.75, 3.12, 3.45, 4.0, 5.2, 7.0],
                  [(80, 68, 42), (88, 74, 44), (108, 88, 50), (148, 118, 62), (208, 172, 92), (232, 196, 112), (242, 212, 130), (252, 221, 138), (253, 230, 158)])
LATERAL_LINE = ([0.70, 0.85, 1.05, 1.30, 1.65, 2.10, 2.50, 2.85, 3.30],
                [0.860, 0.790, 0.715, 0.655, 0.618, 0.622, 0.665, 0.720, 0.790])
FIRST_SCALE = 0.72                              # where the lateral line starts
COLUMNS = ((14, 8), (16, 7), (12, 6))           # scales along it and their length in texels: 40 of them, shorter towards the tail
ROW = ([0.75, 1.40, 1.95, 2.50, 3.00], [0.086, 0.094, 0.086, 0.068, 0.054])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, d, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    start = LAYOUT["skin"][0] + FIRST_SCALE * DENSITY
    x = xs - np.floor(start)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, d, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # a greenish bronze in large soft patches, and a warmer gold between them
    colour = mix(colour, (222, 220, 124), 0.34 * step(0.20, 0.34, t) * step(0.86, 0.66, t) * noise(d * 2.4, t * 4, 8))
    colour = mix(colour, (255, 206, 88), 0.34 * step(0.18, 0.32, t) * step(0.84, 0.62, t) * noise(d * 2.0 + 5, t * 4, 9))
    # Each scale is a bright plate that darkens where it comes out from under the others, with a dark rear edge.
    # Little contrast from scale to scale, so that they do not flicker as a chequer from afar.
    dark = ramp(t, *NET)
    colour *= (1 + 0.05 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 246, 190), 0.32 * step(0.30, 0.60, u) * step(0.50, 0.20, v) * step(0.12, 0.28, t) * step(0.92, 0.70, t))
    colour = mix(colour, dark, 0.20 * step(0.34, 0.05, u))
    colour = mix(colour, dark, np.interp(t, [0.10, 0.30, 0.70], [0.62, 0.52, 0.46]) * (rim <= 1.0))
    # lateral line: one dark dot to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 1.0) & (j == 0) & (d > FIRST_SCALE + 0.06) & (d < 3.22)
    colour = mix(colour, (120, 90, 42), 0.42 * on_line * (rim > 1.6) * (rim < 3.7))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.95, 1.0, 1.03, 1.02, 0.99, 0.94, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    # the stalk darkens where the scales end on the fin
    colour = mix(colour, (150, 112, 52), 0.35 * step(3.05, 3.28, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the reddish skin at the root of the pectoral fin
    colour *= (1 - 0.38 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    root = np.hypot((d - 0.775) / 0.060, (y - 0.485) / 0.072)
    colour = mix(colour, (236, 150, 84), 0.55 * step(1.05, 0.75, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive crown, a golden cheek and gill cover, a reddish snout.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 15, block(t) * 13, 2)
    head = ramp(k + 0.35 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (222, 128, 70), 0.55 * step(0.24, 0.03, d + 0.05 * (fleck - 0.5)))     # the reddish snout
    head *= (1 + 0.09 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.470, 0.965), (0.488, 0.86), (0.488, 0.76), (0.470, 0.66), (0.432, 0.575), (0.370, 0.520), (0.290, 0.490)]
    crease, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.49, 0.52, 0.575, 0.66, 0.76, 0.86, 0.965], [0.29, 0.37, 0.432, 0.470, 0.488, 0.488, 0.470])) & (y < 0.985)
    cheek = ~behind & (d > 0.19) & (y < 0.80)
    head *= (1 + cheek * sides * (0.07 * step(0.13, 0.03, np.hypot(d - 0.375, (y - 0.65) * 1.1)) - 0.16 * step(0.042, 0.006, crease)))[..., None]
    fade = step(0.985, 0.88, y)
    head = mix(head, (255, 244, 188), 0.55 * fade * behind * sides * step(0.008, 0.022, crease) * step(0.072, 0.034, crease))
    # greenish gold and brass on the gill cover, in patches
    sheen = np.round(step(0.38, 0.72, noise(block(d) * 9, block(y) * 9, 4)) * 3) / 3
    head = mix(head, (206, 206, 122), 0.40 * fade * behind * sheen * sides)
    head = mix(head, (232, 176, 84), 0.26 * fade * behind * (1 - sheen) * sides)
    head = mix(head, (118, 88, 46), 0.66 * sides * (crease < 0.0062) * step(0.970, 0.90, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(0.460, 0.570), (0.565, 0.505), (0.680, 0.520)])
    head = mix(head, (172, 132, 72), 0.50 * (seam < 0.0056) * sides)
    # reddish skin along the free edge of the gill cover, folds of the throat
    head = mix(head, (218, 146, 82), 0.60 * (ring > GILL_RING - 0.13) * (k > 3.0) * (k < 6.7))
    head = mix(head, (142, 98, 52), 0.50 * (np.abs(ring - GILL_RING + 0.16) < 0.03) * (k > 3.0) * (k < 6.4))

    # Lips around a small, steep mouth, a fold behind them, two nostrils in front of the eye.
    front = (d < MOUTH_CORNER + 0.022) & (k > 2.0) & (k < 4.2)
    height = y - mouth(np.minimum(d, MOUTH_CORNER))
    lip = front & (height < np.interp(d, [0.03, 0.12, 0.142], [0.040, 0.026, 0.008]))
    fold = front & ~lip & (height < np.interp(d, [0.03, 0.12, 0.142], [0.050, 0.036, 0.018]))
    head = mix(head, (236, 122, 78), 0.60 * lip)
    head = mix(head, (120, 76, 42), 0.34 * fold)
    head = mix(head, (92, 44, 32), 0.85 * (d < MOUTH_CORNER + 0.012) * (height > -0.02) * (height < 0.0095) * (k > 2.0) * (k < 4.2))
    for at in (0.142, 0.166):
        head = mix(head, (52, 40, 26), 0.80 * (np.hypot((d - at) / 0.0095, (k - 2.55 + 4 * (at - 0.142)) / 0.17) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(238, 130, 84), (238, 150, 96), (240, 176, 112), (247, 208, 140), (250, 222, 158)])
    colour = mix(colour, (164, 98, 56), 0.24 * (np.abs(k - 1.62) < 0.14) * step(0.02, 0.05, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 16, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.22 * step(0.05, 0.02, d))[..., None]     # the tip looks up into the light
    return mix(colour, (110, 52, 38), 0.40 * (k < 1.10))


def paint_eye(attrs):
    """Golden with a spot of red above the pupil: not the deep red ring of the roach."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, turn = np.hypot(a, b), np.arctan2(a, b)     # `turn` is 0 above the pupil
    colour = ramp(b, [-0.95, -0.4, 0.2, 0.9], [(255, 218, 112), (255, 204, 84), (252, 178, 58), (236, 144, 44)])
    colour *= (1 + 0.10 * (paintkit.cell_random(np.floor(turn * 7), np.floor(radius * 5), 21) - 0.5))[..., None]
    colour = mix(colour, (222, 54, 24), 0.92 * step(0.85, 0.55, np.abs(turn)) * step(0.50, 0.58, radius))
    colour = mix(colour, (150, 96, 40), 0.55 * step(0.76, 0.94, radius))
    colour = np.where(((radius > 0.47) & (radius < 0.555))[..., None], (255, 226, 128), colour)
    colour = np.where((radius <= 0.47)[..., None], (13, 12, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (98, 74, 40), colour)
    colour = np.where((radius > 1.05)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], [(244, 212, 134), (220, 184, 106), (160, 128, 68), (106, 86, 50)]), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.085)[..., None], (250, 248, 238), colour)


THIN = 0.0046   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0, thickness=THIN):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def cut(m, dip=0.04):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_caudal(m):
    """Olive gold at its root, then blood-red; the upper lobe a little browner, the rear edge pale."""
    lobe = np.minimum(m.position, 1 - m.position) * (m.count - 1)       # rays from the outer edge
    colour = ramp(m.along, [0.0, 0.17, 0.38, 0.62, 0.90, 1.0], [(212, 168, 70), (250, 180, 58), (255, 116, 40), (255, 70, 30), (255, 54, 26), (244, 108, 80)])
    colour = mix(colour, (186, 78, 40), 0.38 * step(0.52, 0.85, m.position) * step(0.95, 0.6, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (255, 150, 72), 0.27 * step(0.10, 0.30, m.along), branch=0.50, first=1)
    # The front edge: straight at the root, then curving in towards the tip.
    edge = 1 - np.minimum(1, 2 * (1 - np.clip(m.along, 0, 1)))
    colour = mix(colour, (150, 66, 36), 0.55 * step(edge + 0.85, edge + 0.35, lobe) * step(1.0, 0.75, m.along))
    return colour, cut(m, 0.02) & (lobe >= edge - 1e-6)


def paint_dorsal(m):
    """Dark brown at the base and along the front, red towards the edge."""
    colour = ramp(m.along, [0.0, 0.22, 0.50, 0.88, 1.0], [(100, 76, 44), (140, 90, 48), (236, 90, 44), (255, 74, 36), (234, 104, 72)])
    colour = mix(colour, (124, 80, 46), 0.65 * step(0.24, 0.10, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (108, 66, 38), 0.36 * step(1.05, 0.5, m.along), branch=0.62, first=3)
    colour = mix(colour, (96, 66, 40), 0.55 * (m.ray < 0.0062) * (m.cell + m.across < 2.4))
    return colour, cut(m)


def paint_anal(m):
    """Blood-red from a golden base."""
    colour = ramp(m.along, [0.0, 0.16, 0.40, 0.90, 1.0], [(236, 178, 86), (252, 138, 52), (255, 72, 32), (255, 50, 24), (244, 110, 82)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (255, 150, 72), 0.34 * step(0.10, 0.30, m.along), first=2)
    colour = mix(colour, (232, 128, 66), 0.45 * (m.ray < 0.0062) * (m.cell + m.across < 2.4))
    return colour, cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.15, 0.38, 0.90, 1.0], [(230, 164, 92), (240, 120, 54), (242, 58, 28), (234, 38, 22), (232, 108, 82)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (255, 142, 76), 0.26 * step(0.10, 0.30, m.along), first=1)
    colour = np.where(((m.ray < 0.0085) & (m.cell == 0) & (m.across < 0.5))[..., None], (246, 156, 100), colour)
    # The sheet gets more light than the flank and the anal fin beside it.
    return 0.90 * colour, cut(m, 0.05)


def paint_pectoral(m):
    """Reddish orange and paler than the others, with a brown front edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(196, 134, 66), (208, 130, 64), (206, 114, 62), (196, 132, 88)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (156, 84, 44), 0.34 * (m.ray < THIN) * step(0.10, 0.25, m.along))
    colour = np.where(((m.ray < 0.0090) & (m.cell + m.across < 0.45))[..., None], (124, 82, 46), colour)
    return 0.92 * colour, cut(m, 0.03)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (136, 82, 70)), ("gills", (84, 58, 36))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    gone = skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 3)
    alpha &= ~gone
    for y in np.nonzero(gone.any(axis=1))[0]:       # and nothing of the bled border stays behind it
        end = np.nonzero(skin[y])[0].max() + 1
        alpha[y, end:end + 3] = False
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering among plants: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising calmly, one body length a second. The deep front stays steady, the wave runs through the rear half.
    swim = animkit.Clip(0.55, 12)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.5, 50), ("tail", 10.5, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 8, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 30, 0.04)
    dart.hold("anal_fin", "position", (0, 0.05, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.54 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
