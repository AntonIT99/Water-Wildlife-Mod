"""Longspine snipefish (Macroramphosus scolopax): model, texture and animations.

    python tools/species/longspine_snipefish.py            writes the three asset files
    python tools/species/longspine_snipefish.py --layout   writes a texture that shows the layout instead

An adult of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the
tip of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `h` above the tip
of the snout, which lies BASE above the ground, so that the keel of the belly comes to 0.2. The outline is
the mean of three photographs of fresh fish from the side.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "longspine_snipefish"
WIDTH, HEIGHT = 512, 128
DENSITY = 160       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 200
LENGTH = 2.08
BASE = 0.533


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. The back falls in two steps, behind the
# long spine and again at the soft dorsal fin, which stands on the slope.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.021, -0.022, 0.0215),
    (0.090, 0.016, -0.028, 0.0210),
    (0.250, 0.000, -0.050, 0.0260),
    (0.400, 0.003, -0.086, 0.0400),
    (0.480, 0.024, -0.118, 0.0560),
    (0.560, 0.050, -0.158, 0.0760),
    (0.660, 0.092, -0.217, 0.0960),
    (0.750, 0.128, -0.263, 0.1080),
    (0.870, 0.168, -0.309, 0.1170),
    (1.000, 0.190, -0.333, 0.1190),
    (1.150, 0.202, -0.330, 0.1130),
    (1.350, 0.217, -0.304, 0.0980),
    (1.470, 0.158, -0.272, 0.0850),
    (1.640, 0.112, -0.185, 0.0600),
    (1.715, 0.012, -0.140, 0.0440),
    (1.800, -0.030, -0.108, 0.0300),
    (1.860, -0.034, -0.103, 0.0200),
])
JOINTS = (1.35, 1.715, 1.86)       # body | rear | tail | caudal fin
MOUTH_CORNER = 0.09
# Cross-sections: for the five points between the middle of the back and the keel, the share of the half
# width and of the depth below the back. The flank is high and flat, the back a narrow arch, and the belly
# runs out into the hard sharp keel.
BODY_SHAPE = [(0.42, 0.030), (0.82, 0.155), (1.00, 0.480), (0.84, 0.735), (0.38, 0.915)]
TAIL_SHAPE = [(0.50, 0.050), (0.86, 0.190), (1.00, 0.450), (0.86, 0.710), (0.46, 0.910)]
# The snout is a tube with fewer sides: two points share a place, and the faces between them vanish.
TUBE_SHAPE = [(0.72, 0.150), (0.72, 0.150), (1.00, 0.500), (0.70, 0.860), (0.70, 0.860)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.003, 0.010, 0.013, 0.011, 0.005, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return BASE + OUTLINE("top", d)


def bot(d):
    return BASE + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the tiny jaws meet: it opens a little upwards."""
    return BASE + 0.004 - 0.11 * d


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep forwards on its way down,
    as the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the snout below the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.24 * (m - b), z(d)), (0, b, z(d))]


def rings():
    w, m = half_width(0), mouth(0)
    roof = (0.70 * w, m + 0.75 * (top(0) - m), z(0))
    front = np.array([(0, top(0), z(0)), roof, roof, (w, m, z(0)), (0.6 * w, m - 0.001, z(0)), (0.6 * w, m - 0.001, z(0)), (0, m - 0.001, z(0))])
    corner = section(MOUTH_CORNER, TUBE_SHAPE)
    lip, low, bottom = chin_points(MOUTH_CORNER)
    corner[3:] = lip, low, low, bottom
    gill = section([0.885, 0.885, 0.885, 0.880, 0.805, 0.715, 0.660], [(0.42, 0.028), (0.82, 0.140), (1.00, 0.460), (0.88, 0.730), (0.42, 0.920)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.003)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    middle = (top(JOINTS[2]) + bot(JOINTS[2])) / 2
    fork[:, 1] = middle + (fork[:, 1] - middle) * 0.8
    fork[:, 2] += (0.020, 0.030, 0.045, 0.055, 0.045, 0.030, 0.020)
    return [
        front,
        corner,
        section(0.25, TUBE_SHAPE),
        section(0.40, TUBE_SHAPE),
        section([0.56, 0.56, 0.56, 0.56, 0.535, 0.505, 0.480], [(0.46, 0.015), (0.90, 0.075), (1.00, 0.700), (0.74, 0.850), (0.36, 0.950)]),
        section([0.75, 0.75, 0.75, 0.745, 0.690, 0.620, 0.575], [(0.44, 0.020), (0.88, 0.110), (1.00, 0.590), (0.80, 0.790), (0.38, 0.930)]),
        gill,
        shoulder,
        section([1.02, 1.02, 1.02, 1.02, 0.98, 0.93, 0.90], BODY_SHAPE),
        section(1.18, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.47, BODY_SHAPE),
        section(1.64, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(1.80, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 13, 15
EYE = dict(d=0.655, y=BASE - 0.012, radius=0.080)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (4, 86), "jaw": (46, 100), "mouth": (70, 100), "gills": (80, 100), "spine": (320, 2),
          "dorsal_1": (320, 28), "dorsal_2": (410, 28), "caudal": (440, 70), "anal": (244, 91), "pectoral": (455, 28), "pelvic": (412, 80)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# The long spine: a thin blade with three sides, from the front of its base to its point.
SPINE_ANGLE = np.radians(39)
SPINE_ALONG = np.array([np.cos(SPINE_ANGLE), np.sin(SPINE_ANGLE)])
SPINE_FOOT = np.array([1.372, BASE + 0.205])
SPINE_LENGTH, SPINE_DEPTH, SPINE_HALF = 0.64, 0.050, 0.015
SPINE_BACK = np.array([SPINE_ALONG[1], -SPINE_ALONG[0]])  # from its front edge towards the tail


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Behind the long spine: its saw edge with a rag of membrane, then four short spines.
    root = SPINE_FOOT + 0.5 * SPINE_DEPTH * SPINE_BACK
    dorsal_1 = [(tuple(root), tuple(SPINE_FOOT + 0.60 * SPINE_ALONG))]
    for d, length, angle in ((1.440, 0.150, 47), (1.468, 0.115, 51), (1.496, 0.085, 55), (1.522, 0.055, 58)):
        a = np.radians(angle)
        dorsal_1.append(((d, top(d)), (d + length * np.sin(a), top(d) + length * np.cos(a))))

    feet = np.linspace(1.630, 1.712, 9)
    tips = [(1.705, 0.172), (1.755, 0.186), (1.790, 0.174), (1.800, 0.150), (1.800, 0.126), (1.796, 0.102), (1.790, 0.078), (1.780, 0.056), (1.768, 0.036)]
    dorsal_2 = [((d, top(d)), (p, BASE + h)) for d, (p, h) in zip(feet, tips)]

    below = [0.030, 0.052, 0.064, 0.068, 0.069, 0.068, 0.067, 0.066, 0.064, 0.062, 0.058, 0.054, 0.048]
    anal = []
    for d, length, angle in zip(np.linspace(1.425, 1.715, 13), below, np.radians(np.linspace(38, 62, 13))):
        anal.append(((d, bot(d)), (d + length * np.sin(angle), bot(d) - length * np.cos(angle))))

    # Tail fin: a small fan with a shallow notch.
    spread = np.linspace(-1, 1, 15)
    reach = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.85, 1.0], [0.190, 0.202, 0.232, 0.252, 0.236])
    angle = np.radians(36 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    middle = (top(JOINTS[2]) + bot(JOINTS[2])) / 2
    caudal = [((1.868, middle + 0.032 * t), (hub + r * np.cos(a), middle + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.4, 0.3, 0.8, 1], [0.105, 0.145, 0.185, 0.185, 0.165])
        angle = np.radians(4 + 27 * t)
        base = np.array([0.0, 0.034 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.013, -0.013, 5), [(0.066, 0.036), (0.082, 0.020), (0.084, 0.0), (0.074, -0.018), (0.058, -0.030)])]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 4], pad=0.012, embed=0.03),
        "dorsal_2": Fin(dorsal_2, [0, 2, 8], pad=0.010, embed=0.02),
        "anal": Fin(anal, [0, 2, 12], pad=0.010, embed=0.02),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.010, embed=0.05),
        "pectoral": Fin(pectoral, [0, 4, 10], pad=0.010, embed=0.025),
        "pelvic": Fin(pelvic, [0, 4], pad=0.008, embed=0.02),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.112, BASE - 0.108, z(0.925)])
PECTORAL_ALONG = unit([0.52, 0.20, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.05, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.020, BASE - 0.307, z(1.225)])
PELVIC_ALONG = unit([0.30, -0.34, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, BASE - 0.07, 0))
    body = model.bone("body", "root", (0, BASE - 0.07, z(1.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(MOUTH_CORNER), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "rear", (0, SPINE_FOOT[1] - 0.02, z(SPINE_FOOT[0])))  # the long spine stands behind the first joint
    model.bone("dorsal_fin_2", "rear", (0, top(1.64), z(1.64)))
    model.bone("anal_fin", "rear", (0, bot(1.43), z(1.43)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; the snout lies higher than the rest."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 1 and k >= WIDEST:       # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, BASE + 0.05, z(0.04)), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        corners = [0, 1, 3, 6]
        body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                 island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # On the broad flank it lies nearly level with the skin, or the light would draw a bright stripe there.
    for index, mesh, narrow, deep in ((FIRST_REAR, rear, 0.88, 0.06), (FIRST_TAIL, tail, 0.70, 0.04), (FIRST_CAUDAL, caudal, 0.70, 0.04)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, (1 + narrow) / 2, 1) + centre - (0, 0, deep), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: the underside of the very tip of the snout.
    def jaw_ring(d, scale=1.0, tongue=0.004):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0005, z(d)), *below]
    chin = Loft([jaw_ring(0.002, tongue=0.001), jaw_ring(MOUTH_CORNER + 0.001, 1.03)], DENSITY, anchor=1)  # a hair wider than the snout there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, BASE - 0.003, z(0.045)), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in chin.rings[0]], [uv + chin_corner + (1, 0) for uv in chin.flat[0]], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in range(4)], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))]
    centre, normal, _, _ = frame_of(cheek)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.015) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The long spine: two flanks and a back edge, so that it can be seen from above and behind as well.
    front = SPINE_FOOT - 0.04 * SPINE_ALONG
    point = SPINE_FOOT + SPINE_LENGTH * SPINE_ALONG
    behind = front + SPINE_DEPTH * SPINE_BACK
    at = lambda pq, x=0.0: np.array([x, pq[1], z(pq[0])])
    sx, sy = LAYOUT["spine"]
    long, deep = (SPINE_LENGTH + 0.04) * DENSITY, SPINE_DEPTH * DENSITY
    spine = model.mesh("dorsal_fin_1")
    for side in (1, -1):
        spine.add([at(front), at(point), at(behind, side * SPINE_HALF)], [(sx + 1, sy + 1), (sx + 1 + long, sy + 1), (sx + 1, sy + 1 + deep)], outward=(side, 0, 0),
                  island="spine", attrs=[(0, 0), (1, 0), (0, 1)], mirrored=side < 0)
    spine.add([at(behind, SPINE_HALF), at(behind, -SPINE_HALF), at(point)], [(sx + 1, sy + 13), (sx + 1, sy + 19), (sx + 1 + long, sy + 16)], outward=(0, *(SPINE_BACK[::-1])),
              island="spine", attrs=[(0, 1), (0, 1), (1, 1)])

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0) if name == "pectoral" else (0, -1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=1, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",),
                  tolerance=0.0135)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

RED, ORANGE = (202, 86, 66), (230, 132, 106)
SILVER_PINK, SILVER, KEEL = (255, 208, 190), (255, 220, 204), (255, 230, 217)


def back_edge(d):
    """Height above the snout at which the red of the back ends: from the snout over the eye to the middle of the tail stalk."""
    return np.interp(d, [0.0, 0.25, 0.42, 0.56, 0.75, 0.95, 1.20, 1.40, 1.60, 1.72, 1.86], [-0.010, -0.018, -0.022, 0.014, 0.050, 0.070, 0.066, 0.048, 0.008, -0.044, -0.080])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - BASE
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = lambda a, s: a // s

    # Red back, silvery pink flank, silver belly: the share of the way from the edge of the red up to the
    # back, or down to the keel.
    soft = 0.018 * (noise(d * 14, h * 22, 1) - 0.5)
    edge = back_edge(d)
    upper = np.clip((h + soft - edge) / np.maximum(OUTLINE("top", d) - edge, 0.012), -1, 1)
    lower = np.clip((edge - h - soft) / np.maximum(edge - OUTLINE("bot", d), 0.012), 0, 1)
    colour = np.where((upper > 0)[..., None], ramp(upper, [0.0, 0.18, 0.55, 1.0], [(236, 164, 134), ORANGE, (212, 102, 78), RED]),
                      ramp(lower, [0.0, 0.10, 0.28, 0.62, 0.90, 1.0], [(236, 164, 134), (244, 194, 176), SILVER_PINK, SILVER, KEEL, (240, 214, 196)]))

    # Small rough scales: fine slanting rows, strongest where red meets silver.
    row = (xs + ys // 2) // 3
    chance = paintkit.cell_random(row, ys // 2, 5)
    trunk = step(GILL_RING + 0.6, GILL_RING + 1.2, ring) * step(1.86, 1.74, d)
    colour *= (1 + trunk * (0.075 * (chance - 0.5) - 0.030 * ((xs + ys // 2) % 3 == 0)))[..., None]
    # patches of sheen that wander over the flank
    sheen = np.round(step(0.45, 0.80, noise(d * 9, h * 13 + d * 3, 7)) * 3) / 3
    colour = mix(colour, (255, 246, 238), 0.45 * trunk * sheen * (upper <= 0) * step(1.0, 0.85, lower))
    colour = mix(colour, (232, 158, 140), 0.26 * trunk * step(0.55, 0.85, noise(d * 7 + 20, h * 9, 8)) * (upper <= 0))
    # the bony plates behind the head: a ridge from the nape backwards and the slanting hind edge of the lower plate
    ridge, along = paintkit.polyline_distance(d, h, [(0.905, 0.046), (1.02, 0.036), (1.14, 0.040)])
    colour = mix(colour, (150, 78, 66), 0.34 * (ridge < 0.0040) * trunk)
    colour = mix(colour, (255, 248, 240), 0.5 * (ridge > 0.0045) * (ridge < 0.012) * (h < 0.042) * trunk)
    plate, _ = paintkit.polyline_distance(d, h, [(1.015, -0.150), (1.05, -0.215), (1.12, -0.270)])
    colour = mix(colour, (196, 148, 146), 0.42 * (plate < 0.0045) * trunk)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.20, 0.36, 0.60, 0.80, 0.92, 1.0], [0.86, 0.94, 1.03, 1.04, 1.0, 0.95, 0.97, 1.0])[..., None]
    # the hard edge of the keel, and the feet of the fins
    colour = mix(colour, (232, 176, 150), 0.55 * step(0.965, 0.985, t) * (d > 0.75) * (d < 1.42))
    colour = mix(colour, (214, 116, 76), 0.60 * step(0.93, 0.98, t) * (d > 1.42) * (d < 1.73))
    colour *= (1 - 0.22 * (t < 0.04) * (d > 1.36) * (d < 1.72))[..., None]
    colour = mix(colour, (214, 104, 74), 0.75 * step(1.80, 1.87, d))  # the stalk reddens into the tail fin
    # foot of the pectoral fin: an ochre flap with a dark edge behind it
    foot = np.hypot((d - 0.928) / 0.020, (h + 0.108) / 0.044)
    colour = mix(colour, (222, 160, 112), 0.85 * (foot < 1))
    colour = mix(colour, (150, 92, 78), 0.5 * (foot >= 1) * (foot < 1.35) * (d > 0.928))
    # shadow under the edge of the gill cover
    colour *= (1 - 0.40 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring >= GILL_RING) * (k > 1.2) * (k < 5.4))[..., None]

    head = paint_head(d, h, k, ring, t, colour, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(d, h, k, ring, t, colour, xs, ys):
    head = colour.copy()
    # The snout: reddish above, a pale line along its side, pinkish below; its tip is red.
    tube = step(0.50, 0.36, d)
    head = mix(head, ramp(t, [0.0, 0.25, 0.42, 0.52, 0.75, 1.0], [(206, 92, 62), (222, 116, 82), (232, 142, 108), (246, 200, 178), (244, 196, 176), (236, 176, 156)]), tube)
    head = mix(head, (204, 74, 54), 0.8 * step(0.10, 0.035, d))
    head *= (1 + 0.07 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # cheek and gill cover: bright silver with a hint of pink, a crease before the cover
    socket = np.hypot(d - EYE["d"], h + BASE - EYE["y"]) / EYE["radius"]
    silver = step(0.44, 0.56, d) * (h < back_edge(d) - 0.004)
    head = mix(head, (255, 236, 224), 0.50 * silver)
    head = mix(head, (240, 196, 186), 0.45 * silver * step(0.50, 0.80, noise(d * 13, h * 15, 4)))
    crease, _ = paintkit.polyline_distance(d, h, [(0.775, 0.020), (0.780, -0.060), (0.735, -0.130), (0.660, -0.172), (0.60, -0.160)])
    head = mix(head, (194, 138, 128), 0.50 * (crease < 0.0045))
    head = mix(head, (255, 250, 246), 0.45 * (crease > 0.0045) * (crease < 0.014) * (d < 0.78))
    streaks = (d > 0.79) & (h < 0.03) & (h > -0.19) & (crease > 0.01)
    head *= (1 - 0.055 * streaks * ((xs + ys // 3) % 4 == 0))[..., None]
    # rear edge of the gill cover: a dark line, the most striking mark of the head
    head = mix(head, (150, 92, 84), 0.72 * step(GILL_RING - 0.085, GILL_RING - 0.055, ring) * (k > 1.75) * (k < 5.6))
    # the eye sits in a dark reddish ring
    head = mix(head, (170, 100, 84), 0.36 * (socket < 1.18) * (k > 1.5))
    head *= (1 - 0.10 * (socket >= 1.18) * (k > 1.5) * step(1.6, 1.18, socket))[..., None]
    # nostril, and the cleft of the tiny mouth
    head = mix(head, (150, 78, 64), 0.6 * (np.hypot(d - 0.553, h - 0.012) < 0.0065))
    head = mix(head, (120, 44, 40), 0.7 * (d < MOUTH_CORNER + 0.004) * (np.abs(h + BASE - mouth(d)) < 0.0045))
    return head


def paint_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(d, [0.0, 0.04, 0.10], [(208, 80, 60), (222, 116, 92), (242, 184, 164)])
    return colour * np.interp(k, [1.0, 1.25, 1.7, 3.0], [0.80, 0.96, 1.04, 0.98])[..., None]


def paint_eye(attrs):
    """Silvery iris with a warm rim, large round pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.8, 0.0, 0.8], [(236, 214, 202), (244, 228, 214), (238, 200, 176)])
    colour = mix(colour, (222, 168, 140), 0.6 * step(0.66, 0.84, radius))
    colour = mix(colour, (252, 226, 176), 0.8 * (radius < 0.60))
    colour = np.where((radius < 0.50)[..., None], (18, 16, 24), colour)
    colour = np.where((radius > 0.88)[..., None], (136, 82, 72), colour)
    colour = np.where((np.maximum(np.abs(a + 0.018), np.abs(b - 0.018)) < 0.0078)[..., None], (250, 250, 246), colour)
    return colour, radius <= 1.0


def paint_spine(attrs):
    """Attributes: along the spine, across it from its front to its rear edge."""
    along, across = attrs[..., 0], attrs[..., 1]
    share = across / np.maximum(1 - along, 0.02)
    colour = ramp(along, [0.0, 0.15, 0.6, 1.0], [(204, 92, 62), (216, 110, 80), (236, 152, 122), (250, 214, 194)])
    colour *= np.interp(share, [0.0, 0.30, 0.45, 1.0], [0.92, 1.05, 1.03, 0.88])[..., None]
    return colour, np.ones(along.shape, bool)


def paint_dorsal_1(m, p, q):
    """The teeth of the long spine with a rag of membrane at its foot, and the short spines behind it."""
    rel = np.stack([p - SPINE_FOOT[0], q - SPINE_FOOT[1]], axis=-1)
    along, behind = rel @ SPINE_ALONG, rel @ SPINE_BACK
    edge = SPINE_DEPTH * (1 - (along + 0.04) / (SPINE_LENGTH + 0.04))  # rear edge of the blade
    tooth = 0.021 * (1 - ((along * DENSITY / 7) % 1))      # each tooth points to the tip and falls off behind it
    saw = (along > 0.16) & (along < 0.56) & (behind > edge - 0.012) & (behind < edge + 0.021 - tooth)
    rag = np.interp(along, [-0.05, 0.06, 0.18, 0.28], [0.20, 0.085, 0.026, 0.0])
    membrane = (behind > edge - 0.012) & (behind < edge + rag) & m.inside & (m.along < 0.9)
    colour = ramp(np.clip(along / 0.5, 0, 1), [0.0, 0.3, 1.0], [(214, 116, 84), (238, 172, 146), (244, 188, 164)])
    webs = m.inside & (m.cell >= 1) & (m.along <= 0.62 - 0.12 * np.sin(np.pi * m.across))
    spines = (m.ray < 0.0055) & m.inside & (m.position > 0.2)
    colour = np.where(webs[..., None], (238, 178, 152), colour)
    colour = np.where(spines[..., None], (208, 100, 70), colour)
    return colour, saw | membrane | webs | spines


def soft_fin(m, inner, outer, ray_colour, notch=0.05, slits=None, wide=0.0, thickness=0.0036):
    """A thin fin of soft rays; between `slits`, shares of its length, clear membrane lets the water show through."""
    colour = ramp(m.along, [0.0, 0.35, 1.0], [inner, tuple((np.array(inner) + outer) / 2), outer])
    colour = mix(colour, ray_colour, 0.75 * (m.ray < thickness))
    shape = m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))
    if slits:
        shape &= ~((m.along > slits[0]) & (m.along < slits[1]) & (np.abs(m.across - 0.5) < wide) & (m.gap > 0.012))
    return colour, shape | ((m.ray < thickness) & m.inside & (m.along <= 1))


FIN_PAINTERS = {
    "dorsal_2": lambda m: soft_fin(m, (222, 124, 92), (250, 214, 194), (214, 122, 90), 0.10),
    "anal": lambda m: soft_fin(m, (216, 112, 76), (246, 188, 160), (208, 104, 70), 0.12),
    "caudal": lambda m: soft_fin(m, (212, 98, 68), (246, 186, 156), (204, 96, 66), 0.07),
    "pectoral": lambda m: soft_fin(m, (226, 156, 112), (252, 222, 204), (222, 150, 122), 0.10, (0.50, 0.86), wide=0.20),
    "pelvic": lambda m: soft_fin(m, (232, 164, 134), (250, 218, 200), (220, 140, 112), 0.10),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "spine", WIDTH, HEIGHT)
    colour[mask] = paint_spine(attrs)[0][mask]
    alpha |= mask
    for name, plain in (("mouth", (120, 48, 44)), ("gills", (150, 84, 78))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal_1", *FIN_PAINTERS):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = paint_dorsal_1(fin, p, q) if name == "dorsal_1" else FIN_PAINTERS[name](fin)
        fin_alpha = fin_alpha | (np.min([paintkit.segment_distance(p, q, a, b)[0] for a, b in zip(parts[name].inner, parts[name].rays[:, 0])], axis=0) < 0.012)  # the foot in the body
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The trunk is armoured and stiff: most of the bending happens in the stalk of the tail.

def animations():
    clips = {}

    # Hovering head down, as snipefish do above the bottom, held there by sculling fins.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.8, 50), ("tail", 4.5, 100), ("caudal_fin", 6.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 17 * animkit.sine(phase, 5, l)), s * 10 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (1.5 * animkit.sine(phase, 1, 60), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 7 * animkit.sine(phase, 4, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -6 * animkit.sine(phase, 4, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (20 + 2.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 5.5, 55), ("tail", 12.0, 110), ("caudal_fin", 14.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 5 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 3))
    swim.hold("dorsal_fin_1", "rotation", (-8, 0, 0))
    clips["swim"] = swim

    # Fleeing: faster and wider, the long spine laid back, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.5, 0), ("rear", 9.0, 55), ("tail", 17.0, 110), ("caudal_fin", 20.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 27, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 12, sign * 6))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.75, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side, two bursts of beating, then a pause with a twitch.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -(BASE - 0.07) + 0.125 + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 8 * max(0.0, curl(phase))), 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    if args.layout:
        check_layout(fish)
