"""Bogue (Boops boops): model, texture and animations.

    python tools/species/bogue.py            writes the three asset files
    python tools/species/bogue.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline, eye, lateral line and the place of every fin are measured
from a living fish photographed from the side and checked against one in the hand; the breadth is that of
fish seen from above. The rays are the usual count of the species (D XIV,15; A III,15).

What tells a bogue from other seabreams gets the faces: the spindle of a body, nearly as round as a
herring's, and the huge eye. The flank leans outwards down to below its middle, because the game leaves an
upright flank in half shade, where silver turns into dull grey.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "bogue"
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit: a texel is less than half a millimetre of fish
EYE_DENSITY = 190
LENGTH = 3.2
AXIS = 0.527        # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.636, 0.552, 0.040),
    (0.05, 0.668, 0.514, 0.080),
    (0.10, 0.702, 0.468, 0.108),
    (0.17, 0.744, 0.415, 0.140),
    (0.28, 0.786, 0.350, 0.174),
    (0.40, 0.821, 0.306, 0.196),
    (0.52, 0.857, 0.270, 0.209),
    (0.64, 0.876, 0.250, 0.219),
    (0.76, 0.897, 0.231, 0.227),
    (0.99, 0.920, 0.206, 0.236),
    (1.11, 0.925, 0.200, 0.238),
    (1.34, 0.916, 0.202, 0.236),
    (1.58, 0.889, 0.220, 0.226),
    (1.81, 0.853, 0.244, 0.208),
    (2.05, 0.806, 0.284, 0.178),
    (2.28, 0.742, 0.346, 0.142),
    (2.46, 0.684, 0.398, 0.110),
    (2.64, 0.636, 0.430, 0.082),
    (2.75, 0.621, 0.434, 0.068),
    (2.82, 0.625, 0.428, 0.058),
    (2.93, 0.640, 0.414, 0.038),
])
MOUTH_CORNER = 0.10
JOINTS = (1.78, 2.44, 2.80)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.030), (0.73, 0.140), (0.85, 0.330), (1.00, 0.600), (0.94, 0.800), (0.58, 0.955)]
TAIL_SHAPE = [(0.48, 0.050), (0.76, 0.170), (0.87, 0.350), (1.00, 0.600), (0.94, 0.790), (0.62, 0.935)]
HEAD_SHAPE = [(0.46, 0.018), (0.82, 0.075), (0.91, 0.330), (1.00, 0.600), (0.92, 0.780), (0.60, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.002, 0.012, 0.019, 0.018, 0.015, 0.009, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the very tip, slanting down to its corner."""
    return 0.592 - np.asarray(d) * 0.052 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.09], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.75 * w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


GILL_SWEEP = [0.50, 0.52, 0.575, 0.655, 0.685, 0.660, 0.570, 0.44]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, HEAD_SHAPE)
    lip_end, low, throat = np.array(chin_points(MOUTH_CORNER))
    corner[WIDEST:] = lip_end, (lip_end + low) / 2, low, throat
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([0.40, 0.405, 0.42, 0.43, 0.43, 0.425, 0.405, 0.34], HEAD_SHAPE)
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: the side of the head stays flat for the eye.
    eye = section(EYE["d"], HEAD_SHAPE)
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (eye[k, 2] - corner[k, 2]) / (cheek[k, 2] - corner[k, 2])
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    end = section(2.93, TAIL_SHAPE)     # the flesh of the tail stalk runs out thin over the base of the fin
    end[:, 2] += (0.02, 0.00, -0.025, -0.045, -0.045, -0.035, -0.01, 0.02)
    tip = snout(0.0, [(0.48, 0.10), (0.84, 0.36), (0.97, 0.70)])
    tip[:4, 2] += (0.0, 0.002, 0.003, 0.002)     # the lips are the foremost part of the fish
    lip = snout(0.05, [(0.46, 0.05), (0.82, 0.24), (0.96, 0.62)])
    # the edge of the upper lip runs straight, as the lower jaw and the palate do, which leaves no gap between them
    lip[WIDEST] = tip[WIDEST] + (corner[WIDEST] - tip[WIDEST]) * (lip[WIDEST, 2] - tip[WIDEST, 2]) / (corner[WIDEST, 2] - tip[WIDEST, 2])
    return [
        tip,
        lip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(1.08, BODY_SHAPE),
        section(1.46, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.12, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.63, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.272, y=0.634, radius=0.110)
EYE_RIM = 1.07  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (424, 2), "eye": (460, 150), "jaw": (426, 150), "mouth": (426, 180), "gills": (436, 180), "cap": (426, 190), "nape": (436, 190),
          "dorsal_1": (2, 156), "dorsal_2": (162, 156), "anal": (286, 156), "pectoral": (2, 206), "pelvic": (80, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_SPINES, ANAL_SPINES = 14, 3
DORSAL_END, ANAL_START, ANAL_END = 2.44, 1.88, 2.48


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long, low dorsal fin: fourteen thin spines, then the soft rays without a notch. The first soft ray
    # ends the front part and begins the rear part, which hinges on it at the joint of the body.
    spines = [0.09, 0.140, 0.172, 0.188, 0.192, 0.190, 0.186, 0.180, 0.174, 0.168, 0.162, 0.157, 0.154, 0.152]
    soft = [0.152, 0.152, 0.150, 0.147, 0.143, 0.139, 0.135, 0.131, 0.127, 0.123, 0.120, 0.117, 0.115, 0.115, 0.117]
    dorsal_1 = lean([*np.linspace(0.86, 1.73, DORSAL_SPINES), JOINTS[0]], [*spines, soft[0]], [*np.linspace(34, 52, DORSAL_SPINES), 53])
    dorsal_2 = lean(np.linspace(JOINTS[0], DORSAL_END, 15), soft, np.linspace(53, 68, 15))
    below = [0.05, 0.085, 0.110, 0.125, 0.128, 0.126, 0.123, 0.120, 0.117, 0.114, 0.111, 0.108, 0.105, 0.103, 0.101, 0.100, 0.100, 0.102]
    anal = lean(np.linspace(ANAL_START, ANAL_END, 18), below, np.linspace(42, 66, 18), down=True)

    # Tail fin: a fan from the end of the tail stalk, deeply forked, with slender pointed lobes.
    spread = np.linspace(-1, 1, 21)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0.235, 0.270, 0.360, 0.475, 0.580, 0.640])
    angle = np.radians(39 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((2.835, AXIS + 0.098 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [0.13, 0.19, 0.27, 0.345, 0.385, 0.375])
        angle = np.radians(-6 + 12 * t)
        base = np.array([0.012 * t, 0.045 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.245, 0.052), (0.265, 0.030), (0.255, 0.008), (0.225, -0.014), (0.185, -0.032), (0.140, -0.044)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.026, -0.026, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 3, 8, 14], pad=0.012),
        "dorsal_2": Fin(dorsal_2, [0, 7, 14], pad=0.012),
        "anal": Fin(anal, [0, 3, 17], pad=0.012, embed=0.04),
        "caudal": Fin(caudal, [0, 3, 7, 10, 13, 17, 20], pad=0.012, embed=0.06),
        "pectoral": Fin(pectoral, [0, 4, 10], pad=0.012, embed=0.03),
        "pelvic": Fin(pelvic, [0, 5], pad=0.012, embed=0.035),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.216, 0.515, z(0.725)])
PECTORAL_ALONG = unit([0.27, 0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.22, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.084, 0.247, z(0.92)])
PELVIC_ALONG = unit([0.15, -0.16, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.55, 0))
    body = model.bone("body", "root", (0, 0.55, z(1.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.3)), z(1.3)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_END)) - 0.02, z(DORSAL_END)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    loft.girth[:CORNER_RING] = [loft.girth[CORNER_RING]] * CORNER_RING  # the palate is no part of the girth
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])

    def patch(name="mouth"):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step under the edge of the gill cover, in its own shadow
            mesh.add(points, patch("nape" if k < 2 else "gills"), outward=(0, 0, 1), island="nape" if k < 2 else "gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in (tip[0], tip[1], tip[2], tip[4])], [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([p * (side, 1, 1) for p in (tip[2], tip[3], tip[4])], [loft.flat[0][j] + corner + (1, 0) for j in (2, 3, 4)], outward=(side, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[4], tip[4] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[6] * flip, hinge[6]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve of fewer faces inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.085), (FIRST_TAIL, tail, 0.06), (FIRST_CAUDAL, caudal, 0.04)):
        chosen = [0, 2, 4, 5, 6, 7] if index < FIRST_CAUDAL else [0, 2, 4, 7]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (depth * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (depth * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    stump = loft.rings[FIRST_CAUDAL] + (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([stump[j] * (side, 1, 1) for j in corners], patch("cap")[:len(corners)], outward=(0, 0, 1), island="cap")

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.0015, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.016), jaw_ring(0.05), jaw_ring(MOUTH_CORNER + 0.005, 1.012)], DENSITY, anchor=0)
    chin.rings[1][0] = (chin.rings[0][0] + chin.rings[2][0]) / 2  # as straight as the upper lip
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.56, z(0.06)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings[0], chin.rings[-1]
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that side of the head looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 4), (CORNER_RING, 4))])
    normal = normal if normal[0] > 0 else -normal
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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.022) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.6, z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.15, a, 0.014)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.012)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 2, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# Silver is painted as light, slightly blue tones with wide soft bands of shine, never as neutral grey. The
# game lights the back fully and the flanks at about half, so the flanks are painted lighter than they appear.

BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.21, 0.27, 0.36, 0.50, 0.66, 0.80, 0.91, 1.00],
                 [(66, 86, 80), (78, 102, 96), (102, 130, 128), (142, 172, 176), (206, 228, 240), (226, 242, 255), (228, 243, 255),
                  (222, 243, 255), (226, 245, 255), (236, 249, 255), (246, 253, 255)])
GOLD = (250, 208, 98)
SCALE = (4.0, 5.0)  # texels: about 75 scales along the lateral line

# Runs high on the flank, parallel to the back, and only on the tail stalk down to its middle.
LATERAL_LINE = [(0.62, 0.742), (0.76, 0.745), (0.90, 0.764), (1.11, 0.774), (1.34, 0.767), (1.58, 0.743), (1.81, 0.716), (2.05, 0.676), (2.28, 0.624), (2.52, 0.578), (2.75, 0.545), (2.92, 0.532)]
# The golden lines: share of the way from the lateral line down to the belly, half width, strength.
GOLD_LINES = [(0.13, 0.0080, 0.62), (0.265, 0.0085, 0.66), (0.40, 0.0085, 0.60), (0.61, 0.0080, 0.42)]


def lateral(d):
    return np.interp(d, *np.transpose(LATERAL_LINE))


def rows_from(height, mask, d, y):
    """Distance of every texel from a line `height(d)`, measured round the body in units. A column of the
    unrolled skin is one length `d`, so the line crosses it in one row; counting rows from there keeps the
    line equally wide where the body turns away from the viewer."""
    away, rows = np.full(mask.shape, 9.0), np.arange(HEIGHT)
    for column in np.where(mask.any(axis=0))[0]:
        on = rows[mask[:, column]]
        ys = y[on, column]
        line = height(d[on, column].mean())
        if ys.min() <= line <= ys.max():
            away[:, column] = (rows + 0.5 - np.interp(-line, -ys, on + 0.5)) / DENSITY
    return away


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t, *BACK_TO_BELLY)
    # Small scales in rows along the fish, each lighter at its rear edge.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, rows - row
    chance = cell_random(column, row, 5)
    scaled = step(0.97, 0.84, t) * step(FIRST_CAUDAL + 0.7, FIRST_CAUDAL, ring)
    rim = step(0.42, 0.80, np.hypot(cx - 0.25, (cy - 0.5) * 0.95))
    shine = (cx > 0.45) * (np.abs(cy - 0.5) < 0.32)
    dark_back = step(0.24, 0.14, t)
    colour *= (1 + scaled * (0.02 - (0.095 + 0.05 * dark_back) * rim + 0.06 * (chance - 0.5)))[..., None]
    colour = mix(colour, (252, 254, 255), 0.60 * scaled * shine * step(0.19, 0.30, t) * (0.4 + 0.6 * chance))
    colour = mix(colour, (150, 186, 178), 0.26 * scaled * shine * dark_back * (0.4 + 0.6 * chance))
    # soft patches of shine: sky blue on the flank, a breath of lilac towards the tail
    colour = mix(colour, (160, 206, 250), 0.40 * step(0.24, 0.34, t) * step(0.80, 0.55, t) * step(0.35, 0.80, noise(d * 3.0, t * 4, 9)))
    colour = mix(colour, (222, 214, 255), 0.18 * step(0.55, 0.70, t) * step(0.90, 0.80, t) * step(0.9, 1.4, d))

    # the flank darkens a little towards its lower edge, so that the turn to the shaded belly goes in small steps
    colour *= np.interp(k, [3.2, 4.0, 4.001, 5.0], [1.0, 0.93, 1.0, 0.97])[..., None]

    trunk = step(GILL_RING + 1.0, GILL_RING + 1.15, ring) * step(2.62, 2.15, d)
    for share, half, strength in GOLD_LINES:
        away = rows_from(lambda at, s=share: lateral(at) + s * (bot(at) - lateral(at)), mask, d, y)
        colour = mix(colour, np.array(GOLD) * (1.04 - 0.10 * rim)[..., None], strength * trunk * step(half + 0.005, half - 0.003, np.abs(away)) * (0.8 + 0.2 * chance))
    # The lateral line: thin and dark, a glint of gold above and bright silver below it.
    away = rows_from(lateral, mask, d, y)
    trunk = step(GILL_RING + 1.0, GILL_RING + 1.04, ring) * step(FIRST_CAUDAL + 0.6, FIRST_CAUDAL, ring)
    colour = mix(colour, (190, 178, 98), 0.42 * trunk * step(0.040, 0.016, np.abs(away + 0.016)))
    colour = mix(colour, (40, 56, 62), 0.88 * trunk * (np.abs(away) < 0.0105))
    # a dusky line where each fin stands on the body
    colour *= (1 - 0.10 * step(0.024, 0.006, t) * step(0.80, 1.0, d) * (d < DORSAL_END + 0.03) - 0.10 * (t > 0.984) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]

    # the stalk runs out into the fin: it breaks up between the bases of the rays, each strip at its own length
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    strip = np.floor(y * 34)
    colour = mix(colour, CAUDAL_BASE, 0.9 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.75, ring + 0.3 * (noise(y * 42, d * 10, 23) - 0.5)))
    colour = mix(colour, CAUDAL_BASE, 0.6 * into * (((y * 34) % 1 < 0.45) | (noise(y * 42, d * 10, 23) < into)))
    SKIN_CUT[:] = (into > 0.35 + 0.60 * cell_random(strip, 0, 24)) & mask

    # shadow under the edge of the gill cover, and the small dark spot in the armpit of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.4))[..., None]
    root = np.hypot((d - 0.752) / 0.056, (y - 0.553 + 0.35 * (d - 0.752)) / 0.034)
    colour = mix(colour, (34, 44, 56), 0.90 * step(1.05, 0.80, root) * (ring > GILL_RING + 0.9))

    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


CAUDAL_BASE = (152, 168, 152)
PREOPERCLE = [(0.440, 0.700), (0.462, 0.600), (0.458, 0.500), (0.430, 0.420), (0.375, 0.372), (0.30, 0.372)]  # its edge, from the temple down and forward
HEAD_TO_THROAT = ([0.00, 0.10, 0.18, 0.26, 0.36, 0.60, 0.82, 1.00],
                  [(66, 84, 78), (80, 102, 97), (112, 138, 138), (192, 216, 228), (224, 240, 253), (228, 243, 255), (230, 246, 255), (246, 253, 255)])


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth silver plates: cheek, preopercle and gill cover, each with its own tone; dark skin on the
    crown and snout. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 18, block(t) * 14, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (112, 124, 112), 0.55 * step(0.17, 0.05, d) * step(0.42, 0.25, t))   # the snout is dusky down to the lip
    head *= (1 + 0.08 * (fleck - 0.5) + 0.035 * (cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    edge_line, _ = polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[:-1][::-1]], [p[0] for p in PREOPERCLE[:-1][::-1]])
    behind = (d > edge_d) & (y < 0.73)
    # scales on the gill cover, as large as those of the body
    plate_row = np.floor(ys / 5.0)
    plate_along = xs / 4.0 + 0.5 * (plate_row % 2)
    plate_rim = step(0.40, 0.78, np.hypot(plate_along - np.floor(plate_along) - 0.27, (ys / 5.0 - plate_row - 0.5) * 0.9))
    plate = behind & (t > 0.24) & (t < 0.86)
    head *= (1 + plate * (0.02 - 0.09 * plate_rim))[..., None]
    sheen = np.round(step(0.35, 0.80, noise(bd * 9, by * 9, 4)) * 3) / 3
    head = mix(head, (150, 200, 246), 0.42 * sheen * (t > 0.28) * (t < 0.88))
    head = mix(head, (240, 226, 176), 0.30 * plate * step(0.5, 0.9, noise(bd * 8 + 7, by * 10, 14)))
    # relief: the edge of the preopercle with its crease and a bright rim in front of it
    low = y < 0.69
    head *= (1 - 0.12 * behind * step(0.050, 0.008, edge_line))[..., None]
    head = mix(head, (122, 148, 170), 0.42 * (edge_line < 0.0060) * low)
    head = mix(head, (252, 254, 255), 0.50 * (edge_line > 0.0060) * (edge_line < 0.018) * ~behind * low * (socket > 1.2))
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (250, 253, 255), 0.5 * step(GILL_RING - 0.30, GILL_RING - 0.18, ring) * (k > 1.8) * (k < 6.6))
    head = mix(head, (92, 108, 124), 0.60 * (ring > GILL_RING - 0.07) * step(1.6, 2.4, k) * step(6.8, 5.6, k))
    # the eye sits in a shallow dusky ring
    head = mix(head, (92, 112, 122), 0.60 * (socket < 1.08))
    head *= (1 - 0.13 * (socket >= 1.08) * step(1.40, 1.08, socket))[..., None]

    # Upper jaw: a thin pale lip above the cleft of the mouth; two nostrils close before the eye.
    cleft = mouth(np.clip(d, 0, MOUTH_CORNER))
    lip = (d < 0.105) & (y < cleft + 0.030) & (y > cleft)
    head = mix(head, (226, 226, 214), 0.75 * lip)
    head = mix(head, (78, 74, 76), 0.80 * (d < 0.108) * (y < cleft + 0.0085) * (t > 0.2) * (t < 0.70))
    head = mix(head, (46, 58, 58), 0.80 * (np.hypot((d - 0.128) / 1.3, y - 0.686) < 0.0085))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [0.0, 0.35, 0.6, 1.0, 2.0], [(196, 200, 194), (204, 212, 212), (208, 226, 238), (222, 240, 252), (240, 250, 255)])
    colour *= (1 + 0.05 * (noise(d * 22, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.20 * (d < 0.02))[..., None]  # the front of the chin faces the light
    return mix(colour, (120, 110, 108), 0.40 * (k < 0.10))


def paint_eye(attrs):
    """The eye: a wide silver ring with a breath of yellow, dusky above, and a large black pupil drawn out a little
    to the front, with one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = EYE["radius"]
    radius = np.hypot(a, b) / r
    colour = ramp(b / r, [-0.9, -0.2, 0.35, 0.75, 0.95], [(255, 255, 244), (252, 251, 232), (246, 242, 208), (204, 200, 156), (140, 148, 126)])
    colour = mix(colour, (190, 212, 224), 0.40 * step(0.74, 0.86, radius) * (b < 0.5 * r))
    colour = mix(colour, (255, 253, 232), 0.9 * step(0.62, 0.56, radius))
    pupil = np.hypot(np.where(a < 0, a * 0.88, a), b) / r
    colour = np.where((pupil < 0.49)[..., None], (10, 14, 24), colour)
    colour = np.where((radius > 0.94)[..., None], (84, 98, 98), colour)
    colour = np.where((np.maximum(np.abs(a + 0.024), np.abs(b - 0.022)) < 0.0105)[..., None], (250, 253, 255), colour)
    return colour, radius <= 1.03


def paint_dorsal(m, spines):
    """Clear greyish olive membrane, cut in a little between the tips of the thin spines."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(116, 142, 134), (166, 186, 174), (196, 208, 188)])
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    ray = m.ray < 0.0050
    hard = ray & (np.where(m.across > 0.5, m.cell + 1, m.cell) < spines)
    colour = np.where(hard[..., None], (232, 238, 224), mix(colour, (126, 146, 136), 0.55 * ray))
    dip = np.where(m.cell < spines - 1, 0.12, 0.03)
    return colour, m.inside & (m.along <= 1 - dip * np.sin(np.pi * m.across)) | ray & (m.along <= 1)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(232, 242, 248), (222, 234, 240), (206, 218, 220)])
    ray = m.ray < 0.0050
    colour = np.where((ray & (m.position < (ANAL_SPINES - 0.6) / (m.count - 1)))[..., None], (250, 252, 252), mix(colour, (172, 188, 192), 0.5 * ray))
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across)) | ray


def paint_pelvic(m):
    """White. It catches more light than the anal fin, so it is painted darker to look the same."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(168, 180, 190), (164, 177, 187), (156, 170, 180)])
    ray = m.ray < 0.0045
    colour = mix(colour, (136, 150, 160), 0.5 * ray)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across)) | ray


def paint_caudal(m):
    """Greyish green with fine rays, dusky at the root and along the rear edge."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.20, 0.55, 1.0], [CAUDAL_BASE, (182, 196, 174), (204, 214, 180), (194, 200, 164)])
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    fine = (m.ray < 0.0040) | ((np.abs(m.across - 0.5) * m.gap < 0.0036) & (m.along > 0.45))
    colour = np.where(fine[..., None], colour * 0.86, colour)
    from_edge = (1 - m.along) * np.interp(outer, [0, 0.5, 1], [0.20, 0.36, 0.62])  # roughly in units
    colour = mix(colour, (98, 112, 98), 0.60 * step(0.034, 0.014, from_edge))
    colour = mix(colour, (112, 128, 114), 0.60 * (outer > 0.93))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < 0.0040)


def paint_pectoral(m):
    """Pale and clear, with slits between the rays that let the flank show through."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(196, 198, 176), (222, 224, 204), (232, 238, 226), (238, 244, 238)])
    ray = m.ray < 0.0045
    colour = mix(colour, (172, 180, 166), 0.6 * ray)
    colour = mix(colour, (124, 134, 124), 0.5 * (m.position < 0.06))
    slit = (m.along > 0.42) & (m.along < 0.92) & (m.ray > 0.0060) & (m.cell % 2 == 1)
    return colour, m.inside & (m.along <= 1 - 0.06 * (1 - np.abs(2 * m.across - 1))) & ~slit | ray


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dorsal(m, DORSAL_SPINES), "dorsal_2": lambda m: paint_dorsal(m, 0), "anal": paint_anal,
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (76, 62, 66)), ("nape", (74, 96, 90)), ("gills", (112, 126, 142)), ("cap", (138, 152, 134))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body by the given distances. Sinking both halves of the
        dorsal fin equally keeps them one fin; a bogue lays it into a groove of its back."""
        clip.hold("dorsal_fin_1", "position", (0, -back, 0))
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.4, 40)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 50), ("tail", 3.5, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 14 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 5 * animkit.sine(phase, 2, l + 60))))
    fold(idle, 0.045, 0.01)
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising in the open water at one and a half lengths a second, two beats a second: the whole rear works, in a
    # wave that grows evenly towards the tail. The dorsal fin is all but gone in its groove.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 55), ("tail", 11.0, 110), ("caudal_fin", 15.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold(swim, 0.080, 0.03)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.5, 0), ("rear", 10.0, 55), ("tail", 15.0, 110), ("caudal_fin", 20.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    fold(dart, 0.125, 0.06)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.55 + 0.238 + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.07, 0.03)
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        low, high = Loft(rings(), DENSITY).bounds()
        print("skin", high - low, "eye", EYE_SIZE)
    check_layout(fish)
