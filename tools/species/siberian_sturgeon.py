"""Siberian sturgeon (Acipenser baerii): model, texture and animations.

    python tools/species/siberian_sturgeon.py            writes the three asset files
    python tools/species/siberian_sturgeon.py --layout   writes a texture that shows the layout instead

A fish of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of whole fish from the side, breadths on photographs from above and below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "siberian_sturgeon"
WIDTH, HEIGHT = 512, 512
DENSITY = 50      # texels per unit: 720 along the fish, in two pieces
FIN_DENSITY = 44
EYE_DENSITY = 72
LENGTH = 14.4


def z(d):
    return (d - 0.5) * LENGTH


# Outline without the scutes: height of the middle of the back and of the belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0645, 0.0545, 0.0045),
    (0.010, 0.0680, 0.0490, 0.0100),
    (0.040, 0.0700, 0.0395, 0.0170),
    (0.075, 0.0780, 0.0315, 0.0255),
    (0.105, 0.0915, 0.0262, 0.0345),
    (0.135, 0.1045, 0.0225, 0.0405),
    (0.185, 0.1200, 0.0175, 0.0480),
    (0.232, 0.1335, 0.0150, 0.0530),
    (0.300, 0.1475, 0.0140, 0.0560),
    (0.370, 0.1520, 0.0140, 0.0565),
    (0.470, 0.1480, 0.0145, 0.0530),
    (0.550, 0.1385, 0.0180, 0.0470),
    (0.630, 0.1250, 0.0260, 0.0390),
    (0.700, 0.1155, 0.0350, 0.0310),
    (0.765, 0.1070, 0.0445, 0.0240),
    (0.800, 0.1040, 0.0500, 0.0205),
    (0.835, 0.1060, 0.0560, 0.0170),
    (0.875, 0.1240, 0.0800, 0.0115),
    (0.920, 0.1500, 0.1150, 0.0070),
    (0.962, 0.1760, 0.1520, 0.0040),
    (0.992, 0.1935, 0.1840, 0.0015),
])
LIFT = 0.010  # room for the tips of the anal fin below the belly
OUTLINE.columns["top"] += LIFT
OUTLINE.columns["bot"] += LIFT
JOINTS = (0.470, 0.765, 0.835)  # body | rear | tail | tail fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth. On the trunk the back, the row of scutes on each flank (point 4) and the row
# along each side of the belly (point 6) are the five corners of a pentagon. The head is flat below.
SHAPES = {
    0.000: [(0.45, 0.04), (0.78, 0.20), (0.95, 0.40), (1.00, 0.58), (0.94, 0.78), (0.66, 0.97)],
    0.040: [(0.36, 0.04), (0.66, 0.17), (0.86, 0.38), (0.97, 0.60), (1.00, 0.78), (0.80, 0.97)],
    0.105: [(0.33, 0.03), (0.60, 0.15), (0.78, 0.36), (0.93, 0.62), (1.00, 0.82), (0.82, 0.98)],
    0.185: [(0.32, 0.03), (0.63, 0.16), (0.84, 0.34), (0.98, 0.58), (1.00, 0.80), (0.76, 0.97)],
    0.300: [(0.30, 0.055), (0.64, 0.210), (0.87, 0.370), (1.00, 0.505), (0.93, 0.76), (0.64, 0.965)],
    0.550: [(0.31, 0.060), (0.66, 0.215), (0.88, 0.365), (1.00, 0.490), (0.92, 0.75), (0.62, 0.960)],
    0.765: [(0.40, 0.085), (0.75, 0.250), (0.93, 0.390), (1.00, 0.490), (0.90, 0.74), (0.56, 0.945)],
    0.875: [(0.45, 0.10), (0.80, 0.28), (0.96, 0.42), (1.00, 0.52), (0.90, 0.74), (0.55, 0.93)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
POINTS, FLANK, EDGE = 8, 4, 6  # points of a half ring; the two rows of scutes beside the one on the back


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    return np.stack([[np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)] for k in range(SHAPE.shape[1])])


# The hind edge of the gill cover, for each point of the ring: how far behind its station it lies.
COVER = (0.000, -0.008, -0.017, 0.001, 0.009, 0.006, -0.012, -0.034)


def section(d, lean=(0.0,) * POINTS, narrow=(1.0,) * POINTS):
    """Half ring across the body, in units; `lean` moves single points along the fish."""
    ring = []
    for k in range(POINTS):
        at = d + lean[k]
        fx, fy = (0.0, 0.0) if k == 0 else (0.0, 1.0) if k == POINTS - 1 else shape_at(at)[k - 1]
        ring.append((fx * narrow[k] * float(OUTLINE("w", at)) * LENGTH, float(top(at) - fy * (top(at) - bot(at))) * LENGTH, z(at)))
    ring = np.array(ring)
    if d > JOINTS[1] + 0.001:  # where the tail is thin, two points lie on their neighbours, which saves faces
        ring[2], ring[5] = ring[1], ring[6]
        ring[1] = ring[0]
    return ring


GILL = 0.232
FRONT = (0.000, 0.010, 0.040, 0.075, 0.105, 0.135, 0.185, GILL, GILL + 0.009, 0.300, 0.370, 0.470)
BACK = (0.470, 0.550, 0.630, 0.700, 0.765, 0.800, 0.835, 0.875, 0.920, 0.962, 0.992)
GILL_RING = FRONT.index(GILL)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])


def rings():
    result = [section(d) for d in STATIONS]
    result[GILL_RING] = section(GILL, COVER, (1, 1, 1.01, 1.035, 1.035, 1.02, 1.0, 1))
    result[GILL_RING + 1] = section(FRONT[GILL_RING + 1], COVER, (1, 1, 0.97, 0.90, 0.90, 0.92, 0.95, 1))
    return result


EYE = dict(d=0.1085, k=3.42, radius=0.102)
EYE_RIM = 1.30

LAYOUT = {"skin": (4, 4), "skin_back": (4, 206), "caudal": (4, 366), "pectoral": (138, 366), "dorsal": (242, 366), "anal": (360, 366), "pelvic": (428, 366),
          "mouth": (420, 206), "eye": (470, 206), "keel": (4, 500), "barbel": (420, 254), "scute": (420, 270)}


# ---------------------------------------------------------------------------------------------
# Fins, each a flat sheet given by rays between (base, tip) points.

def rays(controls, count):
    """Evenly spreads `count` rays over the rays given as controls."""
    controls = np.asarray(controls, float) * LENGTH
    at = np.linspace(0, len(controls) - 1, count)
    return np.stack([np.interp(at, np.arange(len(controls)), controls[:, c]) for c in range(4)], axis=1).reshape(count, 2, 2)


def on_back(base, tip, height):
    return base, float(top(base)), tip, float(top(tip)) + height


def under_belly(base, tip, depth):
    return base, float(bot(base)), tip, float(bot(tip)) - depth


def fins():
    dorsal = [on_back(0.657, 0.665, 0.0105), on_back(0.667, 0.697, 0.042), on_back(0.677, 0.722, 0.073), on_back(0.686, 0.743, 0.087), on_back(0.697, 0.754, 0.085),
              on_back(0.710, 0.760, 0.066), on_back(0.725, 0.766, 0.044), on_back(0.741, 0.779, 0.027), on_back(0.755, 0.798, 0.016), on_back(0.762, 0.803, 0.008)]
    anal = [under_belly(0.714, 0.724, 0.006), under_belly(0.720, 0.750, 0.033), under_belly(0.726, 0.775, 0.052), under_belly(0.733, 0.791, 0.057), under_belly(0.740, 0.798, 0.050),
            under_belly(0.747, 0.796, 0.036), under_belly(0.754, 0.790, 0.018), under_belly(0.761, 0.788, 0.006)]
    axis = lambda d, share=0.45: (d, float(bot(d) + share * (top(d) - bot(d))))
    caudal = [(*axis(0.822, 0.25), 0.845, 0.047), (*axis(0.828, 0.3), 0.872, 0.034), (*axis(0.834, 0.35), 0.903, 0.018), (*axis(0.841, 0.4), 0.915, 0.017), (*axis(0.849), 0.909, 0.040),
              (*axis(0.862), 0.903, 0.070), (*axis(0.880), 0.916, 0.099), (*axis(0.910), 0.942, 0.130), (*axis(0.945), 0.973, 0.164), (*axis(0.984), 1.000, 0.197)]
    caudal = [(d, y, tip, at + LIFT) for d, y, tip, at in caudal]
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = [(0.0, 0.000, 0.030, -0.007), (0.0, -0.004, 0.066, -0.022), (0.0, -0.008, 0.098, -0.043), (0.0, -0.012, 0.121, -0.066), (0.0, -0.016, 0.129, -0.084), (0.0, -0.020, 0.122, -0.098),
                (0.0, -0.025, 0.101, -0.106), (0.0, -0.030, 0.072, -0.105), (0.0, -0.035, 0.044, -0.096), (0.0, -0.040, 0.020, -0.080), (0.0, -0.043, 0.006, -0.064)]
    pelvic = [(0.0, 0.000, 0.014, -0.006), (0.0, -0.005, 0.036, -0.026), (0.0, -0.011, 0.053, -0.048), (0.0, -0.017, 0.056, -0.063), (0.0, -0.023, 0.044, -0.073), (0.0, -0.029, 0.024, -0.074), (0.0, -0.036, 0.006, -0.064)]
    return {"dorsal": Fin(rays(dorsal, 28), (0, 8, 14, 20, 27), pad=0.05, embed=0.14), "anal": Fin(rays(anal, 22), (0, 6, 9, 12, 16, 21), pad=0.03, embed=0.14),
            "caudal": Fin(rays(caudal, 37), (0, 8, 12, 16, 20, 28, 36), pad=0.02, embed=0.10), "pectoral": Fin(rays(pectoral, 31), (0, 9, 16, 22, 30), pad=0.05, embed=0.20),
            "pelvic": Fin(rays(pelvic, 19), (0, 7, 12, 18), pad=0.05, embed=0.20)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(out, ahead) * np.sign(np.cross(out, ahead)[1])


PECTORAL = paired(0.252, 0.0400, 0.0275 + LIFT, 9.0, 5.0)
PELVIC = paired(0.588, 0.0260, 0.0250 + LIFT, 24.0, 3.0)
ARCH = {"pectoral": 0.13, "pelvic": 0.0}  # how far the middle of the fin is raised over the straight line, in units


def paired_quads(fin, frame, arch, rows):
    """The sheet of a paired fin, vaulted a little: yields (points, (p, q) of the corners)."""
    origin, out, ahead, normal = frame
    wide = fin.high[0]
    place = lambda p, q: origin + p * out + q * ahead + normal * arch * 4 * np.clip(p / wide, 0, 1) * (1 - np.clip(p / wide, 0, 1))
    for quad in fin.quads():
        a, b, c, d = (np.asarray(v) for v in quad)  # base, base, tip, tip
        for low, high in zip(rows, rows[1:]):
            flat = [a + low * (d - a), b + low * (c - b), b + high * (c - b), a + high * (d - a)]
            yield [place(*pq) for pq in flat], flat


# ---------------------------------------------------------------------------------------------
# Scutes of the back: (front end, hind end, height), each hooked backwards.
BACK_SCUTES = 14
SCUTES_FROM, SCUTES_TO = 0.228, 0.653


def back_scutes():
    ends = np.linspace(SCUTES_FROM, SCUTES_TO, BACK_SCUTES + 1)
    height = np.interp(ends[:-1], [0.228, 0.29, 0.42, 0.62], [0.0070, 0.0118, 0.0105, 0.0065])
    return [(a, b, h) for a, b, h in zip(ends, ends[1:], height)]


def back_at(d, x):
    """Height of the back at a breadth, both as shares of the length."""
    ring = section(d) / LENGTH
    return float(np.interp(x, ring[:FLANK, 0], ring[:FLANK, 1]))


SCUTE_BOX = (34, 22)  # texels one scute fills: along the fish, and from its keel down to its foot


def scute_corners(a, b, high):
    """Front end, foot, hind end and point of the hook, with their places on the texture."""
    wide, middle, hook = 0.0140 * (0.6 + 0.4 * high / 0.0118), a + 0.55 * (b - a), a + 0.88 * (b - a)
    x0, y0 = LAYOUT["scute"]
    w, h = SCUTE_BOX
    points = [(0, top(a) + 0.0006, a), (wide, back_at(middle, wide) + 0.0004, middle), (0, top(b) + 0.0006, b), (0, top(hook) + high, hook)]
    shares = [(0.0, 0.55), (0.55, 1.0), (1.0, 0.55), (0.88, 0.0)]
    return [np.array([x * LENGTH, y * LENGTH, z(d)]) for x, y, d in points], [(x0 + u * w, y0 + v * h) for u, v in shares], shares


BARBELS = ((0.0072, 0.0660), (0.0172, 0.0690))  # x and d of the feet; the same on the other side
MOUTH = dict(d=0.1370, half_length=0.0140, half_width=0.0245, low=0.0060)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 1.26, 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, float(bot(MOUTH["d"])) * LENGTH, z(MOUTH["d"])))
    barbels = model.bone("barbels", "body", (0, float(bot(0.068)) * LENGTH, z(0.068)))
    parts = fins()
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.662)) * LENGTH, z(0.662)))
    model.bone("anal_fin", "rear", (0, float(bot(0.725)) * LENGTH, z(0.725)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft(rings(), DENSITY, anchor=FLANK)
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in loft.rings[i:i + 2]]), np.mean([p[2] for p in points]))
        mesh = meshes[sum(i >= first for first in joints[1:])]
        if i == GILL_RING and 2 <= k <= 5:  # the step down behind the gill cover looks backwards, not outwards
            mesh.add(points, [uv + corner for uv in flat], outward=(side * 0.3, 0, 1), island="skin", attrs=attrs, mirrored=side < 0)
        else:
            skin(mesh, points, flat, attrs, side, inside)

    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]  # front of the snout
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, girth[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 2, 4, 6, 7]
        ring = loft.rings[index][chosen]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=chosen.index(FLANK))
        painted = loft.flat[index][chosen]
        sleeve.flat = [painted + (DENSITY * reach, 0), painted]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: low six-sided domes on the side of the head.
    a, b = loft.rings[4], loft.rings[5]
    centre, normal, _, _ = frame_of([a[3], b[3], b[4], a[4]])
    normal = normal if normal[0] > 0 else -normal
    share = (EYE["d"] - FRONT[4]) / (FRONT[5] - FRONT[4])
    line = a * (1 - share) + b * share
    spot = line[3] + (EYE["k"] - 3) * (line[4] - line[3])
    along = unit(np.array([0, 0.08, 1.0]) - normal * np.dot(normal, [0, 0.08, 1.0]))
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = EYE["radius"] * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        p, q = reach * share * np.cos(angle), reach * share * np.sin(angle)
        return spot + p * along + q * up + height * normal, eye_centre + EYE_DENSITY * np.array([p, -q]), (p, q)

    angles = np.radians(np.arange(6) * 60 + 30)
    outer, inner = [eye_point(1.12, a, -0.012) for a in angles], [eye_point(0.74, a, 0.050) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The mouth: a short, soft tube under the head, which can be pushed out.
    def lip(j, wide, low):
        angle = np.radians(60 * j)
        x, d = wide * MOUTH["half_width"] * np.cos(angle), MOUTH["d"] + wide * MOUTH["half_length"] * np.sin(angle)
        u, v = LAYOUT["mouth"]
        return (np.array([x, float(bot(d)) + low, z(d) / LENGTH]) * LENGTH,
                (u + (x / MOUTH["half_width"] / 1.18 + 1) * 23, v + ((d - MOUTH["d"]) / MOUTH["half_length"] / 1.18 + 1) * 20 + 1), (x, d))
    foot, rim = [lip(j, 1.18, 0.0035) for j in range(6)], [lip(j, 0.86, -MOUTH["low"]) for j in range(6)]
    for face in [[foot[j], foot[(j + 1) % 6], rim[(j + 1) % 6], rim[j]] for j in range(6)] + [[rim[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]:
        jaw.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.055 * LENGTH, z(MOUTH["d"])), island="mouth", attrs=[a for _, _, a in face])

    # Barbels: thin three-sided tubes with one bend, running out in a point.
    for index, (x, d) in enumerate(BARBELS):
        foot_y = float(bot(d))
        line = [np.array(p) * LENGTH for p in ((x, foot_y + 0.004, d - 0.5), (x * 1.16, foot_y - 0.0165, d - 0.5 + 0.0045), (x * 1.30, 0.0030 + LIFT * 0.6 + 0.003 * index, d - 0.5 + 0.0190))]
        around = [np.array([np.cos(a), 0.0, np.sin(a)]) for a in np.radians((90, 210, 330))]
        rows = [[line[0] + 0.050 * v for v in around], [line[1] + 0.036 * v for v in around]]
        u0, v0 = LAYOUT["barbel"]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for j in range(3):
                n = (j + 1) % 3
                v, w = v0 + 1 + 3 * j, v0 + 4 + 3 * j
                painted = side < 0 or index > 0
                barbels.add([p * flip for p in (rows[0][j], rows[0][n], rows[1][n], rows[1][j])], [(u0, v), (u0, w), (u0 + 16, w), (u0 + 16, v)], inside=(line[0] + line[1]) / 2 * flip,
                            island="barbel", attrs=[(0.0,), (0.0,), (0.5,), (0.5,)], mirrored=painted)
                barbels.add([p * flip for p in (rows[1][j], rows[1][n], line[2])], [(u0 + 16, v), (u0 + 16, w), (u0 + 34, (v + w) / 2)], inside=(line[1] + line[2]) / 2 * flip,
                            island="barbel", attrs=[(0.5,), (0.5,), (1.0,)], mirrored=painted)

    # Scutes on the back. From afar two plain faces each keep the saw in the outline.
    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=[eye_point(1.05, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "barbels"), tolerance=FAR_TOLERANCE)
    for index, (a, b, high) in enumerate(back_scutes()):
        (front, side_, hind, hook), uvs, shares = scute_corners(a, b, high)
        bone = "body" if (a + b) / 2 < JOINTS[0] else "rear"
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for corners in ((0, 1, 3), (3, 1, 2)):
                points = (front, side_, hind, hook)
                model.mesh(bone).add([points[j] * flip for j in corners], [uvs[j] for j in corners], outward=(side, 0.6, 0), island="scute",
                                     attrs=[shares[j] for j in corners], mirrored=side < 0 or index > 0)
            foot = np.array([0.55 * side_[0], -0.010 * LENGTH, 0])
            model.far[bone].add([p * flip for p in (front + foot, hind + foot, hook)], [uvs[0], uvs[2], uvs[3]], outward=(side, 0.6, 0), island="scute", mirrored=True)

    # A narrow jagged sheet along each flank: the hooks of the scutes there, seen from above and in front.
    u0, v0 = LAYOUT["keel"]
    first = GILL_RING + 1
    for i in range(first, FIRST_CAUDAL):
        if i == SPLIT - 1:
            continue
        a, b = loft.rings[i][FLANK], loft.rings[i + 1][FLANK]
        da, db = a[2] / LENGTH + 0.5, b[2] / LENGTH + 0.5
        u = [u0 + (d - 0.24) * LENGTH * 50 for d in (da, db)]
        wide = [KEEL * np.interp(d, [0.24, 0.27, 0.70, 0.84], [0.5, 1, 0.8, 0.5]) for d in (da, db)]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            points = [a - (0.02, 0, 0), b - (0.02, 0, 0), b + (wide[1], 0, 0), a + (wide[0], 0, 0)]
            meshes[sum(i >= f for f in joints[1:])].add([p * flip for p in points], [(u[0], v0), (u[1], v0), (u[1], v0 + 7), (u[0], v0 + 7)], outward=(0, 1, 0), island="keel",
                                                        attrs=[(da, 0), (db, 0), (db, 1), (da, 1)], mirrored=side < 0)

    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=FIN_DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    parts["caudal"].add_to(model.far["caudal_fin"], corner=LAYOUT["caudal"], island="caudal", mirrored=True, **midline)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        rows = (0, 0.5, 1) if ARCH[name] else (0, 1)
        for side in (1, -1):
            bone, flip = f"{name}_{'right' if side > 0 else 'left'}", np.array([side, 1, 1])
            for far in (False, True) if ARCH[name] else (False,):
                mesh = model.far.setdefault(bone, Mesh()) if far else model.mesh(bone)
                for points, flat in paired_quads(parts[name], frame, 0 if far else ARCH[name], (0, 1) if far else rows):
                    mesh.add([p * flip for p in points], [parts[name].pixel(pq, FIN_DENSITY, LAYOUT[name]) for pq in flat], outward=(0, 1, 0), island=name,
                             attrs=[tuple(pq) for pq in flat], mirrored=far or side < 0)
    return model, parts


KEEL = 0.06  # breadth of the jagged sheet along the flank, in units
FAR_TOLERANCE = 0.0063

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_COLOUR = (62, 56, 50)
SCUTE_LIGHT, SCUTE_MID, SCUTE_DARK = (196, 184, 158), (146, 134, 113), (40, 36, 33)
BELLY = (236, 230, 212)
FLANK_SCUTES, EDGE_SCUTES = 42, 13
FLANK_FROM, FLANK_TO = 0.250, 0.838
EDGE_FROM, EDGE_TO = 0.292, 0.575
WAYS = np.array([np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) for ring in rings()])  # from the middle of the back round to each point, in units


def paint_scute_row(colour, d, down, first, last, count, high, light, shade, strength, tail=0.16):
    """A row of keeled plates along the body. `down` is the way below the middle of the row, in units."""
    place = (d - first) / (last - first) * count
    here = (place > 0) & (place < count)
    phase = place - np.floor(place)
    chance = paintkit.cell_random(np.floor(place), count, 61)
    # its wings reach furthest up and down in front, its keel runs out behind in a hook over the next one
    half = high * (0.90 + 0.20 * chance) * np.interp(phase, [0.0, 0.18, 0.36, 0.72, 1.0], [tail + 0.04, 0.92, 1.0, 0.18 + tail, tail])
    inside = here & (np.abs(down) < half)
    rim = here & ~inside & (np.abs(down) < half + 0.030)
    under = here & ~inside & (down > 0) & (down < half + 0.050)
    colour = paintkit.mix(colour, shade, strength * (0.42 * rim + 0.30 * under))
    plate = paintkit.ramp(np.abs(down) / np.maximum(half, 1e-6), [0.0, 0.22, 0.5, 1.0], [light, light, SCUTE_MID, np.multiply(SCUTE_MID, 0.86)])
    plate = plate * (np.interp(phase, [0.0, 0.25, 0.75, 1.0], [0.82, 0.98, 1.03, 1.05]) * (0.93 + 0.14 * chance))[..., None]
    return paintkit.mix(colour, plate, strength * inside)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    station = np.arange(len(WAYS))
    way = t * np.interp(ring, station, WAYS[:, -1])
    flank, edge = np.interp(ring, station, WAYS[:, FLANK]), np.interp(ring, station, WAYS[:, EDGE])
    along = d * LENGTH

    # Back to belly, measured by the corners of the pentagon, so that the borders follow them.
    colour = paintkit.ramp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 4.9, 5.55, 6.0, 7.0],
                           [(48, 44, 40), (57, 52, 46), (70, 63, 55), (84, 76, 65), (104, 95, 81), (150, 138, 118), (204, 193, 170), (228, 220, 200), BELLY])
    dark = paintkit.step(5.8, 4.2, k)
    colour *= (1 + dark * (0.16 * (paintkit.noise(along * 1.3, way * 1.6, 1) - 0.5) + 0.09 * (paintkit.noise(along * 5, way * 5, 2) - 0.5)))[..., None]
    # Form: a soft sheen high on the back, shadow below the row of the flank.
    colour *= np.interp(k, [0.0, 0.7, 1.7, 2.6, 3.6, 4.3, 5.3, 6.0, 7.0], [0.90, 0.98, 1.09, 1.07, 0.98, 0.95, 0.94, 0.99, 1.0])[..., None]
    # the tail has no white underside
    colour = paintkit.mix(colour, (104, 94, 80), 0.85 * paintkit.step(0.72, 0.84, d) * paintkit.step(4.0, 6.0, k))

    # Small star-shaped plates in the bare skin between the rows: faint paler specks of a few texels, in clusters.
    trunk = (ring > GILL_RING + 1) & (d < 0.86)
    for size, seed, strength in ((0.155, 21, 0.15), (0.105, 22, 0.09)):
        row = np.floor(way / size)
        shifted = along / size + 0.5 * (row % 2)
        column = np.floor(shifted)
        at_x = shifted - column - 0.5 + 0.44 * (paintkit.cell_random(column, row, seed) - 0.5)
        at_y = way / size - row - 0.5 + 0.44 * (paintkit.cell_random(column, row, seed + 7) - 0.5)
        a, b = np.abs(at_x) * size * DENSITY, np.abs(at_y) * size * DENSITY  # texels from its middle
        star = ((a < 0.6) & (b < 1.6)) | ((b < 0.6) & (a < 1.6))
        chance = paintkit.cell_random(column, row, seed + 13) > 0.38
        colour = paintkit.mix(colour, (188, 176, 150), strength * star * chance * trunk * paintkit.step(5.6, 4.6, k))

    # The rows of scutes.
    down = way - flank
    size = np.interp(d, [0.25, 0.29, 0.55, 0.84], [0.080, 0.135, 0.118, 0.062])
    colour = paintkit.mix(colour, SCUTE_DARK, 0.30 * trunk * (d < 0.838) * (d > 0.25) * paintkit.step(0.26, 0.10, np.abs(down) * 0.125 / size))
    colour = paint_scute_row(colour, d, down, FLANK_FROM, FLANK_TO, FLANK_SCUTES, size, SCUTE_LIGHT, SCUTE_DARK, 1.0)
    colour = paint_scute_row(colour, d, way - edge, EDGE_FROM, EDGE_TO, EDGE_SCUTES, 0.110, (238, 231, 212), (160, 146, 124), 0.80, tail=0.0)
    # the skin beside the scutes of the back lies in their shadow
    saw = (d > SCUTES_FROM) & (d < SCUTES_TO)
    colour *= (1 - 0.24 * saw * paintkit.step(0.34, 0.20, way))[..., None]
    colour *= (1 - 0.18 * ((d > 0.66) & (d < 0.768)) * paintkit.step(0.14, 0.03, way))[..., None]

    # Upper lobe of the tail: small ridged scales in a row along its upper edge.
    lobe = d > 0.84
    colour = paintkit.mix(colour, (134, 122, 102), 0.65 * lobe * (way < 0.09) * ((along * 9 + way * 5) % 1 < 0.55))

    head = paint_head(colour, d, x, y, k, ring, way, along)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)

    # Behind the gill cover: the dark slit, then the shadow it throws.
    slit = (ring > GILL_RING) & (ring < GILL_RING + 1) & (k > 1.9) & (k < 6.2)
    colour = np.where(slit[..., None], paintkit.ramp(k, [1.9, 4.0, 6.2], [(22, 19, 19), (54, 28, 27), (150, 128, 112)]), colour)
    colour *= (1 - 0.32 * paintkit.step(GILL_RING + 1.34, GILL_RING + 1.0, ring) * (ring >= GILL_RING + 1) * paintkit.step(1.7, 2.3, k) * paintkit.step(6.2, 5.0, k))[..., None]
    # shoulder girdle: a pale bony plate behind the slit, from which the pectoral fin grows
    girdle = paintkit.step(GILL_RING + 1.62, GILL_RING + 1.40, ring) * (ring >= GILL_RING + 1.02) * paintkit.step(4.3, 4.8, k) * paintkit.step(6.1, 5.3, k)
    return paintkit.mix(colour, (150, 140, 122), 0.40 * girdle)


def paint_head(colour, d, x, y, k, ring, way, along):
    """The head is covered by bones: a shield above, the gill cover at the side, and a flat pale underside."""
    colour = paintkit.ramp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.6, 6.0, 7.0],
                           [(54, 50, 45), (60, 55, 49), (74, 67, 59), (88, 80, 69), (108, 99, 85), (150, 138, 119), (206, 195, 174), (228, 219, 199), (236, 228, 210)])
    colour *= (1 + paintkit.step(6, 5, k) * (0.15 * (paintkit.noise(along * 2.2, way * 2.6, 4) - 0.5) + 0.09 * (paintkit.noise(along * 8, way * 8, 5) - 0.5)))[..., None]
    colour *= np.interp(k, [0, 0.8, 1.7, 2.6, 3.6, 4.6, 5.6, 7], [0.94, 1.0, 1.10, 1.03, 0.98, 1.0, 0.97, 1.0])[..., None]
    # worn, pale tip of the snout, darker bridge behind it
    colour = paintkit.mix(colour, (176, 164, 144), 0.55 * paintkit.step(0.018, 0.004, d))
    # the seams between the bones of the skull, fine and pale, as fans of the bones
    for line in (((0.050, 1.00), (0.100, 1.25), (0.150, 1.60), (0.200, 1.95)), ((0.150, 1.60), (0.180, 0.90), (0.228, 0.55)), ((0.112, 0.0), (0.150, 0.55), (0.180, 0.90))):
        off, _ = paintkit.polyline_distance(d * 14.4, k * 0.35, [(a * 14.4, b * 0.35) for a, b in line])
        colour = paintkit.mix(colour, (130, 120, 103), 0.32 * (off < 0.022))
        colour = paintkit.mix(colour, (44, 40, 37), 0.22 * (off >= 0.022) * (off < 0.055))
    # sensory pores, dark dots along the side of the snout and below the eye
    size = 0.088
    row, column = np.floor(way / size), np.floor(along / size)
    a = (along / size - column - 0.5 + 0.5 * (paintkit.cell_random(column, row, 51) - 0.5)) * size * DENSITY
    b = (way / size - row - 0.5 + 0.5 * (paintkit.cell_random(column, row, 52) - 0.5)) * size * DENSITY
    pores = (np.maximum(np.abs(a), np.abs(b)) < 0.95) & (paintkit.cell_random(column, row, 53) > 0.35)
    zone = paintkit.step(0.012, 0.030, d) * paintkit.step(0.150, 0.125, d) * paintkit.step(3.9, 4.6, k) * paintkit.step(6.5, 5.9, k)
    colour = paintkit.mix(colour, (58, 50, 45), 0.62 * pores * zone)

    # Gill cover: one large rounded plate, its front edge behind the cheek.
    cover_front = np.interp(k, [2.0, 3.0, 4.0, 5.0, 6.0], [0.186, 0.166, 0.160, 0.163, 0.176])
    plate = (k > 2.05) & (k < 5.9) & (d > cover_front)
    behind = (d - cover_front) / 0.070
    colour = paintkit.mix(colour, (128, 117, 100), 0.36 * plate * np.clip(1 - np.hypot(behind - 0.45, (k - 3.7) / 2.4) / 0.62, 0, 1))
    colour *= (1 - 0.34 * plate * paintkit.step(0.09, 0.0, behind))[..., None]
    colour = paintkit.mix(colour, (150, 138, 118), 0.40 * (k > 2.05) * (k < 5.9) * (d < cover_front) * (d > cover_front - 0.0035))
    colour *= (1 - 0.30 * paintkit.step(0.10, 0.02, np.abs(k - 2.05)) * (d > 0.186))[..., None]
    furrow = np.abs((behind * 2.2 + (k - 3.7) * 0.75) % 1 - 0.5)
    colour *= (1 - 0.07 * plate * (behind > 0.35) * (furrow < 0.16))[..., None]
    colour = paintkit.mix(colour, (164, 152, 132), 0.50 * plate * (ring > GILL_RING - 0.085))

    # Two nostrils in front of the eye, the lower one much larger.
    centre = EYE["k"]
    for at, high, long, tall in ((0.0905, centre - 0.52, 0.0040, 0.17), (0.0920, centre + 0.24, 0.0050, 0.30)):
        hole = np.hypot((d - at + 0.006 * (k - high)) / long, (k - high) / tall)
        colour = paintkit.mix(colour, (138, 126, 108), 0.55 * (hole < 1.45))
        colour = np.where((hole < 1.0)[..., None], (24, 21, 21), colour)
    socket = np.hypot((d - EYE["d"]) * LENGTH, (k - centre) * 0.27) / EYE["radius"]
    colour = paintkit.mix(colour, (150, 138, 118), 0.40 * (socket < 1.75))
    colour *= (1 - 0.20 * (socket < 1.45))[..., None]
    # soft shadow round the foot of the mouth
    rim = np.hypot(x / MOUTH["half_width"], (d - MOUTH["d"]) / MOUTH["half_length"])
    return paintkit.mix(colour, (150, 118, 104), 0.55 * paintkit.step(1.50, 1.10, rim) * (k > 5))


def paint_mouth(attrs):
    """Pale, soft lips round a dark slit across; the lower lip is split in the middle."""
    x, d = attrs[..., 0] / MOUTH["half_width"], (attrs[..., 1] - MOUTH["d"]) / MOUTH["half_length"]
    reach = np.hypot(x, d)
    colour = paintkit.ramp(reach, [0.0, 0.55, 0.85, 1.18], [(204, 170, 152), (222, 194, 174), (206, 178, 158), (188, 164, 144)])
    lobes = (d > 0.10) & (np.abs(x) > 0.10) & (reach < 0.84)
    colour = paintkit.mix(colour, (158, 138, 126), 0.65 * lobes)
    slit = (np.abs(d + 0.16 - 0.10 * x * x) < 0.17) & (np.abs(x) < 0.66)
    colour = np.where(slit[..., None], (62, 32, 34), colour)
    cleft = (np.abs(x) < 0.07) & (d > 0.02) & (d < 0.70)
    return paintkit.mix(colour, (96, 60, 56), 0.75 * cleft)


def paint_eye(attrs):
    """Small, with a round pupil in a brassy ring and a dark lid."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-1, 0, 1], [(166, 142, 100), (146, 122, 84), (108, 90, 65)])
    colour = np.where((radius < 0.54)[..., None], (13, 12, 15), colour)
    colour = np.where((radius > 0.86)[..., None], (40, 35, 32), colour)
    colour = np.where((radius > 1.10)[..., None], (122, 111, 95), colour)
    return np.where((np.maximum(np.abs(a + 0.034), np.abs(b - 0.036)) < 0.0145)[..., None], (232, 232, 224), colour)


def paint_scute(attrs):
    """A plate of the back: bony ridges running up to a pale keel and hook, dark foot."""
    u, v = attrs[..., 0], attrs[..., 1]
    keel = np.interp(u, [0, 0.88, 1.0], [0.55, 0.0, 0.55])
    below = np.clip((v - keel) / np.maximum(1.0 - keel, 1e-6), 0, 1)
    colour = paintkit.ramp(below, [0.0, 0.16, 0.45, 1.0], [(190, 179, 155), (134, 124, 106), (92, 85, 74), (60, 55, 49)])
    colour *= np.where(u > 0.88, 0.70, 1.0)[..., None]  # the steep hind side
    ridge = np.abs(((u - 0.88) / (0.25 + v) * 5.0) % 1 - 0.5) < 0.16
    colour *= (1 - 0.13 * ridge * (below > 0.2))[..., None]
    return paintkit.mix(colour, SCUTE_DARK, 0.45 * (below > 0.88))


def paint_keel(attrs):
    d, out = attrs[..., 0], attrs[..., 1]
    phase = ((d - FLANK_FROM) / (FLANK_TO - FLANK_FROM) * FLANK_SCUTES) % 1
    tooth = np.interp(phase, [0.0, 0.25, 0.86, 1.0], [0.10, 0.45, 1.0, 0.10])
    colour = paintkit.ramp(out, [0, 1], [(150, 138, 116), (198, 187, 162)])
    return colour, (out < tooth) & (d > FLANK_FROM) & (d < FLANK_TO)


FIN_COLOURS = {  # foot, middle, edge
    "pectoral": [(100, 91, 79), (112, 103, 90), (96, 88, 78)],
    "pelvic": [(122, 111, 96), (118, 108, 94), (100, 92, 81)],
    "dorsal": [(80, 73, 64), (96, 88, 77), (84, 77, 68)],
    "anal": [(118, 108, 92), (112, 102, 88), (94, 86, 75)],
    "caudal": [(92, 84, 73), (100, 91, 79), (84, 77, 68)],
}


class RayMap:
    """Places on a fin as `paintkit.FinMap` tells them, but by the distances from the edges of each cell. Where
    the first rays are short and lean far back, solving for the place has two answers and takes the wrong one."""

    def __init__(self, p, q, rays):
        self.cell, self.across, self.along = np.full(p.shape, -1), np.zeros(p.shape), np.zeros(p.shape)
        self.ray = np.full(p.shape, np.inf)

        def within(corners):
            side = [(b - a)[0] * (q - a[1]) - (b - a)[1] * (p - a[0]) for a, b in zip(corners, np.roll(corners, -1, axis=0))]
            return np.all(np.array(side) >= -1e-9, axis=0) | np.all(np.array(side) <= 1e-9, axis=0)
        away = lambda a, b: paintkit.segment_distance(p, q, a, b)[0]
        for i, ((a, d), (b, c)) in enumerate(zip(rays, rays[1:])):
            here = within(np.array([a, b, c])) | within(np.array([a, c, d]))
            foot, tip, near, next_ = away(a, b), away(c, d), away(a, d), away(b, c)
            self.along[here], self.across[here] = (foot / (foot + tip + 1e-9))[here], (near / (near + next_ + 1e-9))[here]
            self.cell[here] = i
            sunk = within(np.array([a, b, b - 0.3 * unit(c - b)])) | within(np.array([a, b - 0.3 * unit(c - b), a - 0.3 * unit(d - a)]))  # what stands in the body
            self.cell[sunk & (self.cell < 0)] = i
        for base, tip in rays:
            self.ray = np.minimum(self.ray, away(base, tip))
        self.inside = self.cell >= 0
        self.position = (self.cell + self.across) / (len(rays) - 1)  # 0 at the first ray, 1 at the last


def paint_fin(name, m, p, q):
    colour = paintkit.ramp(m.along, [0.0, 0.45, 1.0], FIN_COLOURS[name])
    colour *= (1 + 0.14 * (paintkit.noise(p * 2.0, q * 2.0, 31) - 0.5) + 0.07 * (paintkit.noise(p * 9, q * 9, 32) - 0.5))[..., None]
    near = np.where(m.across < 0.5, m.cell, m.cell + 1)  # every second ray, or they would flicker from afar
    line = (m.ray < 0.0125) & (m.along > 0.12) & (near % 2 == 0)
    colour = paintkit.mix(colour, (150, 140, 121), 0.30 * line * np.interp(m.along, [0.12, 0.4, 1.0], [0.2, 1.0, 0.7]))
    colour *= (1 - 0.16 * paintkit.step(0.16, 0.0, m.along))[..., None]
    # the leading edge is stiff and pale, the hem behind a little paler than the fin
    front = m.position < {"pectoral": 0.075, "pelvic": 0.10, "dorsal": 0.09, "anal": 0.11, "caudal": 0.05}[name]
    colour = paintkit.mix(colour, (178, 168, 146), (0.62 if name in ("pectoral", "pelvic") else 0.40) * front)
    colour = paintkit.mix(colour, (164, 154, 134), 0.45 * paintkit.step(0.90, 0.97, m.along) * ~front)
    if name in ("pectoral", "pelvic"):  # fleshy root
        colour = paintkit.mix(colour, (124, 114, 99), 0.6 * paintkit.step(0.20, 0.10, m.along))
    return colour, m.inside


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", paint_skin)
    show("mouth", paint_mouth)
    show("eye", paint_eye)
    show("scute", paint_scute)
    show("barbel", lambda attrs: paintkit.ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(158, 146, 126), (112, 101, 87), (84, 75, 66)]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)

    def cut(island, painted):
        mask, _ = paintkit.bake(faces, island, WIDTH, HEIGHT)
        picture, shape = painted
        spread, _ = paintkit.bleed(np.where(shape[..., None], picture, 0), shape & mask, 2)
        colour[mask], alpha[mask] = spread[mask], shape[mask]
    cut("keel", paint_keel(paintkit.bake(faces, "keel", WIDTH, HEIGHT)[1]))
    for name in FIN_COLOURS:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        box = np.ix_(mask.any(axis=1), mask.any(axis=0))
        p, q = attrs[..., 0][box], attrs[..., 1][box]
        picture, shape = np.zeros_like(colour), np.zeros_like(alpha)
        picture[box], shape[box] = paint_fin(name, RayMap(p, q, parts[name].rays), p, q)
        cut(name, (picture, shape))
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)


def undulate(clip, amplitude, wave, cycles=1):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (cycles * phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about a point between its ends
    share = 0.30 / JOINTS[0]
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[0], phase) * share), 0.0, 0))


def animations():
    clips = {}

    # Hovering just over the bottom: a slow sway, the pectoral fins trim, the mouth is pushed out now and then.
    idle = animkit.Clip(3.0, 48)
    undulate(idle, ([0, 0.25, 0.47, 0.765, 1.0], [0.006, 0.004, 0.007, 0.016, 0.034]), 1.15)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 120)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2.0 * animkit.sine(phase, 2, l + 60), 0, s * (2 + 5 * animkit.sine(phase, 2, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 3 * animkit.sine(phase, 1, l)))
    idle.track("jaw", "position", lambda phase: (0, -0.10 * max(0.0, animkit.sine(phase, 2, 60)) ** 1.5, 0))
    idle.rotate("barbels", lambda phase: (5 * animkit.sine(phase, 2, 20), 0, 4 * animkit.sine(phase, 1, 80)))
    clips["idle"] = idle

    # Searching along the bottom: a slow wave that grows towards the tail, the fins held out level.
    swim = animkit.Clip(0.77, 24)
    undulate(swim, ([0, 0.25, 0.47, 0.765, 0.835, 1.0], [0.016, 0.009, 0.018, 0.048, 0.060, 0.088]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (3 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 4))
    swim.rotate("barbels", lambda phase: (18 + 3 * animkit.sine(phase, 1, 30), 0, 3 * animkit.sine(phase, 1, 110)))
    clips["swim"] = swim

    dart = animkit.Clip(0.25, 12)
    undulate(dart, ([0, 0.25, 0.47, 0.765, 0.835, 1.0], [0.026, 0.014, 0.030, 0.072, 0.088, 0.122]), 1.05)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 46, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 18, sign * 12))
    dart.hold("dorsal_fin_2", "rotation", (-11, 0, 0))
    dart.hold("barbels", "rotation", (52, 0, 0))
    clips["dart"] = dart

    # On land it lies on its side, the lower fins pressed under it, and beats head and tail off the ground.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.20 + 0.50 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.track("jaw", "position", lambda phase: (0, -0.08 * max(0.0, animkit.sine(phase, 2, 40)), 0))
    flop.hold("barbels", "rotation", (24, 0, -30))
    flop.hold("pectoral_left", "rotation", (0, 0, 78))
    flop.hold("pelvic_left", "rotation", (0, 0, 60))
    flop.rotate("pectoral_right", lambda phase: (0, 0, -14 + 10 * curl(phase)))
    flop.hold("pelvic_right", "rotation", (0, 0, -8))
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
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {sum(len(mesh.faces) for mesh in fish.far.values())} replace {replaced}")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
