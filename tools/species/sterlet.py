"""Sterlet (Acipenser ruthenus): model, texture and animations.

    python tools/species/sterlet.py            writes the three asset files
    python tools/species/sterlet.py --layout   writes a texture that shows the layout instead

A fish of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of whole fish from the side, breadths on photographs from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "sterlet"
WIDTH, HEIGHT = 512, 256
DENSITY = 88      # texels per unit: 630 along the fish, in two pieces, so that each small scute of the flank has six
FIN_DENSITY = 64
EYE_DENSITY = 110
LENGTH = 7.2


def z(d):
    return (d - 0.5) * LENGTH


# Outline without the scutes: height of the middle of the back and of the belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0740, 0.0660, 0.0038),
    (0.045, 0.0695, 0.0535, 0.0095),
    (0.083, 0.0685, 0.0415, 0.0170),
    (0.105, 0.0730, 0.0305, 0.0260),
    (0.140, 0.0850, 0.0160, 0.0365),
    (0.180, 0.0975, 0.0065, 0.0425),
    (0.222, 0.1080, 0.0025, 0.0450),
    (0.290, 0.1190, 0.0000, 0.0485),
    (0.370, 0.1210, 0.0000, 0.0480),
    (0.460, 0.1155, 0.0010, 0.0445),
    (0.540, 0.1070, 0.0050, 0.0390),
    (0.620, 0.0970, 0.0110, 0.0320),
    (0.690, 0.0870, 0.0190, 0.0245),
    (0.755, 0.0785, 0.0290, 0.0180),
    (0.795, 0.0765, 0.0345, 0.0148),
    (0.835, 0.0820, 0.0440, 0.0115),
    (0.880, 0.0985, 0.0675, 0.0078),
    (0.935, 0.1220, 0.1005, 0.0045),
    (0.992, 0.1435, 0.1385, 0.0015),
])
LIFT = 0.028  # room for the barbels and the tips of the lower fins below the belly
OUTLINE.columns["top"] += LIFT
OUTLINE.columns["bot"] += LIFT
JOINTS = (0.460, 0.755, 0.835)  # body | rear | tail | tail fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth. On the trunk the back, the row of scutes on each flank (point 4) and the row
# along each side of the belly (point 6) are the five corners of a pentagon. The head is flat below.
SHAPES = {
    0.000: [(0.45, 0.04), (0.78, 0.20), (0.95, 0.40), (1.00, 0.58), (0.94, 0.78), (0.66, 0.97)],
    0.045: [(0.40, 0.04), (0.72, 0.17), (0.90, 0.38), (1.00, 0.60), (0.98, 0.80), (0.74, 0.98)],
    0.105: [(0.32, 0.03), (0.60, 0.15), (0.78, 0.34), (0.93, 0.60), (1.00, 0.82), (0.80, 0.98)],
    0.180: [(0.30, 0.03), (0.61, 0.15), (0.83, 0.31), (0.97, 0.51), (1.00, 0.78), (0.72, 0.97)],
    0.222: [(0.28, 0.040), (0.60, 0.160), (0.83, 0.295), (0.99, 0.415), (1.00, 0.76), (0.70, 0.965)],
    0.290: [(0.26, 0.050), (0.58, 0.175), (0.83, 0.310), (1.00, 0.430), (1.00, 0.75), (0.68, 0.960)],
    0.540: [(0.28, 0.055), (0.61, 0.185), (0.85, 0.320), (1.00, 0.450), (0.99, 0.75), (0.66, 0.955)],
    0.755: [(0.38, 0.080), (0.73, 0.230), (0.92, 0.370), (1.00, 0.490), (0.97, 0.76), (0.62, 0.945)],
    0.880: [(0.45, 0.10), (0.80, 0.28), (0.96, 0.42), (1.00, 0.52), (0.90, 0.74), (0.55, 0.93)],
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


GILL = 0.222
FRONT = (0.000, 0.045, 0.083, 0.105, 0.140, 0.180, GILL, GILL + 0.006, 0.290, 0.370, 0.460)
BACK = (0.460, 0.550, 0.650, 0.755, 0.795, 0.835, 0.890, 0.992)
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


EYE = dict(d=0.1235, k=3.10, radius=0.058)
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 128), "caudal": (308, 2), "pectoral": (412, 2), "dorsal": (412, 72), "anal": (462, 122), "pelvic": (462, 160),
          "mouth": (376, 210), "eye": (430, 210), "barbel": (376, 196), "scute": (462, 212)}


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
    dorsal = [on_back(0.606, 0.614, 0.007), on_back(0.614, 0.640, 0.027), on_back(0.623, 0.666, 0.046), on_back(0.632, 0.687, 0.059), on_back(0.642, 0.698, 0.061),
              on_back(0.654, 0.701, 0.046), on_back(0.668, 0.706, 0.031), on_back(0.682, 0.717, 0.020), on_back(0.695, 0.735, 0.013), on_back(0.702, 0.741, 0.006)]
    anal = [under_belly(0.683, 0.693, 0.004), under_belly(0.689, 0.716, 0.020), under_belly(0.695, 0.739, 0.034), under_belly(0.702, 0.755, 0.040), under_belly(0.709, 0.763, 0.037),
            under_belly(0.717, 0.763, 0.027), under_belly(0.725, 0.759, 0.015), under_belly(0.732, 0.758, 0.005)]
    axis = lambda d, share=0.45: (d, float(bot(d) - LIFT + share * (top(d) - bot(d))))
    caudal = [(*axis(0.800, 0.25), 0.822, 0.031), (*axis(0.806, 0.3), 0.848, 0.018), (*axis(0.813, 0.35), 0.876, 0.004), (*axis(0.821, 0.4), 0.891, 0.001), (*axis(0.831), 0.889, 0.016),
              (*axis(0.845), 0.886, 0.040), (*axis(0.865), 0.899, 0.063), (*axis(0.900), 0.930, 0.088), (*axis(0.940), 0.966, 0.116), (*axis(0.984), 1.000, 0.1425)]
    caudal = [(d, y + LIFT, tip, at + LIFT) for d, y, tip, at in caudal]
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = [(0.0, 0.000, 0.026, -0.010), (0.0, -0.004, 0.060, -0.032), (0.0, -0.008, 0.091, -0.060), (0.0, -0.012, 0.113, -0.082), (0.0, -0.016, 0.123, -0.099), (0.0, -0.020, 0.121, -0.113),
                (0.0, -0.024, 0.104, -0.121), (0.0, -0.028, 0.077, -0.116), (0.0, -0.032, 0.048, -0.101), (0.0, -0.036, 0.020, -0.078), (0.0, -0.039, 0.005, -0.060)]
    pelvic = [(0.0, 0.000, 0.011, -0.006), (0.0, -0.005, 0.030, -0.023), (0.0, -0.010, 0.044, -0.042), (0.0, -0.015, 0.047, -0.056), (0.0, -0.020, 0.038, -0.065), (0.0, -0.026, 0.021, -0.066), (0.0, -0.032, 0.005, -0.057)]
    return {"dorsal": Fin(rays(dorsal, 28), (0, 8, 13, 20, 27), pad=0.03, embed=0.07), "anal": Fin(rays(anal, 19), (0, 6, 10, 18), pad=0.025, embed=0.07),
            "caudal": Fin(rays(caudal, 37), (0, 8, 13, 17, 22, 29, 36), pad=0.02, embed=0.05), "pectoral": Fin(rays(pectoral, 31), (0, 9, 16, 22, 30), pad=0.03, embed=0.10),
            "pelvic": Fin(rays(pelvic, 19), (0, 7, 12, 18), pad=0.03, embed=0.10)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(out, ahead) * np.sign(np.cross(out, ahead)[1])


PECTORAL = paired(0.240, 0.0365, 0.0170 + LIFT, 12.0, 4.0)
PELVIC = paired(0.548, 0.0235, 0.0130 + LIFT, 26.0, 3.0)
ARCH = {"pectoral": 0.06, "pelvic": 0.0}  # how far the middle of the fin is raised over the straight line, in units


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
SCUTES_FROM, SCUTES_TO = 0.206, 0.604


def back_scutes():
    ends = np.linspace(SCUTES_FROM, SCUTES_TO, BACK_SCUTES + 1)
    height = np.interp(ends[:-1], [0.206, 0.26, 0.42, 0.58], [0.0085, 0.0130, 0.0120, 0.0070])
    return [(a, b, h) for a, b, h in zip(ends, ends[1:], height)]


def back_at(d, x):
    """Height of the back at a breadth, both as shares of the length."""
    ring = section(d) / LENGTH
    return float(np.interp(x, ring[:FLANK, 0], ring[:FLANK, 1]))


SCUTE_BOX = (30, 22)  # texels one scute fills: along the fish, and from its keel down to its foot


def scute_corners(a, b, high):
    """Front end, foot, hind end and point of the hook, with their places on the texture."""
    wide, middle, hook = 0.0115 * (0.6 + 0.4 * high / 0.0130), a + 0.55 * (b - a), a + 0.88 * (b - a)
    x0, y0 = LAYOUT["scute"]
    w, h = SCUTE_BOX
    points = [(0, top(a) + 0.0006, a), (wide, back_at(middle, wide) + 0.0004, middle), (0, top(b) + 0.0006, b), (0, top(hook) + high, hook)]
    shares = [(0.0, 0.55), (0.55, 1.0), (1.0, 0.55), (0.88, 0.0)]
    return [np.array([x * LENGTH, y * LENGTH, z(d)]) for x, y, d in points], [(x0 + u * w, y0 + v * h) for u, v in shares], shares


BARBEL_BOX = (28, 10)  # texels one barbel fills
BARBELS = ((0.0050, 0.0800), (0.0125, 0.0870))  # x and d of the feet; the same on the other side
MOUTH = dict(d=0.1520, half_length=0.0105, half_width=0.0175, low=0.0045)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.63, 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, float(bot(MOUTH["d"])) * LENGTH, z(MOUTH["d"])))
    barbels = model.bone("barbels", "body", (0, float(bot(0.084)) * LENGTH, z(0.084)))
    parts = fins()
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.610)) * LENGTH, z(0.610)))
    model.bone("anal_fin", "rear", (0, float(bot(0.690)) * LENGTH, z(0.690)))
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
    a, b = loft.rings[3], loft.rings[4]
    centre, normal, _, _ = frame_of([a[3], b[3], b[4], a[4]])
    normal = normal if normal[0] > 0 else -normal
    share = (EYE["d"] - FRONT[3]) / (FRONT[4] - FRONT[3])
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
    outer, inner = [eye_point(1.12, a, -0.008) for a in angles], [eye_point(0.74, a, 0.026) for a in angles]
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
    foot, rim = [lip(j, 1.18, 0.0030) for j in range(6)], [lip(j, 0.86, -MOUTH["low"]) for j in range(6)]
    for face in [[foot[j], foot[(j + 1) % 6], rim[(j + 1) % 6], rim[j]] for j in range(6)] + [[rim[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]:
        jaw.add([p for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.055 * LENGTH, z(MOUTH["d"])), island="mouth", attrs=[a for _, _, a in face])

    # Barbels: bent strips from which the texture cuts the fringes, set aslant to be seen from the side and from in front.
    u0, v0 = LAYOUT["barbel"]
    long, wide = BARBEL_BOX
    for x, d in BARBELS:
        foot = float(bot(d))
        line = [np.array(p) * LENGTH for p in ((x, foot + 0.003, d - 0.5), (x * 1.25, foot - 0.024, d - 0.5 + 0.003), (x * 1.5, foot - 0.046, d - 0.5 + 0.015))]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            across = np.array([-0.6, 0, 0.8])
            for j in range(2):
                corners = [(j, -1), (j + 1, -1), (j + 1, 1), (j, 1)]
                barbels.add([(line[a] + b * 0.0070 * LENGTH * across) * flip for a, b in corners], [(u0 + a * long / 2, v0 + (b + 1) * wide / 2) for a, b in corners],
                            outward=(side, 0, 0), island="barbel", attrs=[(a * long / 2, b * wide / 2) for a, b in corners], mirrored=len(barbels.faces) > 1)

    # Scutes on the back. From afar two plain faces each keep the saw in the outline.
    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=[eye_point(1.05, a, 0.016)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "barbels"), tolerance=FAR_TOLERANCE)
    for index, (a, b, high) in enumerate(back_scutes()):
        (front, side_, hind, hook), uvs, shares = scute_corners(a, b, high)
        bone = "body" if (a + b) / 2 < JOINTS[0] else "rear"
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for corners in ((0, 1, 2, 3),):
                points = (front, side_, hind, hook)
                model.mesh(bone).add([points[j] * flip for j in corners], [uvs[j] for j in corners], outward=(side, 0.6, 0), island="scute",
                                     attrs=[shares[j] for j in corners], mirrored=side < 0 or index > 0)
            foot = np.array([0.55 * side_[0], -0.008 * LENGTH, 0])
            model.far[bone].add([p * flip for p in (front + foot, hind + foot, hook)], [uvs[0], uvs[2], uvs[3]], outward=(side, 0.6, 0), island="scute", mirrored=True)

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


FAR_TOLERANCE = 0.0072

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SCUTE_LIGHT, SCUTE_MID, SCUTE_DARK = (234, 228, 208), (190, 179, 154), (52, 46, 39)
BELLY = (242, 236, 216)
FLANK_SCUTES, EDGE_SCUTES = 63, 14
FLANK_FROM, FLANK_TO = 0.238, 0.826
EDGE_FROM, EDGE_TO = 0.268, 0.540
TEXEL = 100 / LENGTH / DENSITY  # in hundredths of the length, in which the painters of the skin measure
WAYS = 100 / LENGTH * np.array([np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) for ring in rings()])  # from the middle of the back round to each point


def paint_flank_row(colour, d, down):
    """The small, close-set scutes of the flank: narrow upright plates leaning back, joined by a pale keel, so that they
    make one light line from afar. `down` is the way below the middle of the row."""
    half = np.interp(d, [0.238, 0.28, 0.52, 0.72, 0.826], [0.75, 1.20, 1.05, 0.70, 0.45])
    place = (d * 100 + 0.30 * down) / 100
    place = (place - FLANK_FROM) / (FLANK_TO - FLANK_FROM) * FLANK_SCUTES
    here = (place > 0) & (place < FLANK_SCUTES)
    phase = place - np.floor(place)
    away = np.abs(down) / half
    colour = paintkit.mix(colour, SCUTE_DARK, 0.30 * here * (down < 0) * paintkit.step(1.7, 0.9, away))
    plate = here & (away < np.interp(phase, [0.0, 0.2, 0.6, 1.0], [0.45, 1.0, 0.9, 0.30]))
    gap = here & ~plate & (away < 1.0)
    colour = paintkit.mix(colour, (112, 101, 83), (0.42 - 0.16 * (down > 0)) * gap)
    colour = paintkit.mix(colour, paintkit.ramp(away, [0.0, 0.35, 1.0], [SCUTE_LIGHT, (214, 205, 182), SCUTE_MID]), 0.88 * plate)
    keel = here & (np.abs(down) < 1.1 * TEXEL)
    return paintkit.mix(colour, SCUTE_LIGHT, 0.55 * keel)


def paint_edge_row(colour, d, down):
    """The scutes along the side of the belly: white plates on almost white skin."""
    place = (d - EDGE_FROM) / (EDGE_TO - EDGE_FROM) * EDGE_SCUTES
    here = (place > 0) & (place < EDGE_SCUTES)
    phase = place - np.floor(place)
    half = 0.72 * np.interp(phase, [0.0, 0.25, 0.8, 1.0], [0.35, 1.0, 0.45, 0.1])
    colour = paintkit.mix(colour, (190, 177, 152), 0.35 * here * (np.abs(down) >= half) * (np.abs(down) < half + 1.6 * TEXEL))
    return paintkit.mix(colour, (246, 241, 226), 0.85 * here * (np.abs(down) < half))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    station = np.arange(len(WAYS))
    way = t * np.interp(ring, station, WAYS[:, -1])
    flank, edge = np.interp(ring, station, WAYS[:, FLANK]), np.interp(ring, station, WAYS[:, EDGE])
    along = d * 100

    # Dark above the row of the flank, pale below it, measured by the corners of the cross-section.
    colour = paintkit.ramp(k, [0.0, 1.0, 2.0, 3.0, 3.8, 4.15, 4.6, 5.2, 6.0, 7.0],
                           [(60, 53, 43), (68, 60, 48), (80, 71, 57), (93, 83, 67), (106, 95, 78), (178, 165, 138), (212, 201, 175), (232, 223, 199), (241, 234, 214), BELLY])
    dark = paintkit.step(5.6, 3.8, k)
    colour *= (1 + (0.04 + 0.12 * dark) * (paintkit.noise(along * 0.20, way * 0.25, 1) - 0.5) + 0.06 * dark * (paintkit.noise(along * 0.7, way * 0.7, 2) - 0.5))[..., None]
    # Form: a soft sheen high on the back, shadow above the row of the flank and towards the belly.
    colour *= np.interp(k, [0.0, 0.7, 1.7, 2.6, 3.7, 4.3, 5.3, 6.0, 7.0], [0.92, 0.99, 1.09, 1.05, 0.95, 1.0, 0.97, 0.99, 1.0])[..., None]
    # the root of the tail is darker below than the trunk
    colour = paintkit.mix(colour, (122, 110, 91), 0.75 * paintkit.step(0.76, 0.86, d) * paintkit.step(3.8, 5.0, k))

    # Tiny comb-shaped grains in the bare skin of the back.
    trunk = (ring > GILL_RING + 1) & (d < 0.84)
    size = 1.15
    row = np.floor(way / size)
    column = np.floor(along / size + 0.5 * (row % 2))
    at_x = along / size + 0.5 * (row % 2) - column - 0.5 + 0.44 * (paintkit.cell_random(column, row, 21) - 0.5)
    at_y = way / size - row - 0.5 + 0.44 * (paintkit.cell_random(column, row, 28) - 0.5)
    grain = (np.abs(at_x) * size < 1.0 * TEXEL) & (np.abs(at_y) * size < 0.6 * TEXEL) & (paintkit.cell_random(column, row, 34) > 0.35)
    colour = paintkit.mix(colour, (176, 163, 136), 0.20 * grain * trunk * paintkit.step(5.0, 4.0, k))

    # the skin beside the scutes of the back lies in their shadow
    saw = (d > SCUTES_FROM) & (d < SCUTES_TO)
    colour *= (1 - 0.20 * saw * paintkit.step(2.0, 1.1, way))[..., None]
    colour *= (1 - 0.16 * ((d > 0.61) & (d < 0.705)) * paintkit.step(0.9, 0.2, way))[..., None]
    behind = ring >= GILL_RING + 1
    colour = np.where(behind[..., None], paint_edge_row(colour, d, way - edge), colour)
    colour = np.where(behind[..., None], paint_flank_row(colour, d, way - flank), colour)

    # Upper lobe of the tail: small ridged scales in a row along its upper edge.
    colour = paintkit.mix(colour, (146, 133, 110), 0.55 * (d > 0.84) * (way < 0.65) * ((along * 1.25 + way * 0.7) % 1 < 0.55))

    head = paint_head(colour, d, x, k, ring, way, along)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)

    # Behind the gill cover: the dark slit with the red of the gills, then the shadow it throws.
    slit = (ring > GILL_RING) & (ring < GILL_RING + 1) & (k > 1.9) & (k < 6.2)
    colour = np.where(slit[..., None], paintkit.ramp(k, [1.9, 3.6, 5.0, 6.2], [(28, 22, 20), (48, 26, 25), (68, 38, 35), (190, 172, 150)]), colour)
    colour *= (1 - 0.30 * paintkit.step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * behind * paintkit.step(1.7, 2.3, k) * paintkit.step(6.0, 4.8, k))[..., None]
    # shoulder girdle: a pale bony plate behind the slit, from which the pectoral fin grows
    girdle = paintkit.step(GILL_RING + 1.50, GILL_RING + 1.32, ring) * (ring >= GILL_RING + 1.02) * paintkit.step(4.4, 4.9, k) * paintkit.step(6.3, 5.6, k)
    return paintkit.mix(colour, (212, 200, 176), 0.50 * girdle)


def paint_head(colour, d, x, k, ring, way, along):
    """The head is covered by bones: a dark shield above, a gill cover pale below at the side, a flat white underside."""
    colour = paintkit.ramp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 4.7, 5.4, 6.0, 7.0],
                           [(66, 58, 47), (72, 64, 52), (84, 75, 61), (102, 92, 75), (138, 126, 104), (190, 177, 151), (224, 214, 190), (236, 229, 208), BELLY])
    colour *= (1 + paintkit.step(6, 5, k) * (0.13 * (paintkit.noise(along * 0.32, way * 0.38, 4) - 0.5) + 0.07 * (paintkit.noise(along * 1.1, way * 1.1, 5) - 0.5)))[..., None]
    colour *= np.interp(k, [0, 0.8, 1.7, 2.6, 3.6, 4.6, 5.6, 7], [0.95, 1.0, 1.08, 1.02, 0.98, 1.0, 0.99, 1.0])[..., None]
    # The long snout: paler towards its worn, whitish tip, with a light keel along each side.
    colour = paintkit.mix(colour, (186, 170, 145), 0.60 * paintkit.step(0.075, 0.010, d))
    colour = paintkit.mix(colour, (226, 212, 192), 0.70 * paintkit.step(0.016, 0.003, d))
    keel = paintkit.step(0.42, 0.18, np.abs(k - 4.75)) * paintkit.step(0.142, 0.110, d) * paintkit.step(0.006, 0.02, d)
    colour = paintkit.mix(colour, (216, 204, 180), 0.60 * keel)
    # the seams between the bones of the skull, fine and pale
    for line in (((0.060, 1.2), (0.105, 1.5), (0.150, 1.75), (0.215, 2.0)), ((0.150, 1.75), (0.180, 0.95), (0.206, 0.4)), ((0.120, 0.0), (0.150, 0.55), (0.180, 0.95))):
        off, _ = paintkit.polyline_distance(along, k * 2.2, [(a * 100, b * 2.2) for a, b in line])
        colour = paintkit.mix(colour, (142, 129, 106), 0.38 * (off < 0.13))
        colour = paintkit.mix(colour, (46, 40, 33), 0.20 * (off >= 0.13) * (off < 0.32))
    # sensory pores along the lower side of the snout and below the eye
    size = 0.72
    row, column = np.floor(way / size), np.floor(along / size)
    a = (along / size - column - 0.5 + 0.4 * (paintkit.cell_random(column, row, 51) - 0.5)) * size
    b = (way / size - row - 0.5 + 0.4 * (paintkit.cell_random(column, row, 52) - 0.5)) * size
    pores = (np.maximum(np.abs(a), np.abs(b)) < 0.9 * TEXEL) & (paintkit.cell_random(column, row, 53) > 0.40)
    colour = paintkit.mix(colour, (84, 72, 58), 0.42 * pores * paintkit.step(0.030, 0.050, d) * paintkit.step(0.150, 0.130, d) * paintkit.step(3.9, 4.4, k) * paintkit.step(6.2, 5.6, k))

    # Gill cover: one large rounded plate with fine furrows spreading from its middle, its front edge behind the cheek.
    front = np.interp(k, [2.0, 3.0, 4.0, 5.0, 6.0], [0.178, 0.160, 0.154, 0.157, 0.168])
    plate, behind = (k > 2.05) & (k < 5.9) & (d > front), (d - front) / 0.066
    a, b = behind - 0.35, (k - 3.35) / 2.6
    colour = paintkit.mix(colour, (112, 100, 82), 0.45 * plate * np.clip(1 - np.hypot(a, b) / 0.75, 0, 1))
    furrow = np.abs((np.arctan2(b, a) * 16 / np.pi) % 1 - 0.5) < 0.17
    colour *= (1 - 0.10 * plate * furrow * (np.hypot(a, b) > 0.16) * (np.hypot(a, b) < 0.62) * paintkit.step(5.0, 4.4, k))[..., None]
    colour *= (1 - 0.30 * plate * paintkit.step(0.10, 0.0, behind) * paintkit.step(6.0, 4.6, k))[..., None]
    colour = paintkit.mix(colour, (190, 177, 151), 0.45 * (k > 2.05) * (k < 5.9) * (d < front) * (d > front - 0.0035))
    colour *= (1 - 0.28 * paintkit.step(0.12, 0.03, np.abs(k - 2.05)) * (d > 0.178))[..., None]
    colour = paintkit.mix(colour, (196, 184, 158), 0.50 * plate * (ring > GILL_RING - 0.10))

    # Two nostrils in front of the eye, the lower one much larger.
    centre = EYE["k"]
    for at, high, long, tall in ((0.1070, centre - 0.35, 0.0026, 0.20), (0.1090, centre + 0.52, 0.0034, 0.34)):
        hole = np.hypot((d - at + 0.004 * (k - high)) / long, (k - high) / tall)
        colour = paintkit.mix(colour, (168, 154, 130), 0.50 * (hole < 1.6))
        colour = np.where((hole < 1.0)[..., None], (34, 27, 25), colour)
    ringed = np.interp(d, [0.105, 0.140], WAYS[3:5, 3] + (EYE["k"] - 3) * (WAYS[3:5, 4] - WAYS[3:5, 3]))
    socket = np.hypot((d - EYE["d"]) * 100, way - ringed) / (EYE["radius"] / LENGTH * 100)
    colour = paintkit.mix(colour, (172, 159, 134), 0.45 * (socket < 1.8))
    colour *= (1 - 0.22 * (socket < 1.45))[..., None]
    # soft shadow round the foot of the mouth
    rim = np.hypot(x / MOUTH["half_width"], (d - MOUTH["d"]) / MOUTH["half_length"])
    return paintkit.mix(colour, (186, 150, 130), 0.50 * paintkit.step(1.55, 1.15, rim) * (k > 5))


def paint_mouth(attrs):
    """Pale, soft lips round a dark slit across; the lower lip is broken off in the middle."""
    x, d = attrs[..., 0] / MOUTH["half_width"], (attrs[..., 1] - MOUTH["d"]) / MOUTH["half_length"]
    reach = np.hypot(x, d)
    colour = paintkit.ramp(reach, [0.0, 0.55, 0.85, 1.18], [(216, 180, 160), (232, 204, 184), (218, 192, 170), (204, 182, 160)])
    slit = (np.abs(d + 0.14 - 0.12 * x * x) < 0.15) & (np.abs(x) < 0.74)
    colour = np.where(slit[..., None], (74, 38, 38), colour)
    lips = (d > 0.10) & (d < 0.52) & (np.abs(x) > 0.26) & (np.abs(x) < 0.70)
    colour = paintkit.mix(colour, (190, 142, 126), 0.65 * lips)
    return colour


def paint_eye(attrs):
    """A round pupil in a pale golden ring, under a dark rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = paintkit.ramp(b / EYE["radius"], [-1, 0, 1], [(214, 194, 144), (202, 178, 122), (168, 145, 96)])
    colour = np.where((radius < 0.52)[..., None], (14, 12, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 43, 36), colour)
    colour = np.where((radius > 1.16)[..., None], (128, 115, 94), colour)
    return np.where((np.maximum(np.abs(a + 0.016), np.abs(b - 0.018)) < 0.0095)[..., None], (236, 236, 226), colour)


def paint_scute(attrs):
    """A plate of the back: amber horn, ridges running up to a whitish hook, dark foot."""
    u, v = attrs[..., 0], attrs[..., 1]
    keel = np.interp(u, [0, 0.88, 1.0], [0.55, 0.0, 0.55])
    below = np.clip((v - keel) / np.maximum(1.0 - keel, 1e-6), 0, 1)
    colour = paintkit.ramp(below, [0.0, 0.15, 0.42, 1.0], [(212, 201, 176), (150, 127, 95), (106, 89, 67), (68, 59, 47)])
    colour = paintkit.mix(colour, (232, 225, 206), 0.7 * (v < 0.16))
    colour *= np.where(u > 0.88, 0.76, 1.0)[..., None]  # the steep hind side
    ridge = np.abs(((u - 0.88) / (0.25 + v) * 5.0) % 1 - 0.5) < 0.16
    return colour * (1 - 0.12 * ridge * (below > 0.2))[..., None]


def paint_barbel(attrs):
    """A pale thread with a row of short fringes, thinning out to its tip."""
    u, v = attrs[..., 0], attrs[..., 1]
    share = u / BARBEL_BOX[0]
    thread = np.abs(v) < np.interp(share, [0, 0.6, 1.0], [2.0, 1.5, 0.8])
    comb = (np.floor(u) % 4 < 2) & (share > 0.22) & (np.abs(v) < np.interp(share, [0.22, 0.5, 0.85, 1.0], [2.5, 4.4, 3.6, 1.5]))
    colour = paintkit.ramp(share, [0.0, 0.5, 1.0], [(176, 161, 136), (198, 185, 162), (220, 210, 190)])
    return paintkit.mix(colour, (140, 126, 106), 0.45 * ~thread), thread | comb


FIN_COLOURS = {  # foot, middle, edge
    "pectoral": [(112, 101, 86), (104, 93, 79), (92, 82, 71)],
    "pelvic": [(142, 130, 112), (124, 113, 98), (112, 102, 90)],
    "dorsal": [(84, 75, 63), (102, 92, 78), (92, 83, 71)],
    "anal": [(142, 130, 112), (126, 115, 99), (114, 104, 91)],
    "caudal": [(86, 77, 65), (100, 90, 76), (92, 83, 71)],
}
WHITE = (228, 222, 206)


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
    colour *= (1 + 0.14 * (paintkit.noise(p * 4.0, q * 4.0, 31) - 0.5))[..., None]
    near = np.where(m.across < 0.5, m.cell, m.cell + 1)  # every second ray, or they would flicker from afar
    line = (m.ray < 0.0085) & (m.along > 0.12) & (near % 2 == 0)
    colour = paintkit.mix(colour, (156, 145, 124), 0.30 * line * np.interp(m.along, [0.12, 0.4, 1.0], [0.2, 1.0, 0.7]))
    colour *= (1 - 0.14 * paintkit.step(0.16, 0.0, m.along))[..., None]
    # The white hem: broad on the lower fins and behind the tail, a mere line on the dorsal fin.
    hem, front, strength = {"pectoral": (0.875, 0.085, 0.92), "pelvic": (0.82, 0.12, 0.90), "anal": (0.80, 0.12, 0.90), "caudal": (0.84, 0.03, 0.75), "dorsal": (0.91, 0.05, 0.50)}[name]
    colour = paintkit.mix(colour, WHITE, strength * paintkit.step(hem - 0.03, hem + 0.05, m.along))
    colour = paintkit.mix(colour, WHITE, strength * 0.85 * (m.position < front) * paintkit.step(0.05, 0.25, m.along))
    if name in ("pectoral", "pelvic"):  # fleshy root
        colour = paintkit.mix(colour, (150, 138, 119), 0.6 * paintkit.step(0.20, 0.10, m.along))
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
    colour, alpha = paintkit.bleed(colour, alpha, 2)

    def cut(island, painted):
        mask, _ = paintkit.bake(faces, island, WIDTH, HEIGHT)
        picture, shape = painted
        spread, _ = paintkit.bleed(np.where(shape[..., None], picture, 0), shape & mask, 2)
        colour[mask], alpha[mask] = spread[mask], shape[mask]
    cut("barbel", paint_barbel(paintkit.bake(faces, "barbel", WIDTH, HEIGHT)[1]))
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
    idle = animkit.Clip(2.6, 48)
    undulate(idle, ([0, 0.25, 0.46, 0.755, 1.0], [0.004, 0.003, 0.006, 0.016, 0.036]), 1.15)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 120)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2.0 * animkit.sine(phase, 2, l + 60), 0, s * (2 + 5 * animkit.sine(phase, 2, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 3 * animkit.sine(phase, 1, l)))
    idle.track("jaw", "position", lambda phase: (0, -0.04 * max(0.0, animkit.sine(phase, 2, 60)) ** 1.5, 0))
    idle.rotate("barbels", lambda phase: (5 * animkit.sine(phase, 2, 20), 0, 4 * animkit.sine(phase, 1, 80)))
    clips["idle"] = idle

    # Cruising along the bottom: the front stays stiff, the wave runs through the rear half, the fins are held out level.
    swim = animkit.Clip(0.55, 24)
    undulate(swim, ([0, 0.25, 0.46, 0.755, 0.835, 1.0], [0.009, 0.004, 0.012, 0.043, 0.056, 0.086]), 0.95)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (3 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 4))
    swim.rotate("barbels", lambda phase: (18 + 3 * animkit.sine(phase, 1, 30), 0, 3 * animkit.sine(phase, 1, 110)))
    clips["swim"] = swim

    dart = animkit.Clip(0.17, 12)
    undulate(dart, ([0, 0.25, 0.46, 0.755, 0.835, 1.0], [0.022, 0.012, 0.028, 0.076, 0.094, 0.130]), 1.05)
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
    flop.track("root", "position", lambda phase: (0, -0.20 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.track("jaw", "position", lambda phase: (0, -0.03 * max(0.0, animkit.sine(phase, 2, 40)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 0.7, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
