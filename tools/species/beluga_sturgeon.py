"""Beluga sturgeon (Huso huso): model, texture and animations.

    python tools/species/beluga_sturgeon.py            writes the three asset files
    python tools/species/beluga_sturgeon.py --layout   writes a texture that shows the layout instead

An adult of 220 cm total length at real size: 16 units to the block, so 35.2 units from the snout to the tip
of the upper lobe of the tail. Proportions are shares of that length, `d` behind the tip of the snout and
`y` above the ground, measured on photographs of whole adults from the side; the head follows a mounted one
seen from the front.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "beluga_sturgeon"
WIDTH, HEIGHT = 512, 512
DENSITY = 22      # texels per unit: 774 along the fish
EYE_DENSITY = 56
LENGTH = 35.2


def z(d):
    return (d - 0.5) * LENGTH


# The head, ring by ring: half width x and height y of eight points from the middle of the roof to the middle below.
# Up to the corner of the mouth the sixth point is the edge above the mouth and the last two are the palate; the
# ring behind it reaches down to the throat, so the step between the two is the back wall of the mouth.
HEAD = {
    0.000: [(0, .0815), (.0044, .0809), (.0074, .0791), (.0085, .0769), (.0080, .0747), (.0058, .0730), (.0030, .0722), (0, .0720)],
    0.014: [(0, .0878), (.0080, .0869), (.0140, .0842), (.0172, .0800), (.0174, .0756), (.0144, .0712), (.0080, .0690), (0, .0686)],
    0.036: [(0, .0968), (.0114, .0956), (.0204, .0916), (.0256, .0852), (.0266, .0778), (.0228, .0700), (.0128, .0660), (0, .0652)],
    0.060: [(0, .1110), (.0166, .1092), (.0300, .1034), (.0384, .0938), (.0406, .0818), (.0362, .0690), (.0200, .0632), (0, .0622)],
    0.082: [(0, .1290), (.0210, .1264), (.0384, .1182), (.0486, .1036), (.0524, .0856), (.0482, .0640), (.0270, .0620), (0, .0625)],
    0.104: [(0, .1450), (.0246, .1420), (.0454, .1322), (.0578, .1142), (.0626, .0918), (.0586, .0590), (.0340, .0600), (0, .0620)],
    0.124: [(0, .1572), (.0272, .1540), (.0504, .1424), (.0644, .1218), (.0696, .0960), (.0640, .0510), (.0370, .0570), (0, .0590)],
    0.128: [(0, .1592), (.0275, .1560), (.0510, .1442), (.0652, .1230), (.0704, .0964), (.0646, .0480), (.0400, .0365), (0, .0312)],
}
HEAD_AT, HEAD_RING = np.array(list(HEAD)), np.array(list(HEAD.values()))
CORNER = 6        # the ring at the corner of the mouth
LIP = 5           # the point of the rings before it that is the edge above the mouth
THROAT = HEAD_AT[CORNER + 1]

# Outline of head, trunk and the flesh in the upper lobe of the tail: height of the middle of the back and of
# the belly, half width. Behind the head the back rises to a hump.
OUTLINE = Profile(("top", "bot", "w"), [
    *((d, ring[0, 1], ring[-1, 1], ring[:, 0].max()) for d, ring in zip(HEAD_AT, HEAD_RING)),
    (0.168, 0.1755, 0.0285, 0.0760),
    (0.210, 0.1868, 0.0265, 0.0790),
    (0.226, 0.1905, 0.0255, 0.0805),
    (0.233, 0.1900, 0.0272, 0.0735),
    (0.300, 0.1990, 0.0240, 0.0790),
    (0.365, 0.1985, 0.0235, 0.0785),
    (0.430, 0.1925, 0.0245, 0.0740),
    (0.500, 0.1825, 0.0285, 0.0655),
    (0.570, 0.1700, 0.0365, 0.0545),
    (0.640, 0.1555, 0.0470, 0.0425),
    (0.700, 0.1420, 0.0565, 0.0330),
    (0.752, 0.1300, 0.0645, 0.0255),
    (0.800, 0.1220, 0.0715, 0.0195),
    (0.840, 0.1270, 0.0790, 0.0152),
    (0.872, 0.1455, 0.0960, 0.0117),
    (0.908, 0.1700, 0.1270, 0.0082),
    (0.946, 0.1945, 0.1640, 0.0048),
    (0.985, 0.2165, 0.2050, 0.0016),
])
JOINTS = (0.430, 0.752, 0.840)  # body | rear | tail | tail fin
# Cross-sections behind the mouth: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The trunk is nearly round.
SHAPES = {
    0.128: [(x / HEAD_RING[-1][:, 0].max(), (HEAD_RING[-1][0, 1] - y) / (HEAD_RING[-1][0, 1] - HEAD_RING[-1][-1, 1])) for x, y in HEAD_RING[-1][1:-1]],
    0.168: [(0.40, 0.03), (0.74, 0.13), (0.95, 0.29), (1.00, 0.52), (0.90, 0.81), (0.56, 0.965)],
    0.226: [(0.41, 0.045), (0.75, 0.16), (0.97, 0.34), (1.00, 0.57), (0.86, 0.82), (0.52, 0.96)],
    0.233: [(0.41, 0.05), (0.76, 0.17), (0.98, 0.35), (0.99, 0.58), (0.83, 0.81), (0.50, 0.955)],
    0.365: [(0.41, 0.06), (0.76, 0.19), (0.99, 0.37), (0.98, 0.60), (0.80, 0.81), (0.48, 0.95)],
    0.570: [(0.41, 0.08), (0.77, 0.22), (1.00, 0.41), (0.97, 0.62), (0.79, 0.82), (0.47, 0.95)],
    0.752: [(0.42, 0.10), (0.78, 0.26), (1.00, 0.44), (0.96, 0.64), (0.78, 0.83), (0.45, 0.96)],
    0.840: [(0.45, 0.12), (0.80, 0.29), (1.00, 0.46), (0.94, 0.65), (0.74, 0.84), (0.40, 0.98)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
FLANK, KEEL, BELLY = 3, 6, 7  # points of the ring: plates of the flank, plates of the belly, middle of the belly
# The edge of the gill cover is an arc: how far its points lie behind the rest of their ring.
ARC = np.array([-0.0300, -0.0200, -0.0050, 0.0070, 0.0110, 0.0030, -0.0180, -0.0300])
ARC_AT = ([0.128, 0.168, 0.210, 0.226, 0.233, 0.300], [0.0, 0.35, 0.90, 1.0, 1.0, 0.0])


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring across the body, in units. Where the tail is thin, two of its points lie on their neighbours,
    which saves the faces between them."""
    if d <= THROAT:
        return np.array([(np.interp(d, HEAD_AT, HEAD_RING[:, k, 0]) * LENGTH, np.interp(d, HEAD_AT, HEAD_RING[:, k, 1]) * LENGTH, z(d)) for k in range(BELLY + 1)])
    shares = [(0.0, 0.0), *(tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])), (0.0, 1.0)]
    behind = ARC * np.interp(d, *ARC_AT)
    ring = np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d + b)) for (fx, fy), b in zip(shares, behind)])
    if d > JOINTS[1] + 0.001:
        ring[1], ring[6] = ring[0], ring[7]
    return ring


FRONT = (*HEAD, 0.168, 0.210, 0.226, 0.233, 0.300, 0.365, 0.430)
BACK = (0.430, 0.500, 0.570, 0.640, 0.700, 0.752, 0.800, 0.840, 0.872, 0.908, 0.946, 0.985)
SPLIT = len(FRONT)  # the skin is two pieces on the texture, so the ring between them is there twice
STATIONS = np.array(FRONT + BACK)
# On the snout the skin runs outwards as much as backwards: there the texture advances with the way along it. The step
# at the back of the mouth needs room of its own.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(half_width(STATIONS)) * (STATIONS[1:] < 0.1)))])
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])
GILLS = FRONT.index(0.226)

EYE = dict(d=0.0800, y=0.0985, long=0.215, high=0.195)  # half axes in units
EYE_RIM = 1.35

LAYOUT = {"skin": (3, 3), "skin_back": (3, 218), "dorsal": (3, 424), "anal": (126, 426), "pectoral": (214, 410), "caudal": (358, 3), "pelvic": (338, 432),
          "eye": (440, 242), "scute": (440, 274), "jaw": (440, 178), "lip": (358, 176), "barbel": (480, 274)}

# ---------------------------------------------------------------------------------------------
# The rows of bony plates: in an adult small, worn and half sunk into the skin.

BACK_SCUTES, FLANK_SCUTES, BELLY_SCUTES = 13, 46, 10
ROWS = {"flank": (0.240, 0.838), "belly": (0.262, 0.540)}


def back_scutes():
    """Where each plate of the back begins and ends: the first is the smallest, none behind the dorsal fin."""
    edges = np.interp(np.linspace(0, 1, BACK_SCUTES + 1), [0, 1 / BACK_SCUTES, 0.5, 1], [0.216, 0.236, 0.428, 0.622])
    return list(zip(edges, edges[1:]))


def flank_count(d):
    """How many plates of the flank lie before a place: they grow smaller towards the tail."""
    u = np.clip((d - ROWS["flank"][0]) / (ROWS["flank"][1] - ROWS["flank"][0]), 0, 1)
    return FLANK_SCUTES * (0.80 * u + 0.20 * u * u)


def belly_count(d):
    return BELLY_SCUTES * (d - ROWS["belly"][0]) / (ROWS["belly"][1] - ROWS["belly"][0])


# ---------------------------------------------------------------------------------------------
# Fins.

def smooth(points, count):
    """A curve through the points, evenly spread between them (Catmull and Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for at in np.linspace(0, len(points) - 1, count):
        i = min(int(at), len(points) - 2)
        t, (a, b, c, d) = at - i, p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def fan(pairs, columns, between=4, **more):
    """A fin from its main rays; `columns` names those at which the sheet has an edge."""
    count = (len(pairs) - 1) * between + 1
    rays = np.stack([smooth([pair[side] for pair in pairs], count) for side in (0, 1)], axis=1) * LENGTH
    return Fin(rays, [c * between for c in columns], **more)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    back = lambda d: (d, float(top(d)) - 0.001)
    belly = lambda d: (d, float(bot(d)) + 0.001)
    dorsal = [(back(0.632), (0.645, 0.1610)), (back(0.640), (0.668, 0.1800)), (back(0.650), (0.692, 0.1990)), (back(0.662), (0.712, 0.2085)),
              (back(0.677), (0.722, 0.2020)), (back(0.694), (0.727, 0.1810)), (back(0.714), (0.738, 0.1610)), (back(0.734), (0.755, 0.1450)), (back(0.752), (0.773, 0.1315))]
    anal = [(belly(0.700), (0.712, 0.0480)), (belly(0.708), (0.737, 0.0320)), (belly(0.717), (0.766, 0.0190)), (belly(0.727), (0.787, 0.0150)),
            (belly(0.737), (0.796, 0.0230)), (belly(0.748), (0.791, 0.0400)), (belly(0.758), (0.783, 0.0540)), (belly(0.766), (0.779, 0.0650))]
    caudal = [((0.812, 0.0750), (0.830, 0.0620)), ((0.823, 0.0780), (0.862, 0.0430)), ((0.834, 0.0810), (0.898, 0.0250)), ((0.844, 0.0850), (0.926, 0.0180)),
              ((0.854, 0.0900), (0.938, 0.0310)), ((0.865, 0.0980), (0.931, 0.0570)), ((0.877, 0.1070), (0.923, 0.0830)), ((0.892, 0.1190), (0.930, 0.1040)),
              ((0.912, 0.1370), (0.949, 0.1300)), ((0.938, 0.1620), (0.973, 0.1610)), ((0.962, 0.1860), (0.991, 0.1900)), ((0.980, 0.2070), (1.0000, 0.2140)), ((0.984, 0.2130), (0.9975, 0.2240))]
    # Paired fins: p runs outwards from the flank, q forwards.
    pectoral = [((0.0, 0.0), (0.034, -0.0080)), ((0.0, -0.004), (0.076, -0.0260)), ((0.0, -0.010), (0.112, -0.0500)), ((0.0, -0.016), (0.128, -0.0740)),
                ((0.0, -0.023), (0.124, -0.0950)), ((0.0, -0.031), (0.104, -0.1090)), ((0.0, -0.039), (0.072, -0.1080)), ((0.0, -0.047), (0.038, -0.0950)), ((0.0, -0.054), (0.012, -0.0770))]
    pelvic = [((0.0, 0.0), (0.018, -0.0090)), ((0.0, -0.005), (0.043, -0.0290)), ((0.0, -0.012), (0.060, -0.0510)), ((0.0, -0.019), (0.060, -0.0690)),
              ((0.0, -0.027), (0.041, -0.0780)), ((0.0, -0.035), (0.019, -0.0710)), ((0.0, -0.042), (0.005, -0.0590))]
    return {
        "dorsal": fan(dorsal, [0, 2, 3, 5, 8], embed=0.35),
        "anal": fan(anal, [0, 2, 4, 7], embed=0.30),
        "caudal": fan(caudal, [0, 2, 3, 5, 7, 9, 11, 12], embed=0.14),
        "pectoral": fan(pectoral, [0, 2, 4, 6, 8], embed=0.60),
        "pelvic": fan(pelvic, [0, 2, 4, 6], embed=0.40),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, pitch):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = np.array([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = np.array([0, np.sin(np.radians(pitch)), -np.cos(np.radians(pitch))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    up = np.cross(ahead, out)
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, up * np.sign(up[1])


PECTORAL = paired(0.248, 0.0580, 0.0530, 17.5, 6.0)
PELVIC = paired(0.560, 0.0400, 0.0480, 30.0, 6.0)

# The mouth, the mark of the species: a crescent below the snout, as wide as the head. Its right half from the middle to
# the corner as (x, d, y): the crest of the upper lip, and the rim of the lower jaw, which even at rest does not quite meet it.
UPPER = np.array([(0.0, 0.0680, 0.0535), (0.0230, 0.0725, 0.0530), (0.0420, 0.0860, 0.0512), (0.0550, 0.1040, 0.0485), (0.0648, 0.1275, 0.0452)])
LOWER = np.array([(0.0, 0.0775, 0.0488), (0.0205, 0.0815, 0.0490), (0.0380, 0.0930, 0.0492), (0.0520, 0.1085, 0.0484), (0.0634, 0.1265, 0.0466)])
GAPE = 27
BARBELS = [(0.0085, 0.0455, 0.0400), (0.0205, 0.0490, 0.0430)]  # x, d, length


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 3.3, 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    upper = model.bone("upper_jaw", "body", (0, 0.056 * LENGTH, z(0.112)))
    jaw = model.bone("jaw", "body", (0, 0.050 * LENGTH, z(THROAT)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.69)) * LENGTH, z(0.69)))
    model.bone("anal_fin", "rear", (0, float(bot(0.725)) * LENGTH, z(0.725)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])
    parts = fins()

    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=FLANK)
    for i, flat in enumerate(loft.flat):
        flat[:, 0] += (WAY[i] - STATIONS[i]) * LENGTH * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)
    mesh_at = lambda i: meshes[sum(i >= first for first in joints[1:])]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(mesh_at(i), points, flat, attrs, side, inside)

    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]  # front of the snout
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, girth[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        chosen = [0, 2, 3, 4, 5, 7] if index == FIRST_CAUDAL else list(range(BELLY + 1))
        ring = loft.rings[index][chosen]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=chosen.index(FLANK))
        painted = loft.flat[index][chosen]
        sleeve.flat = [painted + (DENSITY * reach, 0), painted]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    add_back_scutes(meshes)
    add_upper_lip(upper)
    add_jaw(jaw)
    add_barbels(body)
    eye_far = add_eyes(body)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=eye_far, tolerance=FAR_TOLERANCE)
    model.far["jaw"], model.far["upper_jaw"] = Mesh(), Mesh()
    add_jaw(model.far["jaw"], far=True)
    add_upper_lip(model.far["upper_jaw"], far=True)

    upright = ((0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY)
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), *upright, LAYOUT[name], name, (1, 0, 0))
        if bone in model.far:
            parts[name].add_to(model.far[bone], *upright, LAYOUT[name], name, (1, 0, 0), mirrored=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        origin, out, ahead, up = frame
        for side, more in (("right", {}), ("left", dict(mirror=True, mirrored=True))):
            mesh = model.mesh(f"{name}_{side}")
            parts[name].add_to(mesh, origin, out, ahead, DENSITY, LAYOUT[name], name, up, **more)
            if name == "pectoral":
                far = model.far[f"{name}_{side}"] = Mesh()
                far.faces += mesh.faces
                add_spine(mesh, parts[name], frame, side == "left")
    return model, parts


FAR_TOLERANCE = 0.0088
SCUTE_SIZE = (26.0, 9.0)  # texels along and across half a plate of the back


def add_back_scutes(meshes):
    """Each plate of the back is a low, worn roof that rises backwards to a blunt point."""
    x0, y0 = LAYOUT["scute"]
    for index, (start, end) in enumerate(back_scutes()):
        long = 0.90 * (end - start)
        rear = start + 0.6 * long > JOINTS[0]
        high = np.interp(index, [0, 2, 6, BACK_SCUTES - 1], [0.0028, 0.0052, 0.0052, 0.0034])
        wide = np.interp(index, [0, 2, 6, BACK_SCUTES - 1], [0.0085, 0.0135, 0.0130, 0.0090])
        at = lambda share: start + share * long
        foot = lambda share, lift: np.array([0, (float(np.interp(z(at(share)), *BACK_LINE)) + lift * LENGTH), z(at(share))])
        middle = at(0.55)
        beside = np.array([wide * LENGTH, foot(0.55, 0.0)[1] - wide * 0.13 * LENGTH + 0.02, z(middle)])
        fore, hind, peak = foot(0.0, 0.0004), foot(1.03, 0.0004), foot(0.78, high)
        flat = {"fore": (0.0, 0.0), "hind": (1.0, 0.0), "peak": (0.78, 0.0), "side": (0.55, 1.0)}
        for side in (1, -1):
            points = {"fore": fore, "hind": hind, "peak": peak, "side": beside * (side, 1, 1)}
            for names in (("fore", "side", "peak"), ("side", "hind", "peak")):
                meshes[1 if rear else 0].add([points[n] for n in names], [(x0 + flat[n][0] * SCUTE_SIZE[0], y0 + flat[n][1] * SCUTE_SIZE[1]) for n in names],
                                             outward=(side * 0.4, 1, 0), island="scute", attrs=[flat[n] for n in names], mirrored=index > 0 or side < 0)


BACK_LINE = np.array([(section(d)[0, 2], section(d)[0, 1]) for d in STATIONS]).T  # the ridge, which the arc of the gills shifts


def add_spine(mesh, fin, frame, mirror):
    """The stout first ray of the pectoral fin: a ridge above and below the sheet, running out towards its tip."""
    origin, out, ahead, up = frame
    lead = fin.rays[[1, 5, 11], 1] * (1, 1)
    lead[0] = (-0.004 * LENGTH, -0.0010 * LENGTH)
    rows = [(lead + (0, -0.0010 * LENGTH), [0, 0, 0]), (lead + (-0.0010 * LENGTH, -0.0065 * LENGTH), [0.0058, 0.0042, 0.0]), (lead + (-0.0020 * LENGTH, -0.0160 * LENGTH), [0, 0, 0])]
    flip = np.array([-1.0 if mirror else 1.0, 1, 1])
    for side in (1, -1):
        for (a, high_a), (b, high_b) in zip(rows, rows[1:]):
            for i in (0, 1):
                corners = [(a[i], high_a[i]), (a[i + 1], high_a[i + 1]), (b[i + 1], high_b[i + 1]), (b[i], high_b[i])]
                mesh.add([(origin + p * out + q * ahead + side * h * LENGTH * up) * flip for (p, q), h in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for pq, _ in corners],
                         outward=side * up * flip, island="pectoral", mirrored=True)


def crescent(mesh, island, rows, far, out):
    """A sheet along the mouth: `rows` hold its points from the middle to the corner, row by row, in shares of the length.
    On the texture it lies unrolled, the middle at the left."""
    x0, y0 = LAYOUT[island]
    rows = [np.asarray(row, float) for row in rows]
    guide = rows[out]
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))])
    down = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rows, rows[1:])])])
    chosen = (0, 2, 4) if far else range(len(guide))
    chosen_rows = range(len(rows)) if not far else [r for r in range(len(rows)) if r >= out]
    corner = lambda r, j: (rows[r][j] * LENGTH - (0, 0, 0.5 * LENGTH), (x0 + way[j] * LENGTH * DENSITY, y0 + down[r] * LENGTH * DENSITY), (j, r, *rows[r][j]))
    for r, s in zip(chosen_rows, list(chosen_rows)[1:]):
        for a, b in zip(chosen, list(chosen)[1:]):
            corners = [corner(r, a), corner(r, b), corner(s, b), corner(s, a)]
            # which way the sheet looks: outwards and forwards or down, but its inner side into the mouth
            for side in (1, -1):
                middle = (0, (0.056 if r < out else 0.050) * LENGTH, z(0.104 if r >= out else 0.07))
                more = dict(outward=np.array([side * 0.2, 1, 0.3])) if island == "jaw" and r < out else dict(inside=middle)
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], island=island, attrs=[a for _, _, a in corners], mirrored=far or side < 0, **more)


def add_upper_lip(mesh, far=False):
    """The thick lip of the upper jaw. It reaches up into the head, so that it can be pushed out."""
    x, d, y = UPPER.T
    root = np.stack([x * 0.93, np.minimum(y + 0.0240, 0.0720), d - 0.0050 * np.linspace(1, 0, 5)], axis=1)
    crest = np.stack([x, y, d], axis=1)
    # The inner side turns up into the palate in front, but at the corners hangs down as the wall of the mouth, which
    # fills the opening there when the jaw drops.
    inner = np.stack([x * 0.87, y + [0.0110, 0.0080, -0.0030, -0.0045, -0.0005], d + 0.0090], axis=1)
    crescent(mesh, "lip", [root, crest, inner], far, 0)


def add_jaw(mesh, far=False):
    """The lower jaw: a wide shallow trough whose rounded rim lies behind the upper lip."""
    x, d, y = LOWER.T
    fade = np.linspace(1, 0, 5) ** 0.6
    throat = section(THROAT)[LIP:] / LENGTH
    along = np.linspace(0, 1, 5)
    seat = [0, 0.62, 1.0]
    # where the trough goes into the throat; a little inside it, so that no gap opens
    end = np.stack([np.interp(along, seat, throat[::-1, 0]) * 1.004, np.interp(along, seat, throat[::-1, 1]) - 0.0010, np.full(5, THROAT + 0.0060)], axis=1)
    rim = np.stack([x, y, d], axis=1)
    inner = np.stack([x * 0.86, y - 0.0030 * fade, d + 0.0085 * fade + 0.001], axis=1)
    floor = np.stack([x * 0.90, 0.0400 + 0.008 * along, np.full(5, THROAT + 0.002)], axis=1)
    lip = np.stack([x * 1.01, y - 0.0100 * fade - 0.001, d + 0.0020 * fade], axis=1)
    if far:
        rim[:, 1] += 0.0030 * fade
    chin = 0.45 * lip + 0.55 * end
    chin[:, 1] -= 0.0030 * fade
    chin[:, 0] *= 1.02
    crescent(mesh, "jaw", [floor, inner, rim, lip, chin, end], far, 2)


def add_barbels(mesh):
    """Four long barbels in a row before the mouth, flat as leaves, hanging down and trailing."""
    x0, y0 = LAYOUT["barbel"]
    for index, (x, d, long) in enumerate(BARBELS):
        root = float(np.interp(d, HEAD_AT, HEAD_RING[:, 7, 1]))
        rows = [((x, root + 0.004, d), 0.0026), ((x * 1.12, root - 0.50 * long, d + 0.007), 0.0032), ((x * 1.16, root - 0.94 * long, d + 0.023), 0.0024)]
        for side in (1, -1):
            for r in (0, 1):
                corners = [(r, -1), (r, 1), (r + 1, 1), (r + 1, -1)]
                place = lambda row, edge: np.array([rows[row][0][0] * side + 0.25 * edge * rows[row][1] * side, rows[row][0][1] + (edge * 0.3 * rows[row][1] if row else 0), rows[row][0][2] + edge * rows[row][1]]) * LENGTH - (0, 0, 0.5 * LENGTH)
                mesh.add([place(a, e) for a, e in corners], [(x0 + 4 + 4 * e, y0 + a * 18) for a, e in corners], outward=(side, 0, 0), island="barbel",
                         attrs=[(e, a / 2) for a, e in corners], mirrored=side < 0 or index > 0)


def add_eyes(mesh):
    """Small eyes, slightly domed. Returns the four corners that stand for the right one from afar."""
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    ring_a, ring_b = section(0.060), section(0.082)
    side_of = lambda ring: np.interp(-spot[1], -ring[:, 1], ring[:, 0])
    k = int(np.searchsorted(-ring_b[:, 1], -spot[1]))
    _, normal, _, _ = frame_of([ring_a[k - 1], ring_b[k - 1], ring_b[k], ring_a[k]])
    normal = normal if normal[0] > 0 else -normal
    spot[0] = np.interp(spot[2], [ring_a[3, 2], ring_b[3, 2]], [side_of(ring_a), side_of(ring_b)])
    along = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(6) * 60)
    outer, inner = [point(1.0, a, -0.015) for a in angles], [point(0.68, a, 0.075) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point(0.95, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

# from the ridge of the back to the middle of the belly, by the points of the ring
ROUND = ([0.0, 1.0, 2.0, 2.85, 3.4, 4.0, 4.6, 5.3, 6.0, 7.0],
         [(48, 57, 64), (52, 62, 69), (60, 71, 78), (78, 89, 95), (158, 165, 166), (198, 201, 197), (220, 220, 213), (230, 228, 220), (236, 234, 227), (238, 236, 230)])
PALE = (196, 194, 186)  # the hem of the fins
GIRTHS = [np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(section(d)[:, :2], axis=0).T))]) / LENGTH for d in STATIONS]


def way_to(point, ring):
    """How far round the body a point of the ring lies from the middle of the back, in shares of the length."""
    return np.interp(ring, np.arange(len(GIRTHS)), [girth[point] for girth in GIRTHS])


def plates(count, off, high):
    """Plates of a row, seen flat: kites with their tip behind. Returns how much of a plate lies at a place, how
    far along it that is and how far from its middle line."""
    u = count - np.floor(count)
    half = high * np.interp(u, [0.0, 0.10, 0.40, 1.0], [0.0, 0.25, 1.0, 0.04])
    return paintkit.step(0.0010, -0.0006, np.abs(off) - half), u, np.abs(off) / np.maximum(high, 1e-6)


def specks(a, b, size, seed, chance):
    """Scattered small bones in the skin: one at most in each cell, 0 beside and 1 on them."""
    out = np.zeros(np.shape(a))
    ca, cb = np.floor(a / size), np.floor(b / size)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x, y = ca + i, cb + j
            here = paintkit.cell_random(x, y, seed) < chance
            px, py = (x + 0.2 + 0.6 * paintkit.cell_random(x, y, seed + 1)) * size, (y + 0.2 + 0.6 * paintkit.cell_random(x, y, seed + 2)) * size
            radius = 0.0011 + 0.0011 * paintkit.cell_random(x, y, seed + 3)
            out = np.maximum(out, here * paintkit.step(radius + 0.0006, radius - 0.0006, np.hypot(a - px, b - py)))
    return out


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    r = t * way_to(BELLY, ring)
    trunk = paintkit.step(GILLS + 0.9, GILLS + 1.4, ring)
    a, b = d * LENGTH, r * LENGTH

    # The dark back ends in a torn edge near the plates of the flank; the tail stays dark almost to its lower edge.
    level = k * np.interp(d, [0.0, 0.05, 0.12, 0.20, 0.26, 0.78, 0.90, 1.0], [0.86, 0.92, 0.98, 1.0, 1.0, 1.0, 0.80, 0.70])
    edge = paintkit.step(0.8, 2.6, k) * paintkit.step(5.6, 4.0, k)
    level = level + edge * (0.95 * (paintkit.noise(a * 0.55, b * 1.1, 3) - 0.5) + 0.55 * (paintkit.noise(a * 1.7, b * 2.1, 6) - 0.5))
    colour = paintkit.ramp(level, *ROUND)
    upper = paintkit.step(3.6, 2.2, k)
    # greenish and brown clouds above, and paler worn patches on the flank
    colour = paintkit.mix(colour, (66, 78, 68), 0.45 * upper * paintkit.noise(a * 0.45, b * 0.6, 4))
    colour = paintkit.mix(colour, (90, 86, 78), 0.40 * upper * paintkit.step(0.45, 0.95, paintkit.noise(a * 1.1, b * 1.3, 8)))
    middle = paintkit.step(2.4, 3.2, k) * paintkit.step(6.2, 5.0, k)
    colour = paintkit.mix(colour, (120, 126, 126), 0.42 * middle * trunk * paintkit.step(0.50, 0.90, paintkit.noise(a * 0.9, b * 1.4, 9)))
    # fine denticles, felt as grain rather than seen one by one
    grain = 0.10 * (paintkit.noise(a * 5, b * 5, 2) - 0.5) + 0.075 * (paintkit.noise(a * 17, b * 17, 5) - 0.5) * paintkit.step(6.4, 4.8, k)
    colour *= (1 + grain)[..., None]

    # The muscles show below the row of the flank as slanting folds.
    fold = np.sin(2 * np.pi * (d + 0.30 * np.abs(r - 0.115)) / 0.0135 + 2.2 * paintkit.noise(a * 0.8, b * 0.8, 12))
    colour *= (1 - 0.055 * np.clip(fold, 0, 1) * trunk * paintkit.step(3.1, 3.7, k) * paintkit.step(6.3, 5.2, k) * paintkit.step(0.76, 0.66, d))[..., None]

    flank = r - way_to(FLANK, ring)
    # Rough star-shaped bones in the skin of the back, in loose rows.
    star = specks(d + 0.35 * r, r, 0.0115, 11, 0.55) * paintkit.step(0.25, 0.7, k) * paintkit.step(FLANK - 0.10, FLANK - 0.45, k) * trunk * paintkit.step(0.80, 0.70, d)
    colour = paintkit.mix(colour, (112, 120, 120), 0.32 * star)

    # Plates of the flank: pale, small and worn, each with a shadow round it.
    high = np.interp(d, [0.24, 0.30, 0.50, 0.70, 0.84], [0.0040, 0.0066, 0.0062, 0.0046, 0.0032])
    span = (d > ROWS["flank"][0]) & (d < ROWS["flank"][1]) & (ring > GILLS + 1)
    high = high * (0.75 + 0.45 * paintkit.cell_random(np.floor(flank_count(d)), np.zeros_like(d), 61))  # no two are worn alike
    inside, u, off = plates(flank_count(d), flank, high)
    around, _, _ = plates(flank_count(d), flank - 0.0008, high * 1.5)
    colour = paintkit.mix(colour, (78, 86, 89), 0.45 * np.clip(around - inside, 0, 1) * span)
    plate = paintkit.ramp(u, [0.0, 0.45, 1.0], [(150, 152, 146), (188, 189, 181), (212, 211, 201)]) * (1.05 - 0.16 * np.clip(off, 0, 1))[..., None]
    colour = paintkit.mix(colour, plate, 0.80 * inside * span)

    # Plates beside the belly: worn flat, pale on pale.
    keel = r - way_to(KEEL, ring) + 0.004
    span = (d > ROWS["belly"][0]) & (d < ROWS["belly"][1])
    inside, u, off = plates(belly_count(d), keel, 0.0085)
    around, _, _ = plates(belly_count(d), keel, 0.0118)
    colour = paintkit.mix(colour, (160, 158, 149), 0.50 * np.clip(around - inside, 0, 1) * span)
    colour = paintkit.mix(colour, paintkit.ramp(u, [0, 0.5, 1], [(208, 206, 197), (230, 228, 219), (240, 238, 231)]), 0.80 * inside * span)

    colour = paint_head(colour, x, y, d, k, ring, r, a, b)

    # The upper edge of the tail carries a row of narrow scales.
    crest = (d > 0.85) & (k < 1.8)
    colour = paintkit.mix(colour, (112, 120, 122), 0.20 * crest * ((d * 150) % 1 < 0.45))
    # soft shadows at the foot of the dorsal fin and under the pectorals
    return colour * (1 - 0.14 * paintkit.step(0.012, 0.004, r) * paintkit.step(0.635, 0.650, d) * paintkit.step(0.758, 0.745, d))[..., None]


def paint_head(colour, x, y, d, k, ring, r, a, b):
    head = ring < GILLS + 0.001
    snout = paintkit.step(0.075, 0.0, d)
    # Cheek: blotched with ochre and pale flesh, darker again at the edge of the roof.
    cheek = head * paintkit.step(2.5, 3.4, k) * paintkit.step(6.0, 5.0, k) * paintkit.step(0.070, 0.105, d)
    colour = paintkit.mix(colour, (164, 142, 112), 0.62 * cheek * paintkit.step(0.35, 0.75, paintkit.noise(a * 0.75 + 1, b * 0.9, 21)))
    colour = paintkit.mix(colour, (186, 158, 142), 0.45 * cheek * paintkit.step(0.50, 0.85, paintkit.noise(a * 1.6, b * 1.7, 22)))
    # The skin of the roof is thick: only soft dents tell of the bones below.
    roof = head * paintkit.step(3.0, 2.0, k) * paintkit.step(0.040, 0.080, d)
    colour *= (1 - 0.12 * roof * (paintkit.noise(a * 1.4 + 3, b * 1.6, 23) - 0.35))[..., None]
    for line in ([(0.100, 0.000), (0.126, 0.022), (0.160, 0.020), (0.200, 0.004)], [(0.126, 0.022), (0.108, 0.036)], [(0.160, 0.020), (0.186, 0.046)]):
        seam, _ = paintkit.polyline_distance(d, r, line)
        colour = paintkit.mix(colour, (46, 52, 55), 0.22 * head * paintkit.step(0.0045, 0.0008, seam))
    # The tip of the snout is pale, yellowish to pink.
    pale = np.clip(snout ** 1.6 * 1.25 * (0.75 + 0.5 * paintkit.noise(a * 1.8, b * 1.8, 24)), 0, 1)
    colour = paintkit.mix(colour, paintkit.ramp(k, [0, 3, 5, 7], [(176, 152, 128), (206, 174, 148), (228, 204, 184), (234, 216, 200)]), 0.90 * pale)
    pits = specks(d, r, 0.0075, 31, 0.55) * paintkit.step(0.068, 0.050, d) * (d > 0.012) * paintkit.step(0.6, 1.4, k)
    colour = paintkit.mix(colour, (124, 108, 98), 0.42 * pits)

    # The palate, and the back wall of the mouth down to the throat.
    inside = (k > LIP + 0.04) * (d > np.interp(x, UPPER[:, 0], UPPER[:, 1]) + 0.003) * (ring < CORNER + 0.95)
    colour = np.where((inside > 0)[..., None], paintkit.ramp(d, [0.070, 0.095, 0.125], [(150, 104, 96), (112, 66, 64), (58, 32, 34)]), colour)
    # a crease from the corner of the mouth up the cheek
    crease, _ = paintkit.polyline_distance(d, y, [(0.119, 0.050), (0.134, 0.060), (0.139, 0.074)])
    colour = paintkit.mix(colour, (84, 72, 68), 0.34 * head * (k > 3) * paintkit.step(0.0050, 0.0006, crease))

    # The gill cover: a great soft flap with a few folds and a pale hem.
    centre = np.array([0.150, 0.1330])
    angle, far = np.arctan2(y - centre[1], d - centre[0]), np.hypot(d - centre[0], y - centre[1])
    cover = head * paintkit.step(1.9, 2.4, k) * paintkit.step(6.4, 5.6, k) * paintkit.step(0.146, 0.158, d - 0.22 * (0.130 - y))
    colour *= (1 - 0.075 * cover * (np.sin(angle * 13 + 2 * paintkit.noise(a, b, 25)) > 0.35) * (far > 0.018))[..., None]
    front = np.abs(d - 0.22 * (0.130 - y) - 0.150)
    colour *= (1 - 0.11 * head * paintkit.step(0.0080, 0.001, front) * paintkit.step(2.0, 2.6, k) * paintkit.step(5.8, 5.0, k))[..., None]
    lit = paintkit.step(GILLS - 0.40, GILLS - 0.15, ring) * head * paintkit.step(1.4, 2.4, k) * paintkit.step(7.0, 6.0, k)
    colour = paintkit.mix(colour, (188, 180, 168), 0.45 * lit)
    # the slit behind it, dark with a breath of red; below the throat the two covers meet, so there it only fades
    slit = (ring > GILLS + 0.001) * (ring < GILLS + 1)
    deep = np.interp(k, [1.0, 1.7, 2.3, 4.2, 5.2, 6.2, 7.0], [0.0, 0.45, 0.94, 0.90, 0.62, 0.34, 0.22])
    colour = paintkit.mix(colour, paintkit.ramp(k, [1.5, 3.0, 5.5], [(30, 24, 26), (54, 30, 31), (44, 28, 30)]), deep * slit)
    colour *= (1 - 0.26 * paintkit.step(GILLS + 1.40, GILLS + 1.0, ring) * (ring >= GILLS + 1) * paintkit.step(0.8, 2.2, k) * paintkit.step(6.5, 5.5, k))[..., None]

    # Socket of the eye, and before it the two nostrils, the hind one a slanting slit.
    socket = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"]) * LENGTH / EYE["high"])
    side = (k > 1.0) * (k < 4.6) * (d < 0.12)
    colour = paintkit.mix(colour, (62, 64, 64), 0.45 * side * paintkit.step(2.4, 1.3, socket))
    slope = d - 0.0655 + 0.35 * (y - 0.0935)
    hole = np.hypot(slope / 0.0025, (y - 0.0935) / 0.0048)
    small = np.hypot((d - 0.0570) / 0.0024, (y - 0.0935) / 0.0025)
    colour = paintkit.mix(colour, (120, 116, 108), 0.30 * side * (np.minimum(hole, small) < 1.6))
    return np.where((side * (np.minimum(hole, small) < 1.0) > 0)[..., None], (30, 28, 30), colour)


def paint_scute(attrs):
    """A plate of the back: sunk into the dark skin at its feet, worn pale along the keel."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(v, [0.0, 0.25, 0.65, 1.0], [(146, 150, 145), (112, 118, 117), (78, 86, 89), (56, 65, 71)])
    colour = paintkit.mix(colour, (58, 67, 73), 0.80 * paintkit.step(0.50, 0.05, u))
    colour = paintkit.mix(colour, (176, 178, 170), 0.50 * paintkit.step(0.36, 0.08, np.hypot(u - 0.80, v * 0.8)))
    return colour * (1 - 0.08 * (np.sin(np.arctan2(v, u - 0.78) * 11) > 0.2) * (v > 0.16))[..., None]


def paint_lip(attrs):
    """The upper lip: thick, cream-coloured, with a fold along it; dark where it turns into the mouth."""
    j, row = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(row, [0.0, 0.45, 0.70, 1.0, 1.25, 1.55], [(196, 184, 168), (186, 168, 150), (214, 194, 174), (234, 216, 196), (168, 112, 102), (84, 46, 47)])
    colour *= (1 + 0.16 * (paintkit.noise(j * 1.6, row * 5, 52) - 0.5) - 0.07 * paintkit.step(0.10, 0.03, np.abs(row - 0.66 - 0.05 * np.sin(j * 3))))[..., None]
    return paintkit.mix(colour, (150, 132, 118), 0.45 * paintkit.step(3.3, 4.0, j))


def paint_jaw(attrs):
    """The lower jaw: dark flesh inside, a thick lip that is broken in the middle, and the white chin."""
    j, row, x, y, d = (attrs[..., i] for i in range(5))
    colour = paintkit.ramp(row, [0.0, 1.0, 1.55, 2.0, 2.8, 3.25, 4.0, 5.0], [(58, 32, 34), (124, 72, 68), (196, 146, 134), (232, 210, 192), (224, 204, 186), (206, 198, 186), (228, 224, 214), (234, 231, 223)])
    chin = paintkit.step(2.9, 3.3, row)
    colour *= (1 + 0.12 * (1 - chin) * (paintkit.noise(j * 1.6, row * 4, 53) - 0.5) + 0.08 * chin * (paintkit.noise(x * LENGTH * 2.2, d * LENGTH * 2.2, 51) - 0.5))[..., None]
    colour = paintkit.mix(colour, (164, 140, 128), 0.55 * paintkit.step(0.55, 0.30, j) * (row > 1.9) * (row < 3.1))
    # the crease below the lip
    colour = paintkit.mix(colour, (150, 132, 122), 0.55 * paintkit.step(0.22, 0.05, np.abs(row - 3.12)) * paintkit.step(0.4, 0.9, j))
    return paintkit.mix(colour, (176, 164, 148), 0.40 * paintkit.step(3.0, 4.0, j) * (row > 2.4))


def paint_eye(attrs):
    """A small golden iris round a dark round pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, 0.0, 1.0], [(196, 178, 128), (170, 152, 104), (124, 110, 80)])
    colour = np.where((np.hypot(a / (0.55 * EYE["long"]), b / (0.57 * EYE["high"])) < 1)[..., None], (15, 15, 18), colour)
    colour = np.where((rim > 0.84)[..., None], (44, 42, 42), colour)
    colour = np.where((rim > 1.10)[..., None], (84, 84, 80), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.055)) < 0.0220)[..., None], (228, 230, 228), colour)


def paint_barbel(attrs):
    """A leaf: broad below the middle, its edges a little ragged; the rest is cut away."""
    e, v = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(v, [0, 0.4, 1], [(190, 170, 150), (218, 202, 184), (236, 226, 212)])
    return colour * (1 - 0.14 * (np.abs(e) > 0.45))[..., None], np.abs(e) < np.interp(v, [0, 0.35, 0.6, 0.85, 1.0], [0.62, 0.62, 1.01, 0.80, 0.30])


def paint_fin(name, m):
    """Grey skin over many fine rays, darkest along the foot, with a pale hem."""
    ramps = {"dorsal": [(62, 71, 77), (78, 86, 90), (90, 96, 98)], "anal": [(192, 184, 174), (164, 160, 154), (138, 138, 135)], "caudal": [(72, 81, 86), (84, 91, 95), (94, 100, 102)],
             "pectoral": [(76, 83, 87), (82, 89, 92), (92, 97, 98)], "pelvic": [(142, 142, 138), (118, 121, 120), (108, 112, 112)]}
    along = np.clip(m.along, 0, 1)
    colour = paintkit.ramp(along, [0.0, 0.45, 1.0], ramps[name])
    if name == "caudal":  # the lower lobe is paler than the upper one
        colour = paintkit.mix(colour, (142, 138, 133), 0.45 * paintkit.step(0.42, 0.16, m.position))
    colour *= (1 + 0.12 * (paintkit.noise(m.position * 24, along * 4, 41) - 0.5) + 0.05 * (paintkit.noise(m.position * 90, along * 24, 42) - 0.5))[..., None]
    # two or three rays to each that carries the outline
    lines = {"caudal": 2, "pectoral": 1}.get(name, 1)
    beat = np.abs((m.across * lines) % 1 - 0.5) * m.gap / lines
    colour *= (1 - 0.095 * (beat < 0.026) * (m.gap / lines > 0.10) * paintkit.step(0.04, 0.14, along))[..., None]
    colour = paintkit.mix(colour, PALE, 0.72 * paintkit.step(0.86, 0.99, along + 0.05 * (paintkit.noise(m.position * 40, along * 0, 43) - 0.5)))
    lead = {"dorsal": 0.10, "anal": 0.10, "caudal": 0.05, "pectoral": 0.20, "pelvic": 0.13}[name]  # the stiff leading edge
    colour = paintkit.mix(colour, PALE, 0.80 * paintkit.step(lead, lead * 0.45, m.position) * (0.6 + 0.4 * along))
    colour *= (1 - 0.13 * paintkit.step(0.20, 0.0, along))[..., None]
    ragged = 1.0 - 0.018 * (np.sin(np.pi * m.across) if name != "caudal" else 0)
    return colour, m.inside & (m.along <= ragged)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("scute", paint_scute), ("jaw", paint_jaw), ("lip", paint_lip), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    cut = {name: lambda attrs, n=name: paint_fin(n, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[n].rays)) for name in parts}
    cut["barbel"] = paint_barbel
    for name, painter in cut.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
SWING_AT = [0, 0.2, 0.43, 0.60, 0.752, 0.840, 1.0]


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
    share = 0.25 / JOINTS[0]
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[0], phase) * share), 0.0, 0))


def animations():
    clips = {}

    # Hovering in open water on slow strokes of the broad pectoral fins, the tail hardly stirring.
    idle = animkit.Clip(3.0, 30)
    undulate(idle, (SWING_AT, [0.002, 0.002, 0.004, 0.008, 0.013, 0.018, 0.028]), 1.2)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (8 * animkit.sine(phase, 1, 70), 0, s * (2 + 10 * animkit.sine(phase, 1))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * (2 + 4 * animkit.sine(phase, 1, 120))))
    idle.rotate("jaw", lambda phase: (0.5 + 2.5 * max(0.0, animkit.sine(phase, 1, 30)), 0, 0))
    clips["idle"] = idle

    # Cruising, half a length a second: stately beats of the rear half, the pectoral fins held out as wings.
    swim = animkit.Clip(1.25, 26)
    undulate(swim, (SWING_AT, [0.010, 0.006, 0.013, 0.030, 0.050, 0.064, 0.092]), 1.15)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 4, 0))
    clips["swim"] = swim

    dart = animkit.Clip(0.4, 14)
    undulate(dart, (SWING_AT, [0.021, 0.012, 0.025, 0.050, 0.074, 0.091, 0.124]), 1.2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, sign * 12))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 16, sign * 6))
    dart.hold("dorsal_fin_2", "rotation", (-7, 0, 0))
    clips["dart"] = dart

    # On land it lies on its side, the lower fins pressed under it, and beats head and tail off the ground.
    flop = animkit.Clip(2.4, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.80 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -13), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    # the lower fins lie flat on the ground beside the belly, the upper ones hang a little
    flop.hold("pectoral_left", "rotation", (0, 0, 64))
    flop.hold("pelvic_left", "rotation", (0, 0, 56))
    flop.rotate("pectoral_right", lambda phase: (0, 26, -48 + 12 * curl(phase)))
    flop.hold("pelvic_right", "rotation", (0, 15, -38))
    clips["flop"] = flop

    # Sucking in a fish: the whole mouth is pushed out, down and forwards, while the chin drops.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("jaw", "position", (0, -0.10, -0.06))
    gape.hold("upper_jaw", "rotation", (5, 0, 0))
    gape.hold("upper_jaw", "position", (0, -0.12, -0.12))
    clips["gape"] = gape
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
    sturgeon, fin_parts = build()
    replaced = sum(len(sturgeon.mesh(name).faces) for name in sturgeon.far)
    print(f"{len(sturgeon.faces())} faces, {sturgeon.far_faces()} from afar; {sum(len(m.faces) for m in sturgeon.far.values())} replace {replaced}")
    if args.layout:
        for part in sorted({face.island for face in sturgeon.faces()}):
            corners = np.concatenate([face.uvs for face in sturgeon.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1), sum(face.island == part for face in sturgeon.faces()))
    else:
        check_layout(sturgeon)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", sturgeon.json(bounds=(3, 1.5, 0.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(sturgeon) if args.layout else paint(sturgeon, fin_parts)))
