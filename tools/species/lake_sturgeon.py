"""Lake sturgeon (Acipenser fulvescens): model, texture and animations.

    python tools/species/lake_sturgeon.py            writes the three asset files
    python tools/species/lake_sturgeon.py --layout   writes a texture that shows the layout instead

A fish of 130 cm total length at real size: 16 units to the block, so 20.8 units from the snout to the tip
of the upper lobe of the tail. Proportions are shares of that length, `d` behind the tip of the snout and
`y` above the ground, measured on photographs of whole grown fish from the side, breadths on one from above.
Grown lake sturgeons are smooth: their plates are low, blunt and of the colour of the skin around them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "lake_sturgeon"
WIDTH, HEIGHT = 512, 512
DENSITY = 41.5    # texels per unit: 863 along the fish, in two pieces
EYE_DENSITY = 80
LENGTH = 20.8


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh in the upper lobe of the tail: height of the middle of the back and of
# the belly, half width. The scutes stand on top of it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0630, 0.0575, 0.0045),
    (0.006, 0.0690, 0.0515, 0.0140),
    (0.020, 0.0745, 0.0475, 0.0220),
    (0.045, 0.0825, 0.0425, 0.0305),
    (0.070, 0.0915, 0.0390, 0.0375),
    (0.100, 0.1035, 0.0360, 0.0445),
    (0.145, 0.1195, 0.0320, 0.0525),
    (0.202, 0.1350, 0.0285, 0.0580),
    (0.211, 0.1370, 0.0280, 0.0560),
    (0.250, 0.1430, 0.0265, 0.0578),
    (0.310, 0.1490, 0.0250, 0.0590),
    (0.375, 0.1500, 0.0245, 0.0580),
    (0.450, 0.1465, 0.0260, 0.0540),
    (0.520, 0.1395, 0.0300, 0.0480),
    (0.590, 0.1305, 0.0355, 0.0405),
    (0.650, 0.1215, 0.0420, 0.0335),
    (0.700, 0.1130, 0.0480, 0.0275),
    (0.750, 0.1045, 0.0535, 0.0215),
    (0.795, 0.0990, 0.0585, 0.0172),
    (0.840, 0.1040, 0.0650, 0.0135),
    (0.870, 0.1160, 0.0800, 0.0106),
    (0.905, 0.1345, 0.1050, 0.0074),
    (0.945, 0.1550, 0.1350, 0.0043),
    (0.985, 0.1745, 0.1670, 0.0014),
])
JOINTS = (0.450, 0.750, 0.840)  # body | rear | tail | tail fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Behind the head the fish has five edges: the scutes of the back,
# those of the flanks on the third point and those of the belly on the sixth.
SHAPES = {
    0.000: [(0.50, 0.05), (0.84, 0.24), (1.00, 0.50), (1.00, 0.72), (0.84, 0.92), (0.48, 1.00)],
    0.045: [(0.40, 0.04), (0.70, 0.19), (0.90, 0.45), (1.00, 0.72), (0.95, 0.92), (0.60, 1.00)],
    0.085: [(0.37, 0.03), (0.66, 0.16), (0.87, 0.41), (1.00, 0.70), (0.95, 0.92), (0.60, 1.00)],
    0.145: [(0.36, 0.04), (0.67, 0.16), (0.90, 0.38), (1.00, 0.65), (0.93, 0.89), (0.61, 1.00)],
    0.202: [(0.35, 0.055), (0.67, 0.17), (0.92, 0.35), (1.00, 0.61), (0.91, 0.86), (0.61, 0.99)],
    0.211: [(0.35, 0.06), (0.67, 0.17), (0.92, 0.32), (0.93, 0.60), (0.83, 0.85), (0.60, 0.98)],
    0.250: [(0.34, 0.07), (0.69, 0.20), (0.96, 0.36), (0.98, 0.61), (0.88, 0.83), (0.62, 0.97)],
    0.375: [(0.33, 0.08), (0.69, 0.225), (0.985, 0.42), (0.99, 0.64), (0.86, 0.85), (0.59, 0.97)],
    0.590: [(0.34, 0.095), (0.70, 0.255), (1.00, 0.45), (0.96, 0.65), (0.81, 0.85), (0.53, 0.97)],
    0.750: [(0.38, 0.11), (0.74, 0.28), (1.00, 0.46), (0.94, 0.65), (0.77, 0.84), (0.46, 0.97)],
    0.840: [(0.45, 0.12), (0.80, 0.29), (1.00, 0.46), (0.94, 0.65), (0.74, 0.84), (0.40, 0.98)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
FLANK, KEEL, BELLY = 3, 6, 7  # points of the ring: scutes of the flank, scutes of the belly, middle of the belly
# The edge of the gill cover is an arc: how far its points lie behind the rest of their ring.
ARC = np.array([-0.0270, -0.0215, -0.0110, 0.0030, 0.0095, 0.0040, -0.0150, -0.0300])
ARC_AT = ([0.070, 0.100, 0.145, 0.202, 0.211, 0.250], [0.0, 0.10, 0.45, 1.0, 1.0, 0.0])


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring across the body, in units. Where the tail is thin, two of its points lie on their neighbours,
    which saves the faces between them."""
    shares = [(0.0, 0.0), *(tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])), (0.0, 1.0)]
    behind = ARC * np.interp(d, *ARC_AT)
    ring = np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d + b)) for (fx, fy), b in zip(shares, behind)])
    if d > JOINTS[1] + 0.001:
        ring[1], ring[6] = ring[0], ring[7]
    return ring


FRONT = (0.000, 0.006, 0.020, 0.045, 0.070, 0.100, 0.145, 0.202, 0.211, 0.250, 0.310, 0.375, 0.450)
BACK = (0.450, 0.520, 0.590, 0.650, 0.700, 0.750, 0.795, 0.840, 0.870, 0.905, 0.945, 0.985)
SPLIT = len(FRONT)  # the skin is two pieces on the texture, so the ring between them is there twice
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards: there the texture advances with the way along it.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(half_width(STATIONS)) * (STATIONS[1:] < 0.1)))])
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])
GILLS = FRONT.index(0.202)

EYE = dict(d=0.0850, y=0.0745, long=0.168, high=0.155)  # half axes in units
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 188), "dorsal": (3, 365), "anal": (116, 366), "pectoral": (216, 376), "caudal": (333, 292), "pelvic": (437, 404),
          "eye": (424, 6), "scute": (424, 48), "jaw": (424, 76), "barbel": (480, 48), "row_front": (3, 498), "row_back": (3, 485)}

# ---------------------------------------------------------------------------------------------
# The rows of bony plates.

BACK_SCUTES, FLANK_SCUTES, BELLY_SCUTES = 13, 36, 9
ROWS = {"flank": (0.207, 0.836), "belly": (0.262, 0.545)}


def back_scutes():
    """Where each plate of the back begins and ends: the largest over the fore part, none behind the dorsal fin."""
    edges = np.interp(np.linspace(0, 1, BACK_SCUTES + 1), [0, 0.5, 1], [0.208, 0.425, 0.640])
    return list(zip(edges, edges[1:]))


def flank_count(d):
    """How many plates of the flank lie before a place: they grow smaller towards the tail,
    and a joint of the body lies between two of them."""
    u = np.clip((d - ROWS["flank"][0]) / (ROWS["flank"][1] - ROWS["flank"][0]), 0, 1)
    return FLANK_SCUTES * (0.738 * u + 0.262 * u * u)


def belly_count(d):
    return BELLY_SCUTES * (d - ROWS["belly"][0]) / (ROWS["belly"][1] - ROWS["belly"][0])


def flank_reach(d):
    """How far the points of the plates stand off the flank."""
    return np.interp(d, [0.20, 0.26, 0.45, 0.70, 0.84], [0.0024, 0.0036, 0.0036, 0.0030, 0.0020])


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
    dorsal = [(back(0.652), (0.662, 0.1300)), (back(0.659), (0.684, 0.1495)), (back(0.668), (0.707, 0.1690)), (back(0.679), (0.726, 0.1790)),
              (back(0.692), (0.735, 0.1730)), (back(0.706), (0.735, 0.1540)), (back(0.721), (0.740, 0.1350)), (back(0.735), (0.753, 0.1200)), (back(0.746), (0.766, 0.1085))]
    anal = [(belly(0.682), (0.694, 0.0385)), (belly(0.689), (0.719, 0.0220)), (belly(0.698), (0.745, 0.0095)), (belly(0.709), (0.765, 0.0040)),
            (belly(0.721), (0.773, 0.0110)), (belly(0.733), (0.769, 0.0270)), (belly(0.744), (0.768, 0.0410)), (belly(0.752), (0.767, 0.0520))]
    caudal = [((0.806, 0.0620), (0.826, 0.0475)), ((0.816, 0.0645), (0.850, 0.0280)), ((0.827, 0.0670), (0.877, 0.0085)), ((0.838, 0.0700), (0.899, 0.0020)),
              ((0.849, 0.0745), (0.908, 0.0150)), ((0.860, 0.0800), (0.907, 0.0370)), ((0.873, 0.0890), (0.907, 0.0580)), ((0.890, 0.1005), (0.919, 0.0760)),
              ((0.912, 0.1160), (0.944, 0.0985)), ((0.938, 0.1350), (0.970, 0.1250)), ((0.962, 0.1530), (0.990, 0.1510)), ((0.980, 0.1680), (1.0000, 0.1725)), ((0.984, 0.1715), (0.9965, 0.1800))]
    # Paired fins: p runs outwards from the flank, q forwards.
    pectoral = [((0.0, 0.0), (0.030, -0.0090)), ((0.0, -0.003), (0.068, -0.0240)), ((0.0, -0.008), (0.104, -0.0450)), ((0.0, -0.013), (0.126, -0.0670)),
                ((0.0, -0.019), (0.131, -0.0870)), ((0.0, -0.025), (0.114, -0.1010)), ((0.0, -0.032), (0.080, -0.1030)), ((0.0, -0.039), (0.044, -0.0930)), ((0.0, -0.046), (0.016, -0.0750))]
    pelvic = [((0.0, 0.0), (0.016, -0.0110)), ((0.0, -0.005), (0.038, -0.0310)), ((0.0, -0.011), (0.054, -0.0540)), ((0.0, -0.018), (0.056, -0.0720)),
              ((0.0, -0.025), (0.040, -0.0810)), ((0.0, -0.032), (0.020, -0.0760)), ((0.0, -0.038), (0.006, -0.0620))]
    return {
        "dorsal": fan(dorsal, [0, 2, 4, 6, 8], embed=0.30),
        "anal": fan(anal, [0, 2, 4, 7], embed=0.25),
        "caudal": fan(caudal, [0, 1, 2, 4, 6, 7, 9, 11, 12], embed=0.12),
        "pectoral": fan(pectoral, [0, 2, 4, 6, 8], embed=0.42),
        "pelvic": fan(pelvic, [0, 2, 4, 6], embed=0.32),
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


PECTORAL = paired(0.226, 0.0470, 0.0455, 17.0, 6.0)
PELVIC = paired(0.560, 0.0310, 0.0420, 28.0, 5.0)

# The mouth is a short soft tube below the head: the right half of its rim, from the front to the back, as (x, d).
MOUTH = [(0.0, 0.0850), (0.0140, 0.0870), (0.0225, 0.0980), (0.0180, 0.1110), (0.0, 0.1145)]
MOUTH_MIDDLE = 0.0998
MOUTH_DEEP = 0.0058
BARBELS = [(0.0065, 0.0500, 0.0385), (0.0195, 0.0545, 0.0395)]  # x, d, length


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 1.55, 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, float(bot(0.119)) * LENGTH, z(0.119)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.69)) * LENGTH, z(0.69)))
    model.bone("anal_fin", "rear", (0, float(bot(0.705)) * LENGTH, z(0.705)))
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
    add_rows(loft, mesh_at)
    add_mouth(jaw)
    add_barbels(body)
    eye_far = add_eyes(body)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=eye_far, tolerance=FAR_TOLERANCE)
    model.far["jaw"] = Mesh()
    add_mouth(model.far["jaw"], far=True)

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


FAR_TOLERANCE = 0.0075
SCUTE_SIZE = (30.0, 9.5)  # texels along and across half a plate of the back


def add_back_scutes(meshes):
    """Each plate of the back is a low roof whose ridge rises backwards to a blunt end. They are too low to be seen
    from afar, so the simple version goes without them."""
    x0, y0 = LAYOUT["scute"]
    flat = {"fore": (0.0, 0.0), "hind": (1.0, 0.0), "peak": (0.72, 0.0), "side": (0.52, 1.0)}
    for index, (start, end) in enumerate(back_scutes()):
        long = 0.96 * (end - start)
        high = np.interp(index, [0, 3, 8, BACK_SCUTES - 1], [0.0030, 0.0046, 0.0045, 0.0034])
        wide = np.interp(index, [0, 3, 8, BACK_SCUTES - 1], [0.0140, 0.0150, 0.0130, 0.0095])
        foot = lambda share, lift: np.array([0, (float(top(start + share * long)) + lift) * LENGTH, z(start + share * long)])
        middle = start + 0.52 * long
        # its corners lie on the slope of the back beside the ridge
        ring = section(middle)
        beside = np.array([wide * LENGTH, np.interp(wide * LENGTH, ring[:3, 0], ring[:3, 1]) + 0.015, z(middle)])
        for side in (1, -1):
            points = {"fore": foot(0.0, 0.0005), "hind": foot(1.03, 0.0005), "peak": foot(0.72, high), "side": beside * (side, 1, 1)}
            for names in (("fore", "side", "peak"), ("side", "hind", "peak")):
                meshes[int(start + 0.6 * long > JOINTS[0])].add([points[n] for n in names], [(x0 + flat[n][0] * SCUTE_SIZE[0], y0 + flat[n][1] * SCUTE_SIZE[1]) for n in names],
                                                           outward=(side * 0.4, 1, 0), island="scute", attrs=[flat[n] for n in names], mirrored=index > 0 or side < 0)


def add_rows(loft, mesh_at):
    """The low points of the plates on the flank: a narrow sheet, sawn out by the alpha of the texture."""
    first, last = ROWS["flank"]
    out = unit((1, 0.25, 0))
    for i in range(len(loft.rings) - 1):
        a, b = max(STATIONS[i], first), min(STATIONS[i + 1], last)
        if i == SPLIT - 1 or b - a < 1e-6:
            continue
        island, origin = ("row_front", first) if i < SPLIT else ("row_back", JOINTS[0])
        x0, y0 = LAYOUT[island]
        corners = []
        for d, outer in ((a, 0), (b, 0), (b, 1), (a, 1)):
            share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
            spot = loft.rings[i][FLANK] * (1 - share) + loft.rings[i + 1][FLANK] * share
            far = float(flank_reach(d)) if outer else -0.0025
            corners.append((spot + out * far * LENGTH, (x0 + (d - origin) * LENGTH * DENSITY, y0 + (0.0100 - far) * LENGTH * DENSITY), (d, far)))
        for side in (1, -1):
            mesh_at(i).add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(0, 1, 0), island=island,
                           attrs=[at for _, _, at in corners], mirrored=side < 0)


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


def add_mouth(mesh, far=False):
    x0, y0 = LAYOUT["jaw"]
    size = 0.034 * LENGTH * DENSITY

    def point(j, level):  # 0 in the head, 1 the soft rim
        x, d = MOUTH[j]
        share, y = (1.12, float(bot(d)) + 0.004) if level == 0 else (0.90, float(bot(MOUTH_MIDDLE)) - MOUTH_DEEP * np.interp(d, [0.085, 0.1145], [0.8, 1.05]))
        spread = 1.42 if level == 0 else 0.90
        flat = np.array([x, d - MOUTH_MIDDLE]) * spread
        return np.array([x * share * LENGTH, y * LENGTH, z(MOUTH_MIDDLE + (d - MOUTH_MIDDLE) * share)]), (x0 + 1 + flat[0] * LENGTH * DENSITY, y0 + size * 0.72 + flat[1] * LENGTH * DENSITY), (*flat, level)
    chosen = (0, 2, 4) if far else range(len(MOUTH))
    for side in (1, -1):
        turned = lambda corners, **more: mesh.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], island="jaw", attrs=[a for _, _, a in corners], mirrored=far or side < 0, **more)
        for a, b in zip(chosen, chosen[1:]):
            turned([point(a, 0), point(b, 0), point(b, 1), point(a, 1)], inside=(0, 0.06 * LENGTH, z(MOUTH_MIDDLE)))
        if far:
            turned([point(j, 1) for j in chosen], outward=(0, -1, 0))
        else:
            turned([point(j, 1) for j in (0, 1, 2)], outward=(0, -1, 0))
            turned([point(j, 1) for j in (0, 2, 3, 4)], outward=(0, -1, 0))


def add_barbels(mesh):
    """Four soft threads before the mouth, hanging down and trailing a little."""
    x0, y0 = LAYOUT["barbel"]
    for index, (x, d, long) in enumerate(BARBELS):
        thick = 0.0024
        rows = [(np.array([x, float(bot(d)) + 0.003, d]), thick), (np.array([x * 1.12, float(bot(d)) - 0.52 * long, d + 0.006]), 0.75 * thick), (np.array([x * 1.08, float(bot(d)) - 0.96 * long, d + 0.022]), 0.0)]
        place = lambda row, j, side: (rows[row][0] + rows[row][1] * np.array([np.sin(2 * np.pi * j / 3), 0, -np.cos(2 * np.pi * j / 3)])) * (side, 1, 1) * LENGTH - (0, 0, 0.5 * LENGTH)
        for side in (1, -1):
            for j in range(3):
                for row in (0, 1):
                    corners = [(row, j), (row, j + 1), (row + 1, j + 1), (row + 1, j)]
                    mesh.add([place(r, c, side) for r, c in corners], [(x0 + (c - j) * 5, y0 + r * 16) for r, c in corners],
                             inside=(rows[row][0] + rows[row + 1][0]) / 2 * (side, 1, 1) * LENGTH - (0, 0, 0.5 * LENGTH),
                             island="barbel", attrs=[(c - j, r / 2) for r, c in corners], mirrored=side < 0 or index > 0 or j > 0)


def add_eyes(mesh):
    """Small eyes, slightly domed. Returns the four corners that stand for the right one from afar."""
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    ring_a, ring_b = section(0.074), section(0.096)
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
    outer, inner = [point(1.0, a, -0.012) for a in angles], [point(0.68, a, 0.058) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point(0.95, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

# from the ridge of the back to the middle of the belly, by the points of the ring
ROUND = ([0.0, 1.0, 2.0, 2.8, 3.2, 3.9, 4.6, 5.2, 5.8, 6.3, 7.0],
         [(76, 71, 58), (84, 78, 63), (95, 88, 70), (108, 99, 79), (124, 114, 91), (136, 125, 100), (152, 141, 115), (182, 173, 148), (212, 205, 186), (224, 219, 204), (228, 224, 211)])
PALE = (172, 163, 141)  # the hem of the fins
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

    # The white of the belly reaches up to the edge of the snout, and ends before the tail.
    level = k * np.interp(d, [0.0, 0.05, 0.13, 0.24, 0.62, 0.80, 0.90, 1.0], [1.10, 1.16, 1.06, 1.0, 1.0, 0.93, 0.76, 0.68])
    level = level + 0.60 * (paintkit.noise(a * 1.0, b * 1.6, 3) - 0.5) * paintkit.step(6.2, 4.6, k) * paintkit.step(0.5, 2.5, k)
    colour = paintkit.ramp(level, *ROUND)
    # olive and brown clouds, large and faint
    upper = paintkit.step(5.2, 3.6, k)
    colour = paintkit.mix(colour, (104, 86, 62), 0.34 * upper * paintkit.noise(a * 0.7, b * 0.9, 4))
    colour = paintkit.mix(colour, (92, 94, 72), 0.30 * upper * paintkit.noise(a * 0.9 + 7, b * 1.1, 6))
    colour *= (1 + 0.12 * paintkit.step(6.2, 4.4, k) * (paintkit.noise(a * 1.3, b * 1.6, 1) - 0.5) + 0.07 * (paintkit.noise(a * 5, b * 5, 2) - 0.5) + 0.05 * upper * (paintkit.noise(a * 20, b * 20, 5) - 0.5))[..., None]

    # Form: a soft light on the upper flank, a shadow under the ledge of the flank plates.
    flank = r - way_to(FLANK, ring)
    colour *= (1 + 0.08 * np.exp(-((flank + 0.024) / 0.012) ** 2) * trunk - 0.13 * paintkit.step(0.020, 0.003, flank) * (flank > 0) * trunk * paintkit.step(0.84, 0.76, d))[..., None]

    # The skin of a grown fish is nearly smooth: a fine grain of tiny bones, and a few dark flecks.
    grain = specks(d + 0.35 * r, r, 0.0088, 11, 0.45) * paintkit.step(0.4, 1.0, k) * paintkit.step(5.0, 4.0, k) * trunk * paintkit.step(0.82, 0.74, d)
    colour = paintkit.mix(colour, (158, 147, 119), 0.20 * grain)
    fleck = paintkit.step(0.76, 0.86, paintkit.noise(a * 5.5 + 11, b * 7.5, 23)) * paintkit.step(0.45, 0.65, paintkit.noise(a * 0.7, b * 0.9 + 4, 24))
    colour = paintkit.mix(colour, (52, 47, 39), 0.36 * fleck * paintkit.step(0.8, 1.6, k) * paintkit.step(5.6, 4.8, k) * trunk)

    # Plates of the flank: of the colour of the skin, told by the gap around each and a paler keel.
    high = np.interp(d, [0.20, 0.25, 0.45, 0.70, 0.84], [0.0070, 0.0112, 0.0102, 0.0074, 0.0042])
    span = (d > ROWS["flank"][0]) & (d < ROWS["flank"][1]) & (ring > GILLS + 1)
    inside, u, off = plates(flank_count(d), flank, high)
    around, _, _ = plates(flank_count(d), flank, high * 1.36)
    colour = paintkit.mix(colour, (62, 56, 45), 0.36 * np.clip(around - inside, 0, 1) * span * (flank < 0.4 * high))
    plate = paintkit.ramp(u, [0.0, 0.45, 1.0], [(108, 100, 80), (122, 113, 91), (142, 132, 107)]) * (1.06 - 0.16 * np.clip(off, 0, 1))[..., None]
    colour = paintkit.mix(colour, plate, 0.80 * inside * span)
    colour = paintkit.mix(colour, (176, 165, 137), 0.42 * paintkit.step(0.0022, 0.0008, np.abs(flank)) * inside * span)

    # Plates beside the belly: nearly grown over, only a faint row of kites.
    keel = r - way_to(KEEL, ring) + 0.006
    span = (d > ROWS["belly"][0]) & (d < ROWS["belly"][1])
    inside, u, off = plates(belly_count(d), keel, 0.0085)
    around, _, _ = plates(belly_count(d), keel, 0.0120)
    colour = paintkit.mix(colour, (150, 140, 116), 0.30 * np.clip(around - inside, 0, 1) * span)
    colour = paintkit.mix(colour, (226, 220, 203), 0.45 * inside * span * (0.4 + 0.6 * u))

    colour = paint_head(colour, x, y, d, k, ring, r, a, b)

    # The upper edge of the tail carries a row of narrow scales.
    crest = (d > 0.85) & (k < 1.8)
    colour = paintkit.mix(colour, (128, 119, 96), 0.28 * crest * ((d * 150) % 1 < 0.45))
    # a soft shadow at the foot of the dorsal fin
    return colour * (1 - 0.14 * paintkit.step(0.012, 0.004, r) * paintkit.step(0.655, 0.670, d) * paintkit.step(0.752, 0.740, d))[..., None]


def paint_head(colour, x, y, d, k, ring, r, a, b):
    head = ring < GILLS + 0.001
    # The roof of bone: its plates are grown over, so their seams are faint.
    roof = head * paintkit.step(3.2, 2.4, k) * paintkit.step(0.020, 0.050, d)
    colour = paintkit.mix(colour, (108, 101, 80), 0.36 * roof * paintkit.noise(a * 1.9 + 3, b * 2.2, 21))
    for line in ([(0.098, 0.000), (0.114, 0.015), (0.147, 0.013), (0.182, 0.000)], [(0.114, 0.015), (0.108, 0.032), (0.092, 0.029)], [(0.147, 0.013), (0.160, 0.034), (0.180, 0.043)],
                 [(0.160, 0.034), (0.130, 0.041), (0.108, 0.032)], [(0.062, 0.0), (0.074, 0.012), (0.098, 0.010)]):
        seam, _ = paintkit.polyline_distance(d, r, line)
        colour = paintkit.mix(colour, (58, 53, 43), 0.30 * head * paintkit.step(0.0018, 0.0006, seam))
    # the pale rim of the snout
    colour = paintkit.mix(colour, (150, 141, 117), 0.30 * paintkit.step(0.030, 0.000, d + 0.004 * np.maximum(0, 3.4 - k)))
    # sense pits, scattered in dark dots over the sides of the snout and below its edge
    pits = specks(d, r, 0.0064, 31, 0.55) * paintkit.step(1.4, 2.4, k) * paintkit.step(6.4, 5.6, k) * paintkit.step(0.082, 0.062, d) * (d > 0.010)
    colour = paintkit.mix(colour, (70, 63, 51), 0.36 * pits)

    # Cheek and gill cover: one large rounded plate, faintly ribbed from its upper front corner, dull brown with a pale edge.
    centre = np.array([0.138, 0.0970])
    angle, far = np.arctan2(y - centre[1], d - centre[0]), np.hypot(d - centre[0], y - centre[1])
    front = paintkit.step(0.128, 0.138, d - 0.35 * (0.090 - y) * np.sign(0.090 - y))
    cover = head * paintkit.step(2.2, 2.6, k) * paintkit.step(5.8, 5.1, k) * front
    colour = paintkit.mix(colour, (142, 126, 100), 0.42 * cover)
    colour = paintkit.mix(colour, (70, 62, 50), 0.26 * head * paintkit.step(2.0, 2.4, k) * paintkit.step(5.4, 4.6, k) * front * (1 - front) * 4)
    colour *= (1 - 0.060 * cover * (np.sin(angle * 17) > 0.25) * (far > 0.016))[..., None]
    lit = paintkit.step(GILLS - 0.17, GILLS - 0.08, ring) * head * paintkit.step(1.6, 2.4, k) * paintkit.step(6.6, 5.8, k)
    colour = paintkit.mix(colour, (178, 164, 134), 0.50 * lit)
    # the slit of the gills behind it, darkest on the side; the shadow it throws on the shoulder
    slit = (ring > GILLS + 0.001) * (ring < GILLS + 1)
    deep = np.interp(k, [1.0, 1.7, 2.4, 3.6, 5.4, 6.3, 6.9], [0.0, 0.50, 0.95, 0.90, 0.62, 0.22, 0.0])
    colour = paintkit.mix(colour, (38, 28, 27), deep * slit * paintkit.step(GILLS + 1.0, GILLS + 0.7, ring))
    colour *= (1 - 0.24 * paintkit.step(GILLS + 1.45, GILLS + 1.0, ring) * (ring >= GILLS + 1) * paintkit.step(0.8, 2.2, k) * paintkit.step(6.5, 5.5, k))[..., None]

    # Socket of the eye, and close before it the two nostrils, the hind one a large slanting slit.
    socket = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"]) * LENGTH / EYE["high"])
    side = (k > 1.2) * (k < 4.4)
    colour = paintkit.mix(colour, (62, 56, 46), 0.45 * side * paintkit.step(2.1, 1.3, socket))
    hole = np.hypot((d - 0.0690 + 0.35 * (y - 0.0730)) / 0.0026, (y - 0.0730) / 0.0052)
    small = np.hypot((d - 0.0605) / 0.0022, (y - 0.0745) / 0.0026)
    colour = paintkit.mix(colour, (146, 136, 110), 0.45 * side * (np.minimum(hole, small) < 1.6))
    return np.where((side * (np.minimum(hole, small) < 1.0) > 0)[..., None], (30, 26, 24), colour)


def paint_scute(attrs):
    """A plate of the back: of the olive brown of the skin, a little paler along the blunt keel."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(v, [0.0, 0.25, 0.70, 1.0], [(118, 109, 87), (100, 93, 74), (88, 81, 65), (78, 72, 58)])
    colour = paintkit.mix(colour, (76, 70, 56), 0.75 * paintkit.step(0.40, 0.05, u))
    colour = paintkit.mix(colour, (142, 132, 106), 0.50 * paintkit.step(0.34, 0.08, np.hypot(u - 0.76, v * 0.8)))
    angle = np.arctan2(v, u - 0.72)
    return colour * (1 - 0.06 * (np.sin(angle * 13) > 0.2) * (v > 0.16))[..., None]


def paint_row(attrs):
    """The low points of the flank plates; what lies between them is cut away."""
    d, out = attrs[..., 0], attrs[..., 1]
    u, reach = flank_count(d) % 1, flank_reach(d)
    tip = reach * np.interp(u, [0.0, 0.15, 0.70, 0.90, 1.0], [0.10, 0.30, 1.0, 0.60, 0.10])
    return paintkit.ramp(out / reach, [-0.2, 0.3, 1.0], [(122, 113, 91), (142, 132, 107), (164, 153, 126)]), (out < tip) & (tip > 0.0008)


def paint_jaw(attrs):
    """Thick white lips round a dark toothless opening, cleft behind."""
    x, d = attrs[..., 0], attrs[..., 1]
    near = np.hypot(x / 0.0216, d / 0.0140)
    colour = paintkit.ramp(near, [0.0, 0.62, 0.80, 1.0, 1.35, 1.7], [(70, 42, 42), (92, 58, 56), (226, 206, 196), (236, 226, 216), (206, 198, 188), (216, 212, 203)])
    hole = np.hypot(x / 0.0135, (d + 0.0010) / 0.0060)
    colour = np.where((near < 0.95)[..., None], paintkit.ramp(hole, [0.0, 0.85, 1.05, 1.5], [(62, 34, 36), (92, 58, 56), (224, 202, 192), (236, 226, 217)]), colour)
    return paintkit.mix(colour, (160, 132, 124), 0.6 * (np.abs(x) < 0.0013) * (d > 0.006) * (near < 1.02))


def paint_eye(attrs):
    """A small golden-grey iris round a dark pupil that is a little drawn out."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, 0.0, 1.0], [(176, 162, 118), (150, 134, 92), (112, 99, 70)])
    colour = np.where((np.hypot(a / (0.50 * EYE["long"]), b / (0.52 * EYE["high"])) < 1)[..., None], (16, 15, 18), colour)
    colour = np.where((rim > 0.84)[..., None], (52, 48, 46), colour)
    colour = np.where((rim > 1.08)[..., None], (92, 88, 82), colour)
    return np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.042)) < 0.0130)[..., None], (228, 230, 228), colour)


def paint_barbel(attrs):
    return paintkit.ramp(attrs[..., 1], [0, 0.4, 1], [(176, 166, 144), (208, 200, 181), (230, 225, 212)])


def paint_fin(name, m):
    """Brown skin over many fine rays, darkest along the foot, with a thin paler hem."""
    ramps = {"dorsal": [(84, 77, 62), (104, 95, 75), (112, 102, 81)], "anal": [(168, 156, 128), (142, 129, 102), (122, 110, 87)], "caudal": [(94, 86, 68), (108, 98, 78), (112, 102, 81)],
             "pectoral": [(92, 85, 69), (102, 94, 76), (108, 99, 80)], "pelvic": [(140, 129, 104), (126, 115, 92), (114, 104, 83)]}
    along = np.clip(m.along, 0, 1)
    colour = paintkit.ramp(along, [0.0, 0.45, 1.0], ramps[name])
    if name == "caudal":  # the lower lobe is paler than the upper one
        colour = paintkit.mix(colour, (130, 118, 93), 0.45 * paintkit.step(0.42, 0.16, m.position))
    colour *= (1 + 0.12 * (paintkit.noise(m.position * 24, along * 4, 41) - 0.5) + 0.05 * (paintkit.noise(m.position * 90, along * 24, 42) - 0.5))[..., None]
    # two or three rays to each that carries the outline
    lines = {"caudal": 2, "pectoral": 1}.get(name, 1)
    beat = np.abs((m.across * lines) % 1 - 0.5) * m.gap / lines
    colour *= (1 - 0.095 * (beat < 0.019) * (m.gap / lines > 0.072) * paintkit.step(0.04, 0.14, along))[..., None]
    colour = paintkit.mix(colour, PALE, 0.60 * paintkit.step(0.90, 0.99, along + 0.05 * (paintkit.noise(m.position * 40, along * 0, 43) - 0.5)))
    lead = {"dorsal": 0.10, "anal": 0.10, "caudal": 0.05, "pectoral": 0.20, "pelvic": 0.13}[name]  # the stiff leading edge
    colour = paintkit.mix(colour, PALE, 0.55 * paintkit.step(lead, lead * 0.45, m.position) * (0.6 + 0.4 * along))
    colour *= (1 - 0.13 * paintkit.step(0.20, 0.0, along))[..., None]
    ragged = 1.0 - 0.018 * (np.sin(np.pi * m.across) if name != "caudal" else 0)
    return colour, m.inside & (m.along <= ragged)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("scute", paint_scute), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    cut = {name: lambda attrs, n=name: paint_fin(n, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[n].rays)) for name in parts}
    cut |= {name: paint_row for name in ("row_front", "row_back")}
    for name, painter in cut.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
SWING_AT = [0, 0.2, 0.44, 0.60, 0.745, 0.835, 1.0]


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

    # Hanging over the ground, held by slow strokes of the broad pectoral fins and a lazy tail.
    idle = animkit.Clip(3.0, 30)
    undulate(idle, (SWING_AT, [0.003, 0.003, 0.006, 0.011, 0.018, 0.024, 0.036]), 1.1)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (5 * animkit.sine(phase, 1, 70), 0, s * (3 + 8 * animkit.sine(phase, 1))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * (2 + 4 * animkit.sine(phase, 1, 120))))
    idle.rotate("jaw", lambda phase: (0.5 + 3.0 * max(0.0, animkit.sine(phase, 1, 30)), 0, 0))
    clips["idle"] = idle

    # Cruising: one slow beat a second through the hind half, the pectoral fins held out as wings.
    swim = animkit.Clip(1.0, 24)
    undulate(swim, (SWING_AT, [0.013, 0.008, 0.016, 0.031, 0.048, 0.060, 0.085]), 1.2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 4, 0))
    clips["swim"] = swim

    dart = animkit.Clip(0.33, 12)
    undulate(dart, (SWING_AT, [0.024, 0.015, 0.027, 0.049, 0.070, 0.086, 0.116]), 1.25)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 44, sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 16, sign * 6))
    clips["dart"] = dart

    # On land it lies on its side, the lower fins pressed under it, and beats head and tail off the ground.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.10 + 0.60 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -15), ("tail", -15), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    # the lower fins lie flat on the ground beside the belly, the upper ones hang a little
    flop.hold("pectoral_left", "rotation", (0, 0, 68))
    flop.hold("pelvic_left", "rotation", (0, 0, 58))
    flop.rotate("pectoral_right", lambda phase: (0, 26, -48 + 12 * curl(phase)))
    flop.hold("pelvic_right", "rotation", (0, 15, -38))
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
    sturgeon, fin_parts = build()
    replaced = sum(len(sturgeon.mesh(name).faces) for name in sturgeon.far)
    print(f"{len(sturgeon.faces())} faces, {sturgeon.far_faces()} from afar; {sum(len(m.faces) for m in sturgeon.far.values())} replace {replaced}")
    if args.layout:
        for part in sorted({face.island for face in sturgeon.faces()}):
            corners = np.concatenate([face.uvs for face in sturgeon.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1), sum(face.island == part for face in sturgeon.faces()))
    else:
        check_layout(sturgeon)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", sturgeon.json(bounds=(2.5, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(sturgeon) if args.layout else paint(sturgeon, fin_parts)))
