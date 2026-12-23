"""White sturgeon (Acipenser transmontanus): model, texture and animations.

    python tools/species/white_sturgeon.py            writes the three asset files
    python tools/species/white_sturgeon.py --layout   writes a texture that shows the layout instead

A fish of 180 cm total length at real size: 16 units to the block, so 28.8 units from the snout to the tip
of the upper lobe of the tail. Proportions are shares of that length, `d` behind the tip of the snout and
`y` above the ground, measured on photographs of whole fish in pure side view and on a plate from below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "white_sturgeon"
WIDTH, HEIGHT = 512, 512
DENSITY = 30      # texels per unit: 864 along the fish
EYE_DENSITY = 60
LENGTH = 28.8


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh in the upper lobe of the tail: height of the middle of the back and of
# the belly, half width. The scutes stand on top of it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0985, 0.0890, 0.0105),
    (0.005, 0.1070, 0.0830, 0.0225),
    (0.018, 0.1165, 0.0790, 0.0315),
    (0.038, 0.1255, 0.0755, 0.0390),
    (0.064, 0.1350, 0.0700, 0.0470),
    (0.098, 0.1440, 0.0635, 0.0555),
    (0.138, 0.1510, 0.0540, 0.0620),
    (0.178, 0.1555, 0.0450, 0.0655),
    (0.187, 0.1560, 0.0435, 0.0625),
    (0.235, 0.1590, 0.0345, 0.0620),
    (0.300, 0.1615, 0.0300, 0.0625),
    (0.370, 0.1600, 0.0295, 0.0605),
    (0.440, 0.1550, 0.0305, 0.0555),
    (0.510, 0.1470, 0.0345, 0.0485),
    (0.580, 0.1380, 0.0415, 0.0405),
    (0.640, 0.1285, 0.0485, 0.0330),
    (0.695, 0.1185, 0.0545, 0.0260),
    (0.745, 0.1095, 0.0590, 0.0205),
    (0.790, 0.1045, 0.0635, 0.0165),
    (0.835, 0.1120, 0.0710, 0.0128),
    (0.868, 0.1310, 0.0890, 0.0098),
    (0.905, 0.1535, 0.1180, 0.0068),
    (0.945, 0.1755, 0.1520, 0.0040),
    (0.985, 0.1945, 0.1870, 0.0014),
])
JOINTS = (0.440, 0.745, 0.835)  # body | rear | tail | tail fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Behind the head the fish has five edges: the scutes of the back,
# those of the flanks on the third point and those of the belly on the sixth.
SHAPES = {
    0.000: [(0.50, 0.05), (0.84, 0.24), (1.00, 0.50), (1.00, 0.72), (0.84, 0.92), (0.48, 1.00)],
    0.034: [(0.46, 0.04), (0.78, 0.23), (0.95, 0.50), (1.00, 0.74), (0.90, 0.94), (0.52, 1.00)],
    0.062: [(0.42, 0.03), (0.70, 0.19), (0.90, 0.47), (1.00, 0.74), (0.91, 0.94), (0.55, 1.00)],
    0.138: [(0.40, 0.04), (0.71, 0.17), (0.92, 0.41), (1.00, 0.67), (0.92, 0.90), (0.60, 1.00)],
    0.178: [(0.38, 0.06), (0.71, 0.17), (0.94, 0.35), (1.00, 0.62), (0.91, 0.87), (0.62, 0.99)],
    0.187: [(0.37, 0.07), (0.70, 0.17), (0.93, 0.29), (0.92, 0.60), (0.82, 0.86), (0.62, 0.98)],
    0.235: [(0.36, 0.09), (0.71, 0.21), (0.98, 0.32), (0.98, 0.59), (0.90, 0.84), (0.70, 0.97)],
    0.350: [(0.35, 0.11), (0.71, 0.26), (1.00, 0.38), (0.97, 0.62), (0.90, 0.84), (0.72, 0.965)],
    0.550: [(0.35, 0.12), (0.71, 0.28), (1.00, 0.42), (0.95, 0.63), (0.86, 0.84), (0.66, 0.965)],
    0.745: [(0.38, 0.12), (0.74, 0.29), (1.00, 0.43), (0.94, 0.63), (0.80, 0.83), (0.50, 0.97)],
    0.835: [(0.45, 0.12), (0.80, 0.29), (1.00, 0.46), (0.94, 0.65), (0.74, 0.84), (0.40, 0.98)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
FLANK, KEEL, BELLY = 3, 6, 7  # points of the ring: scutes of the flank, scutes of the belly, middle of the belly
# The edge of the gill cover is an arc: how far its points lie behind the rest of their ring.
ARC = np.array([-0.0230, -0.0165, -0.0050, 0.0050, 0.0085, 0.0010, -0.0170, -0.0300])
ARC_AT = ([0.062, 0.098, 0.138, 0.178, 0.187, 0.235], [0.0, 0.10, 0.45, 1.0, 1.0, 0.0])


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


FRONT = (0.000, 0.005, 0.018, 0.038, 0.064, 0.098, 0.138, 0.178, 0.187, 0.235, 0.300, 0.370, 0.440)
BACK = (0.440, 0.510, 0.580, 0.640, 0.695, 0.745, 0.790, 0.835, 0.868, 0.905, 0.945, 0.985)
SPLIT = len(FRONT)  # the skin is two pieces on the texture, so the ring between them is there twice
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards: there the texture advances with the way along it.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(half_width(STATIONS)) * (STATIONS[1:] < 0.1)))])
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])
GILLS = FRONT.index(0.178)

EYE = dict(d=0.0610, y=0.1125, long=0.215, high=0.185)  # half axes in units
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 188), "dorsal": (3, 389), "anal": (108, 366), "pectoral": (216, 376), "caudal": (340, 330), "pelvic": (264, 318),
          "eye": (424, 6), "scute": (424, 48), "jaw": (424, 76), "barbel": (480, 48), "row_front": (3, 498), "row_back": (3, 485), "row_belly": (230, 498)}

# ---------------------------------------------------------------------------------------------
# The rows of bony plates.

BACK_SCUTES, FLANK_SCUTES, BELLY_SCUTES = 12, 42, 10
ROWS = {"flank": (0.183, 0.832), "belly": (0.212, 0.496)}


def back_scutes():
    """Where each plate of the back begins and ends: the largest over the fore part, none behind the dorsal fin."""
    edges = np.interp(np.linspace(0, 1, BACK_SCUTES + 1), [0, 0.5, 1], [0.178, 0.402, 0.612])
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
    return np.interp(d, [0.18, 0.24, 0.45, 0.70, 0.84], [0.0070, 0.0098, 0.0088, 0.0058, 0.0034])


def belly_reach(d):
    return np.interp(d, [0.21, 0.26, 0.45, 0.50], [0.0045, 0.0062, 0.0060, 0.0045])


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
    dorsal = [(back(0.622), (0.634, 0.1400)), (back(0.629), (0.655, 0.1570)), (back(0.638), (0.678, 0.1740)), (back(0.649), (0.696, 0.1845)),
              (back(0.662), (0.706, 0.1800)), (back(0.678), (0.711, 0.1610)), (back(0.698), (0.721, 0.1420)), (back(0.718), (0.737, 0.1260)), (back(0.735), (0.754, 0.1125))]
    anal = [(belly(0.688), (0.700, 0.0455)), (belly(0.695), (0.728, 0.0290)), (belly(0.703), (0.757, 0.0150)), (belly(0.713), (0.779, 0.0085)),
            (belly(0.724), (0.790, 0.0140)), (belly(0.736), (0.783, 0.0310)), (belly(0.746), (0.772, 0.0450)), (belly(0.753), (0.765, 0.0570))]
    caudal = [((0.812, 0.0690), (0.832, 0.0540)), ((0.822, 0.0720), (0.866, 0.0350)), ((0.832, 0.0750), (0.905, 0.0180)), ((0.842, 0.0790), (0.938, 0.0150)),
              ((0.852, 0.0850), (0.950, 0.0290)), ((0.862, 0.0920), (0.940, 0.0540)), ((0.874, 0.1020), (0.924, 0.0790)), ((0.890, 0.1140), (0.931, 0.0970)),
              ((0.912, 0.1320), (0.951, 0.1200)), ((0.938, 0.1540), (0.975, 0.1460)), ((0.962, 0.1750), (0.993, 0.1700)), ((0.980, 0.1890), (1.0000, 0.1895)), ((0.984, 0.1930), (0.9965, 0.1990))]
    # Paired fins: p runs outwards from the flank, q forwards.
    pectoral = [((0.0, 0.0), (0.028, -0.0100)), ((0.0, -0.003), (0.062, -0.0270)), ((0.0, -0.008), (0.094, -0.0500)), ((0.0, -0.013), (0.111, -0.0720)),
                ((0.0, -0.019), (0.112, -0.0910)), ((0.0, -0.025), (0.094, -0.1030)), ((0.0, -0.032), (0.062, -0.1000)), ((0.0, -0.039), (0.030, -0.0860)), ((0.0, -0.045), (0.010, -0.0680))]
    pelvic = [((0.0, 0.0), (0.016, -0.0100)), ((0.0, -0.005), (0.038, -0.0290)), ((0.0, -0.012), (0.053, -0.0500)), ((0.0, -0.019), (0.053, -0.0660)),
              ((0.0, -0.027), (0.036, -0.0730)), ((0.0, -0.034), (0.017, -0.0670)), ((0.0, -0.040), (0.005, -0.0560))]
    return {
        "dorsal": fan(dorsal, [0, 2, 4, 6, 8], embed=0.30),
        "anal": fan(anal, [0, 2, 4, 7], embed=0.25),
        "caudal": fan(caudal, [0, 2, 4, 6, 7, 9, 11, 12], embed=0.12),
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


PECTORAL = paired(0.196, 0.0500, 0.0520, 20.0, 6.0)
PELVIC = paired(0.512, 0.0320, 0.0410, 28.0, 6.0)

# The mouth is a short soft tube below the head: the right half of its rim, from the front to the back, as (x, d).
MOUTH = [(0.0, 0.0770), (0.0150, 0.0790), (0.0240, 0.0900), (0.0190, 0.1040), (0.0, 0.1080)]
MOUTH_MIDDLE = 0.0925
MOUTH_DEEP = 0.0095
BARBELS = [(0.0065, 0.0325, 0.0330), (0.0185, 0.0365, 0.0350)]  # x, d, length


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 2.6, 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, float(bot(0.112)) * LENGTH, z(0.112)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.66)) * LENGTH, z(0.66)))
    model.bone("anal_fin", "rear", (0, float(bot(0.71)) * LENGTH, z(0.71)))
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

    add_back_scutes(model, meshes)
    add_rows(loft, mesh_at)
    add_mouth(jaw)
    add_barbels(body)
    eye_far = add_eyes(body)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=eye_far, tolerance=FAR_TOLERANCE)
    add_back_scutes(model, None)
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


FAR_TOLERANCE = 0.0055
SCUTE_SIZE = (30.0, 9.5)  # texels along and across half a plate of the back


def add_back_scutes(model, meshes):
    """Each plate of the back is a low roof whose ridge rises backwards to a blunt point. From afar two leaning
    sheets are left of it, which keep the saw of the back in the outline."""
    x0, y0 = LAYOUT["scute"]
    for index, (start, end) in enumerate(back_scutes()):
        long = 0.95 * (end - start)
        rear = start + 0.6 * long > JOINTS[0]
        high = np.interp(index, [0, 2, 7, BACK_SCUTES - 1], [0.0075, 0.0100, 0.0095, 0.0070])
        wide = np.interp(index, [0, 2, 7, BACK_SCUTES - 1], [0.0155, 0.0170, 0.0150, 0.0110])
        at = lambda share: start + share * long
        foot = lambda share, lift: np.array([0, (float(top(at(share))) + lift) * LENGTH, z(at(share))])
        middle = at(0.52)
        # its corners lie on the slope of the back beside the ridge
        ring = section(middle)
        beside = np.array([wide * LENGTH, np.interp(wide * LENGTH, ring[:3, 0], ring[:3, 1]) + 0.02, z(middle)])
        fore, hind, peak = foot(0.0, 0.0005), foot(1.03, 0.0005), foot(0.80, high)
        if meshes is None:
            for side in (1, -1):
                out = np.array([side * 0.55 * wide * LENGTH, 0, 0])
                model.far["rear" if rear else "body"].add([fore + out, hind + out, peak], [(x0 + 2, y0 + 6), (x0 + SCUTE_SIZE[0] - 2, y0 + 4), (x0 + 0.8 * SCUTE_SIZE[0], y0 + 0.5)],
                                                          outward=(side, 0.5, 0), island="scute", mirrored=True)
            continue
        flat = {"fore": (0.0, 0.0), "hind": (1.0, 0.0), "peak": (0.8, 0.0), "side": (0.52, 1.0)}
        for side in (1, -1):
            points = {"fore": fore, "hind": hind, "peak": peak, "side": beside * (side, 1, 1)}
            for names in (("fore", "side", "peak"), ("side", "hind", "peak")):
                meshes[1 if rear else 0].add([points[n] for n in names], [(x0 + flat[n][0] * SCUTE_SIZE[0], y0 + flat[n][1] * SCUTE_SIZE[1]) for n in names],
                                             outward=(side * 0.4, 1, 0), island="scute", attrs=[flat[n] for n in names], mirrored=index > 0 or side < 0)


def add_rows(loft, mesh_at):
    """The points of the plates on the flank and beside the belly: narrow sheets, sawn out by the alpha of the texture."""
    for row, point, reach, tilt in (("flank", FLANK, flank_reach, 0.30), ("belly", KEEL, belly_reach, -0.62)):
        first, last = ROWS[row]
        out = unit((1, tilt, 0))
        for i in range(len(loft.rings) - 1):
            if i == SPLIT - 1:
                continue
            a, b = max(STATIONS[i], first), min(STATIONS[i + 1], last)
            if b - a < 1e-6:
                continue
            island = "row_belly" if row == "belly" else "row_front" if i < SPLIT else "row_back"
            origin = first if row == "belly" or i < SPLIT else JOINTS[0]
            if row == "belly" and i >= SPLIT:
                a = JOINTS[0]
            x0, y0 = LAYOUT[island]
            corners = []
            for d, outer in ((a, 0), (b, 0), (b, 1), (a, 1)):
                share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
                spot = loft.rings[i][point] * (1 - share) + loft.rings[i + 1][point] * share
                far = float(reach(d)) if outer else -0.0025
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
        share, y = (1.12, float(bot(d)) + 0.004) if level == 0 else (0.90, float(bot(MOUTH_MIDDLE)) - MOUTH_DEEP * np.interp(d, [0.077, 0.108], [0.8, 1.05]))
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
    ring_a, ring_b = section(0.050), section(0.074)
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
ROUND = ([0.0, 1.0, 2.0, 2.8, 3.2, 3.9, 4.6, 5.3, 6.0, 7.0],
         [(88, 86, 82), (98, 96, 91), (110, 107, 101), (122, 119, 112), (158, 155, 146), (196, 193, 184), (221, 218, 210), (232, 230, 223), (236, 234, 228), (238, 236, 230)])
PLATE = (204, 200, 188)
PALE = (228, 225, 217)  # the hem of the fins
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

    # On the head the pale underside begins at the edge of the snout, and at the tail the flesh has no belly of its own.
    level = k * np.interp(d, [0.0, 0.05, 0.12, 0.80, 0.90, 1.0], [0.80, 0.93, 1.0, 1.0, 0.82, 0.74])
    level = level + 0.55 * (paintkit.noise(a * 0.8, b * 1.2, 3) - 0.5) * paintkit.step(5.6, 4.0, k) * paintkit.step(0.5, 2.5, k)
    colour = paintkit.ramp(level, *ROUND)
    # brownish clouds above
    upper = paintkit.step(4.6, 3.0, k)
    colour = paintkit.mix(colour, (108, 98, 84), 0.45 * upper * paintkit.noise(a * 0.55, b * 0.7, 4))
    colour *= (1 + 0.12 * paintkit.step(6.0, 4.0, k) * (paintkit.noise(a * 0.9, b * 1.1, 1) - 0.5) + 0.07 * (paintkit.noise(a * 4, b * 4, 2) - 0.5) + 0.05 * upper * (paintkit.noise(a * 15, b * 15, 5) - 0.5))[..., None]

    # Form: a soft light on the upper flank, a shadow under the edge of the flank plates.
    flank = r - way_to(FLANK, ring)
    colour *= (1 + 0.07 * np.exp(-((flank + 0.022) / 0.012) ** 2) * trunk - 0.12 * paintkit.step(0.016, 0.003, flank) * (flank > 0) * trunk)[..., None]

    # Small star-shaped bones in the skin, in loose rows; paler above, hardly seen below.
    star = specks(d + 0.35 * r, r, 0.0098, 11, 0.62) * paintkit.step(0.10, 0.45, k) * paintkit.step(FLANK - 0.10, FLANK - 0.45, k) * trunk * paintkit.step(0.80, 0.70, d)
    colour = paintkit.mix(colour, (178, 174, 163), 0.46 * star)
    star = specks(d + 0.35 * r, r, 0.0085, 17, 0.5) * paintkit.step(FLANK + 0.35, FLANK + 0.6, k) * paintkit.step(5.4, 4.6, k) * trunk * paintkit.step(0.80, 0.70, d)
    colour = paintkit.mix(colour, (206, 202, 191), 0.38 * star)

    # Plates of the flank, each with a dark gap around it and a pale keel to its point.
    high = np.interp(d, [0.18, 0.23, 0.45, 0.70, 0.84], [0.0090, 0.0150, 0.0130, 0.0085, 0.0045])
    span = (d > ROWS["flank"][0]) & (d < ROWS["flank"][1]) & (ring > GILLS + 1)
    inside, u, off = plates(flank_count(d), flank, high)
    around, _, _ = plates(flank_count(d), flank, high * 1.32)
    colour = paintkit.mix(colour, (74, 71, 67), 0.42 * np.clip(around - inside, 0, 1) * span * (flank < 0.35 * high))
    plate = paintkit.ramp(u, [0.0, 0.45, 1.0], [(158, 154, 143), (196, 192, 180), (222, 219, 208)])
    plate = plate * (1.05 - 0.17 * np.clip(off, 0, 1))[..., None]
    colour = paintkit.mix(colour, plate, 0.94 * inside * span)

    # Plates beside the belly: pale on pale, told by the shadow behind each.
    keel = r - way_to(KEEL, ring)
    span = (d > ROWS["belly"][0]) & (d < ROWS["belly"][1])
    inside, u, off = plates(belly_count(d), keel, 0.0125)
    around, _, _ = plates(belly_count(d), keel, 0.0165)
    colour = paintkit.mix(colour, (158, 153, 142), 0.50 * np.clip(around - inside, 0, 1) * span)
    colour = paintkit.mix(colour, paintkit.ramp(u, [0, 0.5, 1], [(206, 202, 191), (232, 229, 220), (240, 238, 231)]), 0.85 * inside * span)

    colour = paint_head(colour, x, y, d, k, ring, r, a, b)

    # The upper edge of the tail carries a row of narrow scales.
    crest = (d > 0.85) & (k < 1.8)
    colour = paintkit.mix(colour, (150, 147, 138), 0.26 * crest * ((d * 150) % 1 < 0.45))
    # a soft shadow at the foot of the dorsal fin
    return colour * (1 - 0.14 * paintkit.step(0.012, 0.004, r) * paintkit.step(0.625, 0.640, d) * paintkit.step(0.742, 0.730, d))[..., None]


def paint_head(colour, x, y, d, k, ring, r, a, b):
    head = ring < GILLS + 0.001
    # The roof of bone: smoother and a little lighter than the back, its plates parted by fine dark seams.
    roof = head * paintkit.step(3.3, 2.5, k) * paintkit.step(0.020, 0.050, d)
    colour = paintkit.mix(colour, (124, 119, 110), 0.38 * roof * paintkit.noise(a * 1.4 + 3, b * 1.6, 21))
    for line in ([(0.082, 0.000), (0.098, 0.016), (0.128, 0.014), (0.160, 0.000)], [(0.098, 0.016), (0.092, 0.034), (0.074, 0.030)], [(0.128, 0.014), (0.140, 0.036), (0.158, 0.046)],
                 [(0.140, 0.036), (0.112, 0.044), (0.092, 0.034)], [(0.052, 0.0), (0.062, 0.013), (0.082, 0.010)]):
        seam, _ = paintkit.polyline_distance(d, r, line)
        colour = paintkit.mix(colour, (70, 67, 63), 0.40 * head * paintkit.step(0.0017, 0.0006, seam))
    # the pale rim of the snout
    colour = paintkit.mix(colour, (186, 182, 172), 0.34 * paintkit.step(0.060, 0.000, d + 0.004 * np.maximum(0, 3.4 - k)))
    # sense pits below the edge of the snout
    pits = specks(d, r, 0.0062, 31, 0.55) * paintkit.step(4.2, 4.6, k) * paintkit.step(6.2, 5.6, k) * paintkit.step(0.072, 0.055, d) * (d > 0.012)
    colour = paintkit.mix(colour, (150, 143, 132), 0.45 * pits)

    # Cheek and gill cover: a plate with ribs that spread from its upper front corner, and a bright edge.
    centre = np.array([0.128, 0.1220])
    angle, far = np.arctan2(y - centre[1], d - centre[0]), np.hypot(d - centre[0], y - centre[1])
    cover = head * paintkit.step(2.3, 2.7, k) * paintkit.step(5.7, 5.1, k) * paintkit.step(0.124, 0.134, d - 0.25 * (0.122 - y))
    colour = paintkit.mix(colour, (170, 166, 156), 0.34 * cover)
    colour *= (1 - 0.085 * cover * (np.sin(angle * 17) > 0.25) * (far > 0.014))[..., None]
    lit = paintkit.step(GILLS - 0.17, GILLS - 0.09, ring) * head * paintkit.step(1.6, 2.4, k) * paintkit.step(6.6, 5.8, k)
    colour = paintkit.mix(colour, (198, 194, 183), 0.55 * lit)
    # the slit of the gills behind it, darkest on the side; the shadow it throws on the shoulder
    slit = (ring > GILLS + 0.001) * (ring < GILLS + 1)
    deep = np.interp(k, [1.2, 1.9, 2.6, 5.6, 6.6], [0.0, 0.40, 0.94, 0.85, 0.22])
    colour = paintkit.mix(colour, (44, 34, 34), deep * slit * paintkit.step(GILLS + 1.0, GILLS + 0.7, ring))
    colour *= (1 - 0.24 * paintkit.step(GILLS + 1.45, GILLS + 1.0, ring) * (ring >= GILLS + 1) * paintkit.step(0.8, 2.2, k) * paintkit.step(6.5, 5.5, k))[..., None]

    # Socket of the eye, and before it the two nostrils, the hind one a slanting slit.
    socket = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"]) * LENGTH / EYE["high"])
    side = (k > 1.5) * (k < 4.4)
    colour = paintkit.mix(colour, (78, 74, 70), 0.45 * side * paintkit.step(2.1, 1.3, socket))
    slope = d - 0.0485 + 0.35 * (y - 0.1095)
    hole = np.hypot(slope / 0.0024, (y - 0.1095) / 0.0056)
    small = np.hypot((d - 0.0415) / 0.0022, (y - 0.1125) / 0.0024)
    colour = paintkit.mix(colour, (168, 163, 152), 0.45 * side * (np.minimum(hole, small) < 1.55))
    return np.where((side * (np.minimum(hole, small) < 1.0) > 0)[..., None], (34, 30, 31), colour)


def paint_scute(attrs):
    """A plate of the back: grey at its feet with fine ribs, pale along the keel and at the point."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(v, [0.0, 0.25, 0.70, 1.0], [(206, 202, 190), (170, 166, 155), (134, 131, 122), (106, 103, 97)])
    colour = paintkit.mix(colour, (108, 105, 98), 0.80 * paintkit.step(0.55, 0.08, u))
    colour = paintkit.mix(colour, (228, 225, 215), 0.70 * paintkit.step(0.42, 0.10, np.hypot(u - 0.84, v * 0.8)))
    angle = np.arctan2(v, u - 0.80)
    return colour * (1 - 0.07 * (np.sin(angle * 13) > 0.2) * (v > 0.16))[..., None]


def paint_row(attrs, count, reach):
    """The points of a row of plates; what lies between them is cut away."""
    d, out = attrs[..., 0], attrs[..., 1]
    u = count(d) % 1
    tip = reach(d) * np.interp(u, [0.0, 0.18, 0.78, 0.92, 1.0], [0.0, 0.10, 1.0, 0.55, 0.0])
    colour = paintkit.ramp(out / reach(d), [-0.2, 0.3, 1.0], [(176, 172, 161), (208, 204, 193), (234, 231, 222)])
    return colour, (out < tip) & (tip > 0.0008)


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
    colour = paintkit.ramp(b / EYE["high"], [-1, 0.0, 1.0], [(188, 176, 138), (166, 152, 112), (124, 112, 86)])
    colour = np.where((np.hypot(a / (0.50 * EYE["long"]), b / (0.52 * EYE["high"])) < 1)[..., None], (16, 15, 18), colour)
    colour = np.where((rim > 0.84)[..., None], (52, 48, 46), colour)
    colour = np.where((rim > 1.08)[..., None], (92, 88, 82), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.050)) < 0.0170)[..., None], (228, 230, 228), colour)


def paint_barbel(attrs):
    return paintkit.ramp(attrs[..., 1], [0, 0.4, 1], [(188, 182, 171), (214, 209, 199), (236, 232, 224)])


def paint_fin(name, m):
    """Grey skin over many fine rays, darkest along the foot, with a pale hem."""
    ramps = {"dorsal": [(108, 105, 99), (132, 129, 121), (142, 138, 130)], "anal": [(186, 182, 173), (172, 168, 159), (160, 156, 147)], "caudal": [(122, 119, 112), (140, 137, 129), (146, 143, 135)],
             "pectoral": [(116, 112, 105), (126, 122, 114), (134, 130, 122)], "pelvic": [(152, 148, 140), (146, 142, 134), (142, 138, 130)]}
    along = np.clip(m.along, 0, 1)
    colour = paintkit.ramp(along, [0.0, 0.45, 1.0], ramps[name])
    if name == "caudal":  # the lower lobe is paler than the upper one
        colour = paintkit.mix(colour, (164, 160, 151), 0.45 * paintkit.step(0.42, 0.16, m.position))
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
    for island, painter in (("skin", paint_skin), ("scute", paint_scute), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    cut = {name: lambda attrs, n=name: paint_fin(n, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[n].rays)) for name in parts}
    cut |= {name: lambda attrs: paint_row(attrs, flank_count, flank_reach) for name in ("row_front", "row_back")}
    cut["row_belly"] = lambda attrs: paint_row(attrs, belly_count, belly_reach)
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
    flop.track("root", "position", lambda phase: (0, 0.30 + 0.80 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", sturgeon.json(bounds=(3, 1.5, 0.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(sturgeon) if args.layout else paint(sturgeon, fin_parts)))
