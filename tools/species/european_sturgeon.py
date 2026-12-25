"""European sturgeon (Acipenser sturio): model, texture and animations.

    python tools/species/european_sturgeon.py            writes the three asset files
    python tools/species/european_sturgeon.py --layout   writes a texture that shows the layout instead

A fish of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the tip
of the upper lobe of the tail. Proportions are shares of that length, `d` behind the tip of the snout and
`y` above the ground, measured on photographs of mounted and freshly dead fish, the breadths on one from above.
What tells it from other sturgeons are its plates: large, rough and pale, those of the flanks taller than long
and close together, with dense rows of small rhombic bones in the skin between them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "european_sturgeon"
WIDTH, HEIGHT = 512, 512
DENSITY = 38      # texels per unit: 912 along the fish, in two pieces
FIN_DENSITY = 31
EYE_DENSITY = 80
LENGTH = 24.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh in the upper lobe of the tail: height of the middle of the back and of
# the belly, half width. The scutes stand on top of it.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0550, 0.0500, 0.0035),
    (0.006, 0.0605, 0.0445, 0.0095),
    (0.030, 0.0672, 0.0395, 0.0165),
    (0.060, 0.0738, 0.0360, 0.0222),
    (0.092, 0.0860, 0.0322, 0.0300),
    (0.126, 0.1050, 0.0275, 0.0415),
    (0.165, 0.1220, 0.0240, 0.0505),
    (0.218, 0.1360, 0.0215, 0.0560),
    (0.227, 0.1378, 0.0210, 0.0535),
    (0.270, 0.1440, 0.0200, 0.0555),
    (0.330, 0.1480, 0.0195, 0.0570),
    (0.400, 0.1475, 0.0200, 0.0550),
    (0.480, 0.1425, 0.0225, 0.0500),
    (0.550, 0.1345, 0.0275, 0.0430),
    (0.615, 0.1245, 0.0340, 0.0360),
    (0.670, 0.1150, 0.0405, 0.0298),
    (0.710, 0.1080, 0.0455, 0.0250),
    (0.755, 0.1010, 0.0510, 0.0200),
    (0.800, 0.0965, 0.0560, 0.0160),
    (0.840, 0.1010, 0.0625, 0.0125),
    (0.870, 0.1130, 0.0775, 0.0098),
    (0.905, 0.1320, 0.1030, 0.0070),
    (0.945, 0.1540, 0.1335, 0.0040),
    (0.985, 0.1755, 0.1680, 0.0014),
])
JOINTS = (0.480, 0.755, 0.840)  # body | rear | tail | tail fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Behind the head the fish has five edges: the scutes of the back,
# those of the flanks on the third point and those of the belly on the sixth.
SHAPES = {
    0.000: [(0.50, 0.05), (0.84, 0.24), (1.00, 0.50), (1.00, 0.72), (0.84, 0.92), (0.48, 1.00)],
    0.030: [(0.42, 0.04), (0.74, 0.18), (0.94, 0.44), (1.00, 0.70), (0.94, 0.91), (0.62, 1.00)],
    0.060: [(0.38, 0.04), (0.68, 0.17), (0.90, 0.43), (1.00, 0.71), (0.95, 0.92), (0.62, 1.00)],
    0.092: [(0.37, 0.04), (0.66, 0.16), (0.87, 0.41), (1.00, 0.70), (0.95, 0.92), (0.60, 1.00)],
    0.165: [(0.37, 0.045), (0.68, 0.16), (0.90, 0.37), (1.00, 0.64), (0.93, 0.89), (0.61, 1.00)],
    0.218: [(0.36, 0.065), (0.68, 0.18), (0.93, 0.35), (1.00, 0.60), (0.91, 0.86), (0.62, 0.99)],
    0.227: [(0.36, 0.08), (0.68, 0.20), (0.95, 0.33), (0.93, 0.59), (0.83, 0.85), (0.61, 0.98)],
    0.270: [(0.35, 0.095), (0.69, 0.225), (1.00, 0.375), (0.97, 0.61), (0.86, 0.83), (0.64, 0.965)],
    0.400: [(0.34, 0.105), (0.69, 0.245), (1.00, 0.405), (0.96, 0.63), (0.84, 0.84), (0.62, 0.965)],
    0.615: [(0.34, 0.110), (0.69, 0.265), (1.00, 0.440), (0.93, 0.65), (0.77, 0.85), (0.54, 0.97)],
    0.755: [(0.38, 0.12), (0.72, 0.28), (1.00, 0.46), (0.92, 0.65), (0.74, 0.84), (0.46, 0.97)],
    0.840: [(0.45, 0.12), (0.80, 0.29), (1.00, 0.46), (0.94, 0.65), (0.74, 0.84), (0.40, 0.98)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
FLANK, KEEL, BELLY = 3, 6, 7  # points of the ring: scutes of the flank, scutes of the belly, middle of the belly
# The edge of the gill cover is an arc: how far its points lie behind the rest of their ring.
ARC = np.array([-0.0270, -0.0215, -0.0110, 0.0030, 0.0095, 0.0040, -0.0150, -0.0300])
ARC_AT = ([0.092, 0.126, 0.165, 0.218, 0.227, 0.270], [0.0, 0.10, 0.45, 1.0, 1.0, 0.0])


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


FRONT = (0.000, 0.006, 0.030, 0.060, 0.092, 0.126, 0.165, 0.218, 0.227, 0.270, 0.330, 0.400, 0.480)
BACK = (0.480, 0.550, 0.615, 0.670, 0.710, 0.755, 0.800, 0.840, 0.870, 0.905, 0.945, 0.985)
SPLIT = len(FRONT)  # the skin is two pieces on the texture, so the ring between them is there twice
STATIONS = np.array(FRONT + BACK)
# On the narrow snout the skin runs outwards as much as backwards: there the texture advances with the way along it.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(half_width(STATIONS)) * (STATIONS[1:] < 0.1)))])
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])
GILLS = FRONT.index(0.218)

EYE = dict(d=0.1090, y=0.0730, long=0.180, high=0.166)  # half axes in units
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 186), "roof_front": (3, 357), "roof_back": (3, 397), "belly_row": (180, 470), "dorsal": (3, 433), "anal": (238, 317),
          "pectoral": (360, 366), "pelvic": (106, 433), "caudal": (358, 215), "eye": (466, 4), "scute": (462, 46), "jaw": (462, 72), "barbel": (466, 120)}

# ---------------------------------------------------------------------------------------------
# The rows of bony plates.

BACK_SCUTES, FLANK_SCUTES, BELLY_SCUTES = 12, 31, 12
ROWS = {"flank": (0.232, 0.838), "belly": (0.262, 0.562)}


def back_scutes():
    """Where each plate of the back begins and ends. They all but touch; a joint of the body lies between two."""
    edges = np.interp(np.arange(BACK_SCUTES + 1), [0, 7, BACK_SCUTES], [0.222, JOINTS[0], 0.640])
    return list(zip(edges, edges[1:]))


def flank_count(d):
    """How many plates of the flank lie before a place: they grow smaller towards the tail,
    and the joints of the body lie between two of them."""
    u = np.clip((d - ROWS["flank"][0]) / (ROWS["flank"][1] - ROWS["flank"][0]), 0, 1)
    return FLANK_SCUTES * (0.776 * u + 0.224 * u * u)


def belly_count(d):
    return BELLY_SCUTES * (d - ROWS["belly"][0]) / (ROWS["belly"][1] - ROWS["belly"][0])


def flank_high(d):
    """How far up and down round the body the wings of the plates of the flank reach."""
    return np.interp(d, [0.232, 0.270, 0.400, 0.620, 0.755, 0.838], [0.0150, 0.0205, 0.0205, 0.0150, 0.0100, 0.0060])


def flank_reach(d):
    """How far the keels of these plates stand off the flank."""
    return np.interp(d, [0.227, 0.27, 0.45, 0.70, 0.84], [0.0035, 0.0062, 0.0060, 0.0042, 0.0022])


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
    dorsal = [(back(0.646), (0.655, 0.1300)), (back(0.653), (0.678, 0.1520)), (back(0.662), (0.703, 0.1740)), (back(0.673), (0.722, 0.1840)),
              (back(0.686), (0.729, 0.1740)), (back(0.700), (0.727, 0.1500)), (back(0.715), (0.731, 0.1310)), (back(0.729), (0.745, 0.1175)), (back(0.741), (0.762, 0.1065))]
    anal = [(belly(0.688), (0.700, 0.0350)), (belly(0.694), (0.722, 0.0180)), (belly(0.702), (0.745, 0.0065)), (belly(0.712), (0.763, 0.0020)),
            (belly(0.722), (0.770, 0.0100)), (belly(0.732), (0.767, 0.0260)), (belly(0.742), (0.766, 0.0390)), (belly(0.750), (0.766, 0.0490))]
    caudal = [((0.808, 0.0595), (0.826, 0.0460)), ((0.817, 0.0615), (0.848, 0.0280)), ((0.827, 0.0640), (0.872, 0.0110)), ((0.838, 0.0670), (0.892, 0.0040)),
              ((0.849, 0.0715), (0.900, 0.0170)), ((0.860, 0.0775), (0.899, 0.0385)), ((0.873, 0.0865), (0.901, 0.0580)), ((0.890, 0.0985), (0.914, 0.0755)),
              ((0.912, 0.1145), (0.940, 0.0980)), ((0.938, 0.1340), (0.968, 0.1250)), ((0.962, 0.1525), (0.989, 0.1515)), ((0.980, 0.1680), (1.0000, 0.1745)), ((0.984, 0.1720), (0.9965, 0.1815))]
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


PECTORAL = paired(0.243, 0.0450, 0.0385, 15.0, 6.0)
PELVIC = paired(0.580, 0.0275, 0.0385, 27.0, 5.0)

# The mouth is a short soft tube below the head: the right half of its rim, from the front to the back, as (x, d).
MOUTH = [(0.0, 0.1100), (0.0125, 0.1120), (0.0200, 0.1215), (0.0160, 0.1330), (0.0, 0.1360)]
MOUTH_MIDDLE = 0.1230
MOUTH_DEEP = 0.0062
BARBELS = [(0.0055, 0.0580, 0.0300), (0.0150, 0.0620, 0.0310)]  # x, d, length


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 1.75, 0))
    meshes = [model.bone("body", "root", middle_of(0.27))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, float(bot(0.140)) * LENGTH, z(0.140)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(0.685)) * LENGTH, z(0.685)))
    model.bone("anal_fin", "rear", (0, float(bot(0.712)) * LENGTH, z(0.712)))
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

    add_flank_plates(loft, mesh_at)
    add_belly_plates(loft, mesh_at)
    add_mouth(jaw)
    add_barbels(body)
    eye_far = add_eyes(body)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=FLANK, eye=eye_far, tolerance=FAR_TOLERANCE)
    add_back_scutes(model)
    model.far["jaw"] = Mesh()
    add_mouth(model.far["jaw"], far=True)

    upright = ((0, 0, z(0)), (0, 0, 1), (0, 1, 0), FIN_DENSITY)
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), *upright, LAYOUT[name], name, (1, 0, 0))
        if bone in model.far:
            parts[name].add_to(model.far[bone], *upright, LAYOUT[name], name, (1, 0, 0), mirrored=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        origin, out, ahead, up = frame
        for side, more in (("right", {}), ("left", dict(mirror=True, mirrored=True))):
            mesh = model.mesh(f"{name}_{side}")
            parts[name].add_to(mesh, origin, out, ahead, FIN_DENSITY, LAYOUT[name], name, up, **more)
            if name == "pectoral":
                far = model.far[f"{name}_{side}"] = Mesh()
                far.faces += mesh.faces
                add_spine(mesh, parts[name], frame, side == "left")
    return model, parts


FAR_TOLERANCE = 0.0078
SCUTE_SIZE = (34.0, 18.0)  # texels along and across half a plate of the back


def add_back_scutes(model):
    """Each plate of the back is a broad low roof of six sides, highest behind its middle. From afar one
    sloping face on each side stands for it."""
    x0, y0 = LAYOUT["scute"]
    flat = {"fore": (0.0, 0.0), "low_fore": (0.24, 1.0), "low_hind": (0.74, 1.0), "hind": (1.0, 0.0), "peak": (0.64, 0.0), "far_fore": (0.10, 0.0), "far_hind": (0.96, 0.0)}
    for index, (start, end) in enumerate(back_scutes()):
        long = 0.97 * (end - start)
        high = np.interp(index, [0, 2, 8, BACK_SCUTES - 1], [0.0055, 0.0085, 0.0080, 0.0050])
        wide = np.interp(index, [0, 2, 8, BACK_SCUTES - 1], [0.0165, 0.0205, 0.0175, 0.0115])
        ridge = lambda share, lift: np.array([0, (float(top(start + share * long)) + lift) * LENGTH, z(start + share * long)])

        def low(share):  # on the slope of the back
            ring = section(start + share * long)
            return np.array([wide * LENGTH, np.interp(wide * LENGTH, ring[:4, 0], ring[:4, 1]) + 0.03, z(start + share * long)])
        points = {"fore": ridge(0.0, 0.0012), "low_fore": low(0.24), "low_hind": low(0.74), "hind": ridge(1.0, 0.0012), "peak": ridge(0.64, high), "far_fore": ridge(0.10, 0.6 * high), "far_hind": ridge(0.96, 0.6 * high)}
        bone = "body" if (start + end) / 2 < JOINTS[0] else "rear"
        for side in (1, -1):
            def add(mesh, names, borrowed):
                mesh.add([points[n] * (side, 1, 1) for n in names], [(x0 + flat[n][0] * SCUTE_SIZE[0], y0 + flat[n][1] * SCUTE_SIZE[1]) for n in names],
                         outward=(side * 0.4, 1, 0), island="scute", attrs=[flat[n] for n in names], mirrored=borrowed or index > 0 or side < 0)
            for names in (("fore", "low_fore", "peak"), ("low_fore", "low_hind", "peak"), ("low_hind", "hind", "peak")):
                add(model.mesh(bone), names, False)
            add(model.far[bone], ("low_fore", "low_hind", "far_hind", "far_fore"), True)


def girth_point(ring, way):
    """The point of a half ring a way round from the ridge of the back, in units."""
    girth = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])
    return np.array([np.interp(way, girth, ring[:, c]) for c in range(3)]), girth


def add_flank_plates(loft, mesh_at):
    """The plates of the flank stand off it as a long roof of two sheets, one above and one below their keels, out of
    which the alpha of the texture cuts the single plates. The skin below shows them too, for the view from afar."""
    first, last = ROWS["flank"]
    for i in range(GILLS + 1, len(loft.rings) - 1):
        a, b = max(STATIONS[i], first), min(STATIONS[i + 1], last)
        if i == SPLIT - 1 or b - a < 1e-6:
            continue
        island, origin, tall = ("roof_front", first, 0.0210) if i < SPLIT else ("roof_back", JOINTS[0], 0.0185)
        x0, y0 = LAYOUT[island]

        def corner(d, s):  # s: -1 at the upper end of the wings, 0 on the keel, 1 at the lower end
            share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
            ring = loft.rings[i] * (1 - share) + loft.rings[i + 1] * share
            high = float(flank_high(d))
            _, girth = girth_point(ring, 0)
            spot, _ = girth_point(ring, girth[FLANK] + s * high * LENGTH)
            lift = np.array([flank_reach(d) * LENGTH, 0, 0]) if s == 0 else 0.022 * unit((1, -0.8 * s, 0))
            return spot + lift, (x0 + (d - origin) * LENGTH * DENSITY, y0 + (tall + s * high) * LENGTH * DENSITY), (d, s * high)
        for s in (-1, 1):
            corners = [corner(a, s), corner(b, s), corner(b, 0), corner(a, 0)]
            for side in (1, -1):
                mesh_at(i).add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, -0.5 * s, 0), island=island,
                               attrs=[at for _, _, at in corners], mirrored=side < 0)


def add_belly_plates(loft, mesh_at):
    """The points of the plates beside the belly: a narrow sheet sawn out by the alpha of the texture."""
    first, last = ROWS["belly"]
    x0, y0 = LAYOUT["belly_row"]
    out = unit((0.72, -0.70, 0))
    for i in range(GILLS + 1, len(loft.rings) - 1):
        a, b = max(STATIONS[i], first), min(STATIONS[i + 1], last)
        if i == SPLIT - 1 or b - a < 0.005:
            continue
        corners = []
        for d, far in ((a, -0.0015), (b, -0.0015), (b, BELLY_REACH), (a, BELLY_REACH)):
            share = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
            spot = loft.rings[i][KEEL] * (1 - share) + loft.rings[i + 1][KEEL] * share
            corners.append((spot + out * far * LENGTH, (x0 + (d - first) * LENGTH * DENSITY, y0 + (far + 0.0015) * LENGTH * DENSITY), (d, far)))
        for side in (1, -1):
            mesh_at(i).add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0.6, 0), island="belly_row",
                           attrs=[at for _, _, at in corners], mirrored=side < 0)


BELLY_REACH = 0.0050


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
                mesh.add([(origin + p * out + q * ahead + side * h * LENGTH * up) * flip for (p, q), h in corners], [fin.pixel(pq, FIN_DENSITY, LAYOUT["pectoral"]) for pq, _ in corners],
                         outward=side * up * flip, island="pectoral", mirrored=True)


def add_mouth(mesh, far=False):
    x0, y0 = LAYOUT["jaw"]
    size = 0.032 * LENGTH * DENSITY

    def point(j, level):  # 0 in the head, 1 the soft rim
        x, d = MOUTH[j]
        share, y = (1.12, float(bot(d)) + 0.004) if level == 0 else (0.90, float(bot(MOUTH_MIDDLE)) - MOUTH_DEEP * np.interp(d, [0.110, 0.136], [0.8, 1.05]))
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
    ring_a, ring_b = section(0.092), section(0.126)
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
ROUND = ([0.0, 1.0, 2.0, 2.8, 3.3, 3.9, 4.6, 5.3, 6.0, 7.0],
         [(50, 50, 42), (59, 58, 47), (72, 69, 53), (84, 81, 63), (120, 120, 104), (172, 177, 170), (207, 211, 207), (226, 228, 222), (236, 234, 224), (242, 239, 230)])
IVORY = (214, 204, 176)
PALE = (196, 189, 168)  # the hem of the fins
GIRTHS = [np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(section(d)[:, :2], axis=0).T))]) / LENGTH for d in STATIONS]


def way_to(point, ring):
    """How far round the body a point of the ring lies from the middle of the back, in shares of the length."""
    return np.interp(ring, np.arange(len(GIRTHS)), [girth[point] for girth in GIRTHS])


def flank_plates(d, off, grow=0.0):
    """The plates of the flank, seen flat: a broad middle whose hind end runs out in a hook, and two pointed wings, the
    upper one leaning further forward. Returns whether a place lies on one, how far along it and how far up or down."""
    count = flank_count(d)
    u, high = count - np.floor(count), flank_high(d)
    s = off / high
    out = np.clip(np.abs(s) / (1 + grow), 0, 1)
    tip = np.where(s < 0, 0.12, 0.34)
    fore, hind = 0.05 + (tip - 0.05) * out ** 1.5, 0.98 + (tip - 0.98) * out ** 0.72
    inside = (u > fore - grow) & (u < hind + grow) & (np.abs(s) < 1 + grow)
    return inside & (count > 0) & (count < FLANK_SCUTES), u, s


def plate_colour(d, u, s):
    """Rough bone: ribs run from the keel out into the wings, the keel and the hook behind are palest."""
    out = np.abs(s)
    colour = paintkit.ramp(out, [0.0, 0.10, 0.22, 0.65, 1.0], [(232, 224, 200), (224, 215, 188), (198, 188, 160), (182, 172, 144), (160, 151, 125)])
    ribs = np.abs(((u - 0.62) / (0.30 + out) * 3.2) % 1 - 0.5) < 0.17
    colour = colour * (1 - 0.13 * ribs * (out > 0.16))[..., None]
    colour = colour * np.interp(u, [0.0, 0.30, 0.85, 1.0], [0.84, 0.97, 1.03, 1.05])[..., None]
    return colour * (0.95 + 0.10 * paintkit.cell_random(np.floor(flank_count(d)), s > 0, 61))[..., None]


def rhombs(a, b, size, seed):
    """Dense slanting rows of small rhombic bones: how strongly each shows at a place, 0 between them."""
    p, q = (a + 0.62 * b) / size, (a - 0.62 * b) / size
    cell_p, cell_q = np.floor(p), np.floor(q)
    edge = np.maximum(np.abs(p - cell_p - 0.5), np.abs(q - cell_q - 0.5))
    return (edge < 0.33) * (0.35 + 0.65 * paintkit.cell_random(cell_p, cell_q, seed)) * (paintkit.cell_random(cell_p, cell_q, seed + 5) > 0.16)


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

    level = k * np.interp(d, [0.0, 0.05, 0.13, 0.24, 0.62, 0.80, 0.90, 1.0], [1.10, 1.16, 1.06, 1.0, 1.0, 0.95, 0.78, 0.68])
    level = level + 0.50 * (paintkit.noise(a * 0.9, b * 1.5, 3) - 0.5) * paintkit.step(6.2, 4.6, k) * paintkit.step(0.5, 2.5, k)
    colour = paintkit.ramp(level, *ROUND)
    upper = paintkit.step(4.0, 3.0, k)
    # a golden shimmer over the olive of the back, and a cool one in the silver below
    colour = paintkit.mix(colour, (132, 110, 60), 0.34 * upper * paintkit.step(0.6, 1.8, k) * paintkit.noise(a * 0.6, b * 0.9, 4))
    colour = paintkit.mix(colour, (44, 50, 46), 0.34 * upper * paintkit.noise(a * 0.8 + 7, b * 1.1, 6))
    silver = paintkit.step(3.3, 4.0, k) * paintkit.step(6.2, 5.0, k)
    colour = paintkit.mix(colour, (232, 240, 242), 0.45 * silver * paintkit.noise(a * 0.7 + 3, b * 2.4, 8))
    colour *= (1 + 0.12 * upper * (paintkit.noise(a * 1.3, b * 1.6, 1) - 0.5) + 0.06 * paintkit.step(6.5, 5, k) * (paintkit.noise(a * 5, b * 5, 2) - 0.5))[..., None]

    # Form: a soft light on the slope of the back, a shadow under the ledge of the plates of the flank.
    flank = r - way_to(FLANK, ring)
    high = flank_high(d)
    colour *= (1 + 0.07 * np.exp(-((flank + 0.034) / 0.012) ** 2) * trunk - 0.20 * paintkit.step(2.0, 0.8, flank / high) * (flank > 0) * trunk * paintkit.step(0.85, 0.78, d))[..., None]

    # Small rhombic bones: dense and pale on the dark back, few and faint on the silver flank.
    skin_only = trunk * paintkit.step(0.85, 0.78, d)
    small = rhombs(a, b, 0.215, 11) * skin_only
    colour = paintkit.mix(colour, (164, 153, 118), 0.40 * small * paintkit.step(0.2, 0.6, k) * paintkit.step(3.7, 3.1, k))
    colour = paintkit.mix(colour, (222, 222, 212), 0.30 * small * paintkit.step(3.3, 3.8, k) * paintkit.step(5.8, 4.6, k))

    # The plates of the flank, each with a dark seam round it.
    here = ring > GILLS + 1
    around, _, _ = flank_plates(d, flank, 0.11)
    inside, u, s = flank_plates(d, flank)
    colour = paintkit.mix(colour, (46, 45, 38), (0.62 - 0.30 * paintkit.step(0.2, 1.0, s)) * around * here)
    colour = np.where((inside & here)[..., None], plate_colour(d, u, s) * 0.96, colour)

    # Plates beside the belly: whitish kites on the white, told by their shadow.
    keel = (r - way_to(KEEL, ring)) / 0.0125
    count = belly_count(d)
    u = count - np.floor(count)
    half = np.interp(u, [0.0, 0.12, 0.45, 1.0], [0.0, 0.45, 1.0, 0.06])
    span = (count > 0) & (count < BELLY_SCUTES) & here
    colour = paintkit.mix(colour, (160, 156, 141), 0.42 * span * (np.abs(keel) < half + 0.20) * (np.abs(keel) >= half))
    colour = paintkit.mix(colour, (236, 230, 211), 0.80 * span * (np.abs(keel) < half))
    colour *= (1 - 0.08 * span * (np.abs(keel) < half) * (np.abs((u - 0.5) / (0.3 + np.abs(keel)) * 3 % 1 - 0.5) < 0.17))[..., None]

    # the skin beside the plates of the back lies in their shadow
    first, last = back_scutes()[0][0], back_scutes()[-1][1]
    colour *= (1 - 0.24 * (d > first) * (d < last) * paintkit.step(0.034, 0.022, r))[..., None]

    colour = paint_head(colour, x, y, d, k, ring, r, a, b)

    # The upper edge of the tail carries a row of narrow scales.
    crest = (d > 0.85) & (k < 1.8)
    colour = paintkit.mix(colour, (128, 119, 96), 0.28 * crest * ((d * 150) % 1 < 0.45))
    # a soft shadow at the foot of the dorsal fin
    return colour * (1 - 0.14 * paintkit.step(0.012, 0.004, r) * paintkit.step(0.655, 0.670, d) * paintkit.step(0.752, 0.740, d))[..., None]


def paint_head(colour, x, y, d, k, ring, r, a, b):
    head = ring < GILLS + 0.001
    # The skull reaches back to the first plate.
    nape = (ring >= GILLS) * paintkit.step(0.262, 0.240, d + 0.010 * k) * paintkit.step(2.2, 1.6, k)
    colour = paintkit.mix(colour, (96, 88, 65), 0.75 * nape)
    # The roof of rough bone, browner and paler than the back, with clear seams between its plates.
    roof = head * paintkit.step(3.0, 2.3, k) * paintkit.step(6.0, 5.0, k)
    colour = paintkit.mix(colour, (112, 101, 74), 0.62 * roof * (0.55 + 0.45 * paintkit.noise(a * 1.7 + 3, b * 2.2, 21)))
    colour *= (1 + 0.12 * roof * (paintkit.noise(a * 7, b * 7, 22) - 0.5))[..., None]
    for line in ([(0.112, 0.000), (0.128, 0.014), (0.160, 0.013), (0.196, 0.000)], [(0.128, 0.014), (0.121, 0.028), (0.106, 0.026)], [(0.160, 0.013), (0.172, 0.032), (0.194, 0.042)],
                 [(0.172, 0.032), (0.144, 0.038), (0.121, 0.028)], [(0.074, 0.0), (0.086, 0.011), (0.112, 0.010)], [(0.040, 0.0), (0.052, 0.009), (0.074, 0.008)], [(0.086, 0.011), (0.080, 0.021), (0.066, 0.020)]):
        seam, _ = paintkit.polyline_distance(d, r, line)
        colour = paintkit.mix(colour, (46, 43, 34), 0.42 * head * paintkit.step(0.0017, 0.0006, seam))
    # the snout is worn paler, most of all at its tip and along its edge
    snout = paintkit.step(0.088, 0.030, d) * paintkit.step(4.4, 3.0, k)
    colour = paintkit.mix(colour, (138, 125, 95), 0.40 * snout)
    colour = paintkit.mix(colour, (178, 164, 134), 0.45 * paintkit.step(0.022, 0.000, d + 0.004 * np.maximum(0, 3.4 - k)))
    pits = specks(d, r, 0.0062, 31, 0.50) * paintkit.step(2.0, 2.8, k) * paintkit.step(6.4, 5.6, k) * paintkit.step(0.098, 0.080, d) * (d > 0.012)
    colour = paintkit.mix(colour, (66, 60, 48), 0.40 * pits)

    # Cheek: dark skin with small yellowish bones. Behind it the gill cover, one large ribbed plate.
    cheek = head * paintkit.step(2.2, 2.8, k) * paintkit.step(6.0, 4.8, k) * paintkit.step(0.100, 0.122, d)
    colour = paintkit.mix(colour, (92, 87, 68), 0.55 * cheek * paintkit.step(5.4, 4.0, k))
    colour = paintkit.mix(colour, (188, 172, 122), 0.55 * specks(d, r, 0.0070, 41, 0.62) * cheek)
    way = np.hypot((d - 0.216) / 0.050, (y - 0.0880) / np.where(y > 0.0880, 0.0330, 0.0400))
    way = way + 0.10 * (paintkit.noise(a * 2.6, y * 60, 43) - 0.5)
    cover = head * (way < 1) * (k > 1.95)
    angle, far = np.arctan2(y - 0.094, d - 0.178), np.hypot(d - 0.178, y - 0.094)
    colour = paintkit.mix(colour, (52, 48, 38), 0.42 * head * paintkit.step(1.14, 1.02, way) * (way >= 1) * (k > 1.95))
    colour = paintkit.mix(colour, paintkit.ramp(far, [0.0, 0.05], [(150, 138, 106), (180, 168, 134)]), 0.82 * cover)
    colour *= (1 - 0.09 * cover * (np.sin(angle * 17) > 0.35) * (far > 0.010))[..., None]
    lit = paintkit.step(GILLS - 0.13, GILLS - 0.07, ring) * head * paintkit.step(1.6, 2.4, k) * paintkit.step(6.6, 5.8, k)
    colour = paintkit.mix(colour, (200, 188, 156), 0.50 * lit)
    # the slit of the gills behind it, darkest on the side; the shadow it throws on the shoulder
    slit = (ring > GILLS + 0.001) * (ring < GILLS + 1)
    deep = np.interp(k, [1.0, 1.7, 2.4, 3.6, 5.4, 6.3, 6.9], [0.0, 0.50, 0.95, 0.90, 0.62, 0.22, 0.0])
    colour = paintkit.mix(colour, (52, 30, 27), deep * slit * paintkit.step(GILLS + 1.0, GILLS + 0.7, ring))
    colour *= (1 - 0.24 * paintkit.step(GILLS + 1.45, GILLS + 1.0, ring) * (ring >= GILLS + 1) * paintkit.step(0.8, 2.2, k) * paintkit.step(6.5, 5.5, k))[..., None]

    # Socket of the eye, and close before it the two nostrils, the hind one a large slanting slit.
    socket = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"]) * LENGTH / EYE["high"])
    side = (k > 1.2) * (k < 4.4)
    colour = paintkit.mix(colour, (62, 56, 46), 0.45 * side * paintkit.step(2.1, 1.3, socket))
    hole = np.hypot((d - 0.0935 + 0.35 * (y - 0.0710)) / 0.0029, (y - 0.0710) / 0.0050)
    small = np.hypot((d - 0.0860) / 0.0024, (y - 0.0740) / 0.0028)
    colour = paintkit.mix(colour, (146, 136, 110), 0.45 * side * (np.minimum(hole, small) < 1.6))
    return np.where((side * (np.minimum(hole, small) < 1.0) > 0)[..., None], (30, 26, 24), colour)


def paint_scute(attrs):
    """A plate of the back: rough pale bone, ribs running down from its peak, darker at the foot."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(v, [0.0, 0.12, 0.35, 0.80, 1.0], [(224, 215, 189), (206, 196, 168), (178, 168, 139), (152, 143, 116), (112, 105, 85)])
    colour = paintkit.mix(colour, (120, 112, 90), 0.55 * paintkit.step(0.22, 0.0, u))
    angle = np.arctan2(v, (u - 0.64) * 1.9)
    colour *= (1 - 0.13 * (np.sin(angle * 15) > 0.25) * (np.hypot((u - 0.64) * 1.9, v) > 0.22))[..., None]
    return paintkit.mix(colour, IVORY, 0.50 * paintkit.step(0.30, 0.06, np.hypot((u - 0.64) * 1.4, v)))


def paint_roof(attrs):
    """The plates of the flank that stand off it; what lies between them is cut away."""
    d, off = attrs[..., 0], attrs[..., 1]
    inside, u, s = flank_plates(d, off)
    return plate_colour(d, u, s) * np.where(s > 0, 1.12, 1.0)[..., None], inside  # the lower wings look down, away from the light


def paint_belly_row(attrs):
    d, out = attrs[..., 0], attrs[..., 1]
    count = belly_count(d)
    tip = BELLY_REACH * np.interp(count - np.floor(count), [0.0, 0.20, 0.80, 0.94, 1.0], [0.05, 0.40, 1.0, 0.55, 0.05])
    return paintkit.ramp(out / BELLY_REACH, [0.0, 1.0], [(206, 199, 179), (234, 228, 209)]), (out < tip) & (count > 0) & (count < BELLY_SCUTES)


def paint_jaw(attrs):
    """Thick white lips round a dark toothless opening, cleft behind."""
    x, d = attrs[..., 0], attrs[..., 1]
    near = np.hypot(x / 0.0192, d / 0.0125)
    colour = paintkit.ramp(near, [0.0, 0.62, 0.80, 1.0, 1.35, 1.7], [(70, 42, 42), (92, 58, 56), (226, 206, 196), (236, 226, 216), (206, 198, 188), (216, 212, 203)])
    hole = np.hypot(x / 0.0118, (d + 0.0010) / 0.0054)
    colour = np.where((near < 0.95)[..., None], paintkit.ramp(hole, [0.0, 0.85, 1.05, 1.5], [(62, 34, 36), (92, 58, 56), (224, 202, 192), (236, 226, 217)]), colour)
    return paintkit.mix(colour, (160, 132, 124), 0.6 * (np.abs(x) < 0.0013) * (d > 0.005) * (near < 1.02))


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
    ramps = {"dorsal": [(70, 68, 54), (92, 88, 70), (108, 103, 84)], "anal": [(176, 170, 150), (150, 144, 124), (132, 126, 107)], "caudal": [(84, 81, 65), (102, 98, 80), (112, 107, 89)],
             "pectoral": [(98, 94, 76), (112, 107, 89), (122, 117, 98)], "pelvic": [(152, 147, 128), (138, 133, 114), (128, 122, 104)]}
    along = np.clip(m.along, 0, 1)
    colour = paintkit.ramp(along, [0.0, 0.45, 1.0], ramps[name])
    if name == "caudal":  # the lower lobe is paler than the upper one
        colour = paintkit.mix(colour, (146, 140, 120), 0.45 * paintkit.step(0.42, 0.16, m.position))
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


def without_crumbs(mask, least=8):
    """Takes away the few texels that lie apart from the fin, where the hindmost short rays cross."""
    left, out = mask.copy(), np.zeros_like(mask)
    while left.any():
        part = np.zeros_like(mask)
        part[tuple(np.argwhere(left)[0])] = True
        while (wider := paintkit.grow(part, 1) & left).sum() > part.sum():
            part = wider
        left &= ~part
        if part.sum() >= least:
            out |= part
    return out


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("scute", paint_scute), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    cut = {name: lambda attrs, n=name: paint_fin(n, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[n].rays)) for name in parts}
    cut |= {name: paint_roof for name in ("roof_front", "roof_back")} | {"belly_row": paint_belly_row}
    for name, painter in cut.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs)
        if name in parts:
            fin_alpha = without_crumbs(fin_alpha & mask)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
SWING_AT = [0, 0.2, 0.47, 0.62, 0.755, 0.840, 1.0]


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
    idle.rotate("jaw", lambda phase: (0.5 + 2.5 * max(0.0, animkit.sine(phase, 1, 30)), 0, 0))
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
    dart.hold("dorsal_fin_2", "rotation", (-10, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", sturgeon.json(bounds=(2.8, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(sturgeon) if args.layout else paint(sturgeon, fin_parts)))
