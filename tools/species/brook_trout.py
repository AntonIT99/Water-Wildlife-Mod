"""Brook trout (Salvelinus fontinalis), the char of eastern North America: model, texture and animations.

    python tools/species/brook_trout.py            writes the asset files, with a second texture for the young
    python tools/species/brook_trout.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on photographs of living fish
from the side and of others laid flat: head 24 % of the total length, greatest depth 25 % in front of the
dorsal fin, tail stalk 10.5 %, dorsal fin from 43 to 55 %, adipose fin at 76 %, anal fin from 65 to 75 %.
The upper jaw reaches well behind the eye. The colours are those of an ordinary adult, not of a spawning male.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "brook_trout"
WIDTH, HEIGHT = 512, 256
DENSITY = 94        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 150
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.80, 1.222, 0.372, 0.292),
    (1.16, 1.312, 0.272, 0.316),
    (1.52, 1.366, 0.216, 0.332),
    (1.90, 1.390, 0.200, 0.336),
    (2.26, 1.380, 0.206, 0.326),
    (2.56, 1.346, 0.230, 0.306),
    (2.83, 1.300, 0.264, 0.278),
    (3.26, 1.214, 0.362, 0.218),
    (3.70, 1.130, 0.504, 0.158),
    (3.95, 1.102, 0.592, 0.128),
    (4.17, 1.106, 0.590, 0.084),
    (4.40, 1.106, 0.590, 0.048),
])
JOINTS = (2.83, 3.70, 4.17)       # body | rear | tail | caudal fin
AXIS = 0.848                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.38, 0.028), (0.70, 0.112), (0.900, 0.265), (1.00, 0.50), (0.935, 0.735), (0.59, 0.93)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone, which reaches well beyond the rear edge of the eye. The snout is a rounded wedge.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.832), (0.004, 0.052, 0.827), (0.012, 0.092, 0.808), (0.024, 0.116, 0.780), (0.036, 0.124, 0.748), (0.036, 0.119, 0.716),
     (0.022, 0.060, 0.714), (0.010, 0.000, 0.714)],
    [(0.075, 0.000, 0.924), (0.077, 0.074, 0.918), (0.084, 0.132, 0.891), (0.096, 0.164, 0.844), (0.108, 0.178, 0.772), (0.108, 0.173, 0.703),
     (0.108, 0.086, 0.701), (0.108, 0.000, 0.701)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.255, 0.000, 1.026), (0.255, 0.100, 1.018), (0.255, 0.168, 0.988), (0.258, 0.206, 0.934), (0.264, 0.232, 0.752), (0.264, 0.226, 0.668),
     (0.264, 0.115, 0.665), (0.264, 0.000, 0.665)],
    [(0.570, 0.000, 1.146), (0.570, 0.120, 1.136), (0.570, 0.202, 1.094), (0.574, 0.248, 1.014), (0.600, 0.284, 0.690), (0.665, 0.276, 0.570),
     (0.665, 0.220, 0.458), (0.665, 0.000, 0.404)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.810, 0.000, 1.225), (0.812, 0.140, 1.214), (0.824, 0.244, 1.164), (0.842, 0.295, 1.056), (0.860, 0.318, 0.810), (0.836, 0.306, 0.590),
     (0.768, 0.228, 0.406), (0.715, 0.000, 0.386)],
    # rear edge of the gill cover
    [(1.050, 0.000, 1.287), (1.056, 0.150, 1.275), (1.082, 0.258, 1.220), (1.132, 0.318, 1.096), (1.186, 0.342, 0.830), (1.150, 0.329, 0.578),
     (1.000, 0.224, 0.344), (0.890, 0.000, 0.336)],
]
STEP = (0.0, 0.0, 0.010, 0.022, 0.030, 0.028, 0.014, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.036, 0.108, 0.264, 0.665]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.716, 0.703, 0.668, 0.570])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, JAW_LINE, [0.119, 0.173, 0.226, 0.276])
    m, b = mouth(d), np.interp(d, JAW_LINE, [0.636, 0.592, 0.526, 0.402])
    return [(w, m, z(d)), (0.80 * w, b + 0.31 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.04, 0.08, 0.13, 0.165, 0.178, 0.155, 0.105, 0.05)
    return [
        *head,
        shoulder,
        section([1.48, 1.48, 1.49, 1.51, 1.53, 1.51, 1.44, 1.38], BODY_SHAPE),
        section(1.90, BODY_SHAPE),
        section(2.26, BODY_SHAPE),
        section(2.56, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.26, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 13, 14
EYE = dict(d=0.412, y=0.858, radius=0.098)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.22    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (420, 118), "jaw": (420, 160), "mouth": (462, 118), "gills": (470, 118),
          "dorsal": (2, 164), "anal": (92, 164), "pectoral": (164, 164), "pelvic": (240, 164), "adipose": (420, 226),
          "far_skin": (306, 164), "far_caudal": (306, 206), "far_dorsal": (330, 206), "far_anal": (356, 206), "far_pectoral": (306, 238),
          "far_pelvic": (332, 238)}
# From afar the fins show a coarse picture too, where their white edges are wide enough to be seen.
COARSE_FINS = {"caudal": ("caudal_fin",), "dorsal": ("dorsal_fin_2",), "anal": ("anal_fin",), "pectoral": ("pectoral_left", "pectoral_right"),
               "pelvic": ("pelvic_left", "pelvic_right")}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.07, 2.65
ANAL_START, ANAL_END = 3.13, 3.58
ADIPOSE_START, ADIPOSE_END = 3.60, 3.76


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.035], np.linspace(DORSAL_START + 0.075, DORSAL_END, 11)])
    dorsal = lean(bases, [0.20, 0.38, 0.500, 0.525, 0.520, 0.500, 0.472, 0.442, 0.412, 0.382, 0.354, 0.326, 0.296],
                  np.interp(np.arange(13), [0, 2, 12], [36, 38, 52]))
    # The anal fin ends in front in a corner, its first ray is the longest and carries the white edge.
    anal = lean(np.linspace(ANAL_START, ANAL_END, 11), [0.545, 0.550, 0.535, 0.505, 0.468, 0.430, 0.392, 0.356, 0.322, 0.290, 0.258],
                np.interp(np.arange(11), [0, 10], [44, 50]), down=True)
    # The adipose fin: a small fleshy lobe, narrower at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (3.665, 1.206)), (foot(3.64), (3.745, 1.246)), (foot(3.675), (3.825, 1.252)),
               (foot(3.71), (3.875, 1.226)), (foot(3.735), (3.880, 1.184)), (foot(ADIPOSE_END), (3.840, 1.146))]

    # Tail fin: broad, cut off almost straight, which gave the fish the name squaretail.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [4.716, 4.720, 4.734, 4.756, 4.782, LENGTH, 4.755])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.104, 0.214, 0.330, 0.446, 0.516, 0.530])
    caudal = [((4.182 + 0.05 * (1 - s), AXIS + 0.236 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.25, 0.36, 0.48, 0.57, 0.635, 0.660, 0.655])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -12, 5]))
        base = np.array([0.02 * t, 0.060 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.27, 0.36, 0.44, 0.49, 0.51, 0.51])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 9]))
        pelvic.append(((0.0, 0.050 * t), (length * np.cos(angle), 0.050 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12]),
        "anal": Fin(anal, [0, 2, 5, 10]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.04),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.232, 0.412, z(1.130)])
PECTORAL_ALONG = unit([0.44, -0.34, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.132, 0.292, z(2.300)])
PELVIC_ALONG = unit([0.32, -0.32, 0.89])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def unrolled(points, density):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the
    line where the jaws meet runs along a row of texels."""
    loft = Loft(points, density, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.79, 0))
    body = model.bone("body", "root", (0, 0.79, z(1.80)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.560, z(0.680)))
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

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
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.84, 0.93, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.02):
        lip, *below = chin_points(d, scale)
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below])
        ring[:, 2] -= np.interp(d, [0.036, 0.25], [0.034, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.042, 0.95, tongue=0.003), jaw_ring(0.116, 0.98), jaw_ring(0.264, 0.99), jaw_ring(0.680, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([mouth(p[2] + LENGTH / 2) for p in points])) - 0.02, np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][:, 0].max() + 2, 0) + chin_corner for j in range(4)],
                outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in range(4)], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # The marbling is finer than a screen pixel from afar and would flicker there. The simple skin and the fins
    # therefore show a coarse picture of their own.
    small = unrolled(rings(), DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("adipose",), without=("jaw",), tolerance=0.008)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    for name, bone in ((name, bone) for name, bones in COARSE_FINS.items() for bone in bones):
        model.far.setdefault(bone, Mesh())
        for face in model.mesh(bone).faces:
            if face.island == name:
                uvs = [tuple((np.array(uv) - LAYOUT[name]) / FAR_STEP + LAYOUT[f"far_{name}"]) for uv in face.uvs]
                model.far[bone].faces.append(Face(face.points, uvs, island=f"far_{name}", mirrored=True))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.008), circle(EYE_RIM, 0.012), circle(0.66, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): the dark ground between the marks, and the marks themselves. Painted much
# lighter than the living fish looks, because a flank that faces east or west shows only half of it.
GROUND = ([0.00, 0.12, 0.24, 0.36, 0.50, 0.62, 0.70, 0.78, 0.86, 0.93, 1.00],
          [(58, 52, 24), (64, 58, 27), (84, 78, 34), (116, 112, 48), (150, 146, 60), (194, 174, 68), (240, 184, 80), (255, 172, 90), (255, 158, 90), (255, 170, 108), (255, 206, 160)])
MARKS = ([0.00, 0.14, 0.30, 0.42, 0.60, 0.70, 0.80],
         [(138, 116, 50), (156, 134, 58), (208, 186, 82), (255, 246, 142), (255, 244, 136), (255, 224, 92), (255, 150, 40)])
# The young (parr) are dark and mottled above and silvery below, with broad upright bars along the flank and only narrow pale
# gaps between them. The bars are a little bolder than in life, because a fish this small is nearly always seen from afar.
YOUNG_GROUND = ([0.00, 0.12, 0.22, 0.30, 0.38, 0.50, 0.62, 0.72, 0.84, 1.00],
                [(72, 64, 42), (82, 73, 48), (106, 95, 62), (160, 148, 98), (220, 208, 142), (244, 234, 180), (252, 245, 206), (255, 250, 226), (255, 252, 238), (255, 254, 246)])
PARR = (50, 58, 72)
PARR_MARKS = [1.40 + 0.335 * i for i in range(9)]       # d of their middles
PARR_WIDTH = 0.120                                      # half of it: the gaps are much narrower
PARR_HEIGHT = ([1.20, 1.80, 2.60, 3.40, 4.10], [0.235, 0.265, 0.225, 0.160, 0.125])     # half of it, too
INK = (34, 30, 22)
RED = (255, 40, 34)
HALO = (134, 166, 196)          # the blue ring around each red spot
WHITE = (255, 253, 246)         # the front edge of the lower fins
LATERAL_LINE = ([1.15, 1.80, 2.83, 3.70, 4.37], [0.915, 0.895, 0.866, 0.850, 0.848])


def labyrinth(bias, wavelength, seed, rounds=24):
    """A pattern as skins grow it: every place is lit by its near neighbours and dimmed by those half a wavelength away.
    Returns a field that is positive on the marks. Where `bias` is 0 the marks are winding worms as wide as the gaps between
    them, below that they break up into round spots, and further down they vanish."""
    height, width = bias.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(height), np.fft.rfftfreq(width), indexing="ij")
    f = np.hypot(fx, fy)
    short, long = float(wavelength.min()), float(wavelength.max())
    bands = [np.exp(-((f * size - 1) / 0.42) ** 2) for size in (short, long)]
    share = (wavelength - short) / max(long - short, 1e-6)
    ys, xs = np.mgrid[0:height, 0:width]
    u = paintkit.cell_random(xs, ys, seed) - 0.5
    for _ in range(rounds):
        wave = np.fft.rfft2(u)
        near, far = (np.fft.irfft2(wave * band, s=bias.shape) for band in bands)
        field = near * (1 - share) + far * share + bias
        u = np.tanh(4 * field)
    return field


def red_spots(mask, d, y):
    """Where the red spots lie, as (column, row): a loose double row along the lateral line and below it."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(6000):
        px, py = int(x0 + chance(i, 71) * (x1 - x0)), int(chance(i, 72) * y1)
        # A spot across a joint would tear when the fish bends.
        if not mask[py, px] or min(abs(d[py, px] - joint) for joint in JOINTS) * DENSITY < 6:
            continue
        below = (np.interp(d[py, px], *LATERAL_LINE) - y[py, px]) / np.interp(d[py, px], [2.8, 3.8], [1.0, 0.55])
        near = abs(below - (0.05 if chance(i, 74) < 0.5 else 0.21)) < 0.055
        if near and 1.36 < d[py, px] < 3.62 and all(np.hypot(px - a, py - b) > 14 + 9 * chance(i, 76) for a, b in placed):
            placed.append((px, py))
    return placed


def yellow_spots(mask, d, t, reds):
    """Round pale spots, as (column, row, radius, height by width), packed over the flank as closely as their size allows."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(16000):
        px, py = int(x0 + chance(i, 41) * (x1 - x0)), int(chance(i, 42) * y1)
        if not mask[py, px]:
            continue
        at, girth = d[py, px], t[py, px]
        if not 1.225 < at < 4.30 or not 0.31 + 0.05 * noise(at * 3.1, 0.5, 45) < girth < 0.80 or min(abs(at - joint) for joint in JOINTS) * DENSITY < 3.5:
            continue
        radius = (2.35 + 0.75 * chance(i, 43)) * np.interp(girth, [0.55, 0.78], [1.0, 0.66]) * np.interp(at, [3.0, 4.2], [1.0, 0.84])
        if all(np.hypot(px - a, py - b) > 9.6 for a, b in reds) and all(np.hypot(px - a, py - b) > 4.3 + radius + r for a, b, r, _ in placed):
            placed.append((px, py, radius, 0.95 + 0.45 * chance(i, 44)))
    return placed


def pattern(mask, d, y, k, t, reds, spots):
    """The pale marks of the skin, positive inside them: worms on the back and the crown, round spots on the flanks."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # Texels that no face shows take the place of the nearest one above or beside, so that the pattern runs on over the edge.
    girth = np.where(mask, t, np.where(ys < 70, 0.0, 1.0))
    wobble = 0.06 * (noise(xs / 26, ys / 14, 33) - 0.5)
    bias = np.interp(girth + wobble, [0.0, 0.14, 0.24, 0.32, 0.60, 0.72, 0.80, 0.86], [-0.02, -0.03, -0.09, -0.20, -0.70, -0.70, -0.70, -0.70])
    # Small faults in the skin keep the worms short and crooked.
    bias = bias + 0.17 * (noise(xs / 4.5, ys / 4.5, 35) - 0.5)
    # Both flanks show the same texels: worms that met on the ridge would close to rings like an inkblot, so it stays dark.
    bias = bias - 0.30 * step(0.050, 0.012, girth) * (0.15 + 1.3 * noise(xs / 9, 0.5 * np.ones(mask.shape), 36))
    size = np.interp(girth, [0.0, 0.16, 0.36, 0.70, 0.85], [7.4, 7.8, 10.6, 10.2, 9.0])
    size = size * np.where(mask, np.interp(d, [0.2, 1.1, 1.5, 3.3, 4.2], [0.90, 0.95, 1.0, 1.0, 0.86]), 1.0)
    discs = np.full(mask.shape, -1.0)
    for px, py, radius, tall in [*((px, py, 4.0, 1.0) for px, py in reds), *spots]:
        away = np.hypot((xs - px) * np.sqrt(tall), (ys - py) / np.sqrt(tall))
        bias = np.where(away < radius + 3.0, -0.9, bias)       # the worms grow around the spots
    for px, py, radius, tall in spots:
        away = np.hypot((xs - px) * np.sqrt(tall), (ys - py) / np.sqrt(tall))
        discs = np.maximum(discs, (radius + 0.25 - away) * 0.08)
    # On the head only the crown is marbled; the cheek and the gill cover are plain.
    plain = mask & (d < 1.19) & (k > np.interp(d, [0.3, 0.7, 1.15], [2.7, 2.9, 3.3]))
    bias = np.where(plain, -0.9, bias)
    return np.maximum(labyrinth(bias, size, 5) - np.interp(girth, [0.0, 0.2, 0.36], [0.02, 0.04, 0.10]), discs)


def parr_marks(d, y):
    """How much of a parr mark each place holds, centred on the lateral line; uneven as in life."""
    marks = np.zeros(d.shape)
    for i, middle in enumerate(PARR_MARKS):
        chance = lambda seed: float(paintkit.cell_random(i, 0, seed)) - 0.5
        tall = np.interp(middle, *PARR_HEIGHT) * (1 + 0.20 * chance(81))
        centre = np.interp(middle, *LATERAL_LINE) - 0.02 + 0.04 * chance(82)
        lean = 0.10 * chance(83)
        away = (np.abs((d - middle - lean * (y - centre)) / PARR_WIDTH) ** 3.2 + np.abs((y - centre) / tall) ** 3.2) ** (1 / 3.2)
        away += 0.30 * (noise(d * 11, y * 11, 85) - 0.5)        # a ragged edge, no button
        marks = np.maximum(marks, step(1.16, 0.84, away) * (0.95 + 0.10 * chance(86)))
    return marks


def young_reds(mask, d, y):
    """A few small red spots, each in a gap between two bars."""
    placed = []
    for i in (1, 3, 4, 6):
        at = (PARR_MARKS[i] + PARR_MARKS[i + 1]) / 2
        if min(abs(at - joint) for joint in JOINTS) * DENSITY > 4.5:       # it would tear at a joint
            height = np.interp(at, *LATERAL_LINE) + (0.04 if i % 2 else -0.05)
            py, px = np.unravel_index(np.argmin(np.where(mask, np.hypot(d - at, y - height), np.inf)), mask.shape)
            placed.append((int(px), int(py)))
    return placed


def paint_skin(mask, attrs, marks, reds, coarse=False, young=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    shade = t + 0.030 * (noise(d * 2.6, t * 6, 21) - 0.5)
    # The orange of the belly begins behind the pectoral fins; the throat is white, and the tail stalk pale below.
    ground = ramp(shade, *(YOUNG_GROUND if young else GROUND))
    ground = mix(ground, (255, 240, 220), step(0.68, 0.80, shade) * np.interp(d, [1.15, 1.45, 1.85, 3.3, 3.9], [0.95, 0.70, 0.0, 0.0, 0.45]))
    # Scales are tiny here: a faint grain in rows, no more.
    row = ys // 2
    grain = 0.5 * (paintkit.cell_random((xs + row % 2) // 3, row, 23) - 0.5) + 0.35 * ((row % 2) - 0.5)
    ground *= (1 + 0.055 * grain * step(0.95, 0.75, t) + 0.05 * (noise(d * 6, t * 9, 1) - 0.5))[..., None]
    if young:
        # Pale flecks loosen the dark back; no worms yet.
        fleck = step(0.56, 0.70, noise(d * 17 + 0.8 * noise(d * 9, t * 20, 92), t * 44, 91)) * step(0.02, 0.07, t) * step(0.38, 0.28, t)
        ground = mix(ground, (190, 170, 114), (0.45 if coarse else 0.60) * fleck)
        bars = np.array(PARR) * (1 + 0.45 * grain + 0.5 * (noise(d * 9, y * 12, 87) - 0.5))[..., None]
        ground = mix(ground, bars, (0.95 if coarse else 0.90) * parr_marks(d, y))
    # A bluish bloom on the flank behind the gill cover.
    ground = mix(ground, (142, 158, 120), (0.0 if young else 0.40) * np.exp(-((t - 0.52) / 0.12) ** 2) * np.interp(d, [1.1, 1.3, 2.2, 3.2], [0.6, 1.0, 0.7, 0.1]))

    head = ring <= GILL_RING
    ground = np.where(head[..., None], paint_head(mask, y, d, k, ring, t, xs, ys, young), ground)
    light = ramp(t, *MARKS)
    light = np.where(head[..., None], mix(light, (190, 160, 74), 0.6), light)
    strength = np.where(head, 0.80, 1.0) * step(0.86, 0.74, t)
    if coarse:      # reduced, the finest worms would only be noise
        strength *= np.interp(t, [0.0, 0.25, 0.42], [0.66, 0.80, 1.0])
        inside = step(-0.10, 0.10, marks)
    else:
        inside = step(-0.035, 0.045, marks)
        # A thin darker rim keeps each spot apart from the ground.
        ground = mix(ground, ground * 0.87, step(-0.20, -0.06, marks) * step(0.80, 0.66, t) * ~head)
    colour = mix(ground, light, inside * strength)

    # The lateral line: a hair of pale scales.
    line = np.abs(y - np.interp(d, *LATERAL_LINE)) * DENSITY < 0.55
    if not coarse and not young:
        colour = mix(colour, (222, 210, 140), 0.34 * line * ~head * (d < 4.3) * (inside < 0.5))
    for px, py in reds:
        away = np.hypot(xs - px, ys - py)
        colour = colour if young else mix(colour, HALO, (0.6 if coarse else 0.90) * step(5.4, 4.0, away) * mask)
        colour = mix(colour, RED, step(2.7 + coarse, 1.7 + coarse, away + 0.5 * young) * mask)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.0, 1.03, 1.03, 1.0, 0.95, 0.98, 1.0])[..., None]
    colour *= np.interp(k, [4.25, 4.97, 5.03], [1.0, 0.90, 1.0])[..., None]
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # the flesh turns towards the light where it ends
    # shadow behind the gill cover, and the black smudge above the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]
    return mix(colour, INK, (0.30 if young else 0.75) * step(1.0, 0.7, np.hypot((d - 1.17) / 0.085, (y - 0.475) / 0.042)) * ~head)


def paint_head(mask, y, d, k, ring, t, xs, ys, young=False):
    """Smooth and without scales: a dark crown under the worms, a cheek of old gold, silver in the young, and a white throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.0, 5.6, 7.0],
                [(66, 60, 26), (74, 68, 30), (92, 82, 36), (124, 108, 46), (164, 144, 62), (196, 174, 78), (212, 188, 86), (232, 208, 116), (255, 238, 200), (255, 248, 232)])
    head = mix(head, (196, 124, 50), step(0.24, 0.02, d) * np.where(y > mouth(d) + 0.03, 0.55, 0.3))     # the snout has a tan tip
    head = mix(head, (232, 196, 84), 0.45 * np.exp(-((d - 0.72) / 0.16) ** 2 - ((y - 0.74) / 0.15) ** 2))      # gold on the cheek
    head = mix(head, (150, 158, 92), 0.45 * np.exp(-((d - 1.02) / 0.13) ** 2 - ((y - 0.86) / 0.17) ** 2))      # a green gleam on the gill cover
    # A dusky smear behind the eye breaks up the plain cheek.
    head = mix(head, (104, 92, 44), 0.55 * step(0.42, 0.72, 0.5 * noise(d * 9 + y * 5, y * 11 - d * 6, 8) + 0.5 * noise(d * 21 - y * 9, y * 19 + d * 8, 18)) * step(2.7, 3.2, k) * step(4.9, 4.3, k) * (d > 0.54))
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    if young:
        head = mix(head, head.mean(axis=-1, keepdims=True) * (1.12, 1.09, 0.90), 0.65)
        head = mix(head, (255, 250, 226), 0.50 * step(3.3, 4.6, k) * (d > 0.40))
        head = mix(head, PARR, 0.60 * step(1.15, 0.75, np.hypot((d - 1.00) / 0.065, (y - 0.905) / 0.100)))
        # the flecks of the back begin on the crown
        head = mix(head, (184, 166, 112), 0.50 * step(0.56, 0.70, noise(d * 17, t * 44, 91)) * step(0.2, 0.5, k) * step(3.0, 2.4, k) * step(0.25, 0.45, d))
    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.85) * 0.33      # about units from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.16 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (255, 236, 160), 0.32 * sides * behind * step(0.012, 0.026, width) * step(0.080, 0.036, width))
    head = mix(head, (84, 70, 32), 0.60 * sides * behind * (width < 0.012))
    seam, _ = paintkit.polyline_distance(d, y, [(0.845, 0.610), (0.98, 0.550), (1.12, 0.545)])
    head = mix(head, (120, 98, 46), 0.45 * (seam < 0.0070) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (250, 226, 158), 0.45 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 6.6))
    head = mix(head, (92, 74, 36), 0.42 * (np.abs(ring - GILL_RING + 0.095) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a long plate from the snout to well behind the eye, wider and rounded at its end.
    away, along = paintkit.segment_distance(d, y, (0.10, 0.722), (0.660, 0.602))
    away -= np.interp(along, [0.0, 0.3, 0.75, 1.0], [0.004, 0.017, 0.032, 0.036])
    head = mix(head, (244, 208, 128), 0.75 * (away < 0))
    head = mix(head, (255, 240, 190), 0.50 * (away < 0) * (away > -0.020) * (y > 0.728 - 0.20 * d) * step(0.15, 0.4, along))
    head = mix(head, (86, 70, 34), 0.62 * (away >= 0) * (away < 0.0125))
    head = mix(head, (62, 40, 30), 0.85 * (d < 0.66) * (np.abs(y - mouth(d)) < 0.0080))
    # a nostril in front of the eye
    return mix(head, (34, 28, 18), 0.80 * (np.abs(d - 0.205) < 0.015) * (np.abs(y - 0.886) < 0.012))


def paint_jaw(attrs):
    """White below, dusky orange at the tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(246, 212, 146), (255, 230, 172), (255, 240, 200), (255, 246, 220)])
    colour = mix(colour, (214, 138, 62), 0.70 * step(0.24, 0.05, d) * step(3.4, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 12, k * 5, 6) - 0.5) - 0.22 * step(0.13, 0.08, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (110, 76, 50), 0.40 * (k < 1.14))


def paint_eye(attrs):
    """A pale golden iris, dusky above, with a bright ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.1, 0.55, 0.95], [(244, 226, 150), (226, 206, 126), (190, 166, 92), (132, 114, 60), (88, 76, 42)])
    colour = np.where(((radius > 0.56) & (radius < 0.68))[..., None], (255, 240, 170), colour)
    colour = np.where((radius <= 0.56)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (54, 46, 28), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(206, 184, 96), (176, 156, 80), (128, 114, 54), (90, 80, 38)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.028)) < 0.0105)[..., None], (250, 250, 244), colour)


THIN = 0.0056   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def edged(colour, m, first, white, black):
    """The mark of the chars: a pure white front edge with a black line behind it, both narrower at the root."""
    away, along = paintkit.segment_distance(m.p, m.q, *first)
    taper = np.interp(along, [0.0, 0.25, 0.8, 1.0], [0.45, 1.0, 1.0, 0.85])
    colour = np.where((away < (white + black) * taper)[..., None], INK, colour)
    return np.where((away < white * taper)[..., None], WHITE, colour)


def paint_dorsal(m, rays, coarse):
    """Straw yellow with black wavy bars across the rays, which break up into blots towards the rear."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(176, 158, 74), (226, 204, 104), (246, 222, 128), (240, 190, 104)])
    colour = mix(colour, (240, 168, 82), 0.40 * step(0.55, 1.0, m.position))
    colour *= (1 - 0.14 * (m.ray < THIN))[..., None]
    wave = m.along * 5.0 + 1.6 * noise(m.position * 4.2, m.along * 2.0, 7) + 0.7 * m.position + 0.5 * noise(m.position * 13, m.along * 5, 19)
    bar = np.sin(2 * np.pi * wave) + np.interp(m.position, [0.2, 0.9], [1.5, 2.3]) * (noise(m.position * 14, m.along * 8, 9) - 0.55) - 0.12
    colour = mix(colour, INK, (0.70 if coarse else 0.92) * step(-0.10, 0.12, bar))
    colour = mix(colour, (255, 246, 214), 0.75 * step(0.90, 0.95, m.along) * step(0.42, 0.25, m.position))
    return colour, cut(m)


def paint_adipose(m):
    """Straw yellow and fleshy, without rays, with a dark rim."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(112, 104, 46), (206, 186, 86), (236, 212, 104)])
    return mix(colour, (70, 60, 30), 0.75 * step(0.76, 0.86, m.along) * step(0.05, 0.25, m.position)), m.inside & (m.along <= 1.0)


def paint_lower(seed, rays, upward, white, black, far_white, young=False):
    """Pectoral, pelvic and anal fins: orange red, with the black and white front edge."""
    def painter(m, coarse):
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(250, 158, 96), (255, 122, 62), (255, 98, 48), (246, 92, 50)])
        colour = mix(colour, (255, 158, 104), 0.50 * step(0.45, 1.0, m.position))
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, (186, 52, 30), 0.42 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        if young:
            colour = mix(colour, (255, 178, 92), 0.62)
        colour = edged(colour, m, rays[0], far_white if coarse else white, black)
        # A sheet that faces upwards gets full light, unlike the flank beside it; the white may keep it.
        bright = colour.min(axis=-1) > 200
        return np.where(bright[..., None] | (not upward), colour, 0.86 * colour), cut(m)
    return painter


def paint_caudal(m, rays, coarse):
    """Dusky orange with dark rays, straw yellow with dark dashes in the upper lobe, and a thin white edge below."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(176, 152, 68), (222, 148, 72), (236, 136, 72), (206, 116, 66)])
    colour = mix(colour, (244, 214, 112), 0.85 * step(0.66, 0.90, m.position) * step(0.1, 0.35, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    # each ray carries its own row of dashes, a little out of step with the next
    wave = m.along * 6.0 + 0.9 * noise(m.position * 9, m.along * 2, 15) + 0.35 * paintkit.cell_random(np.maximum(m.cell, 0), 0, 16)
    dash = np.sin(2 * np.pi * wave) + 1.5 * (noise(m.position * 24, m.along * 7, 17) - 0.5)
    lobe = np.interp(m.position, [0.0, 0.55, 0.80, 1.0], [0.34, 0.34, 0.80, 0.85])
    colour = mix(colour, (52, 44, 26), (0.7 if coarse else 1.0) * lobe * step(0.10, 0.40, dash) * step(0.06, 0.16, m.along))
    colour = mix(colour, (96, 62, 34), 0.40 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    colour = mix(colour, (70, 54, 34), 0.60 * step(0.90, 0.95, m.along))
    colour = mix(colour, (60, 48, 28), 0.70 * step(0.965, 0.985, m.position))
    return edged(colour, m, rays[0], 0.040 if coarse else 0.026, 0.030), cut(m, 0.0)


def paler(painter, tint, share):
    """A fin of the young: that of the grown fish, thinner and paler."""
    def paint_fin(m, coarse):
        colour, alpha = painter(m, coarse)
        return mix(colour, tint, share), alpha
    return paint_fin


def averaged(colour, alpha, source, size):
    """A part of the texture reduced by FAR_STEP, painted texels only, and which texels hold enough of them."""
    x, y = source
    w, h = (int(np.ceil(s / FAR_STEP)) for s in size)
    small, share = np.zeros((h, w, 3)), np.zeros((h, w))
    for row in range(h):
        for column in range(w):
            box = np.s_[y + row * FAR_STEP:y + (row + 1) * FAR_STEP, x + column * FAR_STEP:x + (column + 1) * FAR_STEP]
            share[row, column] = alpha[box].mean()
            if share[row, column] > 0:
                small[row, column] = colour[box][alpha[box]].mean(axis=0)
    return small, share


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    skin_attrs = attrs
    y, d, k, t = attrs[..., 1], attrs[..., 2] + LENGTH / 2, attrs[..., 3], attrs[..., 5]
    reds = (young_reds if young else red_spots)(skin, d, y)
    marks = np.full(skin.shape, -1.0) if young else pattern(skin, d, y, k, t, reds, yellow_spots(skin, d, t, reds))
    colour[skin] = paint_skin(skin, skin_attrs, marks, reds, young=young)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (236, 196, 184)), ("gills", (92, 44, 34))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, share = averaged(paint_skin(skin, skin_attrs, marks, reds, coarse=True, young=young), skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
    small, _ = paintkit.bleed(small, share > 0, 3)
    far = np.zeros_like(alpha)
    x, y = LAYOUT["far_skin"]
    h, w = share.shape
    far[y:y + h, x:x + w] = share > 0
    colour[y:y + h, x:x + w] = small
    alpha |= far

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    rays = {name: part.rays for name, part in parts.items()}
    painters = {"dorsal": lambda m, coarse: paint_dorsal(m, rays["dorsal"], coarse), "adipose": lambda m, coarse: paint_adipose(m),
                "caudal": lambda m, coarse: paint_caudal(m, rays["caudal"], coarse),
                "anal": paint_lower(11, rays["anal"], False, 0.056, 0.016 if young else 0.042, 0.085, young),
                "pelvic": paint_lower(12, rays["pelvic"], True, 0.050, 0.016 if young else 0.040, 0.075, young),
                "pectoral": paint_lower(14, rays["pectoral"], True, 0.042, 0.016 if young else 0.042, 0.070, young)}
    if young:
        for name, tint, share in (("dorsal", (250, 226, 156), 0.22), ("adipose", (240, 214, 130), 0.35), ("caudal", (255, 206, 132), 0.55)):
            painters[name] = paler(painters[name], tint, share)
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays[name])
        place.p, place.q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(place, False)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in COARSE_FINS:
            fin_colour, fin_alpha = painter(place, True)
            small, share = averaged(fin_colour, fin_alpha & mask, LAYOUT[name], parts[name].size(DENSITY))
            x, y = LAYOUT[f"far_{name}"]
            h, w = share.shape
            colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = small, share > 0.45
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Holding its place: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising against the current: two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 5.5, 45), ("tail", 10.5, 100), ("caudal_fin", 13.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 10.0, 45), ("tail", 16.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 13, sign * 8))
    fold_dorsal(dart, 34, 0.04)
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
    flop.track("root", "position", lambda phase: (0, -0.45 + 0.34 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def all_faces(model):
    return model.faces() + [face for mesh in model.far.values() for face in mesh.faces]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = all_faces(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = all_faces(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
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
    for suffix, young in (("", False), ("_young", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, young)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
