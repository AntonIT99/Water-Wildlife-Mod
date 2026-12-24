"""Arctic char (Salvelinus alpinus), the northernmost of all freshwater fish: model, textures and animations.

    python tools/species/arctic_char.py            writes the four asset files
    python tools/species/arctic_char.py --layout   writes textures that show the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on two photographs of living fish
taken straight from the side: a small, pointed head of 19 % of the total length, the eye 6 % behind the snout, the
mouth ending just behind it; greatest depth 18 %, tail stalk 6.8 %, dorsal fin from 41 to 54 %, pelvic fins at
47 %, anal fin from 66 to 75 %, adipose fin at 74 %, tail forked by 5 %. The usual texture is the silvery everyday
dress, the one of the male the spawning dress. Both share the model, so the hook of his lower jaw is only painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "arctic_char"
WIDTH, HEIGHT = 512, 256
DENSITY = 59        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 128
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.10, 1.505, 0.500, 0.372),
    (1.95, 1.612, 0.300, 0.414),
    (2.55, 1.652, 0.232, 0.424),
    (3.30, 1.664, 0.200, 0.420),
    (4.05, 1.628, 0.216, 0.392),
    (4.72, 1.560, 0.318, 0.340),
    (5.20, 1.500, 0.446, 0.286),
    (5.70, 1.444, 0.606, 0.224),
    (6.20, 1.392, 0.752, 0.164),
    (6.55, 1.363, 0.812, 0.132),
    (6.95, 1.357, 0.815, 0.094),
    (7.25, 1.357, 0.815, 0.056),
])
JOINTS = (4.72, 6.20, 6.95)       # body | rear | tail | caudal fin
AXIS = 1.086                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.37, 0.026), (0.69, 0.110), (0.895, 0.265), (1.00, 0.51), (0.960, 0.735), (0.63, 0.925)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone, which ends just behind the eye. The head is a small, pointed cone.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 1.135), (0.006, 0.062, 1.129), (0.018, 0.108, 1.110), (0.034, 0.134, 1.079), (0.048, 0.143, 1.046), (0.050, 0.138, 1.015),
     (0.028, 0.069, 1.012), (0.014, 0.000, 1.012)],
    [(0.150, 0.000, 1.256), (0.152, 0.098, 1.248), (0.156, 0.170, 1.220), (0.166, 0.208, 1.168), (0.178, 0.226, 1.074), (0.178, 0.220, 0.968),
     (0.178, 0.110, 0.965), (0.178, 0.000, 0.965)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.330, 0.000, 1.346), (0.330, 0.128, 1.338), (0.330, 0.216, 1.306), (0.332, 0.264, 1.240), (0.340, 0.298, 0.996), (0.340, 0.290, 0.908),
     (0.340, 0.145, 0.905), (0.340, 0.000, 0.905)],
    [(0.610, 0.000, 1.424), (0.610, 0.152, 1.414), (0.610, 0.258, 1.374), (0.612, 0.318, 1.288), (0.626, 0.362, 0.926), (0.640, 0.352, 0.796),
     (0.640, 0.274, 0.676), (0.640, 0.000, 0.632)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.000, 0.000, 1.492), (1.000, 0.176, 1.481), (1.010, 0.306, 1.428), (1.028, 0.372, 1.300), (1.060, 0.402, 0.968), (1.026, 0.388, 0.728),
     (0.920, 0.290, 0.560), (0.840, 0.000, 0.548)],
    # rear edge of the gill cover
    [(1.300, 0.000, 1.538), (1.310, 0.190, 1.525), (1.358, 0.330, 1.462), (1.436, 0.406, 1.322), (1.520, 0.434, 0.985), (1.472, 0.416, 0.690),
     (1.290, 0.284, 0.466), (1.150, 0.000, 0.476)],
]
STEP = (0.0, 0.0, 0.012, 0.028, 0.038, 0.034, 0.016, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.050, 0.178, 0.340, 0.640]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [1.015, 0.968, 0.908, 0.796])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, JAW_LINE, [0.138, 0.220, 0.290, 0.352])
    m, b = mouth(d), np.interp(d, JAW_LINE, [0.912, 0.820, 0.742, 0.626])
    return [(w, m, z(d)), (0.80 * w, b + 0.31 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.05, 0.10, 0.17, 0.22, 0.24, 0.21, 0.15, 0.06)
    return [
        *head,
        shoulder,
        section([1.90, 1.90, 1.91, 1.94, 1.96, 1.93, 1.80, 1.72], BODY_SHAPE),
        section(2.55, BODY_SHAPE),
        section(3.30, BODY_SHAPE),
        section(4.05, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.20, BODY_SHAPE),
        section(5.70, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 14, 15
EYE = dict(d=0.482, y=1.134, radius=0.116)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "eye": (434, 112), "jaw": (434, 158), "mouth": (480, 112), "gills": (488, 112),
          "dorsal": (2, 162), "anal": (92, 162), "pectoral": (164, 162), "pelvic": (250, 162), "adipose": (434, 216),
          "far_skin": (316, 162), "far_caudal": (312, 200), "far_dorsal": (336, 200), "far_anal": (362, 200),
          "far_pectoral": (384, 200), "far_pelvic": (408, 200)}
# Fins with a coarse picture of their own: from afar their rays would flicker and the white edges be lost.
COARSE_FINS = {"caudal": ["caudal_fin"], "dorsal": ["dorsal_fin_1"], "anal": ["anal_fin"],
               "pectoral": ["pectoral_right", "pectoral_left"], "pelvic": ["pelvic_right", "pelvic_left"]}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 3.30, 4.30
ANAL_START, ANAL_END = 5.28, 6.02
ADIPOSE_START, ADIPOSE_END = 5.80, 6.00


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front. The hind edge is a little hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.05], np.linspace(DORSAL_START + 0.11, DORSAL_END, 11)])
    dorsal = lean(bases, [0.28, 0.58, 0.830, 0.880, 0.850, 0.790, 0.720, 0.650, 0.585, 0.525, 0.470, 0.420, 0.380],
                  np.interp(np.arange(13), [0, 2, 12], [45, 47, 58]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.05], np.linspace(ANAL_START + 0.10, ANAL_END, 9)])
    anal = lean(bases, [0.26, 0.52, 0.730, 0.765, 0.720, 0.645, 0.565, 0.490, 0.420, 0.360, 0.310],
                np.interp(np.arange(11), [0, 2, 10], [40, 42, 50]), down=True)
    # The adipose fin: a small fleshy paddle.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (5.905, 1.508)), (foot(5.845), (6.000, 1.566)), (foot(5.885), (6.105, 1.588)),
               (foot(5.930), (6.185, 1.566)), (foot(5.970), (6.210, 1.510)), (foot(ADIPOSE_END), (6.155, 1.446))]

    # Tail fin: moderately forked, its hind edge hollow, with lobes that are pointed but not sharp.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [7.590, 7.620, 7.690, 7.790, 7.905, 7.965, LENGTH])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.145, 0.300, 0.465, 0.640, 0.730, 0.795])
    caudal = [((6.985 + 0.07 * (1 - s), AXIS + 0.250 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.38, 0.56, 0.75, 0.90, 1.020, 1.065, 1.035])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -12, 3]))
        base = np.array([0.03 * t, 0.082 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.36, 0.52, 0.65, 0.750, 0.780, 0.755])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 9]))
        pelvic.append(((0.0, 0.070 * t), (length * np.cos(angle), 0.070 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12]),
        "anal": Fin(anal, [0, 2, 5, 10]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.06),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.14),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.280, 0.500, z(1.560)])
PECTORAL_ALONG = unit([0.40, -0.17, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.165, 0.292, z(3.780)])
PELVIC_ALONG = unit([0.32, -0.36, 0.87])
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
    model.bone("root", None, (0, 0.93, 0))
    body = model.bone("body", "root", (0, 0.93, z(2.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.774, z(0.660)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
    # It continues the skin in front of it, turned inwards by about as much as the joint bends in flight, so that
    # it lies level with that skin just when it shows and catches the same light.
    for index, mesh, reach, inset in ((FIRST_REAR, rear, 0.20, 0.034), (FIRST_TAIL, tail, 0.15, 0.030), (FIRST_CAUDAL, caudal, 0.10, 0.025)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        ahead = ring + (loft.rings[index - 1] - ring) * reach / (ring[0, 2] - loft.rings[index - 1][0, 2])
        front = (ahead - centre) * (1 - inset / ahead[:, 0].max(), 0.975, 1) + centre
        sleeve = Loft([front, ring], DENSITY, anchor=WIDEST)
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
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] + 0.004, z(d)), *below])
        ring[:, 2] -= np.interp(d, [0.060, 0.36], [0.028, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.058, 0.96, tongue=-0.004) + (0, 0.005, 0), jaw_ring(0.188, 0.98), jaw_ring(0.340, 0.99), jaw_ring(0.656, 1.015) - (0, 0.006, 0)], DENSITY, anchor=1)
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # Dots and rays are finer than a screen pixel from afar and would flicker there. The simple skin and
    # these fins therefore show a coarse picture of their own.
    small = unrolled(rings(), DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("adipose",), without=("jaw",), tolerance=0.007)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    for name, bones in COARSE_FINS.items():
        for bone in bones:
            far = model.far.setdefault(bone, Mesh())
            for face in model.mesh(bone).faces:
                if face.island == name:
                    uvs = [tuple((np.array(uv) - LAYOUT[name]) / FAR_STEP + LAYOUT[f"far_{name}"]) for uv in face.uvs]
                    far.faces.append(Face(face.points, uvs, island=f"far_{name}", mirrored=True))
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

    foot, rim, dome = circle(SOCKET, -0.010), circle(EYE_RIM, 0.016), circle(0.66, 0.038)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The two dresses: the silvery one of every day, and that of a male at spawning time. Both are painted much
# lighter than the living fish looks, because a flank that faces east or west shows only half of it.
# `skin` runs from the back (0) round to the belly (1), `head` over the points of a ring.
GIRTH = [0.00, 0.10, 0.21, 0.32, 0.43, 0.54, 0.65, 0.76, 0.87, 1.00]
CROWN = [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 6.0, 7.0]
WHITE = (255, 253, 246)
USUAL = dict(
    skin=[(62, 84, 88), (76, 100, 104), (108, 134, 136), (156, 180, 182), (200, 218, 220), (224, 236, 236), (242, 240, 234), (255, 236, 220), (255, 247, 238), (255, 252, 246)],
    spots=[(176, 194, 190), (246, 238, 230), (255, 224, 216), (255, 206, 194)], halo=0.92,
    head=[(66, 84, 84), (74, 92, 92), (98, 114, 108), (136, 148, 136), (184, 190, 172), (218, 220, 200), (240, 238, 220), (252, 247, 234), (255, 250, 240), (255, 252, 246)],
    snout=(118, 120, 104), plate=(246, 240, 214), cheek=(150, 156, 142), crease=(92, 98, 92), light=(252, 250, 236),
    bone=(222, 214, 184), shine=(252, 246, 226), lips=(78, 66, 60),
    jaw=[(208, 200, 178), (236, 230, 212), (252, 246, 234), (255, 250, 242)], tip=(236, 178, 138),
    iris=[(214, 210, 186), (188, 188, 168), (146, 152, 142), (104, 114, 110)], ring=(255, 238, 186),
    dorsal=[(112, 126, 124), (132, 144, 140), (150, 160, 154), (172, 180, 174)], dorsal_ray=(190, 198, 190), dorsal_corner=(224, 228, 220),
    lower=[(240, 212, 192), (244, 184, 154), (234, 160, 136), (226, 170, 154)], lower_ray=(186, 124, 110), behind=(180, 130, 118),
    caudal=[(166, 178, 174), (150, 162, 158), (136, 144, 142), (124, 130, 130), (146, 150, 148)], caudal_ray=(186, 194, 188), caudal_low=(212, 164, 152),
    edge=0.72)
SPAWNING = dict(
    skin=[(72, 82, 54), (84, 92, 58), (108, 112, 68), (138, 134, 78), (166, 148, 84), (210, 136, 66), (255, 98, 32), (255, 88, 26), (255, 98, 34), (255, 118, 52)],
    spots=[(178, 150, 88), (240, 150, 92), (255, 122, 66), (255, 136, 76)], halo=1.13,
    head=[(68, 74, 46), (76, 82, 50), (98, 98, 56), (130, 120, 64), (168, 142, 70), (204, 160, 74), (232, 172, 74), (250, 172, 72), (255, 160, 66), (255, 146, 60)],
    snout=(150, 116, 58), plate=(255, 186, 72), cheek=(146, 122, 62), crease=(92, 70, 34), light=(255, 212, 122),
    bone=(240, 186, 98), shine=(255, 232, 176), lips=(84, 44, 28),
    jaw=[(236, 150, 66), (250, 168, 78), (255, 178, 92), (255, 170, 88)], tip=(255, 120, 48),
    iris=[(206, 176, 104), (176, 152, 90), (132, 122, 74), (92, 92, 60)], ring=(255, 226, 140),
    dorsal=[(118, 110, 66), (142, 126, 76), (170, 144, 88), (196, 168, 112)], dorsal_ray=(206, 172, 110), dorsal_corner=(250, 236, 206),
    lower=[(255, 110, 48), (255, 86, 32), (255, 72, 24), (255, 88, 38)], lower_ray=(206, 44, 16), behind=(214, 48, 18),
    caudal=[(168, 136, 76), (158, 122, 68), (150, 112, 60), (142, 102, 56), (176, 128, 78)], caudal_ray=(212, 162, 92), caudal_low=(255, 104, 38),
    edge=1.30)
LATERAL_LINE = ([1.60, 2.55, 4.05, 5.70, 7.25], [1.150, 1.130, 1.120, 1.098, 1.086])


def strewn(mask, x, d, t):
    """Where the spots lie: (column, row, radius, height by width, place between back and belly) in texels, never
    nearer to each other than a distance that varies a little, so that they are spread evenly but not in rows."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(20000):
        px, py = int(x0 + chance(i, 61) * (x1 - x0)), int(chance(i, 62) * y1)
        # A spot across a joint would tear when the fish bends, and one just before it would show twice.
        if not mask[py, px] or any(-7.0 < (d[py, px] - joint) * DENSITY < 3.5 for joint in JOINTS):
            continue
        at, girth, size = d[py, px], t[py, px], chance(i, 63)
        # None on the head, the back and the belly; on the tail stalk they come closer to the back.
        if not 1.85 < at < 7.05 or not np.interp(at, [1.8, 3.0, 5.0, 6.5], [0.30, 0.22, 0.17, 0.15]) < girth < np.interp(at, [1.8, 2.6, 5.5, 6.6], [0.60, 0.70, 0.72, 0.80]):
            continue
        low = float(step(0.24, 0.46, girth))
        stalk = np.interp(at, [4.8, 6.8], [1.0, 0.72])
        radius = (1.35 + 0.45 * size + low * (0.60 + 0.75 * size)) * stalk
        gap = (4.6 + 1.8 * low + 3.0 * chance(i, 64) ** 2) * stalk
        if all(np.hypot(px - column, py - row) > gap + radius + r for column, row, r, _, _ in placed):
            placed.append((px, py, radius, 0.85 + 0.35 * chance(i, 65), girth))
    return placed


def paint_dots(colour, dots, look, coarse):
    """Round spots, larger and warmer towards the belly, each within a ring that sets it off a little."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    for px, py, radius, tall, place in dots:
        box = np.s_[max(py - 7, 0):py + 8, max(px - 7, 0):px + 8]
        away = np.hypot((xs[box] - px) * np.sqrt(tall), (ys[box] - py) / np.sqrt(tall)) - radius - 0.6 * coarse    # larger from afar, or averaging would lose them
        part = colour[box]
        if not coarse:
            part = mix(part, np.minimum(part * look["halo"], 255), step(1.9, 0.7, away))
        colour[box] = mix(part, ramp(np.array(place), [0.12, 0.28, 0.46, 0.66], look["spots"]), 0.90 * step(0.55, -0.45, away))
    return colour


def paint_skin(mask, attrs, dots, look, coarse=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ragged = 0.040 * (noise(d * 1.8, t * 6, 21) - 0.5) + 0.022 * (noise(d * 6, t * 14, 25) - 0.5)
    # The belly's colour begins lowest at the shoulder and on the tail stalk.
    shade = t - np.interp(d, [1.4, 2.4, 3.4, 4.8, 5.8, 6.6, 7.2], [0.06, 0.02, 0.0, 0.0, 0.05, 0.13, 0.18]) * step(0.25, 0.55, t) + ragged
    colour = ramp(shade, GIRTH, look["skin"])
    # The scales are small: a fine grain in rows, no more.
    line = ys // 2
    grain = paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5
    colour *= (1 + (0.065 * grain + 0.026 * ((line % 2) - 0.5)) * step(0.85, 0.70, t) + 0.05 * (noise(d * 4, t * 9, 1) - 0.5))[..., None]
    # The lateral line, a hair darker than the skin.
    colour *= (1 - 0.10 * (np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.0085) * (d > 1.6) * (k > 2.5))[..., None]

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 1.0], [0.88, 0.95, 1.0, 1.03, 1.03, 1.0, 1.0])[..., None]
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # the flesh turns towards the light where it ends
    colour = paint_dots(colour, dots, look, coarse)
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys, look), colour)
    # shadow behind the gill cover
    return colour * (1 - 0.34 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys, look):
    """Without spots: a dark crown, a bright gill cover, a pale throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 7, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), CROWN, look["head"])
    head = mix(head, look["snout"], 0.50 * step(0.32, 0.08, d) * step(4.9, 3.6, k))
    head *= (1 - 0.18 * step(0.075, 0.035, d))[..., None]       # its blunt front gets more light than its sides
    head = mix(head, look["plate"], 0.60 * np.exp(-((d - 1.30) / 0.15) ** 2 - ((y - 0.96) / 0.24) ** 2))     # a gleam on the gill cover
    head = mix(head, look["cheek"], 0.45 * np.exp(-((d - 0.76) / 0.11) ** 2 - ((y - 1.10) / 0.12) ** 2))     # a dusky cheek behind the eye
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    curve = [(0.960, 1.280), (1.036, 1.180), (1.060, 1.040), (1.056, 0.900), (1.016, 0.760), (0.920, 0.640), (0.800, 0.570)]
    width, _ = paintkit.polyline_distance(d, y, curve)
    behind = d > np.interp(y, [c[1] for c in curve[::-1]], [c[0] for c in curve[::-1]])
    sides = (k > 2.95) * (k < 6.6)
    head *= (1 - 0.13 * sides * ~behind * step(0.090, 0.0, width))[..., None]
    head = mix(head, look["light"], 0.34 * sides * behind * step(0.012, 0.030, width) * step(0.105, 0.045, width))
    head = mix(head, look["crease"], 0.50 * sides * (width < 0.0120))
    seam, _ = paintkit.polyline_distance(d, y, [(1.02, 0.720), (1.22, 0.640), (1.45, 0.640)])
    head = mix(head, look["crease"], 0.32 * (seam < 0.0100) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, look["light"], 0.45 * (ring > GILL_RING - 0.065) * (k > 2.6) * (k < 6.6))
    head = mix(head, look["crease"], 0.38 * (np.abs(ring - GILL_RING + 0.090) < 0.022) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a slim plate from the snout to just behind the eye, wider and rounded at its end.
    away, along = paintkit.segment_distance(d, y, (0.140, 1.010), (0.640, 0.838))
    away -= np.interp(along, [0.0, 0.3, 0.75, 1.0], [0.006, 0.022, 0.038, 0.042])
    head = mix(head, look["bone"], 0.65 * (away < 0))
    head = mix(head, look["shine"], 0.55 * (away < 0) * (away > -0.026) * (y > 1.072 - 0.344 * d) * step(0.15, 0.4, along))
    head = mix(head, look["crease"], 0.50 * (away >= 0) * (away < 0.0170) * step(0.08, 0.30, along))
    head = mix(head, look["lips"], 0.80 * (d < 0.640) * (np.abs(y - mouth(d)) < 0.0115))
    # a nostril in front of the eye
    head = mix(head, (38, 38, 32), 0.75 * (np.abs(d - 0.262) < 0.017) * (np.abs(y - 1.186) < 0.015))
    if look is SPAWNING:
        # The hook at the tip of the lower jaw fits into a notch of the upper one.
        head = np.where(((d < 0.115) & (d > 0.020) & (y < 1.062))[..., None], np.array(look["tip"]) * 0.96, head)
        head = mix(head, look["lips"], 0.70 * (d < 0.145) * (np.abs(np.maximum((d - 0.115) * 0.7, y - 1.062)) < 0.011))
    return head


def paint_jaw(attrs, look):
    """Pale below, with a dark lip and a warm tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], look["jaw"])
    colour = mix(colour, look["tip"], 0.75 * step(0.30, 0.09, d))
    colour *= (1 + 0.06 * (noise(d * 8, k * 5, 6) - 0.5) - 0.18 * step(0.17, 0.10, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, look["lips"], 0.32 * (k < 1.14) * (d > 0.13))


def paint_eye(attrs, look):
    """A dusky iris with a bright golden ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.2, 0.4, 0.95], look["iris"])
    colour = np.where(((radius > 0.52) & (radius < 0.68))[..., None], look["ring"], colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 50, 44), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [look["head"][5], look["head"][4], look["head"][3], look["head"][2]])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.028)) < 0.0110)[..., None], (250, 250, 244), colour)


THIN = 0.0088   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def white_edge(m, colour, alpha, count, look, coarse, broad):
    """The white leading edge, the mark of every char: along the first ray and the tips of the `count` rays
    that end on that edge. Wider in the picture for afar, where it would else be thinner than a pixel."""
    front = [m.rays[0][0], *(ray[1] for ray in m.rays[:count])]
    away, _ = paintkit.polyline_distance(m.p, m.q, front)
    width = (max(0.125, 1.3 * broad) if coarse else broad) * np.interp(np.hypot(m.p - front[0][0], m.q - front[0][1]), [0.07, 0.38], [0.45, 1.0])
    alpha = alpha | (away < 0.014) | (away < width) & m.inside & (m.along <= 1.0)     # an unbroken edge, not scalloped
    colour = mix(colour, look["behind"], 0.55 * step(width + 0.060, width + 0.010, away))     # the web is deepest right behind it
    return np.where((away < width)[..., None], WHITE, colour), alpha


def paint_dorsal(m, look, coarse):
    """Plain, paler along the rays and at the front corner. No pattern: that is how the fish is told from a brook trout."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], look["dorsal"])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, look["dorsal_ray"], 0.40 * (m.ray < THIN) * (m.cell >= 2))
    return mix(colour, look["dorsal_corner"], 0.75 * step(0.82, 0.92, m.along) * step(0.65, 0.30, m.position)), cut(m)


def paint_adipose(m, look, coarse):
    """Fleshy, without rays, with a paler edge."""
    return ramp(m.along, [0.0, 0.4, 0.8, 1.0], [look["skin"][1], look["dorsal"][1], look["dorsal"][2], look["dorsal"][3]]), m.inside & (m.along <= 1.0)


def paint_lower(seed, count, broad, light=1.0):
    """Anal and paired fins: rosy or red, deeper along the rays, with the white leading edge."""
    def painter(m, look, coarse):
        colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], look["lower"])
        colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, look["lower_ray"], 0.32 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        return white_edge(m, light * colour, cut(m), count, look, coarse, broad * look["edge"])
    return painter


def paint_caudal(m, look, coarse):
    """Dusky with paler rays, warmer towards the lower lobe, whose lower edge is white."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], look["caudal"])
    place = m.position * 2 - 1      # -1 at the lower edge, 1 at the upper one
    colour = mix(colour, look["caudal_low"], 0.80 * step(0.0, -0.8, place) * step(0.05, 0.4, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, look["caudal_ray"], 0.32 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    edge, along = paintkit.segment_distance(m.p, m.q, *m.rays[0])
    width = (0.095 if coarse else 0.044) * np.interp(along, [0.05, 0.35], [0.4, 1.0])
    return np.where((edge < width)[..., None], WHITE, colour), cut(m, 0.0)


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


def paint(model, parts, look):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    dots = strewn(skin, skin_attrs[..., 0], skin_attrs[..., 2] + LENGTH / 2, skin_attrs[..., 5])
    colour[skin] = paint_skin(skin, skin_attrs, dots, look)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, look)[mask]
        alpha |= mask
    for name, plain in (("mouth", (226, 178, 162)), ("gills", (92, 44, 34))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, share = averaged(paint_skin(skin, skin_attrs, dots, look, coarse=True), skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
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
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_lower(11, 4, 0.070), "pelvic": paint_lower(12, 2, 0.062, 0.86), "caudal": paint_caudal,
                "pectoral": paint_lower(14, 2, 0.056, 0.86)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q, place.rays = attrs[..., 0], attrs[..., 1], parts[name].rays
        fin_colour, fin_alpha = painter(place, look, False)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in COARSE_FINS:
            fin_colour, fin_alpha = painter(place, look, True)
            small, share = averaged(fin_colour, fin_alpha & mask, LAYOUT[name], parts[name].size(DENSITY))
            x, y = LAYOUT[f"far_{name}"]
            h, w = share.shape
            colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = small, share > 0.45
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

GAPE = 28       # degrees

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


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
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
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
    fold_dorsal(dart, 30, 0.05)
    dart.hold("anal_fin", "position", (0, 0.07, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.50 + 0.48 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    for name, dress in ((NAME, USUAL), (f"{NAME}_male", SPAWNING)):
        paintkit.save(ASSETS / f"textures/entity/{name}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, dress)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
