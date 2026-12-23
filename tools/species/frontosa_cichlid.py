"""Frontosa or humphead cichlid (Cyphotilapia frontosa) of Lake Tanganyika: model, texture and animations.

    python tools/species/frontosa_cichlid.py            writes the three asset files
    python tools/species/frontosa_cichlid.py --layout   writes a texture that shows the layout instead

A medium-sized adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the lips
to the end of the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d`
is the way behind the tip of the snout, `h` the height above it. The outline is measured on two photographs
taken from the side: the body is 34 % of the total length deep, the gill cover ends at 27 %, the dorsal fin
stands from 26 to 73 %, the scales end at 82 %, and the tail stalk is 11 % high. The fatty hump is that of a
fish in its prime: the profile rises from the lips at an angle, breaks above the nostrils into a steep
forehead and rounds off into the nape without a step. The number of fin rays was only roughly counted on a photo.

Both sexes look alike and the hump grows with age, so one texture serves all.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "frontosa_cichlid"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.48
DENSITY = 400       # texels per length of the fish: a texel is 0.7 mm of it, a scale of the flank 7 x 7 texels
EYE_DENSITY = 500
SNOUT = 0.232       # height of the tip of the snout above the entity's origin: the long pelvic fins end at 0
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.018, -0.026, 0.0300),
    (0.024, 0.054, -0.047, 0.0430),
    (0.044, 0.080, -0.061, 0.0520),
    (0.055, 0.116, -0.067, 0.0560),
    (0.066, 0.150, -0.072, 0.0595),
    (0.080, 0.174, -0.079, 0.0635),
    (0.098, 0.193, -0.086, 0.0680),
    (0.128, 0.208, -0.098, 0.0740),
    (0.165, 0.2160, -0.109, 0.0795),
    (0.210, 0.2170, -0.119, 0.0835),
    (0.262, 0.2165, -0.127, 0.0860),
    (0.310, 0.2145, -0.129, 0.0860),
    (0.360, 0.2095, -0.128, 0.0840),
    (0.460, 0.1930, -0.122, 0.0770),
    (0.555, 0.1620, -0.111, 0.0655),
    (0.600, 0.1430, -0.098, 0.0580),
    (0.645, 0.1220, -0.078, 0.0495),
    (0.690, 0.0990, -0.056, 0.0415),
    (0.720, 0.0860, -0.045, 0.0360),
    (0.765, 0.0755, -0.037, 0.0280),
    (0.815, 0.0755, -0.037, 0.0180),
    (0.860, 0.0800, -0.042, 0.0120),
])
MOUTH_CORNER = 0.078
JOINTS = (0.555, 0.720, 0.815)      # body | rear | tail | caudal fin
AXIS = 0.019                        # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The back is broad and round, the belly full.
BODY_SHAPE = [(0.40, 0.022), (0.71, 0.092), (0.92, 0.215), (1.00, 0.410), (0.955, 0.630), (0.76, 0.830), (0.43, 0.960)]
REAR_SHAPE = [(0.39, 0.030), (0.70, 0.115), (0.92, 0.250), (1.00, 0.440), (0.930, 0.650), (0.71, 0.840), (0.41, 0.962)]
# The slender tail makes do with six facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.58, 0.075), (0.58, 0.075), (0.93, 0.270), (1.00, 0.490), (0.930, 0.720), (0.58, 0.925), (0.58, 0.925)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and the upper jaw ends there
STEP = (0.0, 0.0, 0.0, 0.0, 0.0080, 0.0085, 0.0080, 0.0055, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a large mouth that slants down to its corners, which makes the sullen face."""
    return SNOUT - d * 0.040 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def points_at(rows):
    """Points given by hand as half breadth, height and length."""
    return np.array([(x, SNOUT + h, z(d)) for x, h, d in rows], float)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.95 * w, b + 0.50 * (m - b), z(d)), (0.76 * w, b + 0.19 * (m - b), z(d)), (0.42 * w, b + 0.04 * (m - b), z(d)), (0, b, z(d))]


def rings():
    def upper_jaw(rows, d):
        """Ends at the mouth; behind that all points meet in the middle of the palate."""
        return np.concatenate([points_at(rows), np.array([(half_width(d) * 0.98, mouth(d), z(d))]), [(0, mouth(d) - 0.0006, z(d))] * 4])

    # The foremost ring lies hidden in the upper lip.
    tip = upper_jaw([(0, 0.0175, 0.0125), (0.014, 0.0170, 0.0135), (0.025, 0.0130, 0.0170), (0.031, 0.0060, 0.0220)], 0.024)
    bridge = upper_jaw([(0, 0.0520, 0.0275), (0.020, 0.0500, 0.0288), (0.0375, 0.0385, 0.0345), (0.0480, 0.0150, 0.0425)], 0.047)
    # Here the profile breaks: below lies the slanting snout, above the hump.
    corner = np.concatenate([points_at([(0, 0.0800, 0.0440), (0.0240, 0.0775, 0.0455), (0.0450, 0.0640, 0.0530), (0.0580, 0.0260, 0.0680)]), chin_points(MOUTH_CORNER)])
    brow = np.concatenate([points_at([(0, 0.1510, 0.0625), (0.0290, 0.1470, 0.0650), (0.0535, 0.1270, 0.0760), (0.0690, 0.1060, 0.0960)]),
                           section([0, 0, 0, 0, 0.128, 0.124, 0.114, 0.102, 0.092], [(0, 0)] * 3 + [(1.0, 0.68), (0.965, 0.815), (0.77, 0.930), (0.42, 0.988)])[4:]])
    cheek = section([0.166, 0.166, 0.170, 0.186, 0.190, 0.188, 0.176, 0.152, 0.126],
                    [(0.40, 0.022), (0.72, 0.100), (0.945, 0.270), (1.0, 0.655), (0.955, 0.80), (0.76, 0.920), (0.42, 0.985)])
    # The top of the hump has a ring of its own, which runs into the one of the cheek below the eye.
    hump = np.concatenate([points_at([(0, 0.1970, 0.0940), (0.0310, 0.1920, 0.0965), (0.0570, 0.1710, 0.1070), (0.0745, 0.1260, 0.1350)]), cheek[4:]])
    gill = section([0.262, 0.262, 0.262, 0.264, 0.273, 0.269, 0.250, 0.208, 0.158],
                   [(0.40, 0.022), (0.71, 0.092), (0.92, 0.218), (1.0, 0.425), (0.965, 0.655), (0.78, 0.850), (0.43, 0.968)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS + (fork[:, 1] - SNOUT - AXIS) * 0.99
    fork[:, 2] += (0.022, 0.028, 0.028, 0.034, 0.037, 0.034, 0.028, 0.028, 0.022)
    return [
        tip,
        bridge,
        corner,
        brow,
        hump,
        cheek,
        gill,
        shoulder,
        section([0.360, 0.360, 0.360, 0.360, 0.362, 0.358, 0.350, 0.335, 0.325], BODY_SHAPE),
        section(0.460, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.645, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 10, 12, 13
# The forehead looks forward, so a picture taken from the side would smear on it: these segments and sectors
# show a strip of their own.
BROW_SEGMENTS, BROW_SECTORS = (1, 2, 3), (0, 1)
EYE = dict(d=0.126, h=0.064, radius=0.0290)
EYE_NORMAL = np.array([0.965, 0.10, -0.24]) / np.linalg.norm([0.965, 0.10, -0.24])
SOCKET = 1.24    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (422, 2), "eye": (342, 2), "jaw": (382, 2), "brow": (342, 68), "lip_upper": (342, 100), "lip_lower": (342, 118), "pelvic": (393, 149),
          "dorsal_2": (162, 176), "dorsal_1": (2, 176), "anal": (308, 186), "pectoral": (400, 99),
          "mouth": (342, 136), "throat": (350, 136), "gills": (358, 136), "fold": (366, 136)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# Lips: two thick rolls that run round the mouth. For every place from the middle to the corner: half breadth and
# length, the way outwards there, how far the roll stands out and how high it is.
LIP_PATH = [(0.0, 0.0110), (0.0235, 0.0150), (0.0455, 0.0400), (0.0610, 0.0800)]
LIP_OUT = [(0.0, -1.0), (0.42, -0.91), (0.86, -0.51), (1.0, -0.05)]
UPPER_OUT, UPPER_HIGH = (0.0106, 0.0106, 0.0095, 0.0045), (0.0240, 0.0240, 0.0225, 0.0130)
LOWER_OUT, LOWER_HIGH = (0.0110, 0.0108, 0.0090, 0.0040), (0.0225, 0.0220, 0.0185, 0.0100)
ROLL = [(0.50, 0.0), (0.96, 0.20), (1.0, 0.66), (-0.65, 1.28)]     # shares of the two, from the mouth to the face

SPINES, SOFT = 18, 9            # rays of the dorsal fin
SPLIT = 15                      # both parts show the membrane behind this spine, so no slit opens between them


def dorsal_rays():
    """A long row of strong spines of nearly one height that passes without a notch into soft rays drawn out to a point behind."""
    bases = np.concatenate([np.linspace(0.264, 0.602, SPINES), np.linspace(0.616, 0.730, SOFT)])
    spine_d = bases[:SPINES] + np.interp(np.arange(SPINES), [0, 2, 8, 17], [0.012, 0.026, 0.040, 0.050])
    spine_h = np.interp(spine_d, [0.276, 0.291, 0.310, 0.340, 0.390, 0.450, 0.520, 0.585, 0.652], [0.252, 0.274, 0.286, 0.292, 0.291, 0.282, 0.263, 0.240, 0.213])
    soft = [(0.672, 0.206), (0.698, 0.198), (0.727, 0.188), (0.760, 0.176), (0.798, 0.162), (0.842, 0.145), (0.797, 0.124), (0.766, 0.107), (0.747, 0.096)]
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(bases, [*zip(spine_d, spine_h), *soft])]


def anal_rays():
    """Three spines, each longer than the one before, and soft rays that end in a point like those of the dorsal fin."""
    bases = np.concatenate([[0.546, 0.560, 0.575], np.linspace(0.591, 0.718, 8)])
    tips = [(0.574, -0.140), (0.602, -0.158), (0.633, -0.170), (0.665, -0.179), (0.700, -0.186), (0.740, -0.190), (0.790, -0.190), (0.846, -0.182), (0.808, -0.150), (0.774, -0.117), (0.748, -0.086)]
    return [((d, float(bot(d))), (a, SNOUT + b)) for d, (a, b) in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is cut off nearly straight, with a very gentle curve and corners a little rounded.
    spread = np.linspace(-1, 1, 15)
    share = [0, 0.30, 0.60, 0.82, 0.93, 1.0]
    far = np.interp(np.abs(spread), share, [1.0, 0.999, 0.994, 0.986, 0.978, 0.960])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.034, 0.068, 0.093, 0.105, 0.110])
    caudal = [((0.817 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.053 * t), (d, SNOUT + AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 8):  # long, its upper rays the longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.070, 0.098, 0.142, 0.186, 0.222, 0.238, 0.222])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-23, -8, 4]))
        base = np.array([0.004 * t, 0.019 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # The first soft ray of the pelvic fin is drawn out to a trailing thread.
    pelvic_tips = [(0.148, 0.026), (0.272, 0.004), (0.196, -0.016), (0.142, -0.034), (0.106, -0.045), (0.074, -0.046)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.015, -0.015, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 1, 3, 9, SPLIT + 1], **more),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 4, 7, 8, 11], **more),
        "anal": Fin(anal, [0, 2, 5, 7, 8, 10], **more),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.006, embed=0.024),
        "pectoral": Fin(pectoral, [0, 1, 4, 7], **more),
        "pelvic": Fin(pelvic, [0, 1, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0725, SNOUT - 0.040, z(0.286)])
PECTORAL_ALONG = unit([0.26, -0.06, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.030, SNOUT - 0.119, z(0.312)])
PELVIC_ALONG = unit([0.26, -0.40, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.34, 0.90, 0.20]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def patch(name):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]


def build():
    """The model, its fins, and faces that are not drawn but show the painter what the simple skin seen from afar needs."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.04, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.04, z(0.40)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, SNOUT - 0.046, z(0.084)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.264)), z(0.264)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.546)), z(0.546)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    hidden = Mesh()

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(i):
        """A point inside the body behind this segment; the forehead looks forward, so it lies well back."""
        pair = np.concatenate(loft.rings[i:i + 2])
        return 0.0, float((pair[:, 1].min() + pair[:, 1].max()) / 2), float(pair[:, 2].max()) + (0.02 if i < GILL_RING else -0.02)

    strip = brow_strip(loft)
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # The wall below the corner of the mouth is seen from both ends: inside the mouth it is red, but its outer edge shows under the chin when the jaw drops.
            name = "throat" if i == CORNER_RING - 1 and k > WIDEST else "mouth"
            mesh.add(points, patch(name), inside=(0, SNOUT + 0.08, z(0.045)), island=name)
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                name = "gills" if k < 6 else "fold"        # paler on the white throat
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        elif i in BROW_SEGMENTS and k in BROW_SECTORS:
            skin(hidden, points, flat, attrs, side, axis(i))
            more = [(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)]
            mesh.add(points, [strip[int(a[4]), int(a[3])] for a in attrs], inside=axis(i), island="brow", attrs=more, mirrored=side < 0)
        else:
            skin(mesh, points, flat, attrs, side, axis(i))

    # The front of the palate, behind the upper lip: without it an open mouth would show the inside of the skull.
    for side in (1, -1):
        body.add([loft.rings[0][j] * (side, 1, 1) for j in (0, 2, 4, 8)], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.95, 1) + centre - (0, 0, 0.027)
        flats = [Loft.unroll(loft, inner), loft.flat[index]]
        chosen = [0, 4, 8] if index == FIRST_CAUDAL else [0, 2, 4, 6, 8]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its foremost ring lies hidden in the lower lip.
    def jaw_ring(d, scale=1.0, tongue=0.0055):
        lip, *below = chin_points(d, scale)
        return np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below])
    front = points_at([(0, -0.0100, 0.0150), (0.030, -0.0115, 0.0230), (0.0285, -0.0150, 0.0220), (0.0235, -0.0175, 0.0180), (0.0130, -0.0190, 0.0145), (0, -0.0195, 0.0135)])
    under = jaw_ring(0.047)
    under[1:3, 0] *= 0.95
    under[2:, 2] -= (0.001, 0.004, 0.007, 0.007)
    under[2:, 1] += (0.0010, 0.0050, 0.0100, 0.0115)
    chin = Loft([front, under, jaw_ring(0.0825, 1.02) - (0, 0.0022, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.020, z(0.07)), island="jaw", attrs=attrs, mirrored=side < 0)

    add_lip(body, "lip_upper", UPPER_OUT, UPPER_HIGH, 1)
    add_lip(jaw, "lip_lower", LOWER_OUT, LOWER_HIGH, -1)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
    return model, parts, hidden.faces


def brow_strip(loft):
    """Texture coordinates of the forehead, laid flat: along the profile, and from the middle outwards."""
    first, last = BROW_SEGMENTS[0], BROW_SEGMENTS[-1] + 1
    sectors = [*BROW_SECTORS, BROW_SECTORS[-1] + 1]
    points = np.stack(loft.rings)[first:last + 1][:, sectors]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=2).mean(axis=1))])
    across = np.concatenate([np.zeros((len(points), 1)), np.cumsum(np.linalg.norm(np.diff(points, axis=1), axis=2), axis=1)], axis=1)
    x, y = LAYOUT["brow"]
    return {(first + i, k): np.array([x + 1 + along[i] * DENSITY, y + 1 + across[i, n] * DENSITY]) for i in range(len(points)) for n, k in enumerate(sectors)}


def add_lip(mesh, island, outs, highs, sign):
    grid = np.array([[(x + ox * out * a if x else 0.0, mouth(d) + sign * high * b, z(d + od * out * a)) for a, b in ROLL]
                     for (x, d), (ox, od), out, high in zip(LIP_PATH, LIP_OUT, outs, highs)])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid[:, 1], axis=0), axis=1))])
    across = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid[1], axis=0), axis=1))])
    corner = np.array(LAYOUT[island]) + 1
    for i in range(len(LIP_PATH) - 1):
        for k in range(len(ROLL) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in (1, -1):
                mesh.add([grid[c] * (side, 1, 1) for c in corners], [corner + np.array([along[a], across[b]]) * DENSITY for a, b in corners],
                         inside=(0, SNOUT - sign * 0.002 - 0.02, z(0.075)), island=island, attrs=[(along[a] / along[-1], b) for a, b in corners], mirrored=side < 0)


def surface_x(loft, y, d):
    """Half breadth of the head at a place seen from the side."""
    for i in range(CORNER_RING, GILL_RING):
        for k in range(POINTS - 1):
            quad = [loft.rings[a][b] for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))]
            s, t = paintkit.inverse_bilinear(np.array([z(d)]), np.array([y]), *[(p[2], p[1]) for p in quad])
            if 0 <= s[0] <= 1 and 0 <= t[0] <= 1:
                a, b, c, e = (p[0] for p in quad)
                return float(a + s[0] * (b - a) + t[0] * (e - a) + s[0] * t[0] * (a - b + c - e))
    raise ValueError("this place is not on the head")


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket. Returns a flat square that stands for the
    right one from afar."""
    y = SNOUT + EYE["h"]
    spot = np.array([surface_x(loft, y, EYE["d"]), y, z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - EYE_NORMAL * EYE_NORMAL[2])
    up = np.cross(back, EYE_NORMAL)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * EYE_NORMAL, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.0035), circle(0.80, 0.0100)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=EYE_NORMAL * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.005)[::2]]


def enlarge(model):
    """From shares of the length to the size in the game. Only once everything is painted, as the painters think in shares."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # near and far skin share some
        face.points = [tuple(c * LENGTH for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * LENGTH for c in bone.pivot)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as they should.

# The pale ground from the back to the belly, by the share of the girth: white with a breath of blue.
SKIN_AT = [0.00, 0.12, 0.26, 0.45, 0.65, 0.82, 1.00]
SKIN = [(176, 184, 206), (192, 200, 220), (216, 223, 239), (226, 234, 250), (228, 236, 252), (238, 243, 253), (246, 248, 252)]
HEAD_AT = [0.00, 0.12, 0.26, 0.42, 0.58, 0.72, 0.86, 1.00]
HEAD = [(150, 158, 186), (162, 171, 200), (180, 190, 219), (196, 208, 235), (212, 223, 244), (228, 235, 248), (240, 243, 250), (246, 247, 250)]
BAR, BAR_LIGHT, BAR_DEEP = (66, 54, 64), (104, 90, 106), (38, 31, 40)      # blackish brown; middle and root of its scales
BLUE = (128, 172, 236)

# The dark bars of the body: at some heights above the snout, their front and rear edges. The first number is the
# height below which a bar fades into the white belly.
BARS = [
    (-0.082, [-0.10, -0.04, 0.03, 0.12, 0.215], [0.306, 0.288, 0.262, 0.240, 0.226], [0.330, 0.344, 0.347, 0.345, 0.338]),
    (-0.098, [-0.11, -0.04, 0.03, 0.12, 0.215], [0.404, 0.397, 0.393, 0.388, 0.378], [0.488, 0.500, 0.500, 0.492, 0.478]),
    (-0.096, [-0.11, -0.04, 0.03, 0.10, 0.180], [0.556, 0.551, 0.547, 0.540, 0.526], [0.628, 0.641, 0.641, 0.632, 0.618]),
    (-0.060, [-0.06, 0.00, 0.05, 0.12], [0.680, 0.680, 0.678, 0.668], [0.738, 0.741, 0.738, 0.728]),
    (-0.050, [-0.04, 0.02, 0.08], [0.772, 0.770, 0.772], [0.846, 0.852, 0.846]),
]
# The bar of the head runs from the forehead through the eye over the cheek.
EYE_BAR = ([-0.090, -0.060, -0.020, 0.030, 0.064, 0.100, 0.125, 0.150, 0.180, 0.220], [0.146, 0.136, 0.122, 0.108, 0.098, 0.082, 0.066, 0.048, 0.040, 0.040],
           [0.168, 0.179, 0.180, 0.172, 0.163, 0.152, 0.146, 0.140, 0.134, 0.128])

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.045, 0.040, 0.030, 0.021, 0.019])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.0190, 0.0186, 0.0165, 0.0135, 0.0120])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.85], [0.0175, 0.0175, 0.0168, 0.0148, 0.0135])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
# Two lateral lines, as in all cichlids: one follows the back, the other the middle of the tail.
LATERAL_LINES = [([0.28, 0.36, 0.46, 0.56, 0.62], [0.118, 0.136, 0.136, 0.116, 0.098]), ([0.55, 0.66, 0.74, 0.81], [0.030, 0.024, 0.020, 0.019])]
BULGE = 0.95     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths


def scales(d, h):
    """Scales lie like tiles in alternating rows, each covering the root of the next one behind. Returns the
    row and column of the scale on top at each place, how far the place lies behind the edge of the scale in
    front, how far before the free edge of its own, both as shares of a scale's length, and the length `d` of its middle."""
    rows = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    shape = np.shape(d)
    root, ahead, row, column = np.full(shape, 9.0), np.full(shape, 9.0), np.zeros(shape), np.zeros(shape)
    for near in (-1, 0, 1):
        r = np.round(rows) + near
        off = rows - r
        behind = along + 0.5 * (r % 2) + BULGE * off ** 2     # behind the round edges of this row
        seen = np.abs(off) < 0.5 + 0.25 / BULGE     # there the edge of the next row takes over
        share = behind - np.floor(behind)
        closer = seen & (share < root)
        row, column = np.where(closer, r, row), np.where(closer, np.floor(behind), column)
        root = np.where(closer, share, root)
        ahead = np.where(seen, np.minimum(ahead, 1 - share), ahead)
    middle = np.interp(column + 0.35 - 0.5 * (row % 2), _COLUMNS, _AT)
    return row, column, root, ahead, middle


def bars(d, y, soft=0.0035):
    """How strongly the dark bars show at a place, 0..1."""
    dark = np.zeros(np.shape(d))
    for foot, heights, front, rear in BARS:
        inside = np.minimum(d - np.interp(y, heights, front), np.interp(y, heights, rear) - d)
        dark = np.maximum(dark, step(-soft, soft, inside) * step(foot - 0.012, foot + 0.008, y))
    return dark


def eye_bar(d, y):
    front, rear = np.interp(y, EYE_BAR[0], EYE_BAR[1]), np.interp(y, EYE_BAR[0], EYE_BAR[2])
    wobble = 0.004 * (noise(y * 60, d * 40, 8) - 0.5)
    soft = np.interp(y, [0.05, 0.11, 0.16], [0.005, 0.016, 0.020])       # on the forehead it fades slowly into the snout
    return step(-soft, soft, d - front + wobble) * step(-0.005, 0.006, rear - d + wobble) * step(-0.094, -0.070, y)


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT
    row, column, root, ahead, middle = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    shown = step(0.97, 0.90, t) * step(0.010, 0.03, t)

    colour = ramp(t, SKIN_AT, SKIN)
    colour = mix(colour, (214, 221, 238), 0.35 * step(0.60, 0.80, d))
    # In the pale bars the scales are no more than a faint net.
    colour = mix(colour, (160, 170, 198), shown * 0.34 * step(0.50, 0.08, root) * np.interp(t, [0, 0.5, 0.8, 1], [1, 1, 0.5, 0.2]))
    # The bars follow the edges of the scales, which makes their borders ragged.
    dark = bars(0.62 * d + 0.38 * middle, y)
    dark = np.where(d > 0.80, bars(d, y), dark)
    band = np.broadcast_to(np.array(BAR, float), colour.shape).copy()
    band *= (1 + 0.16 * (chance - 0.5))[..., None]
    band = mix(band, BAR_LIGHT, 0.75 * shown * step(0.30, 0.55, root) * step(0.10, 0.35, ahead))
    band = mix(band, BAR_DEEP, 0.70 * shown * step(0.42, 0.08, root))
    # here and there a scale shines blue
    band = mix(band, (112, 126, 176), 0.60 * shown * (chance > 0.70) * step(0.34, 0.50, root) * step(0.18, 0.36, ahead) * step(0.10, 0.2, t))
    band *= np.interp(t, [0.0, 0.10, 0.35, 0.70, 0.90], [0.82, 0.94, 1.06, 1.0, 0.94])[..., None]
    colour = mix(colour, band, 0.96 * dark)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.52, 0.70, 0.84, 1.0], [0.86, 0.93, 1.0, 1.02, 1.02, 0.98, 0.95, 0.98])[..., None]
    colour *= (1 + 0.05 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    for line in LATERAL_LINES:
        near = (np.abs(y - np.interp(d, *line)) < 0.0022) & (d > line[0][0]) & (d < line[0][-1]) & ((np.interp(d, _AT, _COLUMNS) % 1) < 0.55)
        colour = mix(colour, np.where((dark > 0.5)[..., None], (128, 116, 132), (170, 178, 202)), 0.55 * near)
    colour = mix(colour, CAUDAL_ROOT, 0.35 * step(0.832, 0.850, d))   # the last scales take on the tone of the fin
    colour *= (1 - 0.14 * step(0.03, 0.0, t) * (d > 0.264) * (d < 0.732))[..., None]     # the foot of the dorsal fin
    # the fleshy root of the pectoral fin, the shadow behind the gill cover
    colour = mix(colour, (150, 146, 170), 0.65 * step(1.1, 0.7, np.hypot((d - 0.290) / 0.016, (y + 0.040) / 0.028)))
    colour *= (1 - 0.34 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 3.0) * (k < 7.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, row, root, chance), colour)


PREOPERCLE = [(0.190, 0.080), (0.197, 0.040), (0.198, -0.010), (0.190, -0.050), (0.170, -0.078), (0.138, -0.090)]


def paint_head(y, d, k, ring, t, h, row, root, chance):
    head = ramp(t, HEAD_AT, HEAD)
    # The upper face is a dusky blue-grey, the lower one white.
    face = step(0.110, 0.060, d) * step(-0.040, 0.010, y)
    head = mix(head, (138, 152, 192), 0.62 * face)
    # The pale band behind the bar turns dusky over the nape, with a hint of rose.
    nape = step(0.135, 0.175, d) * step(0.070, 0.130, y)
    head = mix(head, (164, 156, 180), 0.60 * nape)
    head *= (1 + 0.08 * (noise(d * 46, h * 42, 2) - 0.5))[..., None]
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    scaly = nape * step(0.014, 0.03, t)
    head = mix(head, (118, 112, 138), 0.40 * scaly * step(0.50, 0.08, root))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])) & (y < 0.100)
    cheek = ~behind & (d > 0.075) & (y < 0.040)
    head *= (1 + sides * cheek * (0.05 * step(0.055, 0.01, np.hypot(d - 0.150, (y + 0.030) * 1.2)) - 0.09 * step(0.012, 0.002, line)))[..., None]
    # Blue gleams on cheek and gill cover.
    gleam = noise(d * 70 + 3 * noise(d * 20, y * 20, 3), y * 46, 21)
    head = mix(head, (150, 194, 242), 0.30 * sides * step(0.56, 0.80, gleam) * step(0.095, 0.075, y) * step(0.075, 0.100, d))
    shine = behind * sides * step(0.004, 0.012, line)
    head = mix(head, (196, 222, 246), 0.35 * shine * step(0.045, 0.015, np.hypot(d - 0.232, y - 0.010)))

    # the bar through the eye; on the upper rear corner of the gill cover the first bar of the body begins
    dark = eye_bar(d, y)
    band = mix(np.broadcast_to(np.array((64, 53, 64), float), head.shape), (90, 80, 98), 0.55 * step(0.45, 0.75, noise(d * 60, h * 60, 9)))
    band = mix(band, (102, 98, 126), 0.55 * step(0.085, 0.125, y))        # the skin of the hump is thick and greyish
    head = mix(head, band, 0.93 * dark)
    first = bars(d, y, 0.004) * step(0.075, 0.095, y + 0.25 * (d - 0.25))
    body = mix(np.broadcast_to(np.array(BAR, float), head.shape) * (1 + 0.16 * (chance - 0.5))[..., None], BAR_DEEP, 0.6 * step(0.42, 0.08, root))
    head = mix(head, body, 0.96 * first)

    head = mix(head, (104, 112, 146), 0.50 * sides * (line < 0.0018) * step(0.085, 0.060, y))
    head = mix(head, (240, 246, 252), 0.35 * sides * behind * (line > 0.0028) * (line < 0.0062) * step(0.078, 0.05, y))
    # The gill cover ends in a soft membrane, dusky with a yellow and blue gleam at its upper corner.
    edge = ring > GILL_RING - 0.075
    head = mix(head, (132, 146, 178), 0.65 * edge * (k > 3.4) * (k < 7.3))
    spot = np.hypot((d - 0.258) / 0.013, (y - 0.052) / 0.026)
    head = mix(head, (176, 176, 128), 0.60 * step(1.1, 0.6, spot))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.97, 1.02, 1.02, 1.0, 0.97, 0.99])[..., None]
    # Where the lips run out into the cheek there is a fold; a nostril on each side.
    cleft = mouth(d) - SNOUT
    fold = np.hypot((d - 0.087) / 0.0060, (y - cleft - 0.004) / 0.015)
    head = mix(head, (120, 130, 164), 0.50 * step(1.2, 0.4, fold))
    # From afar the lips are only painted; near by the thick ones lie over this.
    lip = (ring < CORNER_RING) * step(0.0225, 0.0200, y - cleft)
    head = mix(head, (190, 203, 233), 0.85 * lip)
    head = mix(head, (70, 66, 92), 0.80 * (ring < CORNER_RING) * step(0.0060, 0.0035, y - cleft))
    shadow = (d < 0.080) * step(0.034, 0.026, y - cleft) * step(0.004, 0.012, d)
    head = mix(head, (106, 118, 158), 0.45 * shadow)
    return mix(head, (56, 58, 80), 0.85 * (np.hypot(d - 0.0585, y - 0.056) < 0.0034))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0, 5.0], [(204, 214, 238), (222, 230, 246), (236, 240, 250), (244, 246, 251), (246, 247, 250)])
    colour = mix(colour, (120, 130, 164), 0.50 * step(1.2, 0.2, ring))    # shadow under the lower lip
    return colour * (1 + 0.06 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]


def paint_lip(attrs, upper):
    """Thick, smooth lips: the upper one blue-grey, the lower one nearly white; the cleft between them is a dark line."""
    along, k = attrs[..., 0], attrs[..., 1]
    if upper:
        colour = ramp(k, [0.0, 1.0, 2.0, 2.6, 3.0], [(120, 132, 170), (158, 172, 208), (182, 196, 228), (152, 166, 204), (116, 128, 168)])
    else:
        colour = ramp(k, [0.0, 1.0, 2.0, 2.6, 3.0], [(176, 186, 214), (220, 228, 245), (240, 244, 251), (214, 222, 242), (160, 170, 202)])
    colour = mix(colour, (70, 66, 92), 0.80 * step(0.55, 0.25, k))
    return colour * (1 - 0.10 * step(0.8, 1.0, along) + 0.05 * (noise(along * 14, k * 3, 4) - 0.5))[..., None]


def paint_eye(attrs):
    """A dark pupil with a blue sheen in a thin golden ring; the iris around it is dark brown, and so is the rim of the socket, which lies in the dark bar."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(112, 86, 74), (86, 66, 62), (58, 46, 50)])
    colour = np.where((radius > 0.84)[..., None], ramp(b, [-0.9, 0.9], [(138, 120, 116), (78, 68, 78)]), colour)
    colour = np.where((radius < 0.62)[..., None], ramp(b, [-0.6, 0.6], [(238, 184, 104), (206, 146, 82)]), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 15, 26), colour)
    colour = np.where(((radius < 0.40) & (b < -0.05))[..., None], (30, 38, 74), colour)
    colour = np.where((radius > 0.98)[..., None], ramp(b, [-1.2, 0.2, 1.2], [(92, 80, 92), (76, 66, 78), (72, 64, 78)]), colour)
    colour = np.where(((radius > 0.93) & (radius <= 1.03))[..., None], (50, 42, 50), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.09)[..., None], (244, 246, 250), colour)


THIN = 0.0016   # half a ray, a little more than half a texel
CAUDAL_ROOT = (150, 152, 172)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def within(p, q, rays):
    """Whether a place lies between the base and the line of the tips. Where the last rays of a fin draw close
    together, FinMap also finds a place for texels beyond them."""
    rays = np.asarray(rays, float)
    outline = np.concatenate([rays[:, 0], rays[::-1, 1]])
    inside = np.zeros(np.shape(p), bool)
    for (a, b), (c, d) in zip(outline, np.roll(outline, -1, axis=0)):
        if b != d:
            inside ^= ((b > q) != (d > q)) & (p < (c - a) * (q - b) / (d - b) + a)
    return inside


def ray_lengths(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: smoky blue-grey between pale
    spines, light blue along the edge. The dark bars of the back run out into its foot."""
    place = m.cell + m.across
    rays = dorsal_rays()
    soft = m.cell >= SPINES - 1
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(128, 134, 158), (142, 151, 180), (138, 152, 190), (142, 166, 214)])
    colour = mix(colour, ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(148, 156, 180), (178, 188, 212), (172, 190, 224), (150, 184, 236)]), step(SPINES - 4, SPINES + 2, place))
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    # a dusky streak in the middle of each membrane between the spines
    streak = step(0.18, 0.42, m.across) * step(0.98, 0.78, m.across) * step(0.05, 0.20, m.along) * step(0.92, 0.70, m.along)
    colour = mix(colour, (92, 94, 120), 0.50 * streak * ~soft)
    near = np.interp(m.cell + m.across, np.arange(len(rays)), [base[0] for base, _ in rays])
    dark = bars(near, np.full(near.shape, 0.16), 0.010)
    colour = mix(colour, (70, 62, 76), 0.80 * dark * step(0.42, 0.10, m.along + 0.12 * (noise(place * 2.0, 0 * place, 3) - 0.5)))
    colour = np.where(soft[..., None], rays_of(m, colour, (216, 224, 242), THIN, 0.55, first=SPINES), colour)
    spine = 0.0018
    colour = np.where(((m.ray < spine) & ~soft)[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(170, 176, 198), (206, 214, 234), (226, 234, 250)]), colour)
    border = from_edge(m, rays)
    # behind each spine the membrane falls away a little from its tip
    notch = np.interp(m.cell, [0, 3, SPINES - 2], [0.22, 0.17, 0.10])
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, BLUE, 0.70 * (border - (1 - limit) * 0.08 < 0.0070) * (m.cell >= 0))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, spine)) & (m.along <= 1.02))


def paint_anal(m, p, q):
    rays = anal_rays()
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(216, 222, 238), (190, 206, 234), (150, 182, 234), (116, 158, 230)])
    colour *= (1 + 0.08 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (226, 234, 250), THIN, 0.55, first=3)
    limit = np.where(m.cell < 3, 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.030 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = np.where(((m.ray < 0.0020) & (m.cell + m.across < 2.4))[..., None], (226, 234, 250), colour)
    colour = mix(colour, (96, 140, 222), 0.55 * (from_edge(m, rays) < 0.0065) * (m.cell >= 2))
    whole = within(p, q, rays) | (m.cell < 7)
    return colour, whole & (m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0))


def paint_pelvic(m, p):
    """White at the root, light blue further out; the long front ray ends in a white thread."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(224, 230, 244), (186, 204, 236), (150, 184, 238), (134, 172, 236)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (232, 238, 251), THIN, 0.55, first=1)
    colour = mix(colour, (112, 156, 232), 0.60 * (m.inside & (m.cell == 0) & (m.across < 0.55)))
    colour = mix(colour, (240, 243, 250), step(0.185, 0.215, p))
    limit = np.where(m.cell <= 1, 1, 1 - 0.05 * np.sin(np.pi * m.across))
    return colour, m.inside & (m.along <= limit) | (np.abs(p - 0.232) < 0.041) & (m.ray < 0.0026)


def paint_caudal(m):
    """Smoky blue-grey with fine pale rays and a light blue seam."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.20, 0.60, 0.90, 1.0], [CAUDAL_ROOT, (150, 158, 186), (164, 178, 210), (152, 176, 220), (134, 170, 230)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (108, 114, 144), 0.45 * step(0.22, 0.44, np.abs(m.across - 0.5) * -1 + 0.5) * step(0.05, 0.25, m.along) * step(0.96, 0.75, m.along))
    colour = rays_of(m, colour, (208, 218, 240), THIN, 0.60, branch=0.45)
    colour = mix(colour, BLUE, 0.55 * np.maximum(step(0.945, 0.965, m.along), step(0.90, 0.95, outer)))
    limit = 1 - 0.022 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m, attrs):
    """Glassy with dusky rays in life: a smoky blue-grey, on which the bars show faintly that lie behind it at rest."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(132, 136, 162), (150, 158, 186), (166, 176, 204), (178, 190, 218)])
    place = [PECTORAL_ORIGIN[i] + attrs[..., 0] * PECTORAL_ALONG[i] + attrs[..., 1] * PECTORAL_ACROSS[i] for i in (1, 2)]
    dark = bars(place[1] + 0.5, np.maximum(place[0] - SNOUT, -0.07), 0.008)
    colour = mix(mix(colour, (206, 214, 234), 0.62 * (1 - dark)), (96, 90, 110), 0.66 * dark)
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 96, 124), THIN, 0.55, branch=0.45)
    colour = mix(colour, (100, 106, 138), 0.55 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = {"mouth": (196, 142, 142), "throat": (232, 238, 248), "gills": (92, 84, 104), "fold": (150, 154, 178)}


def paint(model, parts, hidden):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces + hidden, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    painters = {"brow": paint_skin, "jaw": paint_jaw, "eye": paint_eye, "lip_upper": lambda a: paint_lip(a, True), "lip_lower": lambda a: paint_lip(a, False)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = PLAIN["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in short, uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.86 + 0.14 * paintkit.cell_random(ys // 3, 0, 31)))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, a: paint_dorsal(m, 0, SPLIT), "dorsal_2": lambda m, a: paint_dorsal(m, SPLIT, len(whole)),
                "anal": lambda m, a: paint_anal(m, a[..., 0], a[..., 1]), "pelvic": lambda m, a: paint_pelvic(m, a[..., 0]),
                "caudal": lambda m, a: paint_caudal(m), "pectoral": lambda m, a: paint_pectoral(m, a)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rays = whole if name.startswith("dorsal") else parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays), attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Distances are shares of the length here as well.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.264
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}

    # Hovering, as these calm fish do most of the day: slow strokes of the pectoral fins in turn, while the hind
    # edges of dorsal, anal and tail fin ripple. The threads of the pelvic fins drift.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.0, 50), ("tail", 2.2, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-24 + 22 * animkit.sine(phase, 2, l)), s * 14 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 + 3 * animkit.sine(phase, 1, l), s * 2 * animkit.sine(phase, 1, l + 30), s * 3 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.6 * animkit.sine(phase, 2, 40), 1.6 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.2 * animkit.sine(phase, 2, 70), 3.0 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.007 * LENGTH * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.1 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.5 leisurely tail beats a second. The heavy front half stays stiff, the pectoral fins keep sculling
    # and the pelvic fins trail behind.
    swim = animkit.Clip(1.3333, 36)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 3.4, 50), ("tail", 8.0, 100), ("caudal_fin", 12.5, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 15 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (9 + 1.5 * animkit.sine(phase, 2, l), s * 5 + 1.5 * animkit.sine(phase, 2, 60), 0))
    fold_dorsal(swim, 0.016, 0.009)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 10, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 11, 0))
    fold_dorsal(dart, 0.048, 0.042)
    dart.hold("anal_fin", "position", (0, 0.020 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.088 - SNOUT - 0.04 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -12), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (5 + 3 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (12, -sign * 12, 0))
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


def check_layout(faces):
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts, unseen = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, unseen)))
    check_layout(fish.faces() + unseen)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
