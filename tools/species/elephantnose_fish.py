"""Peters's elephantnose fish (Gnathonemus petersii): model, texture and animations.

    python tools/species/elephantnose_fish.py            writes the three asset files
    python tools/species/elephantnose_fish.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the tip of the chin
organ to the tips of the tail. Lengths below are `d`, units behind the tip of the organ; heights are `y`
above the entity's origin, with the belly at 0.2. Outline, fins and bands were measured on a photograph of a
living fish exactly from the side: the body is a fifth of the length deep, compressed, and keeps its depth
as far as the bases of the dorsal and anal fin, which run down steeply to a tail stalk as thin as a stick.
The finger on the chin is not the snout: the tiny mouth lies above its base. It is part of the lower jaw,
so it hangs on the bone `jaw` together with the lip.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "elephantnose_fish"
WIDTH, HEIGHT = 512, 192
DENSITY = 128       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 176
LENGTH = 3.52
AXIS = 0.51         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without fins and chin organ: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.258, 0.424, 0.300, 0.040),
    (0.300, 0.468, 0.296, 0.053),
    (0.345, 0.510, 0.292, 0.066),
    (0.400, 0.557, 0.290, 0.081),
    (0.493, 0.630, 0.280, 0.102),
    (0.587, 0.683, 0.264, 0.119),
    (0.680, 0.720, 0.246, 0.133),
    (0.818, 0.756, 0.226, 0.149),
    (0.960, 0.781, 0.215, 0.159),
    (1.150, 0.804, 0.206, 0.168),
    (1.400, 0.826, 0.200, 0.171),
    (1.720, 0.842, 0.198, 0.163),
    (1.920, 0.848, 0.200, 0.148),
    (1.996, 0.849, 0.228, 0.140),
    (2.100, 0.848, 0.268, 0.127),
    (2.205, 0.790, 0.303, 0.113),
    (2.324, 0.729, 0.345, 0.097),
    (2.474, 0.650, 0.397, 0.077),
    (2.608, 0.582, 0.446, 0.060),
    (2.700, 0.564, 0.458, 0.052),
    (2.850, 0.564, 0.456, 0.051),
    (3.020, 0.570, 0.450, 0.047),
])
MOUTH_CORNER = 0.345
# body | rear | tail | caudal fin. The fish swims with a stiff trunk, so the first joint lies just before the
# anal fin; both long fins stand on the rear, and the second joint is where they end.
JOINTS = (1.86, 2.71, 3.02)
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.026), (0.75, 0.115), (0.95, 0.280), (1.00, 0.520), (0.90, 0.765), (0.52, 0.945)]
ROUND_SHAPE = [(np.sin(a), (1 - np.cos(a)) / 2) for a in np.radians([26, 50, 71, 90, 122, 152])]  # the tail stalk
WEDGE_SHAPE = [tuple((np.add(a, b)) / 2) for a, b in zip(BODY_SHAPE, ROUND_SHAPE)]                 # between the long fins
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.005, 0.014, 0.018, 0.017, 0.009, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the front of the snout, right above the organ."""
    return np.interp(d, [0.258, MOUTH_CORNER], [0.352, 0.343])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


GILL_SWEEP = [0.80, 0.82, 0.86, 0.905, 0.915, 0.870, 0.79, 0.73]  # the rear edge of the gill cover


def rings():
    d, front = MOUTH_CORNER, 0.258
    corner = section(d, [(0.48, 0.03), (0.82, 0.12), (0.97, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    w, m, b = half_width(d), mouth(d), bot(d)
    corner[4:] = [(w, m, z(d)), (0.86 * w, b + 0.45 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]
    # The blunt front of the upper jaw. It ends at the mouth; its last three points are the palate.
    w, m = half_width(front), mouth(front)
    snout = np.array([(0, top(front), z(front)), (0.52 * w, 0.418, z(front)), (0.88 * w, 0.403, z(front)), (1.04 * w, 0.378, z(front)),
                      (0.90 * w, m, z(front)), (0.6 * w, m + 0.003, z(front)), (0.3 * w, m + 0.004, z(front)), (0, m + 0.004, z(front))])
    gill = section(GILL_SWEEP, [(0.40, 0.026), (0.75, 0.115), (0.96, 0.28), (1.0, 0.53), (0.90, 0.765), (0.52, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.multiply(np.sign(STEP), -0.006)], axis=1)
    # the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], ROUND_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.55
    fork[:, 2] += (0.11, 0.13, 0.13, 0.12, 0.11, 0.12, 0.13, 0.11)
    return [
        snout,
        corner,
        section([0.47, 0.47, 0.465, 0.46, 0.46, 0.46, 0.46, 0.46], [(0.42, 0.028), (0.78, 0.115), (0.97, 0.30), (1.0, 0.58), (0.86, 0.80), (0.48, 0.95)]),
        # the eye sits on the flat between this ring and the one before
        section([0.66, 0.66, 0.67, 0.68, 0.68, 0.66, 0.63, 0.60], [(0.42, 0.028), (0.77, 0.110), (0.96, 0.265), (1.0, 0.60), (0.88, 0.80), (0.50, 0.95)]),
        gill,
        shoulder,
        section([1.20, 1.20, 1.20, 1.20, 1.20, 1.19, 1.17, 1.15], BODY_SHAPE),
        section(1.54, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        # the corners of the body: the dorsal fin begins further back than the anal fin
        section([2.10, 2.10, 2.085, 2.06, 2.02, 1.97, 1.935, 1.92], BODY_SHAPE),
        section(2.40, WEDGE_SHAPE),
        section([2.62, 2.62, 2.625, 2.63, 2.63, 2.625, 2.62, 2.62], ROUND_SHAPE),
        section(JOINTS[1], ROUND_SHAPE),
        section(JOINTS[2], ROUND_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 4, 8, 12, 13
EYE = dict(d=0.568, y=0.462, radius=0.056)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Lower jaw and chin organ in one: middle (d, y), half width, half height, and how steeply the ring leans.
# It starts well inside the head, so that no gap opens when it swings, and becomes the round finger, blunt at
# its tip.
CHIN = [
    (0.375, 0.318, 0.076, 0.028, 0),
    (0.274, 0.304, 0.046, 0.044, 8),
    (0.232, 0.280, 0.038, 0.038, 26),
    (0.125, 0.223, 0.035, 0.035, 28),
    (0.045, 0.178, 0.031, 0.031, 32),
    (0.013, 0.158, 0.019, 0.019, 34),
]
CHIN_TIP = (0.0, 0.150)
# The half ring from its top over the side to the bottom: six sides in all.
CHIN_SHAPE = [(0.0, 1.0), (1.0, 0.50), (0.90, -0.52), (0.0, -1.0)]
LIP_SHAPE = [(0.0, 0.93), (1.0, 0.93), (0.90, -0.45), (0.0, -1.0)]  # the first two rings are flat on top: the lip closes the mouth

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (390, 106), "mouth": (416, 106), "gills": (426, 106), "crease": (436, 106), "cap": (446, 106), "throat": (456, 106), "jaw": (420, 160),
          "dorsal": (2, 124), "anal": (100, 124), "pectoral": (226, 124), "pelvic": (322, 124)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def through(points, count):
    """Rays between the measured ones: (base length, tip length, tip height) at even steps."""
    points = np.asarray(points, float)
    at = np.linspace(0, len(points) - 1, count)
    return np.stack([np.interp(at, np.arange(len(points)), column) for column in points.T], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Both long fins are highest at their front, lean far back and fall in a hollow line to the stalk.
    dorsal = [((b, top(b)), (d, y)) for b, d, y in through([
        (2.105, 2.165, 0.890), (2.125, 2.265, 0.930), (2.150, 2.375, 0.962), (2.180, 2.465, 0.976), (2.225, 2.492, 0.940), (2.285, 2.508, 0.874),
        (2.355, 2.532, 0.794), (2.430, 2.568, 0.724), (2.510, 2.612, 0.670), (2.590, 2.664, 0.628), (2.665, 2.730, 0.594)], 25)]
    anal = [((b, bot(b)), (d, y)) for b, d, y in through([
        (1.925, 1.940, 0.150), (1.942, 2.010, 0.086), (1.962, 2.085, 0.034), (1.988, 2.150, 0.012), (2.025, 2.200, 0.014), (2.075, 2.240, 0.048), (2.135, 2.285, 0.110),
        (2.205, 2.344, 0.172), (2.285, 2.418, 0.234), (2.380, 2.516, 0.304), (2.490, 2.612, 0.364), (2.595, 2.698, 0.404), (2.690, 2.770, 0.430)], 29)]

    # Tail fin: small, deeply forked, with rounded lobes of even width.
    lobe = [(3.165, 0.000), (3.205, 0.034), (3.270, 0.076), (3.350, 0.128), (3.430, 0.180), (3.493, 0.230), (LENGTH, 0.280), (3.505, 0.322), (3.450, 0.342)]
    tips = [(d, -y) for d, y in lobe[:0:-1]] + lobe
    spread = np.linspace(-1, 1, len(tips))
    caudal = [((3.030, AXIS + 0.056 * t), (d, AXIS + y)) for t, (d, y) in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t, length in zip(np.linspace(1, -1, 11), [0.395, 0.435, 0.450, 0.452, 0.440, 0.415, 0.380, 0.335, 0.285, 0.230, 0.175]):
        a = np.radians(-7 + 15 * t)
        base = np.array([0.012 * t, 0.044 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.026, -0.026, 5), [(0.195, 0.044), (0.205, 0.018), (0.185, -0.010), (0.150, -0.034), (0.105, -0.046)])]
    return {
        "dorsal": Fin(dorsal, [0, 7, 14, 24], embed=0.05),
        "anal": Fin(anal, [0, 5, 9, 17, 28], embed=0.05),
        "caudal": Fin(caudal, [0, 2, 5, 8, 11, 14, 16], embed=0.05),
        "pectoral": Fin(pectoral, [0, 4, 10], embed=0.04),
        "pelvic": Fin(pelvic, [0, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.140, 0.375, z(1.045)])
PECTORAL_ALONG = unit([0.50, -0.38, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, -0.45]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.055, 0.226, z(1.43)])
PELVIC_ALONG = unit([0.20, -0.20, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def chin_loft(sides=CHIN_SHAPE, stations=CHIN):
    """Rings of the jaw and the organ, their texture coordinates unrolled along the bent middle line, and
    for each point the way along that line and the share of the girth."""
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff([s[:2] for s in CHIN], axis=0).T))])
    result = []
    for d, y, wide, high, lean in stations:
        shape = LIP_SHAPE if d > 0.25 and len(sides) == len(LIP_SHAPE) else sides
        a = np.radians(lean)
        ring = np.array([(x * wide, y + h * high * np.cos(a), z(d - h * high * np.sin(a))) for x, h in shape])
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        s = np.interp(-d, [-c[0] for c in CHIN], way)
        result.append((ring, np.stack([np.full(len(arc), way[-1] - s), arc - arc[-1] / 2], axis=1) * DENSITY, [(s, share) for share in arc / arc[-1]]))
    return result


def add_chin(mesh, loft, corner, patch=None):
    """The faces of the jaw. With `patch`, the first piece on top is the floor of the mouth."""
    for i, ((ring, flat, attrs), (ring2, flat2, attrs2)) in enumerate(zip(loft, loft[1:])):
        inside = np.mean([ring.mean(axis=0), ring2.mean(axis=0)], axis=0) * (0, 1, 1)
        for k in range(len(ring) - 1):
            for side in (1, -1):
                points = [p * (side, 1, 1) for p in (ring[k], ring2[k], ring2[k + 1], ring[k + 1])]
                if patch and i == 0 and k == 0:
                    mesh.add(points, patch, outward=(0, 1, 0), island="mouth")
                else:
                    mesh.add(points, [uv + corner for uv in (flat[k], flat2[k], flat2[k + 1], flat[k + 1])], inside=inside, island="jaw",
                             attrs=[attrs[k], attrs2[k], attrs2[k + 1], attrs[k + 1]], mirrored=side < 0)
    ring, flat, attrs = loft[-1]
    tip = np.array([0, CHIN_TIP[1], z(CHIN_TIP[0])])
    for k in range(len(ring) - 1):
        for side in (1, -1):
            mesh.add([ring[k] * (side, 1, 1), ring[k + 1] * (side, 1, 1), tip], [flat[k] + corner, flat[k + 1] + corner, np.mean([flat[k], flat[k + 1]], axis=0) + corner - (1.5, 0)],
                     outward=(0, -0.3, -1), island="jaw", attrs=[attrs[k], attrs[k + 1], attrs[k]], mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.322, z(0.335)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(2.36)), z(2.36)))
    model.bone("anal_fin", "rear", (0, float(bot(2.28)), z(2.28)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.2), island="mouth")
        elif i == GILL_RING:                    # the step under the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 6 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # The blunt front of the snout, above the mouth.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 4)] + corner + (1 + 3 * (j in (0, 7)), 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], min(j, 4), 0, loft.girth[0][min(j, 4)]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.07), (FIRST_TAIL, tail, 0.035), (FIRST_CAUDAL, caudal, 0.03)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap"), outward=(0, 0, 1), island="cap")

    chin = chin_loft()
    chin_corner = np.array(LAYOUT["jaw"]) + 2 - np.min([flat.min(axis=0) for _, flat, _ in chin], axis=0)
    add_chin(jaw, chin, chin_corner, patch("mouth"))

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    before = CORNER_RING + 1
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((before, 3), (before + 1, 3), (before + 1, 4), (before, 4))])
    if normal[0] < 0:
        normal = -normal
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.008) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.012) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), tolerance=0.0095)
    # The organ makes the outline of this fish, so it stays from afar, only with fewer rings. With four sides
    # instead of six it would face the light quite differently.
    model.far["jaw"] = Mesh()
    add_chin(model.far["jaw"], chin_loft(stations=[CHIN[0], CHIN[2], CHIN[4]]), chin_corner)
    return model, parts




# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at less than half. So that this dark fish does not become a
# black hole, the flanks are painted about twice as light as they are to appear, in blackish brown with a hint of violet,
# and only the back is nearly as dark as the living animal.

# Colours round the girth, from the middle of the back (0) to the middle of the belly (1).
TRUNK = ([0.00, 0.10, 0.20, 0.30, 0.42, 0.55, 0.70, 0.84, 0.93, 1.00],
         [(42, 38, 36), (46, 40, 38), (54, 47, 45), (70, 61, 59), (94, 82, 77), (107, 94, 89), (123, 110, 104), (142, 130, 125), (144, 133, 128), (139, 128, 122)])
HIND = (86, 74, 71)     # the darker hind end, from the first band to the tail
CREAM = (238, 226, 214)
SCALE = (4.0, 4.0)      # texels: very small scales
LATERAL = [(0.95, 0.553), (1.20, 0.550), (1.90, 0.541), (2.60, 0.516), (3.05, 0.510)]
# The two cross bands: middle line (d, y) and half width, from the back to the belly.
BAND_1 = [(2.098, 0.860, 0.018), (2.078, 0.780, 0.034), (2.036, 0.670, 0.044), (1.990, 0.520, 0.052), (1.958, 0.380, 0.052), (1.940, 0.180, 0.046)]
BAND_2 = [(2.292, 0.750, 0.014), (2.318, 0.680, 0.022), (2.324, 0.590, 0.028), (2.304, 0.500, 0.031), (2.268, 0.420, 0.027), (2.200, 0.325, 0.017)]


def band(d, y, line):
    """Position across a band: 0 in its middle, 1 at its edge, along with the height range it covers."""
    line = sorted((y0, d0, w) for d0, y0, w in line)
    heights, middles, widths = zip(*line)
    away = np.abs(d - np.interp(y, heights, middles)) / np.interp(y, heights, widths)
    return np.where((y < heights[0]) | (y > heights[-1]), 9.0, away)


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Tiny scales, staggered: each has nearly one tone and a slightly darker rear edge.
    row = np.floor((ys + 0.5) / SCALE[1])
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, (ys + 0.5) / SCALE[1] - row
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    whole = lambda values: np.where(mask[mid_y, mid_x], values[mid_y, mid_x], values)

    colour = ramp(t, *TRUNK)
    # behind the first band the fish is darker all the way down
    hind = step(1.92, 2.02, d + 0.25 * (y - 0.52))
    colour = mix(colour, np.asarray(HIND) * np.interp(t, [0, 0.12, 0.3, 0.6, 1], [0.62, 0.68, 0.90, 1.04, 1.18])[..., None], 0.80 * hind)
    # large soft clouds of warm and cool brown keep the flank from being one flat tone
    cloud = noise(d * 3.2, t * 5, 9)
    colour = mix(colour, (106, 85, 78), 0.35 * step(0.50, 0.85, cloud) * step(0.18, 0.40, t) * step(0.85, 0.65, t))
    colour = mix(colour, (99, 83, 81), 0.24 * step(0.50, 0.15, cloud) * step(0.95, 0.70, t) * step(0.10, 0.30, t))
    # a dull silver sheen on the lower front flank, breaking up into single scales
    glint = step(0.52, 0.72, t) * step(0.98, 0.88, t) * step(0.98, 1.15, d) * step(1.95, 1.60, d)
    colour = mix(colour, (175, 165, 161), glint * 0.50 * step(0.45, 0.95, 0.5 * chance + 0.5 * noise(d * 9, y * 9, 14)))

    scaled = step(GILL_RING + 1.0, GILL_RING + 1.3, ring) * step(0.99, 0.94, t)
    rim = (cx > 1 - 1.01 / SCALE[0]) & (np.abs(cy - 0.5) < 0.30)
    colour *= (1 + scaled * (0.02 - 0.11 * rim + 0.09 * (chance - 0.5)))[..., None]
    # the lateral line: a fine row of paler pores
    line = np.interp(d, *zip(*LATERAL))
    colour = mix(colour, (167, 154, 148), 0.32 * (np.abs(y - line) < 0.5 / DENSITY + 0.0002) * (xs % 4 < 2) * (d > 0.95) * (d < 3.0))

    # The bands follow whole scales, so their edges are a little ragged.
    ragged = 0.22 * (chance - 0.5)
    dark = np.minimum(band(d, y, BAND_1), band(d, y, BAND_2))
    colour *= (1 - 0.20 * step(2.6, 1.3, dark))[..., None]      # what lies next to them is the darkest
    for points, strength in ((BAND_1, 1.0), (BAND_2, 0.92)):
        across = 0.6 * band(d, y, points) + 0.4 * whole(band(d, y, points)) + ragged
        shade = np.interp(t, [0, 0.12, 0.3, 0.8, 1], [0.80, 0.86, 0.95, 1.0, 1.0])[..., None]
        colour = mix(colour, (178, 156, 150), 0.75 * (across < 1.14) * (across >= 0.92))
        colour = mix(colour, np.asarray(CREAM) * shade * (1 - 0.05 * rim)[..., None], strength * (across < 0.92))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.16, 0.30, 0.50, 0.74, 0.88, 1.0], [0.92, 1.0, 1.10, 1.04, 1.0, 1.02, 1.0, 0.94])[..., None]
    # the stalk is round: a light streak along its upper side
    stalk = step(2.55, 2.75, d)
    colour *= (1 + stalk * np.interp(t, [0, 0.16, 0.34, 0.55, 0.80, 1.0], [-0.05, 0.05, 0.16, 0.06, -0.08, -0.12]))[..., None]

    # a dusky line where each long fin stands on the body
    colour *= (1 - 0.22 * (t < 0.035) * (d > 2.12) * (d < 2.68) - 0.22 * (t > 0.965) * (d > 1.95) * (d < 2.70))[..., None]

    # The scales run out over the base of the tail fin and end ragged.
    into = step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 1.0, ring)
    colour = mix(colour, CAUDAL_CORE, 0.85 * into)
    SKIN_CUT[:] = (into > 0.45 + 0.50 * paintkit.cell_random(np.floor(y * 40), 0, 24)) & mask

    # Behind the gill opening the scales begin late: a patch of bare, golden brown skin with a frayed edge.
    shoulder = ring > GILL_RING
    fray = 0.05 * (paintkit.cell_random(np.floor(ys / 2), 0, 31) - 0.5) + 0.07 * (chance - 0.5)
    reach = np.interp(y, [0.36, 0.44, 0.56, 0.64, 0.70], [0.99, 1.09, 1.09, 1.03, 0.90]) + fray
    golden = shoulder & (d < reach) & (y > 0.40) & (y < 0.71)
    gold = ramp(y, [0.40, 0.50, 0.60, 0.70], [(136, 108, 96), (150, 114, 78), (126, 94, 62), (68, 59, 54)])
    colour = np.where(golden[..., None], gold * (1 + 0.16 * (noise(d * 30, y * 22, 8) - 0.5) - 0.12 * (d > reach - 0.02))[..., None], colour)
    # the pinkish root of the pectoral fin
    root = np.hypot((d - 1.03) / 1.2, y - 0.375) / 0.058
    colour = mix(colour, (148, 125, 118), 0.70 * step(1.25, 0.75, root) * shoulder)
    # shadow under the edge of the gill cover
    colour *= (1 - 0.26 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * shoulder * (k > 1.8) * (k < 6.2))[..., None]

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_CORE = (87, 74, 69)
PREOPERCLE = [(0.735, 0.600), (0.752, 0.520), (0.742, 0.430), (0.700, 0.360), (0.630, 0.318)]  # its edge, seen only faintly through the skin


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Bare skin without scales: warm brown on the snout, violet on the gill cover. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 26, by * 26, 2)
    snout = ramp(t, [0.0, 0.14, 0.30, 0.55, 0.80, 1.0], [(66, 59, 55), (78, 64, 58), (108, 87, 75), (142, 114, 98), (156, 128, 116), (148, 124, 118)])
    cheek = ramp(t, [0.0, 0.14, 0.30, 0.55, 0.80, 1.0], [(48, 42, 40), (55, 47, 45), (76, 66, 64), (104, 89, 86), (137, 121, 116), (142, 130, 125)])
    head = mix(snout, cheek, step(0.46, 0.74, d + 0.10 * (fleck - 0.5)))
    head *= (1 + 0.10 * (fleck - 0.5))[..., None]

    # gill cover and cheek bulge a little under the skin
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    inside = (y > 0.318) & (y < 0.600)
    head *= (1 - 0.13 * inside * step(0.030, 0.004, line) * (d > edge_d) + 0.08 * inside * step(0.045, 0.012, line) * (d < edge_d))[..., None]
    bulge = np.hypot((d - 0.83) / 0.075, (y - 0.47) / 0.12)
    head *= (1 + 0.13 * step(1.0, 0.2, bulge))[..., None]
    # folds of the gill membrane under the throat
    head *= (1 - 0.10 * (t > 0.84) * (t < 0.985) * (d > 0.42) * (d < 0.84) * ((t * 24 + d * 3) % 1 < 0.34))[..., None]
    # the edge of the gill cover: a paler rim, then a thin dark line
    head = mix(head, (150, 116, 108), 0.40 * step(GILL_RING - 0.17, GILL_RING - 0.10, ring) * step(2.0, 3.2, k) * step(6.8, 5.8, k))
    head = mix(head, (44, 36, 34), 0.65 * (ring > GILL_RING - 0.055) * (k > 1.6) * step(6.6, 5.6, k))

    # two small nostrils on each side between snout and eye
    for nd, ny in ((0.388, 0.456), (0.432, 0.443)):
        away = np.hypot(d - nd, y - ny)
        head = mix(head, (164, 136, 116), 0.30 * (away < 0.0155))
        head = mix(head, (42, 35, 32), 0.85 * (away < 0.0085))
    # the pale lip and the dark slit of the mouth
    head = mix(head, (170, 134, 118), 0.45 * step(MOUTH_CORNER + 0.03, MOUTH_CORNER - 0.03, d) * step(0.392, 0.366, y) * (k < WIDEST + 0.1))
    head = mix(head, (51, 41, 37), 0.80 * (d < MOUTH_CORNER + 0.012) * (np.abs(y - mouth(d)) < 0.006) * (k < WIDEST + 0.1))
    # the eye lies under the skin, in a soft dusky ring
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (70, 61, 59), 0.50 * step(1.45, 1.05, socket))
    return head


def paint_jaw(attrs):
    """The chin and its finger: velvety brown skin, darker towards the blunt tip."""
    s, share = attrs[..., 0], attrs[..., 1]
    along = (s - 0.030) / 0.41       # 0 at the corner of the mouth, 1 at the tip
    colour = ramp(along, [0.0, 0.25, 0.55, 0.85, 1.0], [(148, 120, 106), (136, 106, 94), (120, 91, 82), (106, 80, 73), (94, 71, 68)])
    colour *= np.interp(share, [0.0, 0.25, 0.5, 0.8, 1.0], [0.68, 0.86, 1.02, 1.06, 1.10])[..., None]  # round, against the light from above
    colour *= (1 + 0.09 * (noise(s * 34, share * 4, 6) - 0.5) - 0.05 * ((s * 24) % 1 < 0.25) * (along > 0.35))[..., None]
    return mix(colour, (96, 66, 62), 0.55 * (share < 0.30) * (along < 0.30))


def paint_eye(attrs):
    """A small bluish eye under clear skin: grey-violet iris with a light ring round the small pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(98, 98, 124), (82, 86, 112), (58, 62, 86)])
    colour = np.where((radius < 0.66)[..., None], (126, 132, 158), colour)
    colour = np.where((radius < 0.46)[..., None], (18, 22, 46), colour)
    colour = np.where((radius > 0.86)[..., None], (70, 58, 70), colour)
    colour = np.where((np.maximum(np.abs(a + 0.013), np.abs(b - 0.013)) < 0.0062)[..., None], (232, 238, 250), colour)
    return colour, radius <= 1.06


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


AMBER = [(116, 84, 60), (150, 108, 60), (184, 138, 70), (226, 194, 112)]     # from the base of a fin to its edge
RAY = (98, 68, 48)


def sheet(m, tones, strength=0.5, dark=None, branch=0.62, seed=7, ray=RAY):
    """A brown fin that shines through like amber and gets yellowish at its edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], tones)
    if dark is not None:
        colour = mix(colour, (104, 74, 58), dark)
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, seed) - 0.5) - 0.18 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.0042, strength, branch)
    keep = m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))
    return colour, keep


def paint_dorsal(m):
    return sheet(m, AMBER, 0.45, branch=1.0, dark=0.55 * step(0.45, 0.10, m.position) * step(1.0, 0.75, m.along))


def paint_anal(m):
    return sheet(m, AMBER, 0.45, branch=1.0, dark=0.60 * step(0.50, 0.12, m.position) * step(1.0, 0.75, m.along), seed=8)


def paint_pelvic(m):
    return sheet(m, [(56, 47, 46), (58, 48, 44), (64, 53, 46), (86, 74, 58)], seed=9, ray=(48, 39, 38))


def paint_pectoral(m):
    colour, keep = sheet(m, [(116, 88, 74), (122, 92, 66), (144, 110, 70), (200, 170, 112)], seed=10)
    return mix(colour, (74, 54, 46), 0.65 * (m.position < 0.09)), keep


def paint_caudal(m):
    """Scales run far out on both lobes as a dark core; the hollow inner edge and the tips are yellowish."""
    outer = np.abs(m.position - 0.5) * 2
    edge = np.maximum(step(0.66, 0.40, outer), 0.45 * step(0.90, 1.0, outer))
    core = step(0.92, 0.72, m.along + 0.10 * (noise(m.position * 40, m.along * 8, 12) - 0.5)) * (1 - edge)
    colour = mix(np.broadcast_to(np.array((186, 152, 86.0)), (*m.along.shape, 3)), CAUDAL_CORE, np.maximum(core, step(0.40, 0.10, m.along)))
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, RAY, 0.0042, 0.32, branch=0.75)
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (114, 88, 79)), ("gills", (74, 60, 55)), ("cap", CAUDAL_CORE), ("crease", (49, 41, 38)), ("throat", (112, 98, 93))):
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
# Animations. The electric sense works best with a straight body, so the trunk is held stiff: the long fins
# undulate and the thin stalk beats. The finger on the chin is never still.

def animations():
    clips = {}
    sine = animkit.sine

    def undulate(clip, cycles, roll, turn):
        """A flat fin can only tilt, so rolling and turning out of step stand in for a wave along it."""
        for bone, sign, lag in (("dorsal_fin_2", 1, 40), ("anal_fin", -1, 75)):
            clip.rotate(bone, lambda phase, s=sign, l=lag: (0, turn * sine(phase, cycles, l + 90), s * roll * sine(phase, cycles, l)))

    def feel(clip, cycles, down, side, rest=0.0):
        """The organ gropes up and down and to the sides, in a figure that is not quite regular."""
        clip.rotate("jaw", lambda phase: (rest + down * (0.75 * sine(phase, cycles, 0) + 0.25 * sine(phase, 2 * cycles, 70)), side * (0.8 * sine(phase, cycles, 110) + 0.2 * sine(phase, 3 * cycles, 20)), 0))

    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("rear", 0.9, 0), ("tail", 3.5, 70), ("caudal_fin", 6.0, 140)], cycles=3)
    undulate(idle, 3, 5.0, 1.5)
    feel(idle, 1, 9.0, 9.0, rest=2.0)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * sine(phase, 3, l + 80), s * (-4 + 13 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The clip holds four of them, so that the organ can swing slowly.
    swim = animkit.Clip(2.0, 56)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 1.8, 40), ("tail", 9.0, 95), ("caudal_fin", 13.0, 155)], cycles=4)
    undulate(swim, 4, 7.0, 2.0)
    feel(swim, 1, 6.0, 6.0)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 5 * sine(phase, 2, l)), s * 4 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 4, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, now with the whole hind body; the organ is held straight ahead.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -2.0, 0), ("rear", 6.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-10, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    dart.hold("jaw", "rotation", (-6, 0, 0))
    dart.hold("dorsal_fin_2", "position", (0, -0.075, 0.03))
    dart.hold("anal_fin", "position", (0, 0.055, 0.03))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.34 + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 8 * max(0.0, sine(phase, 2, 40)), 12 * curl(phase), 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (22 + 6 * max(0.0, curl(phase))), 0))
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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
