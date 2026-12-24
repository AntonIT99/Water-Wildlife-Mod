"""Flying gurnard (Dactylopterus volitans): model, texture and animations.

    python tools/species/flying_gurnard.py            writes the three asset files
    python tools/species/flying_gurnard.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
tips of the tail fin. Lengths below are `d`, units behind the snout; heights are `y` above the ground, on which
the tips of its pelvic fins stand. Proportions are measured on photographs: middle of the eye at 11 % of the
total length, edge of the gill cover at 24 %, tail fin from 82 %, body 16 % wide and nearly as high, spread wings
57 % long and together 1.3 times as wide as the fish is long.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "flying_gurnard"
WIDTH, HEIGHT = 256, 256
DENSITY = 48        # texels per unit: a texel is about 1.3 mm of fish
EYE_DENSITY = 80
LENGTH = 4.8
RAISE = 0.05        # it stands on its pelvic fins: this much is added to all heights below


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.10, 0.860, 0.120, 0.375),
    (1.60, 0.855, 0.120, 0.375),
    (2.05, 0.825, 0.135, 0.345),
    (2.45, 0.785, 0.165, 0.295),
    (2.95, 0.725, 0.245, 0.215),
    (3.40, 0.665, 0.340, 0.138),
    (3.93, 0.610, 0.425, 0.070),
    (4.30, 0.605, 0.430, 0.050),
])
JOINTS = (2.45, 3.40, 3.93)         # body | rear | tail | caudal fin
AXIS = 0.517 + RAISE                # height of the middle of the tail
# Cross-sections of the trunk, almost square: for the seven points between the middle of the back and the middle
# of the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.44, 0.012), (0.83, 0.070), (0.975, 0.245), (1.00, 0.48), (0.965, 0.72), (0.78, 0.925), (0.42, 0.995)]
TAIL_SHAPE = [(0.44, 0.025), (0.82, 0.110), (0.98, 0.290), (1.00, 0.50), (0.94, 0.71), (0.74, 0.890), (0.40, 0.980)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the blunt snout on the plane of symmetry. Point 2 is the edge of the skull, higher than the hollow between the eyes.
HEAD = [
    [(0.170, 0.000, 0.710), (0.110, 0.000, 0.660), (0.075, 0.000, 0.590), (0.060, 0.000, 0.520), (0.040, 0.000, 0.440),
     (0.006, 0.000, 0.365), (0.000, 0.000, 0.320), (0.050, 0.000, 0.328), (0.100, 0.000, 0.332)],
    [(0.205, 0.000, 0.730), (0.175, 0.105, 0.735), (0.165, 0.205, 0.710), (0.125, 0.240, 0.600), (0.105, 0.238, 0.480),
     (0.060, 0.180, 0.370), (0.040, 0.150, 0.310), (0.085, 0.075, 0.325), (0.130, 0.000, 0.330)],
    [(0.330, 0.000, 0.778), (0.330, 0.130, 0.796), (0.325, 0.262, 0.792), (0.310, 0.300, 0.630), (0.300, 0.304, 0.470),
     (0.290, 0.282, 0.345), (0.290, 0.248, 0.262), (0.300, 0.120, 0.275), (0.310, 0.000, 0.280)],
    # behind the corner of the mouth, in front of the eye: the last points are the throat
    [(0.440, 0.000, 0.795), (0.440, 0.145, 0.820), (0.435, 0.292, 0.830), (0.425, 0.320, 0.650), (0.415, 0.328, 0.470),
     (0.400, 0.315, 0.310), (0.385, 0.275, 0.190), (0.360, 0.145, 0.135), (0.345, 0.000, 0.125)],
    [(0.720, 0.000, 0.822), (0.720, 0.155, 0.842), (0.715, 0.310, 0.846), (0.710, 0.348, 0.655), (0.705, 0.358, 0.465),
     (0.695, 0.350, 0.285), (0.680, 0.300, 0.160), (0.660, 0.160, 0.122), (0.650, 0.000, 0.120)],
    # edge of the gill cover
    [(1.120, 0.000, 0.858), (1.120, 0.170, 0.862), (1.110, 0.330, 0.826), (1.130, 0.383, 0.665), (1.170, 0.396, 0.480),
     (1.120, 0.388, 0.285), (1.040, 0.322, 0.155), (0.970, 0.170, 0.122), (0.930, 0.000, 0.120)],
]
STEP = (0.0, 0.0, 0.0, 0.016, 0.028, 0.028, 0.018, 0.0, 0.0)  # how far the gill cover stands out from the shoulder; the nape is one shield


def top(d):
    return OUTLINE("top", d) + RAISE


def bot(d):
    return OUTLINE("bot", d) + RAISE


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y + RAISE, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.06, 0.10, 0.14, 0.17, 0.18, 0.17, 0.14, 0.10, 0.06)
    return [
        *head,
        shoulder,
        section([1.62, 1.62, 1.62, 1.64, 1.66, 1.64, 1.60, 1.56, 1.54], BODY_SHAPE),
        section(2.05, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.95, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 9, 11, 12
EYE = dict(d=0.565, y=0.575 + RAISE, radius=0.150)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "wing": (2, 84), "caudal": (208, 2), "dorsal_1": (150, 84), "dorsal_2": (150, 118), "anal": (150, 148),
          "feeler": (150, 170), "pelvic": (204, 170), "jaw": (226, 84), "eye": (222, 116), "spine": (204, 200), "mouth": (204, 214), "gills": (214, 214)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


WING_RAYS = 22
# Angles of the first and last ray of the spread wing, forwards from straight out.
FAN = (28, -84)
MIDDLE = sum(FAN) / 2
REACH = ([0.0, 0.07, 0.18, 0.32, 0.50, 0.68, 0.84, 0.95, 1.0], [1.55, 2.00, 2.42, 2.68, 2.75, 2.66, 2.46, 2.24, 1.95])
FREE_SPINES = 2     # of the first dorsal fin, on the nape


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def upright(bases, lengths, degrees):
        return [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, np.radians(degrees))]
    dorsal_1 = upright([1.36, 1.52, 1.76, 1.90, 2.04, 2.18, 2.32], [0.56, 0.36, 0.36, 0.38, 0.34, 0.27, 0.18], [14, 24, 26, 32, 38, 44, 50])
    dorsal_2 = upright(np.linspace(2.54, 3.44, 8), [0.36, 0.42, 0.42, 0.40, 0.37, 0.33, 0.29, 0.24], np.linspace(28, 50, 8))
    bases = np.linspace(2.66, 3.40, 6)
    anal = [((b, float(bot(b))), (b + 0.20, float(bot(b)) - h)) for b, h in zip(bases, [0.17, 0.22, 0.23, 0.22, 0.20, 0.16])]

    # Tail fin: slightly forked.
    half = along_contour([(LENGTH - 0.17, 0.0), (LENGTH - 0.14, 0.14), (LENGTH - 0.07, 0.28), (LENGTH - 0.02, 0.37), (LENGTH - 0.01, 0.41)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.95, AXIS + 0.078 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs outwards, q forwards.
    share = np.linspace(0, 1, WING_RAYS)
    turn = np.radians(np.interp(share, [0, 1], FAN))
    wing = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.10, -0.10, WING_RAYS), turn, np.interp(share, *REACH))]
    # The front part of the pectoral: a few rays with free, bent tips.
    turn = np.radians(np.linspace(22, -26, 6))
    feeler = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.05, -0.05, 6), turn, [0.80, 0.86, 0.86, 0.82, 0.76, 0.66])]
    tips = [(0.72, 0.11), (0.84, 0.07), (0.86, 0.01), (0.76, -0.05), (0.60, -0.09)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.045, -0.045, 5), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4, 6], embed=0.05),
        "dorsal_2": Fin(dorsal_2, [0, 3, 7], embed=0.05),
        "anal": Fin(anal[::-1], [0, 2, 5], embed=0.05, pad=0.02),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12], embed=0.08),
        "wing": Fin(wing, [0, 3, 6, 9, 12, 15, 18, 21], embed=0.09, pad=0.03),
        "feeler": Fin(feeler, [0, 2, 5], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The spread wing is a shallow cone about its base, a little domed and pleated like a fan.
WING_ORIGIN = np.array([0.355, 0.385 + RAISE, z(1.300)])
RISE = (-6, 11)  # degrees, of the first and the last ray: the front edge stays below the eye
DOME = 0.13     # height of the arch between base and margin
PLEAT = 0.014   # of every other fold, per unit from the base
FEELER_ORIGIN = np.array([0.365, 0.300 + RAISE, z(1.225)])
FEELER_YAW = 38     # degrees forwards from straight out
PELVIC_ORIGIN = np.array([0.215, 0.140 + RAISE, z(1.260)])
PELVIC_ALONG = unit([0.52, -0.165, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.62, -0.2]), PELVIC_ALONG))

# The lower jaw, small and short. Ring 0 is again the profile on the plane of symmetry. Points: edge of the lip, its
# lower side, side of the chin, middle of the chin.
JAW = [
    [(0.030, 0.000, 0.312), (0.020, 0.000, 0.270), (0.055, 0.000, 0.225), (0.095, 0.000, 0.195)],
    [(0.060, 0.140, 0.302), (0.050, 0.142, 0.252), (0.090, 0.110, 0.195), (0.120, 0.000, 0.175)],
    [(0.300, 0.246, 0.262), (0.300, 0.250, 0.205), (0.320, 0.170, 0.142), (0.330, 0.000, 0.128)],
    [(0.420, 0.262, 0.185), (0.420, 0.262, 0.178), (0.400, 0.160, 0.128), (0.390, 0.000, 0.118)],
]
JAW_PIVOT = np.array([0.0, 0.190 + RAISE, z(0.390)])

# Bony spines of the armour as three-sided spikes: three corners of the foot and the tip, as (d, x, y).
SPIKES = {
    "nape": [(1.46, 0.362, 0.775), (1.20, 0.300, 0.838), (1.46, 0.235, 0.845), (2.08, 0.320, 0.858)],
    "cheek": [(0.86, 0.352, 0.300), (0.84, 0.345, 0.205), (0.90, 0.270, 0.140), (1.50, 0.440, 0.185)],
}
SPIKE_SPAN = 0.72


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.52, 0))
    body = model.bone("body", "root", (0, 0.52, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.36), z(1.36)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.54), z(2.54)))
    model.bone("anal_fin", "rear", (0, bot(2.66), z(2.66)))
    # A wing hangs on two bones: `wing` turns its middle ray straight out, so that `pectoral` can close
    # it like a fan by scaling it along Z before it swings it back.
    for name, parent, origin in (("pectoral", "body", WING_ORIGIN), ("wing", "pectoral", WING_ORIGIN), ("feelers", "body", FEELER_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN)):
        for side, sign in (("left", -1), ("right", 1)):
            model.bone(f"{name}_{side}", parent if parent == "body" else f"{parent}_{side}", origin * (sign, 1, 1))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:
            continue                    # the palate, below
        if i == GILL_RING:              # the edge of the gill cover
            if 1 < k < 7:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    def across(mesh, a, b, outward):
        """A plain face of the inside of the mouth from side to side."""
        left = np.array([-1, 1, 1])
        corners = [a, b, b * left, a * left] if abs(a[0]) > 1e-6 else [a, b, b * left]
        mesh.add(corners, patch("mouth", len(corners)), outward=outward, island="mouth")
    edge = [ring[LIP] for ring in loft.rings[:MOUTH_RINGS + 1]]
    for a, b in zip(edge, edge[1:]):
        across(body, a, b, (0, -1, 0))
    across(body, edge[-1], loft.rings[MOUTH_RINGS][LIP + 1], (0, 0, -1))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y + RAISE, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=0)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        inside = (0, float(np.mean([ring[0][2] for ring in JAW[i:i + 2]])) + RAISE, float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
        jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in zip(chin.rings, chin.rings[1:]):
        across(jaw, a[0], b[0], (0, 1, 0))

    # Eyes: large eight-sided domes, looking sideways and a little up.
    _, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 4), (3, 4))])
    normal = normal if normal[0] > 0 else -normal
    centre = (loft.rings[3][3] + loft.rings[4][3]) / 2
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.018) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.050) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Spines of the armour.
    for name, places in SPIKES.items():
        *foot, tip = [np.array([x, y + RAISE, z(d)]) for d, x, y in places]
        core = np.mean(foot, axis=0)
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for j in range(2):
                corners = [foot[j], foot[j + 1], tip]
                u, v = np.array(LAYOUT["spine"], float) + 1
                body.add([p * flip for p in corners], [(u, v), (u, v + 6), (u + SPIKE_SPAN * DENSITY, v + 3)], inside=(core * 0.6 + tip * 0.4) * flip, island="spine",
                         attrs=[(0, 0), (0, 1), (1, 0.5)], mirrored=side < 0 or j > 0 or name != "nape")

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        left = side == "left"
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.6, 1, 0),
                               mirror=left, mirrored=left)
        add_fan(model.mesh(f"wing_{side}"), parts["wing"], "wing", wing_place, (0, 0.52, 1), left)
        add_fan(model.mesh(f"feelers_{side}"), parts["feeler"], "feeler", feeler_place, (0, 0.55, 1), left)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.030)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0095)
    for side in ("right", "left"):
        far = model.far[f"wing_{side}"] = Mesh()
        add_fan(far, parts["wing"], "wing", wing_place, (0, 0.52, 1), side == "left", columns=(0, 6, 12, 18, 21), borrowed=True)
        far = model.far[f"feelers_{side}"] = Mesh()
        add_fan(far, parts["feeler"], "feeler", feeler_place, (0, 1), side == "left", columns=(0, 5), borrowed=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_fan(mesh, fin, island, place, levels, left, columns=None, borrowed=False):
    """A fin of several strips from base to margin, so that it can be arched. `place` puts a point of it in space."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    columns = columns or fin.columns
    for a, b in zip(columns, columns[1:]):
        for low, high in zip(levels, levels[1:]):
            corners = [(ray, level, fin.inner[ray] * (1 - level) + fin.outer[ray] * level) for ray, level in ((a, low), (b, low), (b, high), (a, high))]
            mesh.add([place(fin, *c) * flip for c in corners], [fin.pixel(pq, DENSITY, LAYOUT[island]) for _, _, pq in corners],
                     outward=(0, 1, 0), island=island, attrs=[tuple(pq) for _, _, pq in corners], mirrored=left or borrowed)


def wing_place(fin, ray, level, pq):
    """Every ray keeps its direction seen from above and rises the more, the further back it points."""
    away = np.hypot(pq[0], pq[1] - fin.rays[ray, 0][1]) * (1 if pq[0] > 0 else -1)
    rise = np.radians(np.interp(ray, [0, len(fin.rays) - 1], RISE))
    fold = PLEAT * away * (1 if ray // 3 % 2 else -1)
    return WING_ORIGIN + np.array([pq[0] * np.cos(rise), away * np.sin(rise) + DOME * np.sin(np.pi * level) + fold, -pq[1] * np.cos(rise)])


def feeler_place(fin, ray, level, pq):
    """It slopes down to the ground, its tips bent down more steeply."""
    yaw = np.radians(FEELER_YAW)
    out, ahead = pq[0] * np.cos(yaw) - pq[1] * np.sin(yaw), pq[0] * np.sin(yaw) + pq[1] * np.cos(yaw)
    return FEELER_ORIGIN + np.array([out * 0.95, -0.335 * max(0.0, level) ** 1.5, -ahead * 0.95])


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.22, 0.40, 0.54, 0.66, 0.76, 0.86, 1.00],
                 [(148, 122, 96), (158, 126, 98), (190, 144, 112), (212, 152, 118), (228, 168, 138), (240, 206, 184), (248, 234, 218), (248, 238, 226)])
DARK = (84, 58, 48)
SPOT = (184, 222, 224)
WHITE = (246, 238, 222)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.018):
    """Strength 0..1 of a line."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def dots(u, v, radius, seed, share=1.0, wander=0.5):
    """Round spots, one in most cells of a staggered grid: their mask. `u` and `v` count cells, `radius` is given in cells."""
    row = np.floor(v)
    u = u + 0.5 * (row % 2)
    column = np.floor(u)
    du = u - column - 0.5 - wander * (paintkit.cell_random(column, row, seed) - 0.5)
    dv = v - row - 0.5 - wander * (paintkit.cell_random(column, row, seed + 1) - 0.5)
    size = radius * (0.78 + 0.44 * paintkit.cell_random(column, row, seed + 2))
    return (np.hypot(du, dv) < size) & (paintkit.cell_random(column, row, seed + 3) < share)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + LENGTH / 2, y - RAISE
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Ground: greyish brown above, reddish low on the flank, whitish below.
    colour = ramp(np.clip(t + 0.07 * (noise(d * 3.0, t * 4, 2) - 0.5) * step(0.2, 0.5, t), 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, (196, 104, 76), 0.42 * step(0.50, 0.68, noise(d * 3.2, arc * 4.5, 3)) * step(0.74, 0.60, t))
    colour = mix(colour, (190, 172, 138), 0.40 * step(0.52, 0.70, noise(d * 3.6 + 5, arc * 5, 4)) * step(0.62, 0.45, t))

    # Dark saddles across the back that break up on the flanks.
    for at, half in ((1.52, 0.13), (2.22, 0.17), (2.86, 0.13), (3.42, 0.11)):
        edge = np.abs(d - at + 0.16 * (noise(arc * 4, 0 * d + at, 5) - 0.5)) / half
        colour = mix(colour, DARK, 0.62 * step(1.15, 0.80, edge) * step(0.56, 0.40, t + 0.16 * (noise(d * 8, arc * 8, 6) - 0.5)))
    colour = mix(colour, DARK, 0.42 * step(0.62, 0.68, noise(d * 7.5, arc * 8, 7)) * step(0.62, 0.52, t))

    # Hard, keeled scales in long rows.
    row = ys % 3
    colour *= (1 + step(0.78, 0.66, t) * (d > 1.20) * (0.035 - 0.105 * (row == 2) - 0.05 * ((xs + 2 * (ys // 3)) % 4 == 0)))[..., None]

    # Form, painted softly and the same on both sides.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0], [0.97, 1.00, 1.04, 1.04, 1.03, 1.02, 1.0, 1.0])[..., None]

    # The groove of the dorsal fins, behind the shield.
    colour *= (1 - 0.26 * (arc < 0.035) * (d > 1.60) * (d < 3.55))[..., None]
    # Shadow under the gill cover, and the fleshy base of the wing.
    colour *= (1 - 0.34 * step(0.35, 0.02, ring - (GILL_RING + 1)) * step(2.2, 2.9, k) * step(6.6, 6.0, k) * (ring > GILL_RING))[..., None]
    colour = mix(colour, (222, 176, 156), 0.80 * step(1.0, 0.6, np.hypot((d - 1.34) / 0.15, (y - 0.375) / 0.12)))
    # The tail stalk turns reddish.
    colour = mix(colour, (186, 96, 70), 0.55 * step(3.55, 3.90, d + 0.12 * (noise(d * 9, t * 9, 8) - 0.5)))

    head = paint_head(x, y, d, k, ring, arc)
    colour = mix(colour, head, (ring <= GILL_RING) * (1 - step(0.95, 1.12, d + 0.10 * (noise(d * 6, x * 6, 9) - 0.5)) * step(2.9, 2.2, k)))

    # The bony shield of the nape: a paler plate whose hind edge is notched in the middle and runs out into the spines.
    rim = [(1.32, 0.0), (1.46, 0.10), (1.44, 0.20), (1.52, 0.29)]
    on_back = step(2.4, 2.1, k)
    colour = mix(colour, (188, 160, 128), 0.32 * on_back * step(0.80, 0.95, d) * step(0.03, -0.02, d - np.interp(x, [p[1] for p in rim], [p[0] for p in rim])))
    colour *= (1 - 0.36 * on_back * line(d - 0.012, x, rim, 0.010))[..., None]

    # Whitish blue spots all over the back and flanks.
    spots = dots(d / 0.160, arc / 0.140, 0.200, 11, 0.86, 0.75) * (t < 0.62) * (d > 0.60) * (d < 3.95) * ((ring > GILL_RING) | (k < 2.3))
    return mix(colour, SPOT, 0.74 * spots)


def paint_head(x, y, d, k, ring, arc):
    """Brown armour, rusty red on the cheek with dark patches, whitish lips and throat."""
    crown = np.interp(d, [0.10, 0.33, 0.72, 1.12], [0.68, 0.80, 0.84, 0.85])
    fall = np.clip((crown - y) / (crown - 0.12), 0, 1)
    head = ramp(fall + 0.07 * (noise(d * 6, arc * 6, 21) - 0.5), [0.0, 0.25, 0.45, 0.62, 0.76, 0.86, 1.0],
                [(150, 122, 96), (180, 136, 106), (206, 138, 106), (218, 124, 92), (226, 126, 94), (244, 214, 196), (248, 238, 226)])
    side = step(1.9, 2.3, k)
    # dark cap between the eyes, as wide as the skull
    head = mix(head, DARK, 0.68 * step(0.17, 0.12, np.abs(d - 0.47 + 0.14 * (noise(x * 9, d * 7, 22) - 0.5))) * step(2.5, 2.1, k))
    # patches on the snout and in a row under the eye
    head = mix(head, (140, 60, 44), 0.52 * dots((d + 0.04) / 0.17, (y - 0.30) / 0.17, 0.33, 23, 0.9, 0.3) * side * step(0.82, 0.74, fall))
    head = mix(head, (214, 172, 146), 0.42 * step(0.60, 0.68, noise(d * 14, y * 14 + 3, 24)) * step(0.84, 0.76, fall))
    # the armour is rough: dark and pale grains, over the snout and crown as well
    head = mix(head, (112, 68, 52), 0.42 * step(0.20, 0.34, d) * step(0.58, 0.66, noise(d * 11, arc * 11, 27)) * step(0.70, 0.60, fall))
    head = mix(head, (212, 182, 150), 0.42 * step(0.20, 0.34, d) * step(0.62, 0.70, noise(d * 13 + 9, arc * 13, 28)) * step(0.62, 0.52, fall))
    # rays over the cheek and gill cover, its edges
    pre = [(0.86, 0.66), (0.93, 0.50), (0.93, 0.34), (0.84, 0.23)]
    head *= (1 - 0.34 * side * line(d - 0.020, y, pre, 0.008))[..., None]
    head = mix(head, (222, 170, 142), 0.46 * side * line(d + 0.012, y, pre, 0.006))
    head = mix(head, (216, 176, 152), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.07, ring) * step(2.7, 3.1, k) * step(6.4, 5.9, k))
    # shade of the socket, nostril
    socket = np.hypot(d - EYE["d"], y + RAISE - EYE["y"]) / EYE["radius"]
    head = mix(head, (92, 44, 38), 0.55 * step(1.42, 1.16, socket) * (k > 1.8))
    head = mix(head, (62, 34, 30), 0.80 * (np.maximum(np.abs(d - 0.255), np.abs(y - 0.655)) < 0.022) * (k > 1.5))
    # thick whitish lip with a dark line over it, blotched at the corner
    jaw = step(MOUTH_RINGS, MOUTH_RINGS - 0.5, ring)
    head = mix(head, (108, 48, 38), 0.50 * jaw * step(0.24, 0.10, np.abs(k - 4.95)))
    lip = mix(np.broadcast_to(np.array([244.0, 218.0, 204.0]), head.shape), (190, 96, 76), 0.65 * (noise(d * 13, 0 * d, 25) > 0.62))
    return mix(head, lip, 0.90 * jaw * step(5.15, 5.35, k))


def paint_jaw(attrs):
    """Whitish lip with a few rusty marks, pale chin."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [0.0, 0.3, 1.0, 1.4, 3.0], [(206, 142, 124), (244, 220, 206), (236, 204, 188), (240, 222, 206), (244, 232, 218)])
    return mix(colour, (182, 88, 68), 0.65 * (noise(d * 12, k * 1.5, 26) > 0.62) * step(1.9, 1.5, k))


def paint_eye(attrs):
    """Red iris in a dark ring, a thin golden line round a large pupil that shimmers blue-green, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(196, 62, 44), (172, 42, 34), (122, 34, 32)])
    colour = mix(colour, (104, 26, 28), 0.45 * (noise((angle / np.pi + 1) * 6, 0 * a, 71) > 0.55) * (radius > 0.66))
    colour = np.where((radius < 0.60)[..., None], (236, 180, 84), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 18, 26), colour)
    colour = mix(colour, (22, 104, 112), 0.75 * (radius < 0.40) * step(0.05, -0.25, b))
    colour = np.where((radius > 0.92)[..., None], (78, 36, 34), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 246, 240), colour)
    return colour, radius <= 1.10


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def banded(m, length, light=(236, 214, 178), dark=(150, 86, 64), width=0.17):
    """Rays ringed light and dark."""
    return np.where(((m.along * length / width + 0.5 * (np.round(m.position * (m.count - 1)) % 2)) % 1 < 0.5)[..., None], light, dark)


def paint_spines(m, p, q, fin):
    """First dorsal fin: two free spines, then a low fin with a brown-marked membrane."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(176, 126, 98), (208, 170, 138), (226, 198, 168)])
    colour = mix(colour, (140, 82, 62), 0.65 * step(0.52, 0.60, noise(p * 8, q * 8, 32)))
    spine = (m.ray < 0.016) & (m.along <= 1.0)
    colour = np.where(spine[..., None], banded(m, 0.4), colour)
    limit = np.interp(m.across, [0.0, 0.25, 0.6, 1.0], [0.96, 0.82, 0.72, 0.84])
    free = m.position * (m.count - 1) < FREE_SPINES
    return colour, (m.inside & ~free & (m.along <= limit)) | spine


def paint_soft(m, p, q, fin):
    """Second dorsal and anal fin: a pale membrane, deeply cut between rays ringed with brown."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(198, 148, 118), (222, 190, 158), (236, 212, 182)])
    ray = m.ray < 0.013
    colour = np.where(ray[..., None], banded(m, 0.4), colour)
    return colour, (m.inside & (m.along <= 0.72)) | (ray & (m.along <= 1))


def paint_caudal(m, p, q, fin):
    """Yellowish, with rows of reddish brown spots on the rays that make bars."""
    colour = ramp(m.along, [0.0, 0.2, 1.0], [(196, 106, 78), (218, 182, 126), (234, 210, 160)])
    colour = np.where((m.ray < 0.011)[..., None], (226, 206, 160), colour)
    bar = (m.along * 4.6 + 0.16 * np.sin(m.position * 61)) % 1
    colour = mix(colour, (166, 78, 56), 0.85 * (bar > 0.56) * (m.ray < 0.030) * (m.along > 0.08))
    colour = mix(colour, (166, 78, 56), 0.16 * (bar > 0.56) * (m.along > 0.08))
    return colour, m.inside & (m.along <= 1 - 0.07 * np.sin(np.pi * m.across))


def paint_wing(m, p, q, fin):
    """The wing, front to rear: olive with pale dots that turn blue towards the margin; dark blue streaks near the
    base; behind them large dark spots; the hind part full of whitish dots. All along the outside a brilliant blue margin."""
    at = m.position
    reach = np.interp(at, *REACH)
    r = m.along * reach
    colour = ramp(at, [0.0, 0.35, 0.60, 0.82, 1.0], [(128, 118, 84), (114, 112, 78), (122, 114, 78), (142, 114, 84), (148, 106, 82)])
    colour = mix(colour, (150, 140, 92), 0.40 * step(1.1, 2.4, r))
    colour = mix(colour, (226, 184, 160), step(0.30, 0.16, r))

    lane = at * (m.count - 1)
    ray = m.ray < 0.013
    colour = mix(colour, (184, 162, 112), 0.42 * ray * (r > 0.25))
    colour = mix(colour, (214, 196, 148), 0.65 * ray * (np.round(lane) % 3 == 1) * (r > 0.5))

    # Spots sit between the rays; where these come close together, on every other gap.
    inner = r < 1.15
    u = np.where(inner, lane / 2, lane)
    cell = np.floor(u)
    width = m.gap * np.where(inner, 2, 1)
    pace = 0.160
    row = np.floor(r / pace + 0.5 * (cell % 2))
    off = (r / pace + 0.5 * (cell % 2) - row - 0.5) * pace
    spot = np.hypot((u - cell - 0.5) * width, off)
    where = (cell + 0.5) * np.where(inner, 2, 1) / (m.count - 1)
    out = (row + 0.5 - 0.5 * (cell % 2)) * pace / np.interp(where, *REACH)
    size = np.interp(out, [0.1, 0.36, 0.75], [0.026, 0.045, 0.058])
    chance = paintkit.cell_random(cell, row, 43)

    dark = (where > 0.40) & (out > 0.36) & (out < 0.70 + 0.12 * chance) & (where < 0.78)
    colour = mix(colour, (36, 28, 30), 0.88 * (spot < size * np.interp(out, [0.35, 0.55, 0.80], [1.10, 1.25, 0.80]) * (0.88 + 0.24 * chance)) * dark)
    pale = ((where <= 0.36) & (out < 0.70)) | ((where > 0.62) & (out <= 0.36)) | ((where >= 0.78) & (out < 0.84))
    colour = mix(colour, WHITE, 0.84 * (spot < size * (0.72 + 0.26 * chance)) * pale * (out > 0.12))
    # between the pale dots of the hind part the ground is darker
    colour = mix(colour, (70, 48, 42), 0.42 * (spot > size * 1.35) * (where >= 0.78) * (out < 0.84))

    # The dark patch behind the base with its blue streaks.
    patch = step(0.33, 0.37, at) * step(0.60, 0.55, at) * step(0.42, 0.55, r) * step(1.24, 1.06, r + 1.0 * np.abs(at - 0.45))
    colour = mix(colour, (44, 32, 34), 0.86 * patch)
    streak = np.abs(lane - np.floor(lane) - 0.5) * m.gap < 0.017
    colour = mix(colour, (46, 72, 214), 0.92 * streak * (patch > 0.3) * (r > 0.50))

    # Blue dots inside the margin, and the margin itself.
    inside = reach - r
    blue = (out >= np.where(where <= 0.36, 0.70, 0.70 + 0.12 * chance)) & (inside > 0.10) & (at < 0.90) & ~pale
    colour = mix(colour, (84, 158, 250), 0.88 * (spot < size * (0.62 + 0.26 * chance)) * blue)
    depth = np.interp(at, [0.0, 0.05, 0.16, 0.84, 0.92], [0.0, 0.05, 0.105, 0.105, 0.0])
    scallop = 0.05 * reach * np.sin(np.pi * m.across) * np.interp(at, [0.0, 0.8, 0.9, 1.0], [0.4, 0.5, 1.6, 1.8])
    colour = np.where((inside - scallop < depth)[..., None], (30, 88, 250), colour)
    colour = np.where((inside - scallop < depth * 0.42)[..., None], (66, 148, 255), colour)
    colour = mix(colour, (150, 196, 244), 0.85 * (at < 0.03) * (m.ray < 0.030) * (r > 0.5))  # the first ray is pale
    colour = np.where(((at > 0.88) & (inside < 0.12) & (m.ray < 0.03))[..., None], WHITE, colour)
    return colour, m.inside & (inside >= scallop)


def paint_feeler(m, p, q, fin):
    """Front part of the pectoral: brown with whitish blocks across, the pale tips of the rays free."""
    colour = ramp(m.along, [0.0, 0.2, 1.0], [(222, 176, 156), (142, 94, 72), (118, 74, 58)])
    colour = np.where((~m.inside & (p > 0.12))[..., None], (142, 94, 72), colour)
    block = ((m.along * 5.2 + 0.5 * (m.cell % 2)) % 1 < 0.42) & (np.abs(m.across - 0.5) < 0.36)
    colour = mix(colour, (238, 226, 208), 0.85 * block * (m.along > 0.14))
    ray = m.ray < 0.020
    colour = np.where((ray & (p > 0.50))[..., None], (240, 222, 182), colour)
    return colour, (m.inside & (m.along <= 0.76 - 0.14 * np.sin(np.pi * m.across))) | (ray & (m.along <= 1))


def paint_pelvic(m, p, q, fin):
    """Reddish orange with brown bars and a pale edge."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(232, 196, 170), (214, 124, 82), (226, 158, 98)])
    colour = mix(colour, (126, 62, 46), 0.70 * ((m.along * 4.2 + 0.3 * noise(p * 9, q * 9, 51)) % 1 > 0.62))
    colour = mix(colour, (244, 222, 170), 0.75 * step(0.88, 0.94, m.along))
    return colour, m.inside & (m.along <= 1 - 0.09 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_soft, "anal": paint_soft, "caudal": paint_caudal, "wing": paint_wing, "feeler": paint_feeler, "pelvic": paint_pelvic}


def paint_spike(attrs):
    return ramp(attrs[..., 0], [0.0, 0.5, 0.85, 1.0], [(172, 132, 104), (184, 142, 112), (226, 200, 156), (244, 228, 188)])


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("spine", lambda mask, attrs: paint_spike(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 122, 108)), ("gills", (92, 48, 40))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = within(p, q, fin) if name == "wing" else True
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def constant(value):
    return value if callable(value) else lambda phase: value


def wings(clip, close, sweep, twist=0.0, lift=0.0, sides=("right", "left"), flat=1.0):
    """Holds the wings partly closed. `close` is the share of the fan's width that is left, `sweep` how far the middle ray
    points back from straight out, `twist` turns the front edge down and `lift` the whole wing up, all in degrees;
    `flat` presses the arch of the wing down."""
    sweep, twist, lift = constant(sweep), constant(twist), constant(lift)
    for side in sides:
        s = 1 if side == "right" else -1
        clip.hold(f"wing_{side}", "rotation", (0, s * MIDDLE, 0))
        clip.hold(f"pectoral_{side}", "scale", (1, flat, close))
        clip.rotate(f"pectoral_{side}", lambda phase, s=s: (twist(phase), s * sweep(phase), s * lift(phase)))


def animations():
    clips = {}
    sine = animkit.sine

    # Standing on its pelvic fins, wings laid back and only a little open: it breathes, and the front rays feel about and scratch the sand in turn.
    idle = animkit.Clip(4.0, 40)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * sine(phase, 1, 60)))
    wings(idle, 0.27, lambda phase: 71 + 2.0 * sine(phase, 1, 30), lambda phase: 14 + 2.0 * sine(phase, 1, 90), lambda phase: 1.5 * sine(phase, 1))
    for side, sign, late in (("right", 1, 0.0), ("left", -1, 0.5)):
        def reach(phase, l=late):
            """One stroke: lifted and swung forwards, then set down and slowly drawn back."""
            at = (phase + l) % 1.0
            return np.interp(at, [0.0, 0.12, 0.24, 1.0], [-1.0, 0.0, 1.0, -1.0]), np.interp(at, [0.0, 0.12, 0.24, 1.0], [0.0, 1.0, 0.0, 0.0])
        idle.rotate(f"feelers_{side}", lambda phase, s=sign, w=reach: (0, s * -14 * w(phase)[0], s * 14 * w(phase)[1]))
    clips["idle"] = idle

    # Cruising close above the ground, wings half open and gently waving, two beats of the tail a second.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -2.5, 0), ("rear", 7.0, 55), ("tail", 10.0, 110), ("caudal_fin", 12.0, 165)])
    wings(swim, 0.50, 48, lambda phase: 5 + 2 * sine(phase, 1, 90), lambda phase: 2.5 * sine(phase, 1))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"feelers_{side}", "rotation", (0, sign * 96, sign * 14))
        swim.hold(f"feelers_{side}", "scale", (0.9, 0.7, 0.6))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 26, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    swim.hold("root", "position", (0, 0.25, 0))
    clips["swim"] = swim

    # Alarmed: the wings fly wide open, and it glides off with them spread, the tail beating six times a second.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 12.0, 55), ("tail", 16.0, 110), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"wing_{side}", "rotation", (0, 0, 0))
        dart.hold(f"pectoral_{side}", "scale", (1, 1, 1))
        dart.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (1 + 2.0 * sine(phase, 1, 40))))
        dart.hold(f"feelers_{side}", "rotation", (0, sign * 100, sign * 16))
        dart.hold(f"feelers_{side}", "scale", (0.85, 0.6, 0.5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 32, 0))
        dart.hold(f"pelvic_{side}", "scale", (0.8, 1, 1))
    dart.hold("dorsal_fin_1", "scale", (1, 0.30, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    dart.hold("root", "position", (0, 0.25, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.12 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # the lower wing is pressed against the flank, or it would hang into the ground
    wings(flop, 0.22, 92, 75, -5, sides=("left",), flat=0.3)
    wings(flop, 0.34, lambda phase: 74 - 26 * max(0.0, curl(phase)), 55, sides=("right",))
    for side, sign in (("right", 1), ("left", -1)):
        flop.hold(f"feelers_{side}", "rotation", (0, sign * 128, 0))
        flop.hold(f"feelers_{side}", "scale", (0.5, 0.5, 0.5))
        flop.hold(f"pelvic_{side}", "rotation", (0, sign * 30, 0))
        flop.hold(f"pelvic_{side}", "scale", (0.6, 1, 1))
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
