"""Clown featherback or clown knifefish (Chitala ornata): model, texture and animations.

    python tools/species/clown_featherback.py            writes the three asset files
    python tools/species/clown_featherback.py --layout   writes a texture that shows the layout instead

A fish of 70 cm total length at real size: 16 units to the block, so 11.2 units from the snout to the end of the tail fin.
Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the edge of the anal fin
near 0. Proportions follow side views of living and freshly caught fish: head a fifth of the length, greatest depth without
the fin 24 % under the hump at a third of the length, the anal fin from 29 % on into the tiny tail fin, the feather of the
dorsal fin at the middle of the back. The body stays nearly straight; waves along the anal fin drive it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "clown_featherback"
WIDTH, HEIGHT = 512, 256
DENSITY = 46        # texels per unit: a texel is about 1.4 mm of fish
EYE_DENSITY = 88
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width. The forehead is hollow,
# then the nape rises steeply into the hump.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.98, 2.120, 0.985, 0.370),
    (1.40, 2.330, 0.870, 0.425),
    (1.85, 2.640, 0.775, 0.465),
    (2.35, 2.930, 0.695, 0.485),
    (2.95, 3.130, 0.615, 0.485),
    (3.65, 3.215, 0.565, 0.465),
    (4.12, 3.205, 0.565, 0.445),
    (4.60, 3.150, 0.590, 0.420),
    (5.15, 3.060, 0.635, 0.386),
    (5.70, 2.945, 0.700, 0.350),
    (6.90, 2.660, 0.920, 0.270),
    (8.00, 2.420, 1.160, 0.200),
    (9.10, 2.240, 1.400, 0.130),
    (10.0, 2.160, 1.590, 0.075),
    (10.6, 2.130, 1.780, 0.028),
])
# The chain that bends: where each bone hands over to the next. The last one carries the end of the flesh too.
CHAIN = ("body", "rear", "tail", "caudal_fin")
JOINTS = (4.60, 6.90, 9.10)
NECK = 2.35     # the front turns about this point
FLESH_END = 10.6

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. The fifth point of the head is the lip; the trunk is a knife, full below the back
# and drawn out to a keel at the belly; the tail is a thin upright oval.
HEAD_SHAPE = np.array([(0.45, 0.035), (0.76, 0.150), (0.95, 0.330), (1.00, 0.540), (0.95, 0.760), (0.68, 0.920), (0.33, 0.985)])
TRUNK_SHAPE = np.array([(0.34, 0.030), (0.66, 0.120), (0.92, 0.270), (1.00, 0.450), (0.86, 0.660), (0.55, 0.845), (0.22, 0.965)])
TAIL_SHAPE = np.array([(0.42, 0.045), (0.76, 0.160), (0.97, 0.320), (1.00, 0.500), (0.88, 0.690), (0.60, 0.860), (0.30, 0.965)])
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width, how far its sides lie behind its middle.
SNOUT = [(0.010, 1.775, 1.610, 0.125, 0.110), (0.250, 1.925, 1.540, 0.240, 0.070), (0.600, 2.025, 1.420, 0.320, 0.020)]
SNOUT_SHAPE = np.array([(0.46, 0.035), (0.80, 0.160), (0.97, 0.380), (1.00, 0.640), (0.96, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin, sweep.
JAW = [(0.018, 0.122, 1.606, 1.450, 0.110), (0.270, 0.232, 1.528, 1.275, 0.070), (0.620, 0.310, 1.405, 1.100, 0.020), (1.030, 0.350, 1.235, 0.955, 0.0)]

# The hind edge of the gill cover, for each of the nine points of a ring: how far it lies before the hindmost one.
COVER = np.array([-0.34, -0.26, -0.10, 0.0, 0.0, -0.10, -0.32, -0.46, -0.50])
COVER_AT = 2.30
COVER_STEP = np.array([0.0, 0.0, 0.026, 0.045, 0.050, 0.045, 0.030, 0.0, 0.0])

# Depth of the anal fin below the belly.
FIN = ([3.25, 3.40, 3.62, 4.10, 5.00, 6.50, 8.00, 9.10, 9.85, 10.30], [0.0, 0.250, 0.400, 0.500, 0.550, 0.560, 0.580, 0.610, 0.620, 0.60])
FIN_START, FIN_END = 3.25, 9.85
FIN_ROOT = 0.17     # how deep it stands in the body
FIN_OVERLAP = 0.17  # how far a piece reaches under the next: their roots part when a wave runs along, and must not show a slit
# Its pieces, each a bone of its own so that a wave can run along: name, bone they hang on, first and last d.
PIECES = [("anal_fin_front", "body", FIN_START, 3.93), ("anal_fin_front_2", "body", 3.93, 4.60),
          ("anal_fin", "rear", 4.60, 5.36), ("anal_fin_2", "rear", 5.36, 6.13), ("anal_fin_3", "rear", 6.13, 6.90),
          ("anal_fin_tail", "tail", 6.90, 7.63), ("anal_fin_tail_2", "tail", 7.63, 8.36), ("anal_fin_tail_3", "tail", 8.36, 9.10),
          ("anal_fin_end", "caudal_fin", 9.10, FIN_END)]

# Outline of the end of the fin seam, where the anal fin runs into the small rounded tail fin.
CAUDAL_LOW = ([9.85, 10.30, 10.65, 10.92, 11.10, 11.20], [0.938, 1.050, 1.180, 1.360, 1.590, 1.860])
CAUDAL_HIGH = ([9.85, 10.35, 10.65, 10.90, 11.09, 11.20], [2.000, 2.150, 2.270, 2.270, 2.130, 1.860])
CAUDAL_ROOT = (10.32, 1.94)     # its rays spread from here


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.01, 0.25, 0.60, 0.98, 1.20], [1.610, 1.540, 1.420, 1.258, 1.12])


def section(d, shift=0.0, inset=0.0):
    """Half ring of the trunk. `shift` moves each point along the body, `inset` takes it in."""
    head, tail = np.interp(d, [0.98, 2.60], [1.0, 0.0]), np.interp(d, [6.0, 9.5], [0.0, 1.0])
    shape = np.array([(0.0, 0.0), *(HEAD_SHAPE * head + TAIL_SHAPE * tail + TRUNK_SHAPE * (1 - head - tail)), (0.0, 1.0)])
    at = d + np.broadcast_to(shift, len(shape))
    return np.stack([np.maximum(shape[:, 0] * half_width(at) - inset, 0), top(at) - shape[:, 1] * (top(at) - bot(at)), z(at)], axis=1)


def snout(d, high, lip, w, sweep):
    arch = np.interp(d, [0.0, 0.5], [0.2, 1.0])
    palate = [(0.66 * w, lip + 0.040 * arch, z(d)), (0.34 * w, lip + 0.070 * arch, z(d)), (0, lip + 0.080 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
    if d < 0.1:     # the tip is rounded from the side too
        ring[:6, 2] += 0.10 * ((ring[:6, 1] - lip) / (high - lip)) ** 1.5
    return ring


def rings():
    """All rings, and the first and last one of each bone."""
    trunk = [section(0.98), section(1.40, 0.15 * COVER), section(1.85, 0.5 * COVER), section(COVER_AT, COVER), section(COVER_AT + 0.045, COVER, COVER_STEP),
             section(2.95, 0.25 * COVER), section(3.65), section(4.12), section(JOINTS[0])]
    result, stretches = [snout(*ring) for ring in SNOUT] + trunk, {}
    stretches["body"] = (0, len(result) - 1)
    for name, stations in (("rear", (5.15, 5.70, JOINTS[1])), ("tail", (8.00, JOINTS[2])), ("caudal_fin", (9.55, 10.0, FLESH_END))):
        first = len(result) - 1
        result += [section(d) for d in stations]
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.530, y=1.775, radius=0.138)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin.
PECTORAL_ORIGIN, PECTORAL_ALONG = np.array([0.370, 1.120, z(2.12)]), unit([0.46, -0.26, 0.86])
PELVIC_ORIGIN, PELVIC_ALONG = np.array([0.085, 0.660, z(2.90)]), unit([0.22, -0.42, 0.86])
DORSAL_AT = 5.52

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "anal": (2, 152), "caudal": (324, 152), "dorsal": (394, 152), "pectoral": (2, 206), "pelvic": (314, 224),
          "jaw": (384, 208), "eye": (440, 212), "mouth": (482, 212)}
PATCH = 8       # width of the patch for the inside of the mouth
GUM = 28        # its height


def pectoral_fin():
    """A long, narrow, rounded blade. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(1.10, 0.235), (1.32, 0.170), (1.42, 0.050), (1.40, -0.080), (1.27, -0.200), (1.03, -0.285), (0.74, -0.310), (0.48, -0.275)]
    return Fin([((0.0, q), tip) for q, tip in zip(np.linspace(0.13, -0.13, len(tips)), tips)], [0, 2, 4, 6, 7], pad=0.02, embed=0.14)


def pelvic_fin():
    """A pair of tiny flaps before the anal fin."""
    tips = [(0.26, 0.050), (0.31, 0.010), (0.29, -0.035), (0.21, -0.065)]
    return Fin([((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, len(tips)), tips)], [0, 1, 3], pad=0.015, embed=0.06)


def dorsal_fin():
    """The feather: a narrow foot, wider towards the end, leaning back. p runs along the back, q upwards."""
    tips = [(0.60, 0.83), (0.72, 0.84), (0.83, 0.80), (0.92, 0.72), (0.97, 0.61), (0.95, 0.48), (0.84, 0.34)]
    return Fin([((p, -0.055 * p / 0.28), tip) for p, tip in zip(np.linspace(0.0, 0.28, len(tips)), tips)], [0, 2, 4, 6], pad=0.02, embed=0.10)


def root_of(d):
    return min(FIN_ROOT, float(top(d) - bot(d)) * 0.4)


def fin_depth(d):
    return float(np.interp(d, *FIN))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, ROOT_Y, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 1.225, z(1.00)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_AT + 0.14)), z(DORSAL_AT + 0.14)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        model.bone(f"pelvic_{side}", "body", PELVIC_ORIGIN * (sign, 1, 1))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    low = loft.bounds()[0]
    loft.flat = [flat + np.array(LAYOUT["skin"]) - low for flat in loft.flat]

    def gum(near, far):
        """The inside of the mouth between two shares of the way from its middle (0) to the lip (1)."""
        x, y = LAYOUT["mouth"]
        near, far = (y + 1.5 + share * (GUM - 3) for share in (near, far))
        return [(x + 1.5, near), (x + PATCH - 1.5, near), (x + PATCH - 1.5, far), (x + 1.5, far)]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    last = len(every[0]) - 1
    for i, k, side, points, flat, attrs in loft.quads():
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum(0, 0.1) if i == MOUTH - 1 else gum((last - k) / (last - LIP), (last - 1 - k) / (last - LIP)), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout, and the end of the flesh.
    tip, end = every[0], every[-1]
    for side in (1, -1):
        for ring in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][0][0] + 2, min(loft.flat[0][min(j, LIP)][1] + 1, loft.flat[0][LIP][1] - 2.5)) for j in ring],
                     outward=(0, 0, -1), island="skin", mirrored=True)
    model.mesh("caudal_fin").add([end[j] * (side, 1, 1) for j, side in ((0, 1), (4, 1), (8, 1), (4, -1))], [loft.flat[-1][j] - (1.5, 0) for j in (0, 4, 8, 4)],
                                 outward=(0, 0, 1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.06 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.84, 0.97, 1) + centre - (0, 0, reach)
        for k in range(last):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][k + 1], loft.flat[first][k + 1] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin, sweep):
        depth = lip - chin
        ring = np.array([(0, lip - np.interp(d, [0.02, 0.25], [0.006, 0.035]), z(d)), (w, lip, z(d)), (0.92 * w, chin + 0.45 * depth, z(d)), (0.55 * w, chin + 0.09 * depth, z(d)), (0, chin, z(d))])
        ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
        if d < 0.1:     # the chin recedes below the lip
            ring[2:, 2] += (0.050, 0.095, 0.110)
        return ring
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, gum(0.25, 1), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:4], JAW[i + 1][2:4]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2), (0, 2, 3), (0, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [(chin.flat[0][1][0] + 6 + j, chin.flat[0][3][1] + (0, 0, 1, 2, 2)[j]) + chin_corner for j in ring],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low dome high on the side of the snout, looking where that face looks.
    segment = MOUTH - 2
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((segment, 2), (segment + 1, 2), (segment + 1, 3), (segment, 3))])
    if normal[0] < 0:
        normal = -normal
    normal = unit(normal * (1, 0.6, 1))
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.004 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.050) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.012) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Paired fins and the feather on the back.
    fins = {"pectoral": pectoral_fin(), "pelvic": pelvic_fin(), "dorsal": dorsal_fin()}
    for name, origin, along, lean in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, (0.45, 1, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, (0.30, 1, 0))):
        across = unit(np.cross(np.cross(along, lean), along))
        for side in ("right", "left"):
            fins[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")
    fins["dorsal"].add_to(model.mesh("dorsal_fin_2"), (0, float(top(DORSAL_AT)), z(DORSAL_AT)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["dorsal"], "dorsal", outward=(-1, 0, 0))

    # The anal fin: one sheet below the belly, piece by piece. Each piece turns about its middle, where the fin leaves the body.
    x, y = LAYOUT["anal"]
    for name, parent, start, end in PIECES:
        middle = (start + end) / 2
        mesh = model.bone(name, parent, (0, float(bot(middle)), z(middle)))
        places = [start, *(d for d in (3.58,) if start < d < end), end]
        for a, b in zip(places, places[1:]):
            b_out = b + FIN_OVERLAP if b == end else b
            quad = [(a, -root_of(a)), (b_out, -root_of(b_out) * (0.5 if b_out > b else 1)), (b_out, fin_depth(b_out) + 0.025), (a, fin_depth(a) + 0.025)]
            mesh.add([(0, float(bot(d)) - h, z(d)) for d, h in quad], [(x + (d - FIN_START) * DENSITY, y + (h + FIN_ROOT) * DENSITY + 1) for d, h in quad],
                     outward=(-1, 0, 0), island="anal", attrs=quad)

    # Its end and the tail fin in one sheet.
    x, y = LAYOUT["caudal"]
    lines = [(9.85, 1.86, 0.91), (10.33, 2.13, 1.03), (10.70, 2.29, 1.180), (10.98, 2.28, 1.37), (11.21, 1.98, 1.70)]
    for (a, a_high, a_low), (b, b_high, b_low) in zip(lines, lines[1:]):
        quad = [(a, a_high), (b, b_high), (b, b_low), (a, a_low)]
        model.mesh("caudal_fin").add([(0, h, z(d)) for d, h in quad], [(x + 1 + (d - 9.85) * DENSITY, y + 1 + (2.30 - h) * DENSITY) for d, h in quad],
                                     outward=(-1, 0, 0), island="caudal", attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, fins


ROOT_Y = 1.85
FAR_TOLERANCE = 0.0065


# ---------------------------------------------------------------------------------------------
# Texture. Light silver with a breath of violet and blue; back and forehead olive grey; the fin seam dusky.

INK = (26, 25, 28)
# The spots above the anal fin: d, height above the base of the fin, half length and half height of the black, width of the ring.
SPOTS = [(5.46, 0.80, 0.085, 0.100, 0.070), (6.04, 0.60, 0.115, 0.135, 0.095), (6.66, 0.49, 0.140, 0.165, 0.120), (7.33, 0.43, 0.155, 0.170, 0.125),
         (7.99, 0.40, 0.145, 0.165, 0.120), (8.61, 0.37, 0.125, 0.150, 0.110), (9.17, 0.33, 0.105, 0.120, 0.090), (9.68, 0.29, 0.080, 0.090, 0.065)]


def stroke(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def spots(colour, d, y):
    for index, (at, high, long, tall, ring) in enumerate(SPOTS):
        a, b = d - at, y - float(bot(at)) - high
        a = a + (0.10, 0.25, -0.05, 0.20, -0.12, 0.08, 0.18, 0.0)[index] * b     # each leans a little its own way
        angle = np.arctan2(b, a)
        wobble = 1 + 0.07 * np.sin(2 * angle + index * 2.1) + 0.05 * np.sin(3 * angle + index)
        reach = np.hypot(a / long, b / tall) / wobble
        outer = np.hypot(a / (long + ring), b / (tall + ring)) / (1 + 0.4 * (wobble - 1))
        colour = mix(colour, (120, 120, 122), 0.40 * step(1.28, 1.02, outer))
        colour = mix(colour, (238, 238, 228), 0.95 * step(1.06, 0.94, outer))
        colour = mix(colour, INK, step(1.12, 0.96, reach))
    return colour


def lateral_line(d):
    share = np.interp(d, [2.2, 3.4, 5.5, 8.0, 10.0], [0.30, 0.33, 0.36, 0.42, 0.48])
    return top(d) - share * (top(d) - bot(d))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    side = k > 0.6
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    share = np.clip((top(d) - y) / np.maximum(top(d) - bot(d), 0.05), 0, 1)
    # Form: dark olive back with a soft edge, a bright shoulder, a calm middle, a light lower flank, a dull keel.
    colour = ramp(share, [0.0, 0.04, 0.10, 0.17, 0.28, 0.45, 0.62, 0.80, 0.93, 1.0],
                  [(76, 78, 68), (92, 94, 85), (130, 133, 129), (180, 185, 189), (212, 217, 227), (211, 215, 229), (219, 222, 235), (232, 233, 241), (230, 227, 232), (200, 193, 196)])
    # The hind body is darker and warmer, above all along the fin.
    colour = mix(colour, colour * (0.84, 0.82, 0.82), step(4.6, 9.8, d))
    colour = mix(colour, (94, 87, 92), step(9.3, 10.2, d))
    cloud, grain = noise(d * 1.6, y * 2.4, 3) - 0.5, paintkit.cell_random(xs, ys, 4) - 0.5
    colour *= (1 + 0.09 * cloud + 0.035 * grain)[..., None]
    trunk = step(2.15, 2.45, d + 0.3 * np.clip(1.2 - y, 0, 1))
    # Very fine scales in slanting rows, and the folds of the muscles, bent like a bow.
    rows = np.where((xs + ys) % 3 == 0, -1.0, 0.0) + np.where((xs - ys) % 3 == 0, 0.6, 0.0)
    colour *= (1 + 0.042 * rows * trunk)[..., None]
    line = lateral_line(d)
    fold = np.mod(d + 0.45 * np.abs(y - line), 0.27) < 0.045
    colour *= (1 - 0.040 * fold * trunk * step(0.14, 0.24, share) * step(0.92, 0.82, share))[..., None]
    colour = mix(colour, (134, 136, 146), 0.45 * step(0.030, 0.008, np.abs(y - line)) * trunk * step(9.8, 9.0, d))
    # The muscles that move the fin: a slightly darker band along its base.
    crease = y - bot(d)
    colour = mix(colour, (128, 122, 128), 0.45 * step(0.24, 0.02, crease) * step(3.1, 3.8, d))
    # The saw-edged keel of the belly.
    colour = mix(colour, (236, 232, 230), 0.30 * (share > 0.93) * (np.mod(d, 0.13) < 0.065) * step(1.7, 1.9, d) * step(3.3, 3.1, d))
    colour = paint_head(colour, x, y, d, k, ring, share)
    return np.where(side[..., None], spots(colour, d, y), colour)


def paint_head(colour, x, y, d, k, ring, share):
    side = k > 1.2
    lip, ahead = mouth(d), ring < MOUTH + 0.02
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # The snout has no throat below it, so it is coloured by its height above the lip.
    above = np.clip((y - lip) / np.maximum(np.interp(d, [0.01, 0.25, 0.6, 0.98], [1.775, 1.925, 2.025, 2.12]) - lip, 0.05), 0, 1)
    muzzle = ramp(above, [0.0, 0.25, 0.50, 0.68, 0.84, 1.0], [(214, 212, 214), (200, 202, 212), (178, 181, 190), (134, 135, 128), (106, 106, 90), (96, 96, 80)])
    muzzle *= (1 + 0.05 * (noise(d * 6, y * 6, 9) - 0.5))[..., None]
    colour = mix(colour, muzzle, step(1.25, 0.90, d) * np.where(ahead, 1.0, step(lip - 0.10, lip + 0.10, y)))
    # Dark forehead and nape: the back colour comes further down over the head, with an olive gold tinge.
    crown = step(0.32, 0.16, share) * step(2.5, 1.7, d) * step(0.80, 1.05, d)
    colour = mix(colour, (104, 104, 90), 0.75 * crown)
    # Fine silver grain on cheek and gill cover.
    glitter = paintkit.cell_random(xs, ys, 17)
    cheek = step(1.00, 0.70, np.hypot((d - 1.45) / 0.75, (y - 1.62) / 0.52))
    colour = mix(colour, (228, 231, 238), 0.50 * cheek * side)
    colour *= (1 + 0.07 * (glitter - 0.5) * step(2.3, 2.1, d))[..., None]
    # Edge of the preopercle, and the hollow above the gill cover.
    front = [(1.62, 2.14), (1.70, 1.86), (1.66, 1.56), (1.50, 1.30), (1.24, 1.15)]
    colour = mix(colour, (138, 141, 154), 0.50 * stroke(d, y, front, 0.012, 0.045) * side)
    colour = mix(colour, (236, 238, 242), 0.45 * stroke(d + 0.075, y, front, 0.010, 0.04) * side)
    colour = mix(colour, (120, 122, 126), 0.45 * step(1.0, 0.3, np.hypot((d - 1.70) / 0.22, (y - 2.28) / 0.10)) * side)
    # The gill opening lies on the narrow step behind the cover; its shadow falls on the skin behind.
    edge = (ring > MOUTH + 2.9) & (ring < MOUTH + 4.05) & (k > 1.95) & (k < 6.9)
    colour = mix(colour, (132, 127, 137), 0.80 * edge * step(7.0, 5.4, k))
    colour = mix(colour, (166, 165, 178), 0.50 * step(MOUTH + 4.28, MOUTH + 4.0, ring) * (ring >= MOUTH + 4) * step(1.2, 2.0, k) * step(7.3, 6.4, k))
    colour = mix(colour, (232, 234, 238), 0.55 * step(MOUTH + 2.70, MOUTH + 2.88, ring) * (ring <= MOUTH + 2.95) * step(1.4, 2.2, k) * step(7.2, 6.4, k))
    # Underside of the head: white, with the edge of the gill membrane.
    colour = mix(colour, (228, 225, 226), 0.65 * step(0.74, 0.90, share) * step(2.0, 1.4, d) * ~ahead)
    # Behind the corner of the mouth the colours of the lower jaw run on.
    colour = mix(colour, jaw_ramp(1.5 + 2.5 * np.clip((k - LIP) / (len(HEAD_SHAPE) + 1 - LIP), 0, 1)), step(1.45, 1.05, d) * step(LIP - 0.5, LIP + 0.2, k) * ~ahead)
    # Lips: a pale, fleshy band, dark in the cleft, and the end of the upper jaw as a blade behind the corner.
    colour = mix(colour, (226, 218, 208), 0.75 * step(0.085, 0.055, y - lip) * ahead * side)
    colour = mix(colour, (112, 108, 112), 0.45 * step(0.026, 0.008, np.abs(y - lip - 0.105)) * ahead * side * step(0.06, 0.18, d))
    colour = mix(colour, (72, 62, 64), 0.80 * (y < lip + 0.038) * ahead * side)
    colour = mix(colour, (92, 82, 86), 0.75 * stroke(d, y, [(0.94, 1.270), (1.08, 1.200), (1.13, 1.130)], 0.014, 0.022) * (ring >= MOUTH - 0.4) * side)
    # Nostril: a short tube near the tip and a slit before the eye.
    colour = mix(colour, (52, 50, 48), 0.90 * step(0.040, 0.020, np.hypot(d - 0.245, y - 1.790)) * side)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (104, 104, 104), 0.65 * step(1.75, 1.20, socket) * side)


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.35, 1.7, 2.3, 3.2, 4.0], [(230, 222, 212), (222, 214, 208), (194, 192, 199), (214, 212, 218), (226, 222, 224), (214, 208, 210)])


def paint_jaw(attrs):
    """Pale, with a fleshy lip and a greyish crease below it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour *= (1 + 0.05 * (noise(d * 6, k * 2, 7) - 0.5))[..., None]
    return colour


def paint_eye(attrs):
    """Pale silver iris with a breath of gold, a round pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.0, 0.55, 0.75, 1.0], [(186, 178, 148), (190, 182, 152), (192, 188, 174), (150, 148, 140)])
    colour = np.where((radius < 0.54)[..., None], (22, 22, 26), colour)
    colour = np.where((radius > 1.02)[..., None], (112, 112, 106), colour)
    return np.where((np.maximum(np.abs(a + 0.30), np.abs(b - 0.30)) < 0.14)[..., None], (238, 242, 246), colour), np.ones(radius.shape, bool)


FIN_STOPS = [0.0, 0.10, 0.45, 0.82, 0.93, 1.0]
FIN_TONES = [(140, 134, 139), (164, 157, 162), (148, 140, 146), (124, 115, 121), (140, 118, 122), (170, 142, 144)]


def fin_tone(d, share, ray):
    """The dusky seam: paler near the body, reddish at the edge, darker towards the tail."""
    colour = ramp(np.clip(share, 0, 1), FIN_STOPS, FIN_TONES)
    colour = mix(colour, colour * (1.16, 1.15, 1.13), step(6.0, 3.4, d))
    colour = mix(colour, colour * (0.80, 0.78, 0.80), step(6.5, 10.3, d))
    colour = mix(colour, colour * 1.13, 0.9 * ray * step(1.0, 0.85, share))
    return colour * (1 + 0.12 * (noise(d * 3, share * 3, 21) - 0.5))[..., None]


def paint_anal(attrs):
    d, h = attrs[..., 0], attrs[..., 1]
    depth = np.interp(d, *FIN)
    # the membrane is a little shorter between the rays
    cut = depth - 0.022 * (np.mod(d - 0.35 * h, 0.196) > 0.13)
    return fin_tone(d, h / np.maximum(depth, 1e-3), np.mod(d - 0.35 * h, 0.098) < 0.044), h <= cut


def paint_caudal(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    low, high = np.interp(d, *CAUDAL_LOW), np.interp(d, *CAUDAL_HIGH)
    along = (bot(d) - y) / np.maximum(np.interp(d, *FIN), 1e-3)
    a, b = d - CAUDAL_ROOT[0], y - CAUDAL_ROOT[1]
    angle, reach = np.arctan2(b, a), np.hypot(a, b)
    outline = np.array([*zip(*CAUDAL_LOW)][1:] + [*zip(*CAUDAL_HIGH)][-2:0:-1]) - CAUDAL_ROOT
    order = np.argsort(np.arctan2(outline[:, 1], outline[:, 0]))
    edge = np.interp(angle, np.arctan2(outline[:, 1], outline[:, 0])[order], np.hypot(*outline.T)[order])
    fan = np.clip((reach - 0.25) / np.maximum(edge - 0.25, 0.1), 0, 1)
    blend = step(10.10, 10.45, d)
    rays = np.where(d < 10.28, np.mod(d - 0.35 * (bot(d) - y), 0.098) < 0.044, np.mod(np.degrees(angle), 11) < 4.6)
    return fin_tone(d, along * (1 - blend) + fan * blend, rays), (y >= low) & (y <= high) & (d <= 11.2)


def paint_dorsal(m):
    """Grey, darker towards the end."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(104, 102, 100), (142, 138, 141), (126, 120, 126), (104, 97, 103)])
    colour = mix(colour, (168, 164, 167), 0.45 * (m.ray < 0.020))
    return colour, m.inside & (m.along <= 1 - 0.05 * (np.abs(m.across - 0.5) < 0.25))


def paint_paired(m):
    """Clear greyish with a yellow and pink breath."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(226, 219, 217), (222, 209, 203), (210, 196, 191), (192, 178, 176)])
    colour = mix(colour, (238, 231, 224), 0.55 * ((m.ray < 0.018) | (np.abs(m.across - 0.5) * m.gap < 0.012) & (m.along > 0.6)))
    colour = mix(colour, (238, 234, 229), 0.60 * (m.position < 0.10))
    return colour, m.inside & (m.along <= 1)


def paint(model, fins):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # The inside of the mouth: whitish pink along the lips, darker in the throat.
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.35, 0.8, 1.0], [(98, 58, 62), (168, 116, 116), (208, 172, 166), (218, 204, 196)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("eye", paint_eye), ("anal", paint_anal), ("caudal", paint_caudal)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, cut = painter(attrs)
        colour[mask], alpha[mask] = part[mask], cut[mask]
    for name, painter in (("pectoral", paint_paired), ("pelvic", paint_paired), ("dorsal", paint_dorsal)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, cut = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], fins[name].rays))
        colour[mask], alpha[mask] = part[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def ripple(clip, height, cycles, length=4.2):
    """A wave that runs backwards along the edge of the anal fin and so drives the fish forwards. Each piece leans to the
    middle of its stretch of the wave and turns along it, so that the edges of neighbours meet; what this shifts at the
    root stays inside the body, for which it turns a little less than the wave would ask. It dies down before the tail fin."""
    def edge(d, phase):
        return height * np.interp(d, [FIN_START, 4.4, 8.3, FIN_END], [0.35, 1.0, 1.0, 0.15]) * animkit.sine(phase, cycles, 360 * d / length)

    for name, _, start, end in PIECES:
        depth = np.mean([fin_depth(d) for d in np.linspace(start, end, 9)])

        def turn(phase, a=start, b=end, h=depth):
            ahead, behind = edge(a, phase), edge(b, phase)
            return 0, -0.45 * np.degrees(np.arcsin((behind - ahead) / (b - a))), np.degrees(np.arcsin(np.clip((ahead + behind) / 2 / h, -0.6, 0.6)))
        clip.rotate(name, turn)


def pectorals(clip, movement):
    """`movement(phase, lag)` gives pitch, spread and roll in degrees; positive spread presses the fin to the body."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        def turn(phase, s=sign, l=lag):
            pitch, press, roll = movement(phase, l)
            return pitch, s * press, s * roll
        clip.rotate(f"pectoral_{side}", turn)


def animations():
    clips, sine = {}, animkit.sine

    # Hovering, a little head down: the body still, a slow ripple in the fin, sculling pectorals.
    idle = animkit.Clip(3.0, 60)
    ripple(idle, 0.11, 2)
    animkit.yaw_wave(idle, [("rear", 0.5, 0), ("tail", 1.4, 50), ("caudal_fin", 3.5, 110)])
    idle.track("root", "position", lambda phase: (0, 0.06 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 + 1.0 * sine(phase, 1, 110), 0, 0))
    pectorals(idle, lambda phase, lag: (0, 13 * sine(phase, 2, lag) - 3, 10 * sine(phase, 2, lag + 80)))
    idle.rotate("jaw", lambda phase: (1.2 - 1.2 * np.cos(2 * np.pi * phase), 0, 0))
    clips["idle"] = idle

    # Cruising: the body nearly straight, the fin drives it.
    swim = animkit.Clip(1.2, 36)
    ripple(swim, 0.18, 2)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 1.2, 20), ("tail", 2.4, 75), ("caudal_fin", 5.0, 130)])
    pectorals(swim, lambda phase, lag: (0, 10 + 5 * sine(phase, 1, lag), 4 * sine(phase, 1, lag + 80)))
    clips["swim"] = swim

    # Fleeing: the whole body beats six times a second and the fin follows.
    dart = animkit.Clip(0.3333, 24)
    ripple(dart, 0.13, 2)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 8.0, 25), ("tail", 14.0, 80), ("caudal_fin", 19.0, 135)], cycles=2)
    pectorals(dart, lambda phase, lag: (0, 25, 0))
    dart.hold("dorsal_fin_2", "rotation", (-28, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: head and tail curl up and slap back, twice, then a pause with a twitch.
    flop = animkit.Clip(1.0, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.50 - ROOT_Y + 0.80 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    ripple(flop, 0.10, 2)
    flop.rotate("jaw", lambda phase: (6 + 6 * sine(phase, 2, 40), 0, 0))
    pectorals(flop, lambda phase, lag: (0, 22 + 5 * sine(phase, 2, lag), 0))
    clips["flop"] = flop

    # Seizing a fish, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, sheets = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, sheets)))
