"""Yellow-bellied sea snake (Hydrophis platurus): model, texture and animations.

    python tools/species/yellow_bellied_sea_snake.py            writes the three asset files
    python tools/species/yellow_bellied_sea_snake.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly at 0.2.
Proportions are measured from photographs: the head is a twentieth of the length, the body 4.5 % deep at its
thickest, the tail 12 %. The eye lies at 57 % of the gape. A reptile: no fins and no gills, and the nostrils
open on top of the snout. The body is higher than wide and ends below in a narrow keel; the tail is a flat oar.

Male and female look alike.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_bellied_sea_snake"
WIDTH, HEIGHT = 512, 384
DENSITY = 150       # texels per unit
EYE_DENSITY = 240
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline from the corner of the mouth on: height of back and belly, half width, and how narrow the belly is
# (0: broad and flat as under the head, 1: a keel).
OUTLINE = Profile(("top", "bot", "w", "keel"), [
    (0.36, 0.584, 0.360, 0.134, 0.0),
    (0.48, 0.594, 0.346, 0.150, 0.0),
    (0.66, 0.592, 0.342, 0.132, 0.1),
    (0.95, 0.590, 0.338, 0.110, 0.3),
    (1.80, 0.612, 0.306, 0.128, 0.6),
    (3.00, 0.652, 0.248, 0.146, 0.9),
    (4.40, 0.688, 0.206, 0.158, 1.0),
    (5.60, 0.700, 0.200, 0.158, 1.0),
    (7.00, 0.684, 0.214, 0.142, 1.0),
    (8.40, 0.632, 0.262, 0.110, 1.0),
    (9.57, 0.584, 0.302, 0.062, 1.0),
    (10.35, 0.612, 0.264, 0.034, 1.0),
    (10.75, 0.606, 0.266, 0.026, 1.0),
    (11.03, 0.560, 0.306, 0.020, 1.0),
    (11.20, 0.476, 0.388, 0.006, 1.0),
])
# The chain that bends: a wave of the body spans about nine links, or it would look like a folding rule.
CHAIN = ("body", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "rear_3", "rear_4", "tail", "tail_2", "tail_3", "tail_4", "caudal_fin")
JOINTS = tuple(round(float(d), 3) for d in np.linspace(1.00, 10.35, len(CHAIN) - 1))
NECK = 0.62     # the head turns about this point

WIDEST = 3      # of the seven points of a half ring; the texture is anchored there
LIP = 4         # the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. Long and flat, with a blunt round snout.
SNOUT = [(0.000, 0.462, 0.424, 0.044), (0.075, 0.500, 0.422, 0.073), (0.160, 0.530, 0.421, 0.091), (0.260, 0.560, 0.420, 0.114)]
# The lower jaw: d, half width, height of the lip and of the chin.
JAW = [(0.014, 0.041, 0.428, 0.398), (0.110, 0.074, 0.426, 0.377), (0.280, 0.110, 0.424, 0.361), (0.400, 0.122, 0.414, 0.356)]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring of the body, from the back to the keel."""
    w, high, low, keel = (float(OUTLINE(name, d)) for name in ("w", "top", "bot", "keel"))
    depth = high - low
    return np.array([(0, high, z(d)), (0.50 * w, high - 0.05 * depth, z(d)), (0.87 * w, high - 0.23 * depth, z(d)), (w, high - 0.47 * depth, z(d)),
                     (0.86 * w, high - 0.74 * depth, z(d)), ((0.60 - 0.24 * keel) * w, high - (0.965 - 0.025 * keel) * depth, z(d)), (0, low, z(d))])


def snout(d, high, lip, w):
    tall = high - lip
    return np.array([(0, high, z(d)), (0.52 * w, high - 0.05 * tall, z(d)), (0.88 * w, high - 0.32 * tall, z(d)), (w, high - 0.68 * tall, z(d)),
                     (0.95 * w, lip, z(d)), (0.50 * w, lip + 0.10 * tall, z(d)), (0, lip + 0.16 * tall, z(d))])


# Rings behind the mouth, bone by bone. The texture lies in four strips; the ring where a new one begins is there twice.
EXTRA = {0: (0.36, 0.48), 13: (10.75, 11.03, 11.20)}
STRIPS = (0, 4, 8, 12)       # the bones they begin with
STRIP_TOP = (2, 91, 191, 287)


def rings():
    """All rings, the first and last one of each bone, and the first ring of each strip."""
    result, stretches, cuts = [snout(*ring) for ring in SNOUT], {}, [0]
    ends = (*JOINTS, None)
    for i, name in enumerate(CHAIN):
        first = max(len(result) - 1, 0) if i else 0
        if i and i in STRIPS:
            first = len(result)
            cuts.append(first)
            result.append(section(JOINTS[i - 1]))
        for d in (*EXTRA.get(i, ()), *(() if ends[i] is None else (ends[i],))):
            result.append(section(d))
        stretches[name] = (first, len(result) - 1)
    return result, stretches, [*cuts, len(result)]


EYE = dict(d=0.203, y=0.477, radius=0.026)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The parts beside the last strip: their top left corners.
LAYOUT = {"jaw": (300, 278), "cap": (380, 292), "eye": (400, 292), "palate": (300, 330), "floor": (360, 330)}
GUM = (48, 20)      # the inside of a jaw: from the tip to the throat, from the middle to the lip


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.45, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, round(float((top(d) + bot(d)) / 2), 4), round(z(d), 4)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.412, z(0.385)))

    every, stretches, cuts = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    for y, first, last in zip(STRIP_TOP, cuts, cuts[1:]):
        low = np.concatenate(loft.flat[first:last]).min(axis=0)
        loft.flat[first:last] = [flat + np.array([2, y]) - low for flat in loft.flat[first:last]]

    def gum(part, d, share):
        """The inside of the mouth at a distance from the tip, and a share of the way from its middle to the lip."""
        x, y = LAYOUT[part]
        return (x + 1.5 + np.clip(d / 0.43, 0, 1) * (GUM[0] - 3), y + 1.5 + share * (GUM[1] - 3))

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            share = {4: 1.0, 5: 0.5, 6: 0.0}
            at = [p[2] + LENGTH / 2 if i < MOUTH - 1 else (0.27 if n in (0, 3) else 0.43) for n, p in enumerate(points)]
            body.add(points, [gum("palate", d, share[j]) for d, j in zip(at, (k, k, k + 1, k + 1))], outward=(0, -1, -0.3), island="mouth", mirrored=True)
        else:
            inside = (0, float(np.mean([ring[WIDEST, 1] for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout: the shield at its tip.
    tip, corner = every[0], np.array(LAYOUT["cap"]) + 1
    for side in (1, -1):
        for ring in ((0, 1, 5, 6), (1, 2, 3, 4), (1, 4, 5)):
            corners = [tip[j] for j in ring]
            body.add([p * (side, 1, 1) for p in corners], [corner + (p[0] * DENSITY, (tip[0, 1] - p[1]) * DENSITY) for p in corners],
                     outward=(0, 0, -1), island="cap", attrs=[tuple(p) for p in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It shows the skin behind the joint once more. The keel and the thin oar open too little to need one.
    for name, joint in zip(CHAIN[1:-1], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.035 + 0.55 * float(half_width(joint))
        centre = np.array([0, ring[WIDEST, 1], ring[0, 2]])
        inner = (ring - centre) * (0.80, 0.97, 1) + centre - (0, 0, reach)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            uvs = [loft.flat[first][a] + (reach * DENSITY, 0), loft.flat[first][a], loft.flat[first][b], loft.flat[first][b] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open.
    chin = Loft([[(0, lip - 0.008, z(d)), (w, lip, z(d)), (0.72 * w, chin + 0.16 * (lip - chin), z(d)), (0, chin, z(d))] for d, w, lip, chin in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, [gum("floor", p[2] + LENGTH / 2, share) for p, share in zip(points, (0, 0, 1, 1))], outward=(0, 1, 0), island="mouth", mirrored=True)
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in range(4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low six-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((1, 2), (3, 2), (3, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.003 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = np.array([0, 0, 1.0]) - normal * normal[2]
    back /= np.linalg.norm(back)
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.010) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # From afar the keel needs no point of its own beside it: with that point on the straight line it is left out.
    plain = copy.copy(loft)
    plain.rings = [ring.copy() for ring in loft.rings]
    for ring in plain.rings:
        ring[5] = (ring[4] + ring[6]) / 2
    model.add_far(plain, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=0.0025)
    return model


# ---------------------------------------------------------------------------------------------
# Texture.

BLACK, SHEEN, RIDGE = (31, 34, 46), (62, 68, 88), (44, 48, 63)
YELLOW, GOLD, OCHRE, KEEL = (255, 232, 84), (255, 222, 80), (250, 200, 88), (248, 214, 138)
CREAM, CREAM_LOW = (250, 238, 190), (240, 222, 160)
SEAM = (96, 68, 22)

# Where black meets yellow, as a height on the head and as a share of the depth on the body.
HEAD_LINE = ([0.0, 0.05, 0.12, 0.17, 0.235, 0.27, 0.36, 0.50, 0.90, 1.60], [0.452, 0.468, 0.480, 0.489, 0.487, 0.470, 0.462, 0.470, 0.476, 0.478])
BODY_LINE = ([1.6, 3.0, 5.0, 8.0, 9.4, 9.9], [0.44, 0.43, 0.42, 0.42, 0.40, 0.36])
# The tail: blotches as d, share of the depth from the back, half length, half height, and how far they lean back.
SADDLES = [(9.93, 0.0, 0.135, 0.62, 0.10), (10.27, 0.0, 0.080, 0.50, -0.06), (10.55, 0.0, 0.110, 0.40, 0.10), (10.82, 0.0, 0.066, 0.56, 0.07), (11.03, 0.0, 0.050, 0.34, 0.0)]
BLOTCHES = [(9.86, 1.0, 0.075, 0.20, 0.0), (10.13, 0.88, 0.082, 0.26, 0.08), (10.41, 0.76, 0.076, 0.20, 0.05), (10.57, 0.99, 0.042, 0.13, 0.0), (10.69, 0.70, 0.056, 0.17, 0.05),
            (10.93, 0.86, 0.074, 0.24, -0.05), (11.14, 0.50, 0.050, 0.55, 0.0)]


def scales(u, v, long=6.0, high=5.0):
    """Small six-sided scales side by side, in texels: 1 on the seams between them, 0 inside, and a number for each scale."""
    far, tone = [], []
    row = np.floor(v / high)
    for i in (-1, 0, 1):
        r = row + i
        shift = 0.5 * (r % 2)
        c = np.floor(u / long - shift + 0.5)
        for j in (-1, 0, 1):
            far.append(np.hypot(u - (c + j + shift) * long, v - (r + 0.5) * high))
            tone.append(paintkit.cell_random(c + j, r, 5))
    far, order = np.array(far), np.argsort(far, axis=0)
    near, second = (np.take_along_axis(far, order[i:i + 1], axis=0)[0] for i in (0, 1))
    return (second - near < 1.3).astype(float), np.take_along_axis(np.array(tone), order[:1], axis=0)[0]


# The large shields on top of the head, from above: polylines of (d, distance from the middle).
SHIELDS = [[(0.0, 0.0), (0.135, 0.0)], [(0.070, 0.0), (0.066, 0.060)], [(0.135, 0.0), (0.150, 0.036), (0.140, 0.090)],
           [(0.150, 0.036), (0.255, 0.040), (0.295, 0.0)], [(0.255, 0.040), (0.262, 0.085)], [(0.295, 0.0), (0.425, 0.0)],
           [(0.262, 0.085), (0.350, 0.092), (0.420, 0.052), (0.425, 0.0)]]


def paint_skin(attrs, uv):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    head = ring < MOUTH
    high = np.where(head, np.interp(d, *np.array(SNOUT).T[:2]), top(d))
    low = np.where(head, np.interp(d, *np.array(JAW).T[[0, 3]]), bot(d))
    share = np.clip((high - y) / np.maximum(high - low, 1e-3), 0, 1)       # 0 at the back, 1 at the belly
    seam, tone = scales(uv[..., 0], uv[..., 1])
    scaled = step(0.36, 0.56, d + 0.5 * np.maximum(0.47 - y, 0))      # shields on the head, small scales from the nape on

    # Black back: softly lighter where the flank turns to the light, so that it stays round and not a flat black hole.
    dark = ramp(share, [0.0, 0.07, 0.22, 0.36, 0.5], [RIDGE, SHEEN, SHEEN, BLACK, BLACK])
    dark = dark * (1 + 0.10 * (tone - 0.5) * scaled)[..., None]
    dark = mix(dark, (20, 22, 31), 0.30 * seam * scaled)
    # Yellow flank and belly: brightest just below the border, ochre lower down, pale along the keel.
    bright = ramp(share, [0.42, 0.56, 0.74, 0.90, 1.0], [YELLOW, YELLOW, GOLD, OCHRE, KEEL])
    bright = mix(bright, YELLOW, 0.75 * step(0.70, 0.40, d))
    bright = bright * (1 + 0.06 * (tone - 0.5) * scaled + 0.08 * (noise(d * 2.2, share * 3, 3) - 0.5))[..., None]
    bright = mix(bright, (176, 112, 22), 0.20 * seam * scaled)

    line = high - np.interp(d, *BODY_LINE) * (high - low)
    line = np.where(d < 1.6, np.interp(d, *HEAD_LINE), line) 
    black = y > line

    # The tail: cream, with saddles hanging from the back and round blotches between them.
    pale = ramp(share, [0.0, 0.6, 1.0], [CREAM, CREAM, CREAM_LOW]) * (1 + 0.06 * (tone - 0.5))[..., None]
    pale = mix(pale, (190, 164, 104), 0.18 * seam)
    edge = 0.10 * (noise(d * 13, share * 4, 31) - 0.5)
    tail = d + 0.10 * (share - 0.4) + 0.4 * edge > 9.80
    spots = np.zeros(d.shape, bool)
    for at, down, long, tall, lean in SADDLES + BLOTCHES:
        spots |= ((d - at - lean * (share - down)) / long) ** 2 + ((share - down) / tall) ** 2 < 1 + 6 * edge
    bright = np.where(tail[..., None], pale, mix(bright, CREAM, 0.45 * step(9.3, 9.8, d)))
    black = np.where(tail, spots, black)
    colour = np.where(black[..., None], np.where(tail[..., None], mix(dark, BLACK, 0.35), dark), bright)

    # Head: seams of the shields, nostrils on top, shields of the lip.
    plates = np.min([paintkit.polyline_distance(d, x, line)[0] for line in SHIELDS], axis=0)
    colour = mix(colour, (17, 19, 27), 0.62 * (plates < 0.0042) * black * (d < 0.45))
    colour = np.where((np.hypot((d - 0.040) / 0.0125, (x - 0.026) / 0.0095) < 1)[..., None] & black[..., None], (6, 6, 9), colour)
    colour = mix(colour, (96, 104, 126), 0.55 * (np.abs(np.hypot((d - 0.040) / 0.0125, (x - 0.026) / 0.0095) - 1.45) < 0.40) * black)
    bars = np.min([np.abs(d + 0.25 * (y - 0.43) - at) for at in (0.055, 0.105, 0.155, 0.205, 0.255, 0.310)], axis=0)
    colour = mix(colour, SEAM, 0.34 * (bars < 0.0036) * ~black * (d < 0.34) * (y > 0.42))
    # The edge of the lip, and the line on which the mouth closes behind it.
    lip = np.interp(d, *np.array(SNOUT).T[[0, 2]])
    colour = mix(colour, SEAM, 0.55 * (y < lip + 0.006) * head)
    crease = paintkit.polyline_distance(d, y, [(0.30, 0.420), (0.36, 0.417), (0.415, 0.424)])[0]
    colour = mix(colour, SEAM, 0.72 * (crease < 0.0045) * (ring >= MOUTH - 1))
    # A narrow yellow ring round the eye, dark smudge behind it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (150, 104, 30), 0.60 * ((socket < 1.40) & (y < EYE["y"] + 0.008)) * (d < 0.4))
    return colour


def paint_jaw(attrs, uv):
    """Yellow, with the shields of the lower lip and a pale chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.7, 2.2, 3.0], [YELLOW, GOLD, GOLD, KEEL])
    bars = np.min([np.abs(d - at) for at in (0.045, 0.095, 0.145, 0.195, 0.25, 0.31)], axis=0)
    colour = mix(colour, SEAM, 0.30 * (bars < 0.0036) * (k < 2.05))
    colour = mix(colour, SEAM, 0.28 * (np.abs(k - 2.05) < 0.10))
    colour = mix(colour, SEAM, 0.26 * (x < 0.0045))
    return mix(colour, SEAM, 0.50 * (k < 1.20))


def paint_eye(attrs, uv):
    """A small dark eye: a brown-black iris that hardly shows, a round pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(116, 88, 50), (92, 70, 44), (62, 50, 38)])
    colour = np.where((radius < 0.52)[..., None], (10, 10, 14), colour)
    colour = np.where((radius > 0.88)[..., None], (74, 58, 36), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.15)[..., None], (236, 240, 246), colour)


def paint_cap(attrs, uv):
    """The tip of the snout: yellow shield, black above."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = np.where((y > 0.4505)[..., None], np.array(RIDGE, float), np.array(YELLOW, float) * 0.97)
    return mix(colour, SEAM, 0.45 * (y < 0.4285))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    vs, us = np.mgrid[0:HEIGHT, 0:WIDTH]
    uv = np.dstack([us, vs])
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("cap", paint_cap), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, uv)[mask]
        alpha |= mask
    # the inside of the mouth: pale pink flesh, dark in the throat
    for name in ("palate", "floor"):
        px, py = LAYOUT[name]
        vs, us = np.mgrid[0:GUM[1], 0:GUM[0]]
        us, vs = us / (GUM[0] - 1), vs / (GUM[1] - 1)
        flesh = ramp(vs, [0.0, 0.35, 0.75, 1.0], [(206, 146, 142), (228, 176, 166), (236, 196, 180), GOLD])
        flesh = mix(flesh, (112, 48, 54), 0.90 * step(0.60, 0.96, us) * step(1.3, 0.5, vs))
        if name == "palate":        # the notch below the tip of the snout, through which the tongue comes out
            flesh = mix(flesh, (84, 44, 40), 0.85 * (us < 0.05))
        colour[py:py + GUM[1], px:px + GUM[0]], alpha[py:py + GUM[1], px:px + GUM[0]] = flesh, True
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. Every link gets a heading in space; the turns of the bones follow from it. A snake bends sideways only.

NODES = np.array([0.0, *JOINTS, LENGTH])
PIVOTS = np.array([(0, float(top(d) + bot(d)) / 2, z(d)) for d in (NECK, *JOINTS, LENGTH)])
MIDDLES = np.array([0.045, *((NODES[1:-1] + NODES[2:]) / 2 / LENGTH)])


def turned(pitch=0.0, yaw=0.0):
    """A heading in degrees: nose up, then turned about the vertical."""
    a, b = np.radians((pitch, yaw))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return ry @ rx


def bone_values(headings):
    """What the file says for each bone so that the links point along these headings; X and Y have the opposite sign there."""
    values, before = [], np.eye(3)
    for heading in headings:
        q = before.T @ heading
        values.append((-np.degrees(np.arctan2(q[2, 1], q[2, 2])), np.degrees(np.arcsin(np.clip(q[2, 0], -1, 1))), np.degrees(np.arctan2(q[1, 0], q[0, 0]))))
        before = heading
    return values


def places(headings):
    """Where the pivots lie in the game, with the root at rest."""
    spots = [PIVOTS[0]]
    for i, heading in enumerate(headings):
        spots.append(spots[-1] + heading @ (PIVOTS[i + 1] - PIVOTS[i]))
    return np.array(spots)


def follow(clip, headings, lift=None):
    """`headings(phase)` gives the heading of each link. The root is moved once for the whole clip, so that the middle of
    the bent animal stays where the straight one has it; `lift(phase)` raises it."""
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: bone_values(headings(phase))[i])
    spots = np.concatenate([places(headings(phase)) for phase in np.arange(24) / 24])
    side, along = ((spots[:, axis].min() + spots[:, axis].max()) / 2 for axis in (0, 2))
    clip.track("root", "position", lambda phase: (side, lift(phase) if lift else 0.0, NECK / 2 - along))
    return clip


def wave(head, tail, length, bend=1.0):
    """Yaw of each link in a wave running down the body, once in each clip. `head` and `tail` are its steepest slope there
    in degrees, `length` the wave's length as a share of the snake."""
    slope = head + (tail - head) * MIDDLES ** bend
    return lambda phase: slope * np.cos(2 * np.pi * (phase - MIDDLES / length))


def level(yaws):
    return lambda phase: [turned(0, yaw) for yaw in yaws(phase)]


def lying():
    """How each link is pitched when the belly rests on the ground all along, and not only where the body is deepest."""
    deep = np.array([float(top(d) - bot(d)) / 2 for d in (NECK, *JOINTS, LENGTH - 0.17)])
    way = np.diff(PIVOTS, axis=0)
    straight = np.degrees(np.arctan2(way[:, 1], way[:, 2]))
    resting = np.degrees(np.arctan2(np.diff(deep), way[:, 2]))
    return straight - resting, deep[0]


def animations():
    clips = {}
    # Drifting at the surface: a loose S that hardly moves.
    sway = wave(5, 9, 0.9)
    pose = np.interp(MIDDLES, [0, 0.15, 1], [0.45, 1, 0.75]) * 40 * np.cos(2 * np.pi * MIDDLES / 0.78 + 0.9)
    clips["idle"] = follow(animkit.Clip(4.0, 32), level(lambda phase: pose + sway(phase)), lambda phase: 0.03 * animkit.sine(phase))

    # Swimming: one and a half waves on the body, growing towards the oar, 1.2 beats a second.
    clips["swim"] = follow(animkit.Clip(0.84, 32), level(wave(15, 46, 0.68, bend=0.8)))

    # Fleeing: four beats a second.
    clips["dart"] = follow(animkit.Clip(0.25, 24), level(wave(12, 42, 0.74, bend=0.8)))

    # Out of the water the narrow belly gives no hold: it lies on it and writhes slowly in place.
    pitch, rest = lying()
    slow, weak = wave(30, 44, 0.72), wave(7, 10, -0.5)
    clips["flop"] = follow(animkit.Clip(3.0, 36), lambda phase: [turned(p, a) for p, a in zip(pitch, slow(phase) + weak(phase))],
                           lambda phase: 0.023 + rest - PIVOTS[0][1])

    clips["gape"] = animkit.Clip(1.0, 1).hold("jaw", "rotation", (35, 0, 0))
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
    snake = build()
    print(f"{len(snake.faces())} faces, {snake.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", snake.json(bounds=(2.5, 2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(snake) if args.layout else paint(snake)))
    if args.layout:
        for island in sorted({face.island for face in snake.faces()}):
            spots = np.concatenate([face.uvs for face in snake.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(snake)
