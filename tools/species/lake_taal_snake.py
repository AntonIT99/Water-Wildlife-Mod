"""Lake Taal snake, Garman's sea snake (Hydrophis semperi): model, texture and animations.

    python tools/species/lake_taal_snake.py            writes the three asset files
    python tools/species/lake_taal_snake.py --layout   writes a texture that shows the layout instead

An adult of 65 cm total length at real size: 16 units to the block, so 10.4 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly at 0.2.
The head is small and hardly wider than the neck, the front of the body thin; behind the middle it is twice as deep
and flattened from the sides. The tail is an upright oar, a ninth of the length.

The bands follow a photograph of a living snake in the lake: fifty-five from the nape to the tip of the tail, pale
and wide on the flank, thin or broken on the back, with edges stepped along the scales; the first ones are open above.
Every joint of the chain lies in the middle of a dark space: a bend never cuts through a band.

Male and female look alike.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lake_taal_snake"
WIDTH, HEIGHT = 512, 384
DENSITY = 160       # texels per unit
EYE_DENSITY = 280
LENGTH = 10.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline from the corner of the mouth on: height of back and belly, half width, and how narrow the belly is
# (0: broad and flat as under the head, 1: a keel).
OUTLINE = Profile(("top", "bot", "w", "keel"), [
    (0.31, 0.540, 0.345, 0.106, 0.0),
    (0.42, 0.546, 0.339, 0.111, 0.0),
    (0.62, 0.539, 0.336, 0.099, 0.0),
    (1.00, 0.540, 0.332, 0.097, 0.1),
    (1.90, 0.556, 0.312, 0.108, 0.25),
    (3.20, 0.588, 0.268, 0.130, 0.4),
    (4.80, 0.614, 0.222, 0.150, 0.5),
    (6.20, 0.619, 0.200, 0.154, 0.5),
    (7.50, 0.604, 0.208, 0.142, 0.5),
    (8.55, 0.560, 0.246, 0.112, 0.6),
    (9.28, 0.514, 0.282, 0.066, 0.8),
    (9.64, 0.548, 0.254, 0.040, 1.0),
    (10.02, 0.560, 0.242, 0.028, 1.0),
    (10.27, 0.520, 0.282, 0.019, 1.0),
    (10.40, 0.444, 0.360, 0.006, 1.0),
])
# The chain that bends: a wave of the body spans about nine links, or it would look like a folding rule.
CHAIN = ("body", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "rear_3", "rear_4", "tail", "tail_2", "tail_3", "tail_4", "caudal_fin")
JOINTS = tuple(round(float(d), 3) for d in np.linspace(1.00, 9.64, len(CHAIN) - 1))
PERIOD = (JOINTS[-1] - JOINTS[0]) / (len(JOINTS) - 1) / 4     # from one band to the next: four to a link
NECK = 0.53     # the head turns about this point

WIDEST = 3      # of the seven points of a half ring; the texture is anchored there
LIP = 4         # the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. Short, with a rounded snout.
SNOUT = [(0.000, 0.448, 0.411, 0.044), (0.055, 0.479, 0.408, 0.073), (0.130, 0.505, 0.406, 0.092), (0.220, 0.528, 0.404, 0.102)]
# The lower jaw: d, half width, height of the lip and of the chin.
JAW = [(0.012, 0.041, 0.414, 0.384), (0.085, 0.074, 0.410, 0.362), (0.220, 0.098, 0.407, 0.347), (0.345, 0.104, 0.399, 0.341)]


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
EXTRA = {0: (0.31, 0.42), 12: (9.28,), 13: (10.02, 10.27, 10.40)}
STRIPS = (0, 4, 8, 12)       # the bones they begin with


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


EYE = dict(d=0.148, y=0.462, radius=0.021)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The parts beside the last strip: their top left corners.
LAYOUT = {"jaw": (260, 290), "cap": (340, 290), "eye": (365, 290), "palate": (260, 340), "floor": (320, 340)}
GUM = (48, 20)      # the inside of a jaw: from the tip to the throat, from the middle to the lip


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.41, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, round(float((top(d) + bot(d)) / 2), 4), round(z(d), 4)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.398, z(0.33)))

    every, stretches, cuts = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    y = 2
    for first, last in zip(cuts, cuts[1:]):
        flat = np.concatenate(loft.flat[first:last])
        low, high = flat.min(axis=0), flat.max(axis=0)
        loft.flat[first:last] = [flat + np.array([2, y]) - low for flat in loft.flat[first:last]]
        y += int(np.ceil(high[1] - low[1])) + 4

    def gum(part, d, share):
        """The inside of the mouth at a distance from the tip, and a share of the way from its middle to the lip."""
        x, y = LAYOUT[part]
        return (x + 1.5 + np.clip(d / 0.36, 0, 1) * (GUM[0] - 3), y + 1.5 + share * (GUM[1] - 3))

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            share = {4: 1.0, 5: 0.5, 6: 0.0}
            at = [p[2] + LENGTH / 2 if i < MOUTH - 1 else (0.24 if n in (0, 3) else 0.36) for n, p in enumerate(points)]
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
    # It shows the dark skin behind the joint once more, and never reaches the next band. The keel and the thin
    # oar open too little to need one.
    for name, joint in zip(CHAIN[1:-1], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.03 + 0.45 * float(half_width(joint))
        shown = min(reach, 0.020) * DENSITY
        centre = np.array([0, ring[WIDEST, 1], ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.97, 1) + centre - (0, 0, reach)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            uvs = [loft.flat[first][a] + (shown, 0), loft.flat[first][a], loft.flat[first][b], loft.flat[first][b] + (shown, 0)]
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
                  without=("jaw",), tolerance=0.0027)
    return model


# ---------------------------------------------------------------------------------------------
# Texture.

BLACK, SHEEN, RIDGE, UNDER = (31, 34, 42), (66, 72, 84), (48, 53, 63), (38, 41, 48)
NET = (19, 21, 28)              # skin between the dark scales
PALE_TOP, PALE, PALE_LOW = (186, 188, 158), (238, 234, 190), (228, 232, 214)
PALE_NET = (158, 158, 124)      # and between the pale ones
UMBER, UMBER_LIGHT, OCHRE = (46, 38, 38), (76, 66, 64), (168, 146, 88)
HEAD_NET = (24, 20, 22)


def scales(u, v, long=5.4, high=4.6):
    """Small six-sided scales side by side, in texels: 1 on the seams between them, 0 inside, a number for each scale, and
    how far back its middle lies from the place."""
    far, tone, ahead = [], [], []
    row = np.floor(v / high)
    for i in (-1, 0, 1):
        r = row + i
        shift = 0.5 * (r % 2)
        c = np.floor(u / long - shift + 0.5)
        for j in (-1, 0, 1):
            far.append(np.hypot(u - (c + j + shift) * long, v - (r + 0.5) * high))
            tone.append(paintkit.cell_random(c + j, r, 5))
            ahead.append((c + j + shift) * long - u)
    far, order = np.array(far), np.argsort(far, axis=0)
    near, second = (np.take_along_axis(far, order[i:i + 1], axis=0)[0] for i in (0, 1))
    tone, ahead = (np.take_along_axis(np.array(values), order[:1], axis=0)[0] for values in (tone, ahead))
    return (second - near < 1.2).astype(float), tone, ahead


# The large shields on top of the head, from above: polylines of (d, distance from the middle).
SHIELDS = [[(0.056, 0.0), (0.053, 0.050)], [(0.112, 0.0), (0.124, 0.030), (0.116, 0.072)],
           [(0.124, 0.030), (0.212, 0.033), (0.246, 0.0)], [(0.212, 0.033), (0.218, 0.070)],
           [(0.218, 0.070), (0.292, 0.076), (0.350, 0.043), (0.355, 0.0)]]


def bands(d, t):
    """Where the pale bands lie. `d` is the middle of the scale, `t` the share of the girth from the back to the belly."""
    at = (d - JOINTS[0]) / PERIOD
    number = np.floor(at)
    lot, other, third = (paintkit.cell_random(number + 40, 0, seed) for seed in (11, 12, 13))
    tail = step(9.1, 9.5, d)
    # Half the width as a share of the period: thin on the back, widest low on the flank.
    wide = np.stack([0.12 + 0.03 * lot, 0.16 + 0.03 * lot, 0.205 + 0.04 * lot, 0.225 + 0.04 * lot, 0.24 + 0.05 * third])
    stops = np.array([0.0, 0.16, 0.36, 0.68, 1.0])
    k = np.clip(np.searchsorted(stops, t, side="right") - 1, 0, 3)
    share = (t - stops[k]) / (stops[k + 1] - stops[k])
    half = np.take_along_axis(wide, k[None], axis=0)[0] * (1 - share) + np.take_along_axis(wide, k[None] + 1, axis=0)[0] * share
    half = np.minimum(half * (0.82 + 0.34 * third) * (1 - 0.18 * tail), 0.33)
    # Open on the back: all of the first ones, later on one in five.
    gap = np.where(d < 1.75, 0.13 - 0.05 * step(0.9, 1.75, d), np.where((other < 0.20) & (d < 9.2), 0.07, -1.0))
    lean = 0.10 * (t - 0.35)        # they hang back a little towards the back of the snake
    return (np.abs(at - number - 0.5 - 0.07 * (other - 0.5) + lean) < half) & (t > gap) & (d > 0.42) & (d < LENGTH - 0.09)


def paint_skin(attrs, uv):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    head = ring < MOUTH
    seam, tone, ahead = scales(uv[..., 0], uv[..., 1])
    scaled = step(0.30, 0.44, d + 0.5 * np.maximum(0.44 - y, 0))      # shields on the head, small scales from the nape on

    # Dark skin: softly lighter where the flank turns to the light, so that it stays round and not a flat black hole.
    dark = ramp(t, [0.0, 0.08, 0.24, 0.46, 0.72, 1.0], [RIDGE, SHEEN, SHEEN, BLACK, BLACK, UNDER])
    dark = dark * (1 + 0.14 * (tone - 0.5) * scaled)[..., None]
    dark = mix(dark, NET, 0.42 * seam * scaled)
    # The bands: clearest on the flank, dusky on the back, a touch bluer below.
    pale = ramp(t, [0.0, 0.12, 0.26, 0.62, 0.85, 1.0], [PALE_TOP, PALE_TOP, PALE, PALE, PALE_LOW, PALE_LOW])
    pale = pale * (1 + 0.08 * (tone - 0.5))[..., None]
    pale = mix(pale, PALE_NET, 0.34 * seam)
    colour = np.where(bands(d + ahead / DENSITY, t)[..., None], pale, dark)

    # The head is a warmer, brownish black.
    umber = ramp(k, [0.0, 0.8, 1.8, 3.0, 6.0], [UMBER, UMBER_LIGHT, UMBER_LIGHT, UMBER, UMBER])
    umber = umber * (1 + 0.10 * (noise(d * 22, x * 22, 7) - 0.5))[..., None]
    umber = mix(umber, HEAD_NET, 0.35 * seam * scaled)
    colour = mix(colour, umber, step(0.47, 0.34, d) * (d < 0.47))
    on_top = k < 2.1
    # A dull yellowish mark across the snout, and a clearer one behind the eye.
    mark = step(0.034, 0.018, np.abs(d - 0.086 - 0.15 * x)) * step(0.072, 0.050, x) * (k < 2.2) * head
    colour = mix(colour, OCHRE, 0.30 * mark)
    streak = np.hypot((d - 0.232) / 0.050, (y - 0.466 + 0.10 * (d - 0.232)) / 0.0135) < 1
    colour = mix(colour, OCHRE, 0.85 * streak * (k > 1.5))
    # Seams of the shields, nostrils on top, shields of the lip.
    plates = np.min([paintkit.polyline_distance(d, x, line)[0] for line in SHIELDS], axis=0)
    colour = mix(colour, HEAD_NET, 0.62 * (plates < 0.0038) * on_top * (d < 0.37))
    nostril = np.hypot((d - 0.034) / 0.0105, (x - 0.024) / 0.0085)
    colour = mix(colour, (104, 94, 88), 0.55 * (np.abs(nostril - 1.45) < 0.40) * on_top)
    colour = np.where((nostril < 1)[..., None] & on_top[..., None], (6, 6, 8), colour)
    lip = np.interp(d, *np.array([*SNOUT, (0.31, 0, 0.396, 0)]).T[[0, 2]])
    bars = np.min([np.abs(d + 0.25 * (y - 0.42) - at) for at in (0.045, 0.088, 0.130, 0.172, 0.216, 0.262)], axis=0)
    colour = mix(colour, (92, 80, 74), 0.40 * (y < lip + 0.030) * (d < 0.31) * (k > 2))      # the lip is a little paler
    colour = mix(colour, HEAD_NET, 0.55 * ((bars < 0.0032) & (y < lip + 0.032)) * (d < 0.30) * (k > 2))
    # The edge of the lip, and the line on which the mouth closes behind it.
    colour = mix(colour, (12, 10, 12), 0.60 * (y < lip + 0.005) * head)
    crease = paintkit.polyline_distance(d, y, [(0.26, 0.400), (0.31, 0.397), (0.355, 0.404)])[0]
    colour = mix(colour, (12, 10, 12), 0.70 * (crease < 0.0040) * (ring >= MOUTH - 1))
    # The hollow round the eye: a thin lighter ring, or the dark eye would be lost on the dark head.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (122, 106, 84), 0.55 * (np.abs(socket - 1.24) < 0.17) * (k > 2) * (d < 0.3))


def paint_jaw(attrs, uv):
    """Dark as the head, with the shields of the lower lip and a slightly paler chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.7, 2.2, 3.0], [(70, 60, 57), UMBER, UMBER, (62, 54, 52)])
    bars = np.min([np.abs(d - at) for at in (0.036, 0.080, 0.122, 0.165, 0.21, 0.26)], axis=0)
    colour = mix(colour, HEAD_NET, 0.55 * (bars < 0.0032) * (k < 2.05))
    colour = mix(colour, HEAD_NET, 0.50 * (np.abs(k - 2.05) < 0.10))
    colour = mix(colour, HEAD_NET, 0.45 * (x < 0.0040))
    return mix(colour, (12, 10, 12), 0.45 * (k < 1.20))


def paint_eye(attrs, uv):
    """A small dark eye: a brown iris that hardly shows, a round pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(126, 104, 72), (102, 84, 60), (72, 60, 48)])
    colour = np.where((radius < 0.56)[..., None], (9, 9, 12), colour)
    colour = np.where((radius > 0.90)[..., None], (40, 33, 31), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.16)[..., None], (232, 238, 242), colour)


def paint_cap(attrs, uv):
    """The shield at the tip of the snout."""
    y = attrs[..., 1]
    colour = ramp(y, [0.411, 0.448], [(86, 75, 70), UMBER_LIGHT])
    return mix(colour, (12, 10, 12), 0.55 * (y < 0.4155))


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
        flesh = ramp(vs, [0.0, 0.35, 0.66, 0.84, 1.0], [(206, 146, 142), (228, 176, 166), (226, 180, 166), UMBER, UMBER])
        flesh = mix(flesh, (112, 48, 54), 0.90 * step(0.60, 0.96, us) * step(1.1, 0.5, vs))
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
    deep = np.array([float(top(d) - bot(d)) / 2 for d in (NECK, *JOINTS, LENGTH - 0.13)])
    way = np.diff(PIVOTS, axis=0)
    straight = np.degrees(np.arctan2(way[:, 1], way[:, 2]))
    resting = np.degrees(np.arctan2(np.diff(deep), way[:, 2]))
    return straight - resting, deep[0]


def animations():
    clips = {}
    # Hanging in the water: a loose S that hardly moves.
    sway = wave(6, 11, 0.85)
    pose = np.interp(MIDDLES, [0, 0.15, 1], [0.45, 1, 0.75]) * 34 * np.cos(2 * np.pi * MIDDLES / 0.70 + 0.4)
    clips["idle"] = follow(animkit.Clip(4.0, 32), level(lambda phase: pose + sway(phase)), lambda phase: 0.03 * animkit.sine(phase))

    # Swimming: one and a half waves on the body, growing towards the oar, just over one beat a second.
    clips["swim"] = follow(animkit.Clip(0.92, 32), level(wave(13, 43, 0.62, bend=0.8)))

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
