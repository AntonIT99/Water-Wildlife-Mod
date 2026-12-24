"""Yellow-lipped sea krait (Laticauda colubrina): model, texture and animations.

    python tools/species/yellow_lipped_sea_krait.py            writes the three asset files
    python tools/species/yellow_lipped_sea_krait.py --layout   writes a texture that shows the layout instead

A snake of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly
at 0.2. Proportions are measured from photographs of living snakes; head and scales follow a drawing of the
head of the specimen B.M. 1936.7.9.8 (its fig. 142): black cap to 3.6 % of the length, eye at 1.2 %, corner of the mouth at 3 %. Body nearly as wide as
high, because it climbs on land; the tail is a flat upright oar. 21 to 25 rows of scales, broad belly plates.

Every joint of the chain lies in the middle of a black band: a bend never cuts through the edge of one.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_lipped_sea_krait"
WIDTH, HEIGHT = 512, 512
DENSITY = 140       # texels per unit
EYE_DENSITY = 200
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# The chain that bends, with the same names as in the ribbon eel.
CHAIN = ("body", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "rear_3", "rear_4", "tail", "tail_2", "tail_3", "tail_4", "caudal_fin")
JOINTS = tuple(round(float(d), 4) for d in np.linspace(1.42, 14.42, len(CHAIN) - 1))
PERIOD = (JOINTS[-1] - JOINTS[0]) / (len(JOINTS) - 1) / 2     # from one black band to the next: two to a link
NECK = 0.75     # the head turns about this point

# Outline from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.475, 0.547, 0.238, 0.186),
    (0.62, 0.556, 0.226, 0.181),
    (0.90, 0.560, 0.212, 0.166),
    (1.42, 0.574, 0.204, 0.171),
    (3.60, 0.634, 0.200, 0.200),
    (6.80, 0.668, 0.200, 0.220),
    (9.00, 0.664, 0.200, 0.218),
    (11.50, 0.618, 0.200, 0.190),
    (13.30, 0.542, 0.203, 0.150),
    (14.42, 0.490, 0.208, 0.108),
    (14.90, 0.560, 0.202, 0.068),
    (15.45, 0.612, 0.200, 0.046),
    (15.80, 0.578, 0.222, 0.032),
    (15.95, 0.510, 0.275, 0.020),
    (16.00, 0.440, 0.335, 0.008),
])

WIDEST = 3      # point of a half ring; the texture is anchored there
LIP = 4         # the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. A blunt, rounded snout.
SNOUT = [(0.000, 0.408, 0.354, 0.060), (0.050, 0.438, 0.346, 0.106), (0.130, 0.466, 0.340, 0.136), (0.270, 0.507, 0.332, 0.166)]
# The lower jaw: d, half width, height of the lip and of the chin.
JAW = [(0.012, 0.058, 0.352, 0.314), (0.090, 0.114, 0.343, 0.286), (0.260, 0.159, 0.333, 0.254), (0.512, 0.187, 0.326, 0.231)]

# Half a ring as shares of half width and height above the belly: as the corner of the mouth needs it, and of the body.
HEAD_RING = np.array([(0, 1), (0.50, 0.950), (0.88, 0.770), (1, 0.530), (0.985, 0.285), (0.55, 0.080), (0, 0)])
BODY_RING = np.array([(0, 1), (0.47, 0.945), (0.83, 0.755), (1, 0.470), (0.90, 0.190), (0.56, 0), (0, 0)])


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    w, high, low = float(half_width(d)), float(top(d)), float(bot(d))
    ring = HEAD_RING + (BODY_RING - HEAD_RING) * step(0.475, 0.62, d)
    return np.array([(x * w, low + y * (high - low), z(d)) for x, y in ring])


def snout(d, high, lip, w):
    tall = high - lip
    return np.array([(0, high, z(d)), (0.50 * w, high - 0.06 * tall, z(d)), (0.88 * w, high - 0.29 * tall, z(d)), (w, high - 0.64 * tall, z(d)),
                     (0.975 * w, lip, z(d)), (0.50 * w, lip + 0.10 * tall, z(d)), (0, lip + 0.16 * tall, z(d))])


# Rings behind the mouth, bone by bone. The skin lies in five strips; the ring where a new one begins is there twice.
EXTRA = {0: (0.475, 0.62, 0.90), 13: (14.90, 15.45, 15.80, 15.95, 16.00)}
STRIPS = (0, 3, 6, 9, 12)       # the bones they begin with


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


EYE = dict(d=0.197, y=0.427, radius=0.033)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The parts beside the last strip: their top left corners.
LAYOUT = {"jaw": (392, 406), "eye": (470, 430), "palate": (392, 468), "floor": (450, 468)}
GUM = (48, 20)      # the inside of a jaw: from the tip to the throat, from the middle to the lip


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.4, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, round(float((top(d) + bot(d)) / 2), 4), round(z(d), 4)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.330, z(0.465)))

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
        return (x + 1.5 + np.clip(d / 0.52, 0, 1) * (GUM[0] - 3), y + 1.5 + share * (GUM[1] - 3))

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            share = {4: 1.0, 5: 0.5, 6: 0.0}
            at = [p[2] + LENGTH / 2 if i < MOUTH - 1 else (0.34 if n in (0, 3) else 0.52) for n, p in enumerate(points)]
            body.add(points, [gum("palate", d, share[j]) for d, j in zip(at, (k, k, k + 1, k + 1))], outward=(0, -1, -0.3), island="mouth", mirrored=True)
        elif i > MOUTH and k == 5:      # the broad flat belly is one face from side to side; its plates look the same all across
            if side > 0:
                (a, b), across = points[:2], np.array([-1, 1, 1])
                model.mesh(owner[i]).add([a, b, b * across, a * across], flat, outward=(0, -1, 0), island="skin", attrs=attrs)
        else:
            inside = (0, float(np.mean([ring[WIDEST, 1] for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout: the shield above the lip.
    for side in (1, -1):
        for ring in ((0, 1, 5, 6), (1, 2, 3, 4), (1, 4, 5)):
            body.add([every[0][j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 3, loft.flat[0][min(j, LIP - 1)][1]) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend. It shows
    # the black of the band it lies in, and never reaches the edge of that band.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.03 + 0.72 * float(half_width(joint))
        shown = min(reach, 0.065) * DENSITY
        centre = np.array([0, ring[WIDEST, 1], ring[0, 2]])
        inner = (ring - centre) * (0.76, 0.96, 1) + centre - (0, 0, reach)
        across = np.array([-1, 1, 1])
        for a in range(6):
            uvs = [loft.flat[first][a] + (shown, 0), loft.flat[first][a], loft.flat[first][a + 1], loft.flat[first][a + 1] + (shown, 0)]
            if a == 5:
                model.mesh(name).add([inner[5], ring[5], ring[5] * across, inner[5] * across], uvs, outward=(0, -1, 0), island="skin", mirrored=True)
                continue
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[a + 1], inner[a + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open.
    chin = Loft([[(0, lip - 0.012, z(d)), (w, lip, z(d)), (0.84 * w, chin + 0.34 * (lip - chin), z(d)), (0, chin, z(d))] for d, w, lip, chin in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, [gum("floor", p[2] + LENGTH / 2, share) for p, share in zip(points, (0, 0, 1, 1))], outward=(0, 1, 0), island="mouth", mirrored=True)
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in range(4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.004 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = np.array([0, 0, 1.0]) - normal * normal[2]
    back /= np.linalg.norm(back)
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.008) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.012) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=0.0033)
    return model


# ---------------------------------------------------------------------------------------------
# Texture.

BACK, FLANK, LOW, BELLY = (142, 167, 188), (174, 198, 211), (214, 224, 224), (240, 238, 222)
NET, NET_LOW = (92, 122, 150), (188, 194, 188)          # skin between the scales
BLACK, SHEEN, BLACK_NET, BLACK_LOW = (28, 29, 38), (66, 72, 94), (50, 54, 70), (40, 39, 46)
YELLOW, YELLOW_TOP, YELLOW_PALE, SEAM = (244, 218, 104), (232, 204, 92), (250, 234, 158), (166, 136, 56)

ROWS = 11           # rows of scales on half a side, above the belly plates
PLATE = PERIOD / 9  # length of a scale and of a belly plate
BELLY_AT = 0.795    # share of the half girth where the belly plates begin
BAND, BAND_BELOW = 0.134, 0.095     # half length of a black band on the back and on the belly


def band(d):
    """How far a place lies from the middle of the nearest black band."""
    return np.abs((d - JOINTS[0] + PERIOD / 2) % PERIOD - PERIOD / 2)


def scales(d, t):
    """Overlapping scales in staggered rows: the middle of the scale a place belongs to, and how near its free edge the place is (0..1)."""
    row = t / BELLY_AT * ROWS
    d = d - JOINTS[0]       # a scale of every other row lies in the middle of each band
    best, middle, edge = np.full(d.shape, np.inf), np.zeros(d.shape), np.zeros(d.shape)
    # Rhombs: every place belongs to the nearest centre, measured along both diagonals.
    for shift in (0, 1):
        r = np.round((row - shift) / 2) * 2 + shift
        c = (np.round(d / PLATE - shift / 2) + shift / 2) * PLATE
        away = np.abs(row - r) + np.abs(d - c) / (PLATE / 2) * 0.98
        nearer = away < best
        best, middle = np.where(nearer, away, best), np.where(nearer, c, middle)
    return middle + JOINTS[0], best


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    trunk = paint_trunk(d, k, t)
    head = paint_head(x, y, d, k, ring)
    # The cap ends along the edges of the scales.
    return np.where((np.where(t > BELLY_AT, d, scales(d, t)[0]) < 0.60)[..., None], head, trunk)


def paint_trunk(d, k, t):
    middle, away = scales(d, t)
    under = t > BELLY_AT
    plate = ((d - JOINTS[0]) / PLATE + 0.5) % 1.0
    where = np.where(under, np.round((d - JOINTS[0]) / PLATE) * PLATE + JOINTS[0], middle)
    # A band follows the edges of the scales, and is a little shorter below.
    reach = np.interp(t, [0.0, 0.45, 0.80, 1.0], [BAND, BAND, BAND_BELOW + 0.012, BAND_BELOW])
    black = band(where) < reach
    # behind the last band the tip of the tail is pale
    black &= d < JOINTS[-1] + 2.5 * PERIOD

    form = noise(d * 1.7, t * 3, 3) - 0.5
    pale = ramp(t, [0.0, 0.30, 0.55, 0.74, 0.86, 1.0], [BACK, BACK, FLANK, LOW, BELLY, BELLY])
    oar = step(14.3, 14.9, d)
    pale = mix(pale, ramp(t, [0.0, 0.5, 1.0], [(196, 210, 216), (226, 230, 224), (236, 234, 220)]), 0.75 * oar)
    pale = pale * (1 + 0.08 * form)[..., None]
    net = ramp(t, [0.0, 0.40, 0.72], [NET, (112, 142, 166), NET_LOW])
    lines = np.where(under, (plate < 0.13) * 0.45, step(0.80, 0.98, away) * 0.62)
    pale = mix(pale, net, lines)
    pale = mix(pale, (236, 244, 248), 0.20 * step(0.45, 0.15, away) * ~under)

    dark = ramp(t, [0.0, 0.16, 0.34, 0.60, 1.0], [(34, 36, 46), SHEEN, (44, 47, 62), BLACK, BLACK_LOW])
    dark = mix(dark, BLACK_NET, np.where(under, (plate < 0.13) * 0.5, step(0.80, 0.98, away) * 0.55))
    colour = np.where(black[..., None], dark, pale)
    # a thin shadow where the plates of the belly meet the flank
    return mix(colour, (120, 128, 128), 0.22 * (np.abs(t - BELLY_AT) < 0.010) * ~black)


def line(px, py, points, width=0.0045):
    return paintkit.polyline_distance(px, py, points)[0] < width


def paint_head(x, y, d, k, ring):
    """Yellow snout and lip, a black cap, and a yellow arm above each eye that reaches back over the temple."""
    shape = (*d.shape, 3)
    ahead = ring < MOUTH
    high = np.where(d < 0.475, np.interp(d, *np.array(SNOUT + [(0.475, 0.547, 0, 0)]).T[:2]), top(d))
    lip = np.interp(d, [s[0] for s in SNOUT] + [0.475], [s[2] for s in SNOUT] + [0.326])
    yellow = ramp(k, [0.0, 1.5, 3.0, 4.0], [YELLOW_TOP, YELLOW, YELLOW, YELLOW_PALE])
    yellow = yellow * (1 + 0.06 * (noise(d * 16, y * 16, 6) - 0.5))[..., None]
    # shields of the snout and of the lip
    seams = line(d, x, [(0.052, 0.0), (0.060, 0.05), (0.050, 0.10)]) * (k < 2.2)
    seams |= line(d, x, [(0.118, 0.0), (0.112, 0.06), (0.128, 0.11)]) * (k < 2.2)
    seams |= (x < 0.0072) * (k < 1) * (d < 0.186)
    seams |= np.any([np.abs(d - at) < 0.0042 for at in (0.098, 0.160, 0.225, 0.295, 0.365)], axis=0) * (y < lip + 0.048) * (k > 2)
    seams |= (np.abs(y - lip - 0.050) < 0.004) * (d > 0.07) * (d < 0.38) * (k > 2)
    yellow = mix(yellow, SEAM, 0.42 * seams)

    black = ramp(k, [0.0, 0.8, 1.8, 3.0, 6.0], [(38, 40, 50), (62, 67, 86), (44, 47, 60), BLACK, BLACK_LOW])
    shields = line(d, x, [(0.300, 0.0), (0.268, 0.055), (0.186, 0.060)]) | line(d, x, [(0.300, 0.0), (0.370, 0.075), (0.470, 0.085)])
    shields |= line(d, x, [(0.395, 0.0), (0.480, 0.050)]) | ((x < 0.0072) & (d > 0.30) & (d < 0.40))
    black = mix(black, (78, 84, 104), 0.45 * shields * (k < 2.4))
    _, away = scales(d, np.clip(k / 6, 0, 1) * BELLY_AT)
    black = mix(black, BLACK_NET, 0.45 * step(0.80, 0.98, away) * (d > 0.44))

    # The cap begins behind the snout, between the arms; it closes behind them.
    front = 0.186 + 0.010 * step(0.03, 0.07, x)
    arm = (k > np.interp(d, [0.18, 0.27, 0.40, 0.435], [0.95, 1.12, 1.34, 1.60])) & (k < np.interp(d, [0.18, 0.27, 0.40, 0.435], [2.40, 2.16, 2.18, 1.95])) & (d < 0.435)
    # The stripe through the eye: a point in front of it, broad on the temple.
    stripe = np.abs(y - np.interp(d, [0.08, 0.197, 0.42], [0.402, 0.424, 0.432])) < np.interp(d, [0.095, 0.13, 0.165, 0.23, 0.30, 0.42], [0, 0.006, 0.012, 0.026, 0.040, 0.060])
    lips = (y < lip + np.interp(d, [0.10, 0.30, 0.38, 0.435], [0.060, 0.044, 0.034, 0.0])) & (k > 2) & (d < 0.435)
    dark = ((d > front) & ~arm & ~lips & ((k < 2.4) | stripe | (d > 0.30))) | (stripe & (d > 0.095) & ~lips & ~arm)
    colour = np.where(dark[..., None], black, yellow)
    # the nostril, on the side of the snout
    colour = mix(colour, (44, 34, 24), 0.92 * (np.maximum(np.abs(d - 0.056), np.abs(y - 0.404)) < 0.0082))
    colour = mix(colour, SEAM, 0.40 * (y < lip + 0.006) * ahead)
    # the hollow round the eye
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (74, 62, 34), 0.60 * step(1.38, 1.16, socket) * (k > 1.6) * ahead)
    # Behind the corner of the mouth all is black but the throat, which is pale in the middle.
    throat = (ring >= MOUTH) & (k > 5.0 + 0.8 * step(0.47, 0.57, d))
    return np.where(throat[..., None], np.broadcast_to(np.array(YELLOW_PALE, float), shape), colour)


def paint_jaw(attrs):
    """Yellow lip and tip, a black stripe along the side, a pale yellow chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0], [YELLOW, YELLOW, YELLOW_PALE, YELLOW_PALE])
    seams = np.any([np.abs(d - at) < 0.0042 for at in (0.10, 0.17, 0.24, 0.31, 0.38)], axis=0) * (k < 1.45)
    seams |= (np.abs(d - 0.20 - 0.05 * (k - 2)) < 0.004) & (k > 2.4)
    colour = mix(colour, SEAM, 0.40 * seams)
    wide = np.interp(d, [0.10, 0.16, 0.30, 0.50], [0.0, 0.18, 0.42, 0.75])
    dark = np.abs(k - np.interp(d, [0.1, 0.5], [1.72, 1.80])) < wide
    dark |= d > 0.435 + 0.04 * step(1.6, 2.6, k)        # black behind the corner of the mouth, as the temple above it
    dark &= k < 2.75
    return np.where(dark[..., None], ramp(k, [1, 2, 3], [(44, 46, 58), BLACK, BLACK_LOW]), colour)


def paint_eye(attrs):
    """Small and dark: a round pupil in a dim iris with a thin lighter ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(96, 92, 88), (78, 76, 78), (58, 58, 64)])
    colour = np.where((np.abs(radius - 0.60) < 0.09)[..., None], (134, 130, 118), colour)
    colour = np.where((radius < 0.52)[..., None], (10, 10, 14), colour)
    colour = np.where((radius > 0.88)[..., None], (36, 34, 36), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.14)[..., None], (232, 240, 246), colour), radius <= 1.03


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: pale pink, dark in the throat
    for name in ("palate", "floor"):
        px, py = LAYOUT[name]
        vs, us = np.mgrid[0:GUM[1], 0:GUM[0]]
        us, vs = us / (GUM[0] - 1), vs / (GUM[1] - 1)
        flesh = ramp(vs, [0.0, 0.35, 0.80, 1.0], [(206, 146, 144), (228, 176, 170), (236, 196, 184), (240, 220, 160)])
        flesh = mix(flesh, (84, 38, 44), 0.92 * step(0.62, 0.95, us) * step(1.60, 0.9, vs))
        flesh = mix(flesh, YELLOW_PALE, us < 0.05)
        colour[py:py + GUM[1], px:px + GUM[0]], alpha[py:py + GUM[1], px:px + GUM[0]] = flesh, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Every link gets a heading in space; the turns of the bones follow from it. All waves lie flat: a snake bends
# to the sides.

PIVOTS = np.array([(0, float(top(d) + bot(d)) / 2, z(d)) for d in (NECK, *JOINTS, LENGTH)])
MIDDLES = np.array([JOINTS[0] / 2, *((np.array(JOINTS) + np.array([*JOINTS[1:], LENGTH])) / 2)]) / LENGTH     # of the links, as shares of the length
WEIGHTS = np.array([JOINTS[0], *np.diff([*JOINTS, LENGTH])]) / LENGTH


def turned(pitch=0.0, yaw=0.0):
    """A heading in degrees: nose up, then turned about the vertical."""
    a, b = np.radians((pitch, yaw))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return ry @ rx


def bone_values(headings):
    """What the file says for each bone so that the links point along these headings."""
    values, before = [], np.eye(3)
    for heading in headings:
        q = before.T @ heading
        values.append((-np.degrees(np.arctan2(q[2, 1], q[2, 2])), np.degrees(np.arcsin(np.clip(q[2, 0], -1, 1))), np.degrees(np.arctan2(q[1, 0], q[0, 0]))))
        before = heading
    return values


def places(headings):
    """Where the pivots lie, seen from the first one."""
    spots = [np.zeros(3)]
    for i, heading in enumerate(headings):
        spots.append(spots[-1] + heading @ (PIVOTS[i + 1] - PIVOTS[i]))
    return np.array(spots)


def centred(headings, height=None):
    """The place of the root that keeps the middle of the animal's weight where it is at rest. With `height`, the belly of the
    third link lies that high above the ground instead of where it is in the model."""
    spots = places(headings) + PIVOTS[0]
    middles = (spots[:-1] + spots[1:]) / 2
    middles[0] = spots[0]
    x, _, along = WEIGHTS @ middles
    rise = 0.0 if height is None else height - float(bot(JOINTS[2])) + PIVOTS[3, 1] - spots[3, 1]
    return -x, rise, -along


def follow(clip, headings, position):
    """`headings(phase)` gives the heading of each link, `position(phase)` the place of the root."""
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: bone_values(headings(phase))[i])

    def place(phase):
        x, y, along = position(phase)
        return -x, y, along         # the file's X has the opposite sign
    clip.track("root", "position", place)
    return clip


def wave(head, tail, length, bend=1.0):
    """Headings of a wave running down the body. `head` and `tail` are its steepest slope there in degrees, `length` the
    wave's length as a share of the animal."""
    slopes = head + (tail - head) * MIDDLES ** bend
    return lambda phase: [turned(0, yaw) for yaw in slopes * np.cos(2 * np.pi * (phase - MIDDLES / length))]


def swimming(clip, headings):
    return follow(clip, headings, lambda phase: centred(headings(phase)))


CRAWL_SLOPE, CRAWL_WAVE = np.radians(50.0), 10.6      # steepest slope of the track, and the way along it from one wave to the next
FINE = 2000


def track():
    """The winding track of one wave, as (sideways, back) for every step along it."""
    u = (np.arange(FINE) + 0.5) / FINE
    slope = CRAWL_SLOPE * np.cos(2 * np.pi * u)
    way = np.stack([np.sin(slope), np.cos(slope)], axis=1) * CRAWL_WAVE / FINE
    return np.concatenate([[(0, 0)], np.cumsum(way, axis=0)])


TRACK = track()


def on_track(way):
    """A place on the endless track."""
    turns, rest = np.divmod(way / CRAWL_WAVE, 1.0)
    at = np.arange(FINE + 1) / FINE
    return np.array([np.interp(rest, at, TRACK[:, 0]), np.interp(rest, at, TRACK[:, 1]) + turns * TRACK[-1, 1]])


def crawl_pose(phase):
    """The whole body glides along one track, which lies still on the ground while the animal moves ahead: seen from
    the animal, the track slides back. Returns the headings and the place of the root."""
    way = np.array([NECK, *JOINTS, LENGTH]) - phase * CRAWL_WAVE
    spots = np.array([on_track(w) for w in way])
    steps = np.diff(spots, axis=0)
    yaws = np.degrees(np.arctan2(steps[:, 0], steps[:, 1]))
    pitches = [9.0, 4.0] + [0.0] * (len(CHAIN) - 2)      # the head is held a little above the ground
    headings = [turned(p, y) for p, y in zip(pitches, yaws)]
    # The mean speed taken away, the neck moves as its place on the track does.
    shift = centred(headings, 0.0)
    middle = np.mean(TRACK[:-1, 0])
    neck = spots[0] + (0, phase * TRACK[-1, 1])
    start = on_track(NECK)[1]
    mean = np.mean([on_track(NECK - p)[1] + p / CRAWL_WAVE * TRACK[-1, 1] - start for p in np.arange(64) / 64 * CRAWL_WAVE])
    length = TRACK[-1, 1] / CRAWL_WAVE      # how much shorter the winding body is
    along = neck[1] - start - mean + (PIVOTS[0, 2] * length - PIVOTS[0, 2])
    return headings, (neck[0] - middle, shift[1], along)


# At rest: how far each joint turns, in degrees. Two easy bends, the head laid beside the body.
RESTING = (14, 30, 36, 37, 36, 28, 4, -26, -36, -38, -37, -33, -24)
REST_YAW = -100


def rest_pose(phase):
    breath = animkit.sine(phase)
    yaws = [REST_YAW + 5.0 * animkit.sine(phase, 1, 60)]
    for i, turn in enumerate(RESTING):
        yaws.append((REST_YAW if i == 0 else yaws[-1]) + turn + 0.7 * animkit.sine(phase, 1, 40 * i) * np.interp(i, [0, 2, 10, 12], [0, 1, 1, 0.3]))
    pitches = [4.0 + 1.6 * breath, 2.0 + 0.8 * breath] + [0.0] * (len(CHAIN) - 2)
    return [turned(p, y) for p, y in zip(pitches, yaws)]


def animations():
    clips = {
        # Hanging in the water: a slow, easy S.
        "idle": swimming(animkit.Clip(4.0, 40), wave(9, 24, 0.85)),
        # Cruising: 1.2 beats a second, a wave and a half on the body.
        "swim": swimming(animkit.Clip(0.8333, 32), wave(13, 42, 0.64, bend=0.8)),
        # Fleeing: four beats a second.
        "dart": swimming(animkit.Clip(0.25, 20), wave(12, 40, 0.70, bend=0.7)),
        # On land: the body follows the head along one track, flat on the ground.
        "crawl": follow(animkit.Clip(1.0, 32), lambda phase: crawl_pose(phase)[0], lambda phase: crawl_pose(phase)[1]),
        # Lying on the ground, breathing slowly.
        "rest": follow(animkit.Clip(5.0, 40), rest_pose, lambda phase: centred(rest_pose(phase), 0.0)),
    }
    # The mouth held open.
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    snake = build()
    print(f"{len(snake.faces())} faces, {snake.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in snake.faces()}):
            spots = np.concatenate([face.uvs for face in snake.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(snake)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", snake.json(bounds=(3, 2.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(snake) if args.layout else paint(snake)))
