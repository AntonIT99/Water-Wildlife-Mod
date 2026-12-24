"""Electric eel (Electrophorus electricus): model, texture and animations.

    python tools/species/electric_eel.py            writes the three asset files
    python tools/species/electric_eel.py --layout   writes a texture that shows the layout instead

No eel but a knifefish. A grown one of 150 cm total length at real size: 16 units to the block, so 24 units from the
tip of the lower jaw to the end of the tail. Lengths below are `d`, units behind that tip; heights are `y` above the
entity's origin. Proportions follow photographs of living fish and a measured side view: pectoral fin at 10 % of the
length, greatest depth and width near 9 % just behind it, anal fin from 19 % to the very tip. There is no dorsal fin,
no pelvic fin and no tail fin; the fish swims with waves along the anal fin while its body stays nearly straight.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "electric_eel"
WIDTH, HEIGHT = 512, 336
DENSITY = 40        # texels per unit: a texel is about 1.6 mm of fish
EYE_DENSITY = 70
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fin from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.66, 1.66, 0.62, 0.740),
    (1.25, 1.91, 0.42, 0.905),
    (1.95, 2.12, 0.28, 1.000),
    (2.90, 2.28, 0.20, 1.020),
    (4.60, 2.30, 0.27, 0.985),
    (6.60, 2.22, 0.41, 0.910),
    (9.50, 2.15, 0.50, 0.810),
    (12.40, 2.10, 0.55, 0.690),
    (15.30, 2.03, 0.58, 0.550),
    (18.20, 1.92, 0.61, 0.415),
    (20.30, 1.75, 0.64, 0.300),
    (22.00, 1.50, 0.67, 0.195),
    (23.00, 1.20, 0.73, 0.105),
    (23.62, 0.86, 0.78, 0.022),
    (23.66, 0.82, 0.82, 0.0),
    (23.85, 0.72, 0.72, 0.0),
    (24.00, 0.52, 0.52, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "rear", "tail", "caudal_fin")
JOINTS = (6.60, 12.40, 18.20)
NECK = 3.60     # the head turns about this point

# Cross-sections: for the eight points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. At the corner of the mouth its sixth point is the lip; the head is broad and
# flat, the trunk a cylinder, the rear pressed flat from the sides.
MOUTH_SHAPE = np.array([(0.36, 0.022), (0.66, 0.100), (0.88, 0.235), (0.98, 0.390), (1.00, 0.550), (0.98, 0.702), (0.80, 0.870), (0.42, 0.972)])
FRONT_SHAPE = np.array([(0.34, 0.030), (0.64, 0.118), (0.87, 0.262), (0.985, 0.430), (0.985, 0.600), (0.85, 0.780), (0.61, 0.910), (0.31, 0.978)])
REAR_SHAPE = np.array([(0.32, 0.036), (0.60, 0.125), (0.83, 0.258), (0.97, 0.405), (1.00, 0.560), (0.88, 0.720), (0.64, 0.865), (0.33, 0.965)])
WIDEST = 5      # index of the widest point: the texture is anchored there
LIP = 6         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width, how far its sides lie behind its middle. Low, very
# broad and rounded like a U from above.
SNOUT = [(0.060, 1.360, 1.060, 0.330, 0.110), (0.160, 1.480, 1.050, 0.520, 0.090), (0.380, 1.580, 1.005, 0.665, 0.030)]
SNOUT_SHAPE = np.array([(0.38, 0.030), (0.70, 0.130), (0.90, 0.320), (0.98, 0.540), (1.00, 0.770), (0.98, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin, sweep. It is a little longer than the upper one.
JAW = [(0.004, 0.300, 1.058, 0.850, 0.110), (0.110, 0.510, 1.046, 0.730, 0.100), (0.360, 0.672, 1.000, 0.668, 0.030), (0.740, 0.752, 0.915, 0.600, 0.0)]

# Depth of the anal fin below the belly.
FIN = ([4.55, 4.75, 5.10, 5.70, 6.60, 8.00, 12.4, 18.2, 21.0, 22.4, 23.0, 23.35, 23.62, 23.85, 23.95, 24.0],
       [0.0, 0.10, 0.22, 0.34, 0.43, 0.50, 0.55, 0.585, 0.59, 0.57, 0.53, 0.49, 0.44, 0.32, 0.16, 0.0])
FIN_START = FIN[0][0]
FIN_ROOM = 0.63     # depth of its strip on the texture
FIN_ROOT = 0.17     # how deep it stands in the body
FIN_OVERLAP = 0.26  # how far a piece reaches under the next: their roots part when a wave runs along, and must not show a slit
# Its pieces, each a bone of its own so that a wave can run along: name, bone they hang on, first and last d.
PIECES = [("anal_fin_front", "body", FIN_START, 6.60), ("anal_fin", "rear", 6.60, 9.50), ("anal_fin_2", "rear", 9.50, 12.40),
          ("anal_fin_tail", "tail", 12.40, 15.30), ("anal_fin_tail_2", "tail", 15.30, 18.20),
          ("anal_fin_end", "caudal_fin", 18.20, 21.10), ("anal_fin_end_2", "caudal_fin", 21.10, LENGTH)]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.06, 0.16, 0.38, 0.66], [1.060, 1.050, 1.005, 0.930])


def section(d):
    """Half ring of the trunk."""
    ahead, behind = np.interp(d, [0.66, 1.60], [1.0, 0.0]), np.interp(d, [6.0, 15.0], [0.0, 1.0])
    shape = MOUTH_SHAPE * ahead + REAR_SHAPE * behind + FRONT_SHAPE * (1 - ahead - behind)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w, sweep):
    arch = np.interp(d, [0.06, 0.30], [0.2, 1.0])
    palate = [(0.66 * w, lip + 0.05 * arch, z(d)), (0.34 * w, lip + 0.08 * arch, z(d)), (0, lip + 0.09 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(0.66, 1.25, 1.95, 2.90, 4.60), (6.60, 9.50), (12.40, 15.30), (18.20, 20.30, 22.00, 23.00, 23.62)]
SECOND_STRIP = 2        # the bone it begins with


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) if i == SECOND_STRIP else len(result) - 1
        for d in stations[(0 if i in (0, SECOND_STRIP) else 1):]:
            result.append(section(d))
        if i < len(JOINTS):
            result.append(section(JOINTS[i]))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.80, y=1.385, radius=0.075)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (2.44, 0.98)     # the slit just before the pectoral fin

# Plane of the right pectoral fin: origin, direction of the fin.
PECTORAL_ORIGIN = np.array([0.965, 0.92, z(2.58)])
PECTORAL_ALONG = np.array([0.50, -0.42, 0.76]) / np.linalg.norm([0.50, -0.42, 0.76])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 148), "anal_1": (2, 262), "anal_2": (2, 300), "jaw": (476, 262),
          "eye": (400, 262), "mouth": (420, 262), "nostril": (432, 262), "pectoral": (446, 262)}
PATCH = 8       # width of the patch for the inside of the mouth
GUM = 28        # its height
TUBE = 7        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pectoral_fin():
    """A small rounded paddle. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(0.56, 0.235), (0.74, 0.180), (0.835, 0.070), (0.835, -0.060), (0.74, -0.175), (0.57, -0.235), (0.36, -0.225)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.105, -0.105, len(tips)), tips)]
    return Fin(rays, [0, 1, 3, 5, 6], pad=0.02, embed=0.10)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, ROOT_Y, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.915, z(0.70)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    cut = stretches[CHAIN[SECOND_STRIP]][0]
    for name, part in (("front", slice(0, cut)), ("rear", slice(cut, None))):
        low = np.concatenate(loft.flat[part]).min(axis=0)
        loft.flat[part] = [flat + np.array(LAYOUT[name]) - low for flat in loft.flat[part]]

    def gum(near, far):
        """The inside of the mouth between two shares of the way from its middle (0) to the lip (1)."""
        x, y = LAYOUT["mouth"]
        near, far = (y + 1.5 + share * (GUM - 3) for share in (near, far))
        return [(x + 1.5, near), (x + PATCH - 1.5, near), (x + PATCH - 1.5, far), (x + 1.5, far)]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    last = len(every[0]) - 1
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between the two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum((last - k) / (last - LIP), (last - 1 - k) / (last - LIP)), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 3, 6, 7), (3, 4, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][3][0] + 5, min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 1.5)) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It runs forward on a circle round the joint, and shows the skin behind the joint once more.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.06 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, 0.97, 1) + centre - (0, 0, reach)
        for k in range(last):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][k + 1], loft.flat[first][k + 1] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin, sweep):
        depth = lip - chin
        ring = np.array([(0, lip - 0.04, z(d)), (w, lip, z(d)), (0.97 * w, chin + 0.52 * depth, z(d)), (0.72 * w, chin + 0.16 * depth, z(d)), (0.36 * w, chin + 0.03 * depth, z(d)), (0, chin, z(d))])
        ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
        return ring
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            floor = gum(0.25, 1)
            if i == 0:                  # the tip is lip all over
                floor[0] = (floor[0][0], floor[2][1])
            jaw.add(points, floor, outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:4], JAW[i + 1][2:4]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2, 5), (2, 3, 4, 5)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (4, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The front nostrils: a pair of short pale tubes above the upper lip. The hind ones are pores before the eyes, painted.
    nx, ny = LAYOUT["nostril"]
    base, way, radius = np.array((0.300, 1.235, z(0.150))), np.array((0.050, 0.020, -0.130)), 0.042
    across = unit(np.cross(way, (0.3, 1, 0.2)))
    other = unit(np.cross(way, across))
    foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
    head = [p + way - 0.20 * (p - base) for p in foot]
    for side in (1, -1):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (foot[a], foot[b], head[b], head[a])], [(nx + 1, ny + TUBE - 1), (nx + 4, ny + TUBE - 1), (nx + 4, ny + 1), (nx + 1, ny + 1)],
                     inside=(base + way / 2) * (side, 1, 1), island="nostril", mirrored=True)

    # Eyes: a tiny low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.010 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.014) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Pectoral fins.
    pectoral = pectoral_fin()
    across = unit(np.cross(np.cross(PECTORAL_ALONG, (0.75, 1, 0)), PECTORAL_ALONG))
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, across, DENSITY, LAYOUT["pectoral"], "pectoral",
                        outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    # The anal fin: one sheet below the belly, piece by piece. Each piece turns about its middle, where the fin leaves the body.
    for name, parent, start, end in PIECES:
        middle = (start + end) / 2
        mesh = model.bone(name, parent, (0, float(bot(middle)), z(middle)))
        island = "anal_1" if parent in CHAIN[:SECOND_STRIP] else "anal_2"
        x, y = LAYOUT[island]
        first = strip_start(island)
        places = [start, *(d for d in (5.40, 23.00, 23.62, 23.85) if start < d < end), end]
        for a, b in zip(places, places[1:]):
            b_out = b + FIN_OVERLAP if b == end and b < LENGTH else b
            quad = [(a, -root_of(a)), (b_out, -root_of(b_out)), (b_out, fin_depth(b_out) + 0.03), (a, fin_depth(a) + 0.03)]
            if b == LENGTH:     # the rounded end is cut out by the texture
                quad[2] = (b, 0.20)
            mesh.add([(0, float(bot(d)) - h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (h + FIN_ROOT) * DENSITY + 1) for d, h in quad],
                     outward=(-1, 0, 0), island=island, attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, pectoral


ROOT_Y = 1.2
FAR_TOLERANCE = 0.0036


def strip_start(island):
    return {"anal_1": FIN_START, "anal_2": JOINTS[SECOND_STRIP - 1]}[island]


def root_of(d):
    return min(FIN_ROOT, float(top(d) - bot(d)) / 2)


def fin_depth(d):
    return float(np.interp(d, *FIN))


# ---------------------------------------------------------------------------------------------
# Texture.

CROWN, BACK, FLANK, LOW = (72, 63, 53), (86, 75, 62), (100, 84, 68), (110, 90, 71)
ORANGE, YELLOW, RED = (206, 118, 64), (214, 152, 88), (184, 88, 54)
DARK = (34, 27, 23)


def dots(d, y, places, radius):
    """Strength 0..1 of small round marks."""
    best = np.full(np.shape(d), np.inf)
    for at, high in places:
        best = np.minimum(best, np.hypot(d - at, y - high))
    return best < radius


def lateral_line(d):
    """It begins above the gill opening, high on the flank, and comes down to the middle of the tail."""
    share = np.interp(d, [1.9, 3.2, 8.0, 16.0, 23.0], [0.40, 0.33, 0.34, 0.40, 0.50])
    return top(d) - share * (top(d) - bot(d))


def throat(t):
    """The warm colours from the border on the flank (0.55) to the middle of the belly (1)."""
    return ramp(t, [0.55, 0.72, 0.88, 1.0], [RED, ORANGE, (212, 136, 76), YELLOW])


def form(t):
    """Light along the upper flank, shade under the curve, light again on the belly."""
    return np.interp(t, [0.0, 0.10, 0.24, 0.42, 0.62, 0.82, 1.0], [1.00, 1.06, 1.13, 1.04, 0.95, 0.97, 1.04])[..., None]


def paint_skin(attrs):
    """Dark grey-brown, throat and front of the belly orange with a ragged border, the lateral line a row of dark pores."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.78, 1.0], [CROWN, (78, 68, 57), BACK, FLANK, LOW, (114, 94, 74)])
    # The rear is a shade darker and colder than the front.
    colour = mix(colour, colour * (0.90, 0.92, 0.97), step(7.0, 19.0, d))

    # The warm belly: from the jaw to the front of the anal fin, then it fades.
    waver = 0.100 * (noise(d * 1.6, t * 3, 5) - 0.5) + 0.070 * (noise(d * 5, t * 14, 6) - 0.5)
    border = np.interp(d, [0.6, 1.2, 2.5, 3.8, 5.0, 6.5, 8.0], [0.62, 0.64, 0.62, 0.68, 0.78, 0.94, 1.12]) + waver
    warm = throat(t)
    warm = mix(warm, (150, 96, 64), 0.34 * step(0.35, 0.95, noise(d * 2.6, t * 7, 8)) * step(1.4, 2.4, d) + 0.30 * step(4.0, 7.5, d))
    colour = mix(colour, (138, 78, 50), 0.62 * step(border - 0.13, border, t))
    colour = mix(colour, warm, 0.92 * step(border - 0.02, border + 0.09, t))

    # Faint reddish spots in loose rows on the flank, above and below the lateral line.
    line = lateral_line(d)
    for offset, seed, size in ((0.30, 11, 0.62), (-0.36, 12, 0.58), (-0.78, 13, 0.70)):
        cell = np.floor(d / size)
        jitter = paintkit.cell_random(cell, 0, seed)
        there = np.hypot(d - (cell + 0.3 + 0.4 * jitter) * size, (y - line - offset - 0.16 * (jitter - 0.5)) * 1.1)
        colour = mix(colour, (140, 98, 76), 0.30 * step(0.080, 0.040, there) * step(2.9, 4.0, d) * step(21.5, 17.0, d) * (jitter > 0.42) * step(border + 0.02, border - 0.08, t))

    # The lateral line: a faint dark thread with darker pores.
    away = np.abs(y - line)
    seen = step(2.0, 2.4, d) * step(23.2, 22.0, d)
    colour = mix(colour, (46, 38, 33), 0.42 * (away < 0.024) * seen)
    colour = mix(colour, DARK, 0.60 * (away < 0.030) * (np.mod(d, 0.30) < 0.055) * seen)

    # On the rear the muscles of the fin show as a paler band low on the flank, with fine slanting folds.
    band = step(0.12, 0.05, np.abs(t - 0.84)) * step(7.0, 10.0, d) * step(23.2, 21.5, d)
    folds = np.mod(d * 1.0 + 0.45 * y, 0.20) < 0.055
    colour = mix(colour, (112, 92, 72), 0.36 * band)
    colour = mix(colour, (66, 54, 45), 0.26 * folds * step(0.70, 0.78, t) * step(7.0, 9.5, d) * step(23.0, 21.5, d))

    # Smooth, scaleless skin: only clouds and a fine grain. Form: light along the upper flank, shade under the curve.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cloud, grain = noise(d * 1.5, t * 5, 3) - 0.5, paintkit.cell_random(xs, ys, 4) - 0.5
    colour *= (1 + 0.15 * cloud + 0.045 * grain)[..., None]
    colour *= form(t)
    return paint_head(colour, x, y, d, k, ring, t)


def stroke(d, y, points, half, soft=0.02):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


CHIN_GIRTH = (0.595, 0.69, 0.82, 0.91, 1.0)

# The pits that feel electric fields and movement, in rows: over and behind the eye, on snout and cheek.
SIDE_PITS = [(0.98, 1.60), (1.22, 1.62), (1.48, 1.60), (1.74, 1.56), (0.54, 1.36), (0.60, 1.20), (0.84, 1.16), (1.10, 1.10), (1.36, 1.06), (1.62, 1.05),
             (1.88, 1.08), (1.16, 1.36), (1.52, 1.34), (0.30, 1.20)]
CROWN_PITS = [(0.30, 0.16), (0.46, 0.34), (0.66, 0.42), (0.92, 0.46), (1.22, 0.46), (1.54, 0.44), (1.88, 0.40), (0.62, 0.14), (1.06, 0.16), (1.70, 0.14)]


def paint_head(colour, x, y, d, k, ring, t):
    """What is drawn over the ground: lips, pits, the gill opening, the ring round the eye."""
    side = k > 2.5
    colour = mix(colour, (58, 50, 43), 0.34 * step(0.34, 0.12, t) * step(2.6, 1.4, d))
    # The upper jaw: it has no throat below it, so its own girth would paint its side orange. Coloured by height instead.
    lip = mouth(d)
    ahead = ring < MOUTH + 0.02
    muzzle = ramp(np.clip((y - lip) / 0.55, 0, 1), [0.0, 0.25, 0.6, 1.0], [(108, 84, 65), (96, 80, 64), (82, 71, 58), (68, 59, 50)])
    muzzle *= (1 + 0.12 * (noise(d * 6, y * 6, 9) - 0.5))[..., None]
    colour = mix(colour, muzzle, step(MOUTH + 0.8, MOUTH, ring) * np.where(ahead, 1.0, step(LIP + 0.2, LIP - 0.8, k)))
    # The lip: a reddish roll above the cleft, set off by a crease.
    colour = mix(colour, (178, 98, 62), 0.78 * step(0.090, 0.060, y - lip) * ahead * side)
    colour = mix(colour, DARK, 0.38 * step(0.032, 0.010, np.abs(y - lip - 0.110)) * ahead * side)
    colour = mix(colour, (70, 38, 32), 0.75 * (y < lip + 0.022) * ahead * side * (k < LIP + 0.05))
    # The corner of the mouth and the fold behind it; below it the colours of the lower jaw run on.
    behind = ring >= MOUTH - 0.02
    colour = mix(colour, (56, 34, 29), 0.82 * stroke(d, y, [(0.60, 0.945), (0.80, 0.880)], 0.018) * (ring >= MOUTH - 0.4) * side)
    colour = mix(colour, (110, 62, 44), 0.55 * stroke(d, y, [(0.80, 0.880), (0.93, 0.790), (0.97, 0.690)], 0.014) * behind * side)
    # Pits, each a dark hole with a pale rim, and the hind nostril before the eye.
    for places, across, where in ((SIDE_PITS, y, k > 2.2), (CROWN_PITS, x, k <= 2.6)):
        colour = mix(colour, (124, 104, 84), 0.30 * dots(d, across, places, 0.052) * where)
        colour = mix(colour, (28, 22, 20), 0.85 * dots(d, across, places, 0.026) * where)
    colour = mix(colour, (130, 104, 82), 0.50 * dots(d, y, [(0.50, 1.275)], 0.062) * side)
    colour = mix(colour, (22, 17, 16), 0.92 * dots(d, y, [(0.50, 1.275)], 0.036) * side)
    # The gill cover swells and ends in a slit before the fin.
    slit = [(GILL[0] - 0.07, GILL[1] + 0.34), (GILL[0] + 0.03, GILL[1] + 0.12), (GILL[0] + 0.02, GILL[1] - 0.12), (GILL[0] - 0.12, GILL[1] - 0.36)]
    colour = mix(colour, colour * 1.16, 0.70 * stroke(d + 0.12, y, slit, 0.05, 0.08) * side)
    colour = mix(colour, (60, 38, 31), 0.62 * stroke(d, y, slit, 0.016, 0.045) * side)
    colour = mix(colour, (30, 20, 18), 0.80 * stroke(d, y, slit[1:3], 0.018) * side)
    # The eye lies in a shallow hollow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (44, 37, 33), 0.60 * step(2.0, 1.3, socket) * side)


def paint_jaw(attrs):
    """Orange-red like the throat, with a thick, redder lip and a few pits."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    # The share of the girth at which the throat behind it has the same height, so that the colours run on.
    t = np.interp(k, [1.0, 1.9, 3.0, 4.2, 5.0], CHIN_GIRTH)
    colour = mix(throat(t), (158, 90, 62), 0.75 * step(2.1, 1.2, k))
    colour *= form(t)
    colour = mix(colour, (138, 78, 56), 0.50 * step(0.30, 0.04, d) * step(3.4, 1.4, k))
    colour *= (1 + 0.12 * (noise(d * 3, k * 2, 7) - 0.5))[..., None]
    colour = mix(colour, (120, 62, 42), 0.40 * step(0.26, 0.08, np.abs(k - 1.72)) * step(0.10, 0.24, d))     # crease under the lip
    colour = mix(colour, (92, 50, 38), 0.75 * dots(d, k * 0.2, [(0.24, 0.49), (0.40, 0.48), (0.56, 0.47)], 0.028))
    return mix(colour, (90, 48, 38), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """Tiny and bluish: a dull iris round a dark pupil, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.zeros((*radius.shape, 3)) + (112, 126, 142)
    colour = np.where((radius < 0.60)[..., None], (18, 20, 28), colour)
    colour = np.where((radius > 0.95)[..., None], (40, 34, 31), colour)
    colour = np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.17)[..., None], (206, 220, 232), colour)
    return colour, np.ones(radius.shape, bool)


def paint_fin(attrs):
    """Dark skin over many fine rays, with a paler, in front orange, edge."""
    d, h = attrs[..., 0], attrs[..., 1]
    depth = np.interp(d, *FIN)
    share = np.clip(h / np.maximum(depth, 1e-3), 0, 1)
    colour = ramp(share, [0.0, 0.5, 1.0], [(94, 78, 63), (84, 71, 60), (100, 84, 69)])
    front = ramp(share, [0.0, 0.5, 1.0], [(118, 78, 54), (92, 68, 52), (150, 92, 58)])
    colour = mix(front, colour, step(5.0, 10.5, d))
    slant = (d - 0.45 * h) / 0.125
    colour = mix(colour, colour * 0.80, 0.75 * (slant - np.floor(slant) < 0.38))
    colour *= (1 + 0.12 * (noise(d * 2.4, h * 6, 21) - 0.5))[..., None]
    edge = mix(np.zeros((*d.shape, 3)) + (196, 108, 62), (124, 104, 86), step(6.5, 12.5, d))
    colour = mix(colour, edge, 0.72 * (depth - h < 0.050))
    return colour, h <= depth


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.30, 0.8, 1.0], [(140, 92, 66), (124, 92, 72), (142, 108, 84), (200, 146, 108)])
    colour = mix(colour, (72, 52, 43), 0.40 * (m.ray < 0.014))
    return colour, m.inside & (m.along <= 1)


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: flesh along the lips, darker in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 0.82, 0.88, 1.0], [(86, 40, 40), (138, 72, 66), (184, 112, 96), (176, 100, 80), (178, 96, 64), (178, 96, 64)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.3, 1.0], [(120, 92, 76), (190, 160, 138), (180, 146, 120), (104, 82, 66)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("eye", paint_eye), ("anal_1", paint_fin), ("anal_2", paint_fin)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, cut = painter(attrs)
        colour[mask], alpha[mask] = part[mask], cut[mask]
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    fin, cut = paint_pectoral(paintkit.FinMap(attrs[..., 0], attrs[..., 1], pectoral.rays))
    colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The bends of the body are made from the curve it follows: `curve(share, phase)` is how far the middle
# line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def turns_along(curve, twist):
    """The rotation of each bone that bends the chain along a curve, as functions of the phase."""
    def turn(phase, i):
        way = headings(curve, phase)
        return 0.0, way[i] - (way[i - 1] if i else 0.0), twist(i, phase)
    return {name: (lambda phase, i=i: turn(phase, i)) for i, name in enumerate(CHAIN)}


def follow(clip, curve, twist=lambda i, phase: 0.0):
    for name, turn in turns_along(curve, twist).items():
        clip.rotate(name, turn)
    return clip


def pectorals(clip, movement):
    """`movement(phase, lag)` gives spread, lift and roll in degrees; positive spread presses the fin to the body."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        def turn(phase, s=sign, l=lag):
            pitch, press, roll = movement(phase, l)
            return pitch, s * press, s * roll
        clip.rotate(f"pectoral_{side}", turn)


def wave(head, tail, length, cycles=1, bend=1.6):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def ripple(clip, height, cycles, length=10.0):
    """A wave along the edge of the anal fin. Each piece leans to the middle of its stretch of the wave and turns along
    it, so that the edges of neighbours meet; what this shifts at the root stays inside the body."""
    def edge(d, phase):
        return height * np.interp(d, [FIN_START, 6.6, 18.2, LENGTH], [0.45, 1.0, 1.0, 0.7]) * animkit.sine(phase, cycles, 360 * d / length)

    for name, _, start, end in PIECES:
        depth = np.mean([fin_depth(d) for d in np.linspace(start, end, 9)])

        def turn(phase, a=start, b=end, h=depth):
            ahead, behind = edge(a, phase), edge(b, phase)
            return 0, -np.degrees(np.arcsin((behind - ahead) / (b - a))), np.degrees(np.arcsin(np.clip((ahead + behind) / 2 / h, -0.32, 0.32)))
        clip.rotate(name, turn)


def lowest(turns, phase):
    """How far a fish lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `turns` gives the rotation of each bone at a phase."""
    point, low = np.zeros(3), []
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    joints = [NECK, *JOINTS, LENGTH]
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in joints])
    for i, name in enumerate(CHAIN):
        rx, ry, rz = np.radians(turns[name](phase)) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y @ rot_x
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.8)) for d, w in ((0.10, 0.40), (0.66, 0.74), (1.95, 1.0), (2.90, 1.02))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + 0.25))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Hovering: the body almost straight, only the fin ripples; the jaw moves a little.
    idle = follow(animkit.Clip(3.0, 36), lambda s, phase: LENGTH * 0.016 * s * np.sin(2 * np.pi * (phase - 0.55 * s)))
    ripple(idle, 0.12, 2)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    pectorals(idle, lambda phase, lag: (0, 14 * animkit.sine(phase, 2, lag), 10 * animkit.sine(phase, 2, lag + 80)))
    idle.rotate("jaw", lambda phase: (1.5 - 1.5 * np.cos(2 * np.pi * phase), 0, 0))
    clips["idle"] = idle

    # Cruising like a knifefish: two waves a second run along the fin, the body follows with a slow, gentle bend.
    swim = follow(animkit.Clip(1.5, 36), wave(0.004, 0.026, 1.05))
    ripple(swim, 0.155, 3)
    pectorals(swim, lambda phase, lag: (0, 16 + 5 * animkit.sine(phase, 1, lag), 0))
    clips["swim"] = swim

    # Fleeing: now the whole body beats like that of an eel, three times a second, the pectoral fins pressed to it.
    dart = follow(animkit.Clip(0.3333, 16), wave(0.016, 0.060, 1.02, bend=1.2))
    ripple(dart, 0.10, 1, 14.0)
    pectorals(dart, lambda phase, lag: (0, 26, 0))
    clips["dart"] = dart

    # Out of the water, on its side.
    flop = animkit.Clip(1.2, 36)
    curve = wave(0.026, 0.066, 1.08, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -9, -9, -7)[i] * (1 + 0.3 * animkit.sine(phase, 1, 60 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.03 - lowest(turns, phase) - ROOT_Y, 0))
    pectorals(flop, lambda phase, lag: (0, 12 + 9 * animkit.sine(phase, 2, lag), 0))
    flop.rotate("jaw", lambda phase: (8 + 6 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # Hunting and breathing air, played on top of the others: only the jaw moves.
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin = build()
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar ({sum(len(mesh.faces) for mesh in fish.far.values())} replace {replaced})")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin)))
