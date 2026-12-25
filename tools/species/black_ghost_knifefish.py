"""Black ghost knifefish (Apteronotus albifrons): model, texture and animations.

    python tools/species/black_ghost_knifefish.py            writes the three asset files
    python tools/species/black_ghost_knifefish.py --layout   writes a texture that shows the layout instead

A fish of 25 cm total length at real size: 16 units to the block, so 4 units from the snout to the end of the tail fin.
Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. Proportions follow side views
of a living and a freshly caught fish: head 15 % of the length, greatest depth without the fin 17 % just behind it, the
anal fin from below the gill opening to 87 %, then a thin rod with a tiny paddle. There is no dorsal fin, only a fleshy
thread that lies in a groove of the hind back, and no pelvic fin. The body stays stiff; waves along the anal fin drive it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_ghost_knifefish"
WIDTH, HEIGHT = 512, 128
DENSITY = 104       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fin from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.28, 0.722, 0.318, 0.120),
    (0.42, 0.770, 0.262, 0.146),
    (0.58, 0.806, 0.212, 0.164),
    (0.80, 0.826, 0.178, 0.172),
    (1.08, 0.824, 0.168, 0.170),
    (1.44, 0.804, 0.174, 0.158),
    (1.98, 0.756, 0.204, 0.134),
    (2.56, 0.678, 0.264, 0.102),
    (3.06, 0.592, 0.342, 0.068),
    (3.44, 0.532, 0.408, 0.046),
    (3.78, 0.504, 0.410, 0.034),
    (3.86, 0.494, 0.418, 0.020),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "rear", "tail")
JOINTS = (1.44, 2.56)
NECK = 0.80     # the front turns about this point
ROD_END = 3.86
FIN_PIVOT = 3.78

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. The head is an oval whose fifth point is the lip; the trunk is a knife, full below
# the back and drawn out to an edge at the belly; the tail is an upright oval.
HEAD_SHAPE = np.array([(0.42, 0.030), (0.75, 0.125), (0.95, 0.290), (1.00, 0.490), (0.92, 0.740), (0.70, 0.900), (0.36, 0.980)])
TRUNK_SHAPE = np.array([(0.42, 0.030), (0.76, 0.110), (0.97, 0.260), (1.00, 0.440), (0.84, 0.640), (0.56, 0.820), (0.26, 0.955)])
TAIL_SHAPE = np.array([(0.45, 0.045), (0.80, 0.155), (0.98, 0.320), (1.00, 0.500), (0.90, 0.690), (0.65, 0.860), (0.34, 0.965)])
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width, how far its sides lie behind its middle. Blunt and
# rounded, a little longer than the lower jaw.
SNOUT = [(0.004, 0.548, 0.462, 0.034, 0.030), (0.050, 0.606, 0.448, 0.068, 0.030), (0.150, 0.662, 0.432, 0.097, 0.012)]
SNOUT_SHAPE = np.array([(0.46, 0.035), (0.80, 0.160), (0.98, 0.380), (1.00, 0.640), (0.94, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin, sweep.
JAW = [(0.014, 0.034, 0.461, 0.410, 0.030), (0.080, 0.071, 0.445, 0.368, 0.026), (0.310, 0.108, 0.417, 0.299, 0.0)]

# Depth of the anal fin below the belly.
FIN = ([0.52, 0.62, 0.78, 1.00, 1.44, 2.00, 2.56, 3.06, 3.24, 3.40, 3.48], [0.0, 0.060, 0.110, 0.140, 0.154, 0.168, 0.172, 0.160, 0.128, 0.060, 0.0])
FIN_START, FIN_END = FIN[0][0], FIN[0][-1]
FIN_ROOT = 0.075    # how deep it stands in the body
FIN_OVERLAP = 0.07  # how far a piece reaches under the next: their roots part when a wave runs along, and must not show a slit
# Its pieces, each a bone of its own so that a wave can run along: name, bone they hang on, first and last d.
PIECES = [("anal_fin_front", "body", FIN_START, 0.82), ("anal_fin_front_2", "body", 0.82, 1.13), ("anal_fin_front_3", "body", 1.13, 1.44),
          ("anal_fin", "rear", 1.44, 1.81), ("anal_fin_2", "rear", 1.81, 2.18), ("anal_fin_3", "rear", 2.18, 2.56),
          ("anal_fin_tail", "tail", 2.56, 2.86), ("anal_fin_tail_2", "tail", 2.86, 3.14), ("anal_fin_tail_3", "tail", 3.14, FIN_END)]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.004, 0.05, 0.15, 0.28, 0.36], [0.462, 0.448, 0.432, 0.423, 0.400])


def section(d):
    """Half ring of the trunk."""
    head, tail = np.interp(d, [0.28, 0.80], [1.0, 0.0]), np.interp(d, [2.3, 3.5], [0.0, 1.0])
    shape = HEAD_SHAPE * head + TAIL_SHAPE * tail + TRUNK_SHAPE * (1 - head - tail)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w, sweep):
    arch = np.interp(d, [0.0, 0.15], [0.2, 1.0])
    palate = [(0.66 * w, lip + 0.012 * arch, z(d)), (0.34 * w, lip + 0.020 * arch, z(d)), (0, lip + 0.022 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone.
STATIONS = [(0.28, 0.42, 0.58, 0.80, 1.08), (1.44, 1.98), (2.56, 3.06, 3.44, 3.78, ROD_END)]


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) - 1
        result += [section(d) for d in stations[0 if i == 0 else 1:]]
        if i < len(JOINTS):
            result.append(section(JOINTS[i]))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.225, y=0.604, radius=0.021)
EYE_RIM = 1.35  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (0.60, 0.50)     # the slit just before the pectoral fin

# Plane of the right pectoral fin: origin, direction of the fin.
PECTORAL_ORIGIN = np.array([0.150, 0.485, z(0.67)])
PECTORAL_ALONG = np.array([0.52, -0.30, 0.80]) / np.linalg.norm([0.52, -0.30, 0.80])
CAUDAL_ORIGIN = np.array([0.0, 0.456, z(3.80)])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "anal": (2, 98), "jaw": (420, 2), "eye": (460, 2), "mouth": (474, 2), "pectoral": (420, 40), "caudal": (480, 40)}
PATCH = 8       # width of the patch for the inside of the mouth
GUM = 28        # its height


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pectoral_fin():
    """A rounded paddle. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(0.255, 0.112), (0.345, 0.092), (0.400, 0.038), (0.402, -0.030), (0.355, -0.090), (0.265, -0.122), (0.155, -0.116)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, len(tips)), tips)]
    return Fin(rays, [0, 1, 3, 5, 6], pad=0.008, embed=0.05)


def caudal_fin():
    """The tiny paddle at the end of the rod, upright."""
    tips = [(0.105, 0.064), (0.160, 0.056), (0.192, 0.026), (0.200, 0.0), (0.192, -0.026), (0.160, -0.056), (0.105, -0.064)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.034, -0.034, len(tips)), tips)]
    return Fin(rays, [0, 1, 5, 6], pad=0.0, embed=0.05)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, ROOT_Y, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    model.bone("caudal_fin", "tail", (0, CAUDAL_ORIGIN[1], z(FIN_PIVOT)))
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.415, z(0.30)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))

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

    # Front of the snout, and the end of the rod.
    tip, end = every[0], every[-1]
    for side in (1, -1):
        for ring in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][3][0] + 3, min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 1.5)) for j in ring],
                     outward=(0, 0, -1), island="skin", mirrored=True)
    model.mesh("tail").add([end[j] * (side, 1, 1) for j, side in ((0, 1), (4, 1), (8, 1), (4, -1))], [loft.flat[-1][j] - (1.5, 0) for j in (0, 4, 8, 4)],
                           outward=(0, 0, 1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.02 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.84, 0.97, 1) + centre - (0, 0, reach)
        for k in range(last):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][k + 1], loft.flat[first][k + 1] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin, sweep):
        depth = lip - chin
        ring = np.array([(0, lip - 0.012, z(d)), (w, lip, z(d)), (0.90 * w, chin + 0.42 * depth, z(d)), (0.50 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))])
        ring[:, 2] += sweep * (ring[:, 0] / w) ** 2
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
        for ring in ((0, 1, 2, 4), (2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][min(max(j, 1), 3)] + chin_corner + (3, 0) for j in ring],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a tiny low dome on the side of the head, looking where that face looks.
    segment = next(i for i in range(len(every) - 1) if every[i][0, 2] <= z(EYE["d"]) <= every[i + 1][0, 2])
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((segment, 2), (segment + 1, 2), (segment + 1, 3), (segment, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.003 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.008) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Pectoral fins.
    pectoral = pectoral_fin()
    across = unit(np.cross(np.cross(PECTORAL_ALONG, (0.55, 1, 0)), PECTORAL_ALONG))
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, across, DENSITY, LAYOUT["pectoral"], "pectoral",
                        outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")
    caudal = caudal_fin()
    caudal.add_to(model.mesh("caudal_fin"), CAUDAL_ORIGIN, (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(1, 0, 0))

    # The anal fin: one sheet below the belly, piece by piece. Each piece turns about its middle, where the fin leaves the body.
    x, y = LAYOUT["anal"]
    for name, parent, start, end in PIECES:
        middle = (start + end) / 2
        mesh = model.bone(name, parent, (0, float(bot(middle)), z(middle)))
        places = [start, *(d for d in (0.66, 3.30) if start < d < end), end]
        for a, b in zip(places, places[1:]):
            b_out = b + FIN_OVERLAP if b == end and b < FIN_END else b
            quad = [(a, -root_of(a)), (b_out, -root_of(b_out) * (0.8 if b_out > b else 1)), (b_out, fin_depth(b_out) + 0.01), (a, fin_depth(a) + 0.01)]
            mesh.add([(0, float(bot(d)) - h, z(d)) for d, h in quad], [(x + (d - FIN_START) * DENSITY, y + (h + FIN_ROOT) * DENSITY + 1) for d, h in quad],
                     outward=(-1, 0, 0), island="anal", attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.006)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, pectoral, caudal


ROOT_Y = 0.5
FAR_TOLERANCE = 0.0040


def root_of(d):
    return min(FIN_ROOT, float(top(d) - bot(d)) * 0.4)


def fin_depth(d):
    return float(np.interp(d, *FIN))


# ---------------------------------------------------------------------------------------------
# Texture. Velvety black, painted as dark violet and blue greys, or the game's light would leave a flat silhouette.

INK, WHITE, CREAM = (20, 18, 27), (236, 228, 214), (226, 217, 190)
BANDS = ((3.13, 3.46), (3.73, 3.83))     # the white rings round the tail


def ring_strength(d, y, seed=31):
    """Strength 0..1 of the white rings; their edges are a little ragged."""
    d = d + 0.05 * (noise(y * 14, d * 2, seed) - 0.5)
    return np.max([step(a - 0.006, a + 0.006, d) * step(b + 0.006, b - 0.006, d) for a, b in BANDS], axis=0)


def lateral_line(d):
    """It begins above the gill opening, high on the flank, and comes down to the middle of the tail."""
    share = np.interp(d, [0.5, 0.8, 1.4, 2.4, 3.4], [0.30, 0.25, 0.25, 0.33, 0.48])
    return top(d) - share * (top(d) - bot(d))


def dots(d, y, places, radius):
    best = np.full(np.shape(d), np.inf)
    for at, high in places:
        best = np.minimum(best, np.hypot(d - at, y - high))
    return best < radius


def stroke(d, y, points, half, soft=0.01):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    side = k > 1.6
    # Form: a sheen along the shoulder of the back, dark in the middle of the flank, a cool reflection low down.
    colour = ramp(t, [0.0, 0.10, 0.20, 0.32, 0.48, 0.64, 0.80, 0.92, 1.0],
                  [(56, 54, 72), (68, 66, 88), (76, 74, 99), (64, 61, 84), (52, 49, 69), (50, 46, 65), (64, 60, 84), (58, 53, 75), (44, 40, 57)])
    # The front shimmers blue, the rear is warmer.
    colour = mix(colour, colour * (0.86, 1.00, 1.16), 0.7 * step(1.7, 0.7, d))
    colour = mix(colour, colour * (1.08, 0.96, 0.92), step(1.6, 3.0, d))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cloud, grain = noise(d * 5, t * 5, 3) - 0.5, paintkit.cell_random(xs, ys, 4) - 0.5
    colour *= (1 + 0.20 * cloud + 0.07 * grain)[..., None]
    trunk = step(0.62, 0.90, d)
    # Tiny scales on the back catch the light.
    colour = mix(colour, (110, 110, 142), 0.24 * (paintkit.cell_random(xs, ys, 9) > 0.84) * step(0.36, 0.22, t) * trunk)
    # Fine folds of the muscles, bent like a bow at the lateral line.
    line = lateral_line(d)
    fold = np.mod(d + 0.55 * np.abs(y - line), 0.115) < 0.022
    colour = mix(colour, INK, 0.26 * fold * step(0.24, 0.32, t) * step(0.76, 0.66, t) * trunk * step(3.1, 2.8, d))
    # The band of muscles that moves the fin, set off by a crease.
    crease = bot(d) + 0.20 * (top(d) - bot(d))
    colour = mix(colour, INK, 0.45 * step(0.016, 0.004, np.abs(y - crease)) * step(0.9, 1.3, d) * step(3.1, 2.7, d) * side)
    slant = np.mod(d - 0.4 * y, 0.050) < 0.019
    colour = mix(colour, (92, 86, 112), 0.24 * slant * (y < crease - 0.008) * step(0.8, 1.2, d) * step(3.1, 2.9, d) * side)
    # The lateral line: a row of pale pores.
    colour = mix(colour, (150, 154, 188), 0.62 * (np.abs(y - line) < 0.0055) * (np.mod(d, 0.058) < 0.022) * step(0.56, 0.62, d) * step(3.1, 2.9, d) * side)
    colour = paint_head(colour, x, y, d, k, ring)

    # The fleshy thread in its groove on the hind back, which stands for a dorsal fin.
    hind = step(1.90, 2.00, d) * step(3.12, 3.02, d) * (k < 1.5)
    colour = mix(colour, INK, 0.60 * hind * (np.abs(x) < 0.030))
    colour = mix(colour, (92, 87, 112), 0.70 * hind * (np.abs(x) < 0.012))

    # The white stripe over forehead and back: broad on the snout, a thin, broken line behind.
    half = np.interp(d, [0.0, 0.10, 0.35, 0.70, 1.20, 1.85], [0.026, 0.036, 0.040, 0.033, 0.022, 0.012])
    half = half + 0.012 * (noise(d * 16, 0 * d, 12) - 0.5)
    stripe = step(half + 0.004, half - 0.004, np.abs(x)) * (k < 2) * step(2.0, 1.2, d)
    stripe = stripe * (1 - 0.7 * (noise(d * 11, 0 * d, 13) > 0.62) * step(0.9, 1.5, d))
    colour = mix(colour, np.array(CREAM) * (0.96 + 0.05 * grain)[..., None], 0.94 * stripe)

    # The rod: black between two white rings.
    white = ramp(t, [0.0, 0.3, 0.7, 1.0], [WHITE, (232, 222, 208), (222, 204, 192), (208, 188, 180)])
    white *= (1 + 0.05 * grain)[..., None]
    colour = mix(colour, (48, 44, 58), 0.6 * step(3.44, 3.50, d) * step(0.18, 0.3, t))
    return mix(colour, white, ring_strength(d, y))


def paint_head(colour, x, y, d, k, ring):
    """Snout, lips, nostrils, the hollow of the eye and the gill cover."""
    side = k > 1.6
    lip = mouth(d)
    ahead = ring < MOUTH + 0.02
    # The head is smoother and greyer than the trunk; the upper jaw is coloured by height, as it has no throat below it.
    head = step(0.62, 0.50, d)
    share = np.clip((y - lip) / np.maximum(top(np.maximum(d, 0.28)) - lip, 0.05), 0, 1)
    muzzle = ramp(share, [0.0, 0.18, 0.45, 0.75, 1.0], [(80, 80, 102), (66, 67, 88), (60, 62, 84), (72, 74, 98), (66, 66, 88)])
    muzzle *= (1 + 0.10 * (noise(d * 18, y * 18, 9) - 0.5))[..., None]
    colour = mix(colour, muzzle, head * np.where(ahead, 1.0, 0.8 * step(lip - 0.02, lip + 0.05, y)))
    # Lip and the cleft of the mouth, which runs on behind the jaw as a fold.
    colour = mix(colour, (94, 93, 116), 0.55 * step(0.026, 0.016, y - lip) * ahead * side)
    colour = mix(colour, INK, 0.35 * step(0.010, 0.003, np.abs(y - lip - 0.034)) * ahead * side)
    colour = mix(colour, INK, 0.90 * (y < lip + 0.008) * ahead * side)
    colour = mix(colour, INK, 0.90 * stroke(d, y, [(0.27, 0.421), (0.33, 0.405), (0.365, 0.380)], 0.006, 0.008) * (ring >= MOUTH - 0.4) * side)
    # Nostrils, the front one a short tube at the tip.
    for at, high, size in ((0.068, 0.505, 0.0075), (0.150, 0.560, 0.0095)):
        colour = mix(colour, (104, 104, 130), 0.60 * dots(d, y, [(at, high)], size + 0.009) * side)
        colour = mix(colour, (10, 9, 14), 0.95 * dots(d, y, [(at, high)], size) * side)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (36, 35, 50), 0.65 * step(2.5, 1.5, socket) * side)
    # Pits on head and cheek.
    pits = [(0.32, 0.655), (0.40, 0.665), (0.48, 0.650), (0.20, 0.510), (0.28, 0.500), (0.36, 0.490), (0.42, 0.440)]
    colour = mix(colour, (26, 25, 36), 0.60 * dots(d, y, pits, 0.0085) * side)
    # The gill cover swells and ends in a slit before the fin.
    cover = np.hypot((d - 0.46) / 0.15, (y - 0.50) / 0.15)
    colour = mix(colour, (88, 90, 118), 0.45 * step(1.0, 0.3, cover) * side)
    slit = [(GILL[0] - 0.055, GILL[1] + 0.130), (GILL[0] + 0.005, GILL[1] + 0.07), (GILL[0] + 0.020, GILL[1]), (GILL[0] - 0.010, GILL[1] - 0.10), (GILL[0] - 0.075, GILL[1] - 0.185)]
    colour = mix(colour, (92, 93, 122), 0.50 * stroke(d + 0.030, y, slit, 0.006, 0.020) * side)
    colour = mix(colour, (30, 28, 40), 0.60 * stroke(d, y, slit, 0.004, 0.012) * side)
    return mix(colour, (12, 10, 16), 0.85 * stroke(d, y, slit[1:4], 0.0045, 0.006) * side)


def paint_jaw(attrs):
    """As dark as the throat, with a paler lip and a pale chin where the white stripe ends."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.4, 3.2, 4.0], [(92, 90, 113), (72, 72, 94), (58, 57, 78), (60, 56, 78), (50, 46, 64)])
    colour *= (1 + 0.10 * (noise(d * 18, k * 2, 7) - 0.5))[..., None]
    colour = mix(colour, INK, 0.25 * step(0.22, 0.06, np.abs(k - 1.62)) * step(0.05, 0.12, d))
    colour = mix(colour, (54, 53, 75), 0.75 * step(0.20, 0.31, d) * step(1.2, 1.8, k))
    return mix(colour, CREAM, 0.70 * (np.abs(x) < np.interp(d, [0.02, 0.10, 0.20], [0.030, 0.022, 0.0])) * (k > 2.2))


def paint_eye(attrs):
    """Tiny, dull blue under clear skin, with a dark pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.zeros((*radius.shape, 3)) + (112, 130, 178)
    colour = np.where((radius < 0.55)[..., None], (14, 16, 30), colour)
    colour = np.where((radius > 1.04)[..., None], (40, 39, 54), colour)
    return np.where((np.maximum(np.abs(a + 0.35), np.abs(b - 0.35)) < 0.17)[..., None], (214, 224, 244), colour), np.ones(radius.shape, bool)


def paint_anal(attrs):
    """Dark membrane over many fine, paler rays; clear white where it crosses the first white ring."""
    d, h = attrs[..., 0], attrs[..., 1]
    depth = np.interp(d, *FIN)
    share = np.clip(h / np.maximum(depth, 1e-3), 0, 1)
    colour = ramp(share, [0.0, 0.12, 0.5, 0.85, 1.0], [(36, 32, 46), (62, 56, 76), (66, 58, 78), (50, 44, 60), (34, 30, 42)])
    slant = np.mod(d - 0.40 * h, 0.0390) < 0.0170
    colour = mix(colour, (96, 86, 110), 0.50 * slant * step(1.0, 0.75, share))
    colour *= (1 + 0.16 * (noise(d * 8, h * 9, 21) - 0.5))[..., None]
    colour = mix(colour, (112, 108, 140), 0.55 * (np.abs(h - 0.010) < 0.006) * (np.mod(d, 0.0390) < 0.0195) * step(0.7, 0.9, d))
    pale = mix(np.zeros((*d.shape, 3)) + (228, 220, 210), (196, 184, 178), 0.6 * slant)
    colour = mix(colour, pale, ring_strength(d - 0.10 * h, 0.4 - h))
    return colour, h <= depth


def paint_pectoral(m):
    """Dusky, with a pale leading ray and brownish towards the edge, where light shines through."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(62, 58, 78), (66, 60, 78), (84, 70, 80), (62, 54, 64)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.005) & (m.along > 0.62)
    colour = mix(colour, (112, 102, 120), 0.42 * ((m.ray < 0.0055) | twig))
    colour = mix(colour, (134, 130, 156), 0.55 * (m.position < 0.08))
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, p):
    """Black behind the last white ring, with a clear, whitish edge."""
    colour = np.zeros((*p.shape, 3)) + (40, 36, 48)
    colour = mix(colour, (72, 66, 84), 0.30 * (m.ray < 0.006))
    colour = mix(colour, WHITE, ring_strength(p + 3.80, 0 * p + 0.45))
    colour = mix(colour, (206, 200, 198), step(0.80, 0.86, m.along))
    return colour, m.inside & (m.along <= 1) | (np.abs(p) < 0.05) & (m.along > -9) & m.inside


def paint(model, pectoral, caudal):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # The inside of the mouth: greyish flesh along the lips, darker in the throat.
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.4, 0.8, 1.0], [(40, 24, 32), (92, 58, 68), (74, 54, 66), (44, 40, 54)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("eye", paint_eye), ("anal", paint_anal)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, cut = painter(attrs)
        colour[mask], alpha[mask] = part[mask], cut[mask]
    for name, fin, painter in (("pectoral", pectoral, lambda m, p: paint_pectoral(m)), ("caudal", caudal, paint_caudal)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, cut = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], fin.rays), attrs[..., 0])
        colour[mask], alpha[mask] = part[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def ripple(clip, height, cycles, length=1.45):
    """A wave that runs backwards along the edge of the anal fin and so drives the fish forwards. Each piece leans to the
    middle of its stretch of the wave and turns along it, so that the edges of neighbours meet; what this shifts at the
    root stays inside the body, for which it turns a little less than the wave would ask."""
    def edge(d, phase):
        return height * np.interp(d, [FIN_START, 1.1, 2.5, FIN_END], [0.35, 1.0, 1.0, 0.45]) * animkit.sine(phase, cycles, 360 * d / length)

    for name, _, start, end in PIECES:
        depth = np.mean([fin_depth(d) for d in np.linspace(start, end, 9)])

        def turn(phase, a=start, b=end, h=depth):
            ahead, behind = edge(a, phase), edge(b, phase)
            return 0, -0.55 * np.degrees(np.arcsin((behind - ahead) / (b - a))), np.degrees(np.arcsin(np.clip((ahead + behind) / 2 / h, -0.6, 0.6)))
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

    # Hovering: the body straight, a slow ripple in the fin, sculling pectorals; only the thin rod sways.
    idle = animkit.Clip(3.0, 60)
    ripple(idle, 0.055, 3)
    animkit.yaw_wave(idle, [("tail", 1.6, 60), ("caudal_fin", 5.0, 130)])
    idle.track("root", "position", lambda phase: (0, 0.025 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 110), 0, 0))
    pectorals(idle, lambda phase, lag: (0, 14 * sine(phase, 3, lag) - 4, 10 * sine(phase, 3, lag + 80)))
    idle.rotate("jaw", lambda phase: (1.5 - 1.5 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising: the body as stiff as a knife, two waves a second run along the fin.
    swim = animkit.Clip(1.0, 32)
    ripple(swim, 0.080, 2)
    animkit.yaw_wave(swim, [("rear", 0.5, 0), ("tail", 1.3, 60), ("caudal_fin", 3.5, 120)])
    pectorals(swim, lambda phase, lag: (0, 9 + 6 * sine(phase, 1, lag), 4 * sine(phase, 1, lag + 80)))
    clips["swim"] = swim

    # Fleeing: the fin beats six times a second, and now the tail bends as well.
    dart = animkit.Clip(0.3333, 24)
    ripple(dart, 0.088, 2)
    animkit.yaw_wave(dart, [("body", -1.6, 0), ("rear", 5.0, 40), ("tail", 13.0, 95), ("caudal_fin", 15.0, 150)], cycles=2)
    pectorals(dart, lambda phase, lag: (0, 25, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: head and tail curl up and slap back, twice, then a pause with a twitch.
    flop = animkit.Clip(1.0, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.32 + 0.26 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    ripple(flop, 0.035, 2)
    flop.rotate("jaw", lambda phase: (6 + 6 * sine(phase, 2, 40), 0, 0))
    pectorals(flop, lambda phase, lag: (0, 22 + 5 * sine(phase, 2, lag), 0))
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
    fish, *fins = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, *fins)))
