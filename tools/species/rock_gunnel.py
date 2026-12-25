"""Rock gunnel or butterfish (Pholis gunnellus): model, texture and animations.

    python tools/species/rock_gunnel.py            writes the three asset files
    python tools/species/rock_gunnel.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the lower jaw to the end of
the tail fin. All measures below are per cent of that length: `d` behind the tip of the lower jaw, heights above the
belly. Proportions are measured from photographs and a scientific drawing: gill opening at 12.5 %, dorsal fin from
there to the tail fin, anal fin from 48 %, greatest depth 11.5 %. The width of 5.3 % follows from photographs from
above and from the length-weight relationship of FishBase (20 g at 18 cm).
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "rock_gunnel"
WIDTH, HEIGHT = 384, 128
LENGTH = 2.88
U = LENGTH / 100            # one per cent of the length
DENSITY = 3.2 / U           # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 5.0 / U
BELLY = 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return BELLY + h * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.4, 8.95, 2.30, 1.92),
    (5.8, 9.70, 1.40, 2.30),
    (9.2, 10.55, 0.65, 2.70),
    (12.3, 11.00, 0.28, 2.78),
    (13.3, 11.10, 0.20, 2.48),
    (18.5, 11.40, 0.02, 2.62),
    (24.0, 11.50, 0.00, 2.65),
    (31.5, 11.50, 0.03, 2.64),
    (39.0, 11.38, 0.12, 2.58),
    (46.5, 11.18, 0.32, 2.46),
    (54.0, 10.90, 0.70, 2.28),
    (61.5, 10.52, 1.20, 2.05),
    (69.0, 10.08, 1.75, 1.78),
    (75.5, 9.62, 2.25, 1.48),
    (82.0, 9.12, 2.85, 1.14),
    (87.5, 8.68, 3.45, 0.82),
    (93.0, 8.25, 4.10, 0.50),
    (95.6, 7.90, 4.50, 0.10),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = (25.0, 43.0, 59.0, 74.0, 93.0)
NECK = 11.0                 # the head turns about this point

# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. Flat flanks and rounded edges in front, a slim lens towards the tail.
FRONT_SHAPE = np.array([(0.44, 0.035), (0.86, 0.180), (1.00, 0.450), (0.90, 0.740), (0.52, 0.945)])
REAR_SHAPE = np.array([(0.40, 0.060), (0.78, 0.220), (1.00, 0.480), (0.82, 0.750), (0.42, 0.935)])
POINTS = 7      # of a half ring
SLIM = 80       # behind this the rings have fewer points
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 2       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. The mouth slants steeply upwards.
SNOUT = [(0.50, 7.45, 5.95, 0.92), (1.80, 8.30, 5.05, 1.56)]
SNOUT_SHAPE = np.array([(0.50, 0.050), (0.90, 0.300), (1.00, 0.680), (0.98, 1.000)])
# The lower jaw, which juts out a little: d, half width, height of the lip, height of the chin.
JAW = [(-0.10, 0.80, 6.22, 4.85), (1.65, 1.50, 5.36, 2.95), (4.30, 1.78, 3.85, 1.82)]

DORSAL_HEIGHT = ([11.4, 13.3, 18.5, 24, 54, 82, 90, 93.0], [0.25, 1.30, 1.85, 2.0, 2.0, 1.85, 1.55, 1.15])
ANAL_HEIGHT = ([47.8, 50.0, 54, 75, 88, 93.0], [0.30, 1.55, 1.85, 1.75, 1.50, 1.10])
FOLD_ROOM, FOLD_ROOT = 2.4, 0.9     # height of its strip on the texture; how deep it stands in the body

EYE = dict(d=4.15, h=7.20, radius=1.28)
EYE_RIM = 1.12

LAYOUT = {"skin": (2, 2), "dorsal": (2, 56), "anal": (2, 72), "caudal": (166, 72), "pectoral": (200, 72), "jaw": (236, 72),
          "eye": (262, 72), "mouth": (282, 72), "lip": (294, 72), "pelvic": (312, 72)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring of the trunk. Near the tail some points lie together, whose faces then vanish."""
    share = np.interp(d, [13, 30, 75], [0.0, 0.25, 1.0])
    shape = FRONT_SHAPE * (1 - share) + REAR_SHAPE * share
    if d > SLIM:
        shape = shape.copy()
        shape[0], shape[4] = (0, 0), (0, 1)
    return np.array([(fx * half_width(d) * U, y(top(d) - fy * (top(d) - bot(d))), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w):
    ring = np.array([(0, y(high), z(d)), *((fx * w * U, y(high - fy * (high - lip)), z(d)) for fx, fy in SNOUT_SHAPE),
                     (0, y(lip + 0.5), z(d)), (0, y(lip + 0.5), z(d))])
    if d < 1:       # round when seen from above
        ring[:, 2] += 0.35 * U * (ring[:, 0] / (w * U)) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone, without those at the joints.
STATIONS = [(3.4, 5.8, 9.2, 12.3, 13.3, 18.5), (), (), (), (80.5, 87.0), (95.6,)]


def skin():
    """All rings with their places on the texture, and the first and last one of each bone. The skin of a bone
    begins a little ahead of the joint, inside that of the bone before it: so no gap opens when the body bends."""
    rings, stretches, ahead = [snout(*ring) for ring in SNOUT], {}, {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = len(rings) if i else 0
        if i:
            joint = section(JOINTS[i - 1])
            reach = 0.50 * float(half_width(JOINTS[i - 1])) * U
            middle = joint[:, 1].mean()
            inner = (joint - (0, middle, 0)) * (0.95, 0.99, 1) + (0, middle, -reach)
            ahead[len(rings)] = reach
            rings.append(inner)
        rings += [section(d) for d in stations]
        if i < len(JOINTS):
            rings.append(section(JOINTS[i]))
        stretches[name] = (first, len(rings) - 1)
    loft = Loft(rings, DENSITY, anchor=WIDEST)
    for i, reach in ahead.items():
        loft.flat[i] = loft.flat[i - 1] - (reach * DENSITY, 0)
        loft.girth[i] = loft.girth[i - 1]
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    loft.flat = [flat + corner for flat in loft.flat]
    return loft, stretches


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fins():
    """Rays of the fins that are fans: the tail fin in (d, h), the pectoral fin in a plane of its own."""
    caudal = []
    for t in np.linspace(1, -1, 13):
        far = 100 - 3.5 * abs(t) ** 2.6
        caudal.append(((93.4 * U, (6.18 + 1.75 * t) * U), (far * U, (6.18 + 3.15 * np.sign(t) * abs(t) ** 0.85) * U)))
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.6, 0, 0.6, 1], [4.3, 5.7, 6.3, 5.8, 4.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, 0, 30]))
        base = np.array([0.15 * abs(t), 0.95 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {"caudal": Fin(caudal, [0, 2, 6, 10, 12], pad=0.35 * U, embed=1.6 * U),
            "pectoral": Fin(pectoral, [0, 2, 5, 9, 11], pad=0.35 * U, embed=0.9 * U)}


PECTORAL_ORIGIN = np.array([2.35 * U, y(3.9), z(13.0)])
PECTORAL_ALONG = unit([0.62, -0.16, 0.77])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.35, 0.90, 0.25]), PECTORAL_ALONG))


def fold_height(table, d):
    return np.interp(d, *table)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, y(5.5), 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float(y((top(d) + bot(d)) / 2)), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, y(4.1), z(3.7)))
    loft, stretches = skin()
    every = loft.rings

    mx, my = LAYOUT["mouth"]
    dark = [(mx + 1.5, my + 1.5), (mx + 6.5, my + 1.5), (mx + 6.5, my + 6.5), (mx + 1.5, my + 6.5)]
    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, dark, outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]

    def front(mesh):
        for side in (1, -1):
            for ring in ((0, 1, 2), (0, 2, 3, 4), (0, 4, 5)):
                mesh.add([tip[j] * (side, 1, 1) for j in ring], [loft.flat[0][min(j, LIP)] + (2.0, -0.8 * (j >= LIP)) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)
    front(body)

    # The thick upper lip: a ridge from the middle of the snout to the corner of the mouth.
    lx, ly = LAYOUT["lip"]
    corner_ring = every[MOUTH]
    ridge = [((0, tip[LIP, 1], tip[LIP, 2] - 0.40 * U), (0, 0, -1)), (tip[LIP], (0.75, 0, -0.6)), (every[1][LIP], (1, 0, -0.1)), (corner_ring[LIP] + (0, 0.2 * U, 0), (1, 0, 0))]
    swell, along = (0.25, 0.30, 0.30, 0.05), (1, 4, 8.5, 14)
    rows = []
    for (point, out), size in zip(ridge, swell):
        point, out = np.array(point, float), unit(out)
        rows.append([point + (0, 1.15 * U, 0) - out * 0.12 * U, point + (0, 0.45 * U, 0) + out * size * U, point - out * 0.05 * U])
    for a in range(3):
        for b in range(2):
            quad = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
            for side in (1, -1):
                points = [rows[i][j] * (side, 1, 1) for i, j in quad]
                body.add(points, [(lx + along[i], ly + 1 + 2.6 * j) for i, j in quad], inside=(0, float(np.mean([p[1] for p in points])), z(4.0)), island="lip", mirrored=True)

    # Lower jaw: a trough of its own with a thick lip.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        ring = np.array([(0, y(lip - 0.15), z(d)), (w * U, y(lip), z(d)), ((w + np.interp(d, [2, 4.3], [0.22, 0.05])) * U, y(lip - 0.30 * depth), z(d)), (0.72 * w * U, y(chin + 0.16 * depth), z(d)), (0, y(chin), z(d))])
        if d < 1:
            ring[:, 2] += 0.45 * U * (ring[:, 0] / (w * U)) ** 2
            ring[3:, 2] += 0.35 * U
        return ring
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    jaw_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, dark, outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, float(y(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2), (0, 2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][max(j, 1)] + jaw_corner + (1.5, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: low domes that stand out from the head, high up on it.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((MOUTH, 2), (MOUTH + 1, 2), (MOUTH + 1, 3), (MOUTH, 3))])
    normal = normal if normal[0] > 0 else -normal
    normal = unit(normal + (0, 0.10, -0.06))
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] + 0.10 * U - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + 8

    def eye_point(radius, angle, height):
        a, b = radius * np.cos(angle), radius * np.sin(angle)
        return spot + (a * back + b * up + height * normal) * U, eye_corner + 5.0 * np.array([a, -b]), (a, b)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.25) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.34) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The low fins along back and belly: sheets that move with the bones they lie on.
    ends = (0, *JOINTS, 93.0)
    for i, name in enumerate(CHAIN[:-1]):
        for island, table, edge, sign in (("dorsal", DORSAL_HEIGHT, top, 1), ("anal", ANAL_HEIGHT, bot, -1)):
            start = table[0][0]
            places = sorted(d for d in {ends[i], *STATIONS[i], ends[i + 1], start} if max(ends[i], start) <= d <= ends[i + 1])
            fx, fy = LAYOUT[island]
            for a, b in zip(places, places[1:]):
                quad = [(a, -FOLD_ROOT), (b, -FOLD_ROOT), (b, fold_height(table, b) + 0.30), (a, fold_height(table, a) + 0.30)]
                model.mesh(name).add([(0, float(y(edge(d) + sign * h)), z(d)) for d, h in quad], [(fx + 1 + (d - start) * 3.2, fy + 1 + (FOLD_ROOM - h) * 3.2) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    parts = fins()
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, BELLY, -LENGTH / 2), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for side in ("right", "left"):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (1 if side == "right" else -1, 1, 1))
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")
    # The pelvic fins are no more than a spine and a ray.
    px, py = LAYOUT["pelvic"]
    for side in (1, -1):
        body.add([(0.75 * U * side, y(0.65), z(12.0)), (0.95 * U * side, y(0.65), z(13.0)), (1.15 * U * side, y(-0.60), z(14.4))],
                 [(px + 1, py + 1), (px + 4, py + 1), (px + 3, py + 5)], outward=(side, 0, 0), island="pelvic", mirrored=side < 0)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.30)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal", "anal", "caudal"), without=("jaw",), tolerance=FAR_TOLERANCE)
    front(model.far["body"])
    return model, parts, loft


FAR_TOLERANCE = 0.0062

# ---------------------------------------------------------------------------------------------
# Texture.

BACK, FLANK, BELLY_COLOUR = (156, 90, 52), (220, 138, 80), (254, 194, 134)
DARK, PALE = (96, 48, 34), (250, 202, 138)
INK, RING = (24, 16, 20), (238, 200, 140)
ORANGE = (244, 156, 52)
# The black spots along the back: far apart in front, closer and smaller towards the tail.
SPOTS = np.array([14.8, 23.6, 32.0, 39.8, 47.2, 54.3, 61.0, 67.4, 73.4, 79.2, 84.6, 89.6])


def spots(colour, d, h):
    """The spots, half on the fin and half on the back: `h` is the height above the foot of the fin."""
    for i, at in enumerate(SPOTS):
        long_ = np.interp(at, [14, 24, 60, 90], [1.25, 1.50, 1.15, 0.85])
        low = np.interp(at, [14, 50, 90], [1.45, 1.55, 1.70])
        skew = 0.18 * h
        size = np.hypot((d - at + skew) / long_, np.where(h > 0, h / 1.25, h / low))
        rim = size + 0.26 * (noise(d * 1.1, h * 1.1, 60 + i) - 0.5)
        ring = np.interp(at, [14, 55, 90], [0.80, 0.62, 0.20])
        colour = mix(colour, RING, ring * step(1.44, 1.32, rim) * step(0.95, 1.05, rim))
        colour = mix(colour, INK, 0.96 * step(1.08, 0.94, size))
    return colour


def bars(d, t):
    """How dark the vague bars are: one below each spot and one between, breaking up towards the belly."""
    wavy = d + 2.0 * (noise(d * 0.30, t * 3.5, 11) - 0.5) + 1.4 * (t - 0.3)
    bar = 0.5 + 0.5 * np.cos(4 * np.pi * np.interp(wavy, SPOTS, np.arange(len(SPOTS)), left=None))
    bar = np.where(wavy < SPOTS[0], 0.5 + 0.5 * np.cos(2 * np.pi * (wavy - SPOTS[0]) / 4.3), bar)
    bar = np.where(wavy > SPOTS[-1], 0.5 + 0.5 * np.cos(2 * np.pi * (wavy - SPOTS[-1]) / 2.4), bar)
    patchy = noise(d * 0.55, t * 6, 12) - 0.5
    return step(0.30, 0.72, bar + 0.75 * patchy) * np.interp(t, [0.0, 0.10, 0.28, 0.55, 0.74, 0.90], [0.35, 0.60, 1.0, 0.85, 0.40, 0.0])


def paint_skin(attrs, loft):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (d + LENGTH / 2) / U, (h - BELLY) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs, ys, 4) - 0.5
    lengths = np.array([(r[0, 2] + LENGTH / 2) / U for r in loft.rings])
    girths = np.array([np.sum(np.hypot(np.diff(r[:, 0]), np.diff(r[:, 1]))) / U for r in loft.rings])
    order = np.argsort(lengths, kind="stable")
    arc = t * np.interp(d, lengths[order], girths[order])

    colour = ramp(t, [0.0, 0.12, 0.32, 0.55, 0.76, 0.92, 1.0], [(166, 100, 58), BACK, (196, 116, 66), FLANK, (240, 172, 110), BELLY_COLOUR, (246, 200, 146)])
    colour = colour * (1 + 0.12 * (noise(d * 0.45, t * 3, 3) - 0.5))[..., None]
    trunk = step(12.4, 13.4, d)
    dark = bars(d, t) * trunk
    colour = mix(colour, DARK, 0.72 * dark)
    blotch = step(0.60, 0.72, noise(d * 0.85, t * 7, 21)) * np.interp(t, [0.08, 0.2, 0.6, 0.85], [0.2, 1, 1, 0])
    colour = mix(colour, PALE, (0.62 - 0.22 * dark) * blotch * trunk)
    # the middle of the back is a lighter, ochre band between the spots
    colour = mix(colour, (196, 136, 76), 0.55 * step(1.2, 0.5, arc) * trunk)
    colour = spots(colour, np.where(trunk > 0, d, -50), -arc)
    colour = mix(colour, (176, 106, 62), step(92.0, 95.0, d))      # runs into the root of the tail fin
    colour = paint_head(colour, d, h, k, t, ring)
    return colour * (1 + 0.07 * grain)[..., None]


def line(d, h, points, half, soft=0.35):
    """Strength 0..1 of a line drawn on the side of the head, in per cent of the length."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


def paint_head(colour, d, h, k, t, ring):
    """Plain red-brown with an ochre stripe from the snout over the nape, and the dark bar through the eye."""
    here = step(13.4, 12.4, d)
    head = ramp(h, [0.3, 2.0, 4.5, 7.0, 9.0, 11.0], [(252, 204, 150), (250, 184, 122), (232, 150, 92), (198, 114, 68), (164, 92, 56), (148, 84, 52)])
    head = head * (1 + 0.14 * (noise(d * 0.8, h * 0.8, 6) - 0.5))[..., None]
    # pale forehead and snout, and the pale streak that runs back from the eye
    head = mix(head, (222, 172, 104), 0.85 * step(0.30, 0.18, t) * step(6.9, 5.6, d + 1.2 * noise(d, t * 8, 8)))
    head = mix(head, (222, 170, 106), 0.60 * line(d, h, [(5.7, 8.1), (7.4, 8.5), (8.9, 8.0)], 0.35, 0.45))
    head = mix(head, (212, 148, 96), 0.5 * step(2.6, 1.6, d) * (h > 5))
    # the dark patch behind the eye, the saddle on the nape with pale edges
    head = mix(head, DARK, 0.70 * line(d, h, [(5.4, 7.0), (7.4, 6.0), (8.6, 4.9)], 0.45, 0.6))
    saddle = d + 0.28 * (h - 10)
    head = mix(head, DARK, 0.75 * step(8.7, 9.3, saddle) * step(11.9, 11.4, saddle) * step(4.6, 6.4, h))
    head = mix(head, (236, 192, 128), 0.75 * (step(0.55, 0.25, np.abs(saddle - 8.5)) + step(0.55, 0.25, np.abs(saddle - 12.3))) * step(6.6, 7.8, h))
    # the bar: from the crown through the eye down the cheek to the throat
    head = mix(head, (66, 32, 26), 0.88 * line(d, h, [(5.0, 9.6), (4.4, 8.0), (4.2, 6.0), (4.6, 4.4), (5.3, 2.7)], 0.50, 0.40))
    head = mix(head, (240, 196, 140), 0.50 * line(d, h, [(5.7, 5.6), (6.0, 4.2), (6.7, 2.9)], 0.15, 0.40))
    # edge of the gill cover: light rim, dark crease behind it
    edge = [(11.0, 8.4), (12.1, 7.0), (12.5, 5.0), (12.0, 2.8), (10.4, 1.3), (8.6, 0.9)]
    head = mix(head, (240, 184, 124), 0.55 * line(d + 0.65, h, edge, 0.12, 0.35))
    colour = mix(colour, head, here)
    colour = mix(colour, (82, 40, 32), 0.75 * line(d, h, edge, 0.12, 0.32))
    # yellow round the root of the pectoral fin
    colour = mix(colour, (240, 168, 72), 0.65 * step(1.9, 0.8, np.hypot(d - 13.6, (h - 3.9) * 1.1)))
    colour = mix(colour, (96, 48, 36), 0.65 * line(d, h, [(3.35, 4.3), (3.75, 3.7)], 0.08, 0.30) * (ring >= MOUTH))
    return colour


def paint_eye(attrs):
    """A copper and gold ring round a black pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(240, 158, 62), (226, 128, 48), (190, 92, 40)])
    colour = np.where((radius < 0.62)[..., None], (252, 214, 112), colour)
    colour = np.where((radius < 0.48)[..., None], (14, 12, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (112, 60, 38), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (244, 246, 250), colour)
    return colour, radius <= 1.2


def paint_fold(attrs, name):
    """The low fins: slanting rays, a light edge; dark bars run out onto the dorsal fin, pale ones cross the anal fin."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *(DORSAL_HEIGHT if name == "dorsal" else ANAL_HEIGHT))
    share = np.clip(h / high, 0, 1)
    lean = d - 0.45 * h
    ray = np.abs((lean / 1.25) % 1 - 0.5) * 2       # 1 on a ray, 0 between two
    if name == "dorsal":
        colour = ramp(share, [0, 0.5, 1], [(186, 124, 70), (176, 110, 62), (214, 142, 74)])
        colour = mix(colour, DARK, 0.45 * bars(np.clip(lean, 13, 95), np.full(d.shape, 0.2)) * step(1.0, 0.6, share))
        colour = mix(colour, (232, 176, 104), 0.30 * step(0.55, 0.9, ray))
        colour = spots(colour, d, np.maximum(h, 0.0))
    else:
        colour = ramp(share, [0, 0.5, 1], [(222, 146, 84), (208, 122, 66), (236, 156, 78)])
        pale = 0.5 + 0.5 * np.cos(2 * np.pi * (d - 0.7 * h) / 3.75)
        colour = mix(colour, (250, 214, 158), 0.70 * step(0.62, 0.82, pale))
        colour = mix(colour, (170, 92, 54), 0.30 * step(0.55, 0.9, ray) * (pale < 0.7))
    return colour, h <= high + 0.12 * (ray - 0.5)


def paint_fan(attrs, fin, name):
    m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], fin.rays)
    if name == "caudal":
        colour = ramp(m.along, [0, 0.35, 0.8, 1], [(176, 106, 62), (194, 118, 64), (226, 146, 74), (246, 190, 116)])
        colour = mix(colour, DARK, 0.45 * step(0.42, 0.30, np.abs(m.along - 0.32) * 2.4))
        ray = (150, 84, 50)
    else:
        colour = ramp(m.along, [0, 0.3, 0.8, 1], [(238, 160, 72), ORANGE, (250, 180, 70), (255, 212, 122)])
        ray = (212, 116, 38)
    colour = mix(colour, ray, 0.50 * step(0.24 * U, 0.10 * U, m.ray) * step(1.0, 0.7, m.along))
    keep = (m.inside | (m.along == 0) & (m.ray < 0.2 * U)) & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))
    return colour, keep


def paint(model, parts, loft):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(attrs, loft)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    lower = ramp(attrs[..., 3], [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], [(226, 164, 116), (236, 178, 128), (206, 136, 90), (188, 114, 72), (212, 144, 94), (232, 174, 122)])
    colour[mask] = mix(lower, (206, 128, 80), 0.85 * step(0.35, 0.80, (attrs[..., 2] + LENGTH / 2) / U / 4.1))[mask]
    alpha |= mask
    px, py = LAYOUT["mouth"]
    colour[py:py + 8, px:px + 8], alpha[py:py + 8, px:px + 8] = (96, 48, 44), True
    px, py = LAYOUT["lip"]
    colour[py:py + 8, px:px + 16] = ramp(np.arange(8), [0, 2, 3.5, 5, 7], [(204, 138, 90), (224, 164, 112), (238, 184, 132), (196, 126, 84), (150, 86, 60)])[:, None]
    alpha[py:py + 8, px:px + 16] = True
    px, py = LAYOUT["pelvic"]
    colour[py:py + 7, px:px + 6], alpha[py:py + 7, px:px + 6] = (246, 180, 100), True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal", "anal", "caudal", "pectoral"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, name) if name in ("dorsal", "anal") else paint_fan(attrs, parts[name], name)
        colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to one side, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, 100.0]) * U


def headings(curve, phase):
    """Where each bone points, in degrees."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def turns(curve, i, phase):
    way = headings(curve, phase)
    return way[i] - (way[i - 1] if i else 0.0)


def follow(clip, curve, twist=lambda i, phase: 0.0):
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: (0.0, turns(curve, i, phase), twist(i, phase)))
    return clip


def wave(head, tail, length, cycles=1, bend=1.4):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def lowest(curve, twist, phase):
    """How far a fish lying on its side reaches below the middle of its neck; the root rises by that."""
    point, low = np.zeros(3), []
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in (NECK, *JOINTS, 100.0)]) * U
    for i, way in enumerate(np.diff(pivots, axis=0)):
        ry, rz = -np.radians(turns(curve, i, phase)), np.radians(twist(i, phase))
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y
        ends = (0.0, 0.5, 1.0) if i else (-NECK / (JOINTS[0] - NECK), 0.0, 1.0)
        for share in ends:
            d = float(np.clip(np.interp(share, [ends[0], 1], [0 if i == 0 else [NECK, *JOINTS][i], [*JOINTS, 100.0][i]]), 3.4, 95))
            half = np.array([half_width(d), (top(d) - bot(d)) / 2 + 1.9]) * U
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half[0], turn[1, 1] * half[1])))
        point = point + turn @ way
    return min(low)


def pectorals(clip, sweep, lift):
    """`sweep` turns the fins forward, away from the body, `lift` raises them; both functions of the phase."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * sweep(phase), s * lift(phase)))


def animations():
    clips = {}

    # Just above the ground, in a lasting curve that slowly shifts; only the pectoral fins scull.
    idle = animkit.Clip(3.0, 48)
    follow(idle, lambda s, phase: LENGTH * 0.055 * np.clip((s - 0.08) / 0.5, 0, 1) ** 1.1 * np.sin(2 * np.pi * 1.02 * (s - 0.10) + 0.30 * animkit.sine(phase, 1, 110 * s)))
    idle.track("root", "position", lambda phase: (0, -0.11 + 0.008 * animkit.sine(phase, 1), 0))
    idle.rotate("jaw", lambda phase: (2.5 - 2.5 * np.cos(2 * np.pi * 3 * phase), 0, 0))
    pectorals(idle, lambda phase: 10 + 16 * animkit.sine(phase, 3), lambda phase: 8 * animkit.sine(phase, 3, 80))
    clips["idle"] = idle

    # Cruising like an eel, low over the ground, a little more than one and a half beats a second.
    swim = follow(animkit.Clip(0.6, 24), wave(0.010, 0.060, 0.74))
    swim.hold("root", "position", (0, -0.06, 0))
    pectorals(swim, lambda phase: -8 + 5 * animkit.sine(phase, 1), lambda phase: 4 * animkit.sine(phase, 1, 90))
    clips["swim"] = swim

    # Fleeing: six beats a second, fins pressed to the body.
    dart = follow(animkit.Clip(0.1667, 12), wave(0.014, 0.082, 0.90))
    pectorals(dart, lambda phase: -27, lambda phase: 0)
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(0.9, 48)
    curve = wave(0.030, 0.078, 0.90, cycles=2, bend=1.0)

    def twist(i, phase):
        return (0, -10, -11, -11, -10, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.01 - lowest(curve, twist, phase) - y(5.5), 0))
    flop.rotate("jaw", lambda phase: (5 + 5 * animkit.sine(phase, 2, 40), 0, 0))
    pectorals(flop, lambda phase: -24, lambda phase: 0)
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
    fish, fans, hull = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fans, hull)))
    check_layout(fish)
