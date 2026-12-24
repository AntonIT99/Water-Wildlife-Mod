"""European conger (Conger conger): model, texture and animations.

    python tools/species/european_conger.py            writes the three asset files
    python tools/species/european_conger.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the tip of the snout to
the end of the tail. Lengths below are `d`, units behind that tip; heights are `y` above the entity's origin, with
the belly at 0.2. Proportions follow photographs: pectoral fin at 17.5 % of the length, large eye at a third of the way
there, corner of the mouth below its middle, greatest depth just under 8 %. The upper jaw is the longer one, with a thick
lip. The dorsal fin begins just behind the tips of the pectoral fins, at 23 % of the length, the anal fin at 40 %; both
have a black margin and meet round a narrow tail.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_conger"
WIDTH, HEIGHT = 512, 512
DENSITY = 48        # texels per unit: a texel is 1.3 mm of fish
EYE_DENSITY = 72
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

CORNER = 1.42       # the corner of the mouth
TAIL_TIP = 23.35    # here the flesh ends and only the fin goes on

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (CORNER, 1.510, 0.285, 0.575),
    (2.05, 1.735, 0.240, 0.690),
    (2.95, 1.920, 0.210, 0.810),
    (3.95, 2.020, 0.200, 0.880),
    (5.30, 2.060, 0.200, 0.870),
    (7.70, 2.070, 0.200, 0.890),
    (10.10, 2.020, 0.200, 0.840),
    (12.70, 1.910, 0.215, 0.720),
    (15.30, 1.760, 0.265, 0.580),
    (17.90, 1.580, 0.360, 0.430),
    (20.20, 1.390, 0.500, 0.300),
    (22.20, 1.160, 0.680, 0.165),
    (TAIL_TIP, 0.965, 0.855, 0.030),
    (23.55, 0.910, 0.910, 0.0),
    (LENGTH, 0.910, 0.910, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "tail_3", "caudal_fin")
JOINTS = (5.30, 7.70, 10.10, 12.70, 15.30, 17.90, 20.20, 22.20)
NECK = 3.60     # the head turns about this point

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. At the corner of the mouth its fifth point is the lip; the
# trunk is round and heavy, the tail a slim lens.
MOUTH_SHAPE = np.array([(0.38, 0.028), (0.70, 0.125), (0.92, 0.290), (1.00, 0.510), (0.95, 0.788), (0.72, 0.925), (0.36, 0.985)])
FRONT_SHAPE = np.array([(0.38, 0.034), (0.71, 0.145), (0.93, 0.312), (1.00, 0.515), (0.93, 0.725), (0.71, 0.880), (0.37, 0.972)])
REAR_SHAPE = np.array([(0.32, 0.050), (0.64, 0.175), (0.90, 0.335), (1.00, 0.510), (0.90, 0.685), (0.64, 0.840), (0.32, 0.955)])
POINTS = 9      # of a half ring
SLIM = 14.0     # behind this the tail is so slim that fewer faces show its curve
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The upper jaw: d, height of its top and of its lip, half width. Deep and broad, with a blunt tip and a swollen lip.
SNOUT = [(0.030, 0.985, 0.715, 0.205), (0.260, 1.125, 0.684, 0.352), (0.680, 1.265, 0.635, 0.475), (1.050, 1.385, 0.590, 0.530)]
SNOUT_SHAPE = np.array([(0.42, 0.030), (0.77, 0.165), (0.94, 0.430), (0.955, 0.740), (1.00, 1.000)])
MOUTH = len(SNOUT)      # ring at the corner of the mouth
# The lower jaw: d, half width, height of the lip, height of the chin. It lies inside the upper one.
JAW = [(0.075, 0.195, 0.722, 0.570), (0.320, 0.352, 0.686, 0.440), (0.800, 0.470, 0.630, 0.340), (1.560, 0.565, 0.545, 0.264)]

# Height of the fins above the back and below the belly. They run into each other round the tail.
FOLD = {"dorsal": ([5.45, 5.75, 6.20, 7.00, 9.00, 12.70, 17.00, 21.00, 22.60, TAIL_TIP, 23.65, 23.85, 23.95, LENGTH],
                   [0.0, 0.110, 0.200, 0.270, 0.320, 0.360, 0.390, 0.400, 0.370, 0.300, 0.235, 0.155, 0.085, 0.0]),
        "anal": ([9.70, 10.00, 10.40, 11.20, 13.50, 17.00, 21.00, 22.60, TAIL_TIP, 23.65, 23.85, 23.95, LENGTH],
                 [0.0, 0.095, 0.170, 0.225, 0.270, 0.310, 0.335, 0.325, 0.275, 0.215, 0.145, 0.080, 0.0])}
FOLD_ROOM = 0.45    # height of its strip on the texture
FOLD_ROOT = 0.10    # how deep it stands in the body
# The strips of the fins on the texture: fold, and the first bone each one shows.
FOLD_STRIPS = {"dorsal_1": ("dorsal", 0), "dorsal_2": ("dorsal", 5), "anal_1": ("anal", 0), "anal_2": ("anal", 6)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def along_snout(d, column):
    """Height of the crown (1) or of the lip (2) in front of the corner of the mouth."""
    at_corner = {1: 1.510, 2: 1.510 - 0.788 * (1.510 - 0.285)}[column]
    return np.interp(d, [ring[0] for ring in SNOUT] + [CORNER], [ring[column] for ring in SNOUT] + [at_corner])


def section(d):
    """Half ring of the trunk. On the slim tail some points lie together, whose faces then vanish."""
    ahead, behind = np.interp(d, [CORNER, 2.95], [1.0, 0.0]), np.interp(d, [7.7, 17.9], [0.0, 1.0])
    shape = MOUTH_SHAPE * ahead + REAR_SHAPE * behind + FRONT_SHAPE * (1 - ahead - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w):
    arch = np.interp(d, [0.04, 0.25], [0.2, 1.0])
    palate = [(0.66 * w, lip + 0.050 * arch, z(d)), (0.34 * w, lip + 0.080 * arch, z(d)), (0, lip + 0.090 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    if d < 0.1:     # the snout is round when seen from above
        ring[:, 2] += 0.090 * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in three strips; the rings where
# the second and the third begin are there twice.
STATIONS = [(CORNER, 2.05, 2.95, 3.95), *((joint,) for joint in JOINTS[:-1]), (JOINTS[-1], TAIL_TIP)]
STRIPS = {"front": 0, "middle": 3, "rear": 6}       # the bone each strip begins with


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        fresh = i in STRIPS.values()
        first = 0 if i == 0 else len(result) if fresh else len(result) - 1
        for d in stations[(0 if fresh else 1):]:
            result.append(section(d))
        if i < len(JOINTS):
            result.append(section(JOINTS[i]))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=1.32, y=0.985, radius=0.225)
EYE_RIM = 1.20  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (3.86, 0.86)     # the slit just before the pectoral fin

# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.830, 0.880, z(4.12)])
PECTORAL_ALONG = np.array([0.44, -0.24, 0.86]) / np.linalg.norm([0.44, -0.24, 0.86])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "middle": (2, 144), "rear": (2, 276), "dorsal_1": (2, 372), "dorsal_2": (2, 400), "anal_1": (2, 428), "anal_2": (2, 456),
          "jaw": (400, 130), "eye": (400, 210), "mouth": (452, 210), "nostril": (468, 210), "pectoral": (320, 280)}
PATCH = 12      # width of the patch for the inside of the mouth
GUM = 30        # its height
TUBE = 8        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pectoral_fin():
    """A pointed blade. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(0.82, 0.225), (1.18, 0.155), (1.36, 0.060), (1.20, -0.060), (0.94, -0.160), (0.66, -0.210), (0.42, -0.205)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.130, -0.130, len(tips)), tips)]
    return Fin(rays, [0, 1, 2, 4, 6], pad=0.020, embed=0.10)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 1.13, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.545, z(1.48)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    cuts = [stretches[CHAIN[i]][0] for i in STRIPS.values()] + [None]
    for name, first, last in zip(STRIPS, cuts, cuts[1:]):
        low = np.concatenate(loft.flat[first:last]).min(axis=0)
        loft.flat[first:last] = [flat + np.array(LAYOUT[name]) - low for flat in loft.flat[first:last]]

    def gum(near, far):
        """The inside of the mouth between two shares of the way from its middle (0) to the lip (1)."""
        x, y = LAYOUT["mouth"]
        near, far = (y + 1.5 + share * (GUM - 3) for share in (near, far))
        return [(x + 1.5, near), (x + PATCH - 1.5, near), (x + PATCH - 1.5, far), (x + 1.5, far)]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum((8 - k) / 3, (7 - k) / 3), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 5, min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 1.5)) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It runs forward on a circle round the joint, and shows the skin behind the joint once more.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.04 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, 0.97, 1) + centre - (0, 0, reach)
        around = (0, 2, 3, 4, 5, 6, 8) if joint < SLIM else (0, 2, 4, 6, 8)
        for k, m in zip(around, around[1:]):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][m], loft.flat[first][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - (0.035 if d > 0.2 else 0.0), z(d)), (w, lip, z(d)), (0.95 * w, chin + 0.48 * depth, z(d)), (0.62 * w, chin + 0.12 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin.rings[0][:, 2] += 0.090 * (chin.rings[0][:, 0] / JAW[0][1]) ** 2     # round from above
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            floor = gum(0.25, 1)
            if i == 0:                  # the tip is lip all over
                floor[0] = (floor[0][0], floor[2][1])
            jaw.add(points, floor, outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2, 4), (2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (4, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The front nostrils: a pair of short tubes at the tip of the snout. The hind ones are pores before the eyes, painted.
    nx, ny = LAYOUT["nostril"]
    base, way, radius = np.array((0.150, 0.800, z(0.085))), np.array((0.055, -0.020, -0.085)), 0.034
    across = unit(np.cross(way, (0.3, 1, 0.2)))
    other = unit(np.cross(way, across))
    foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
    head = [p + way - 0.20 * (p - base) for p in foot]
    for side in (1, -1):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (foot[a], foot[b], head[b], head[a])], [(nx + 1, ny + TUBE - 1), (nx + 4, ny + TUBE - 1), (nx + 4, ny + 1), (nx + 1, ny + 1)],
                     inside=(base + way / 2) * (side, 1, 1), island="nostril", mirrored=True)

    # Eyes: a low six-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((MOUTH - 1, 2), (MOUTH + 1, 2), (MOUTH + 1, 4), (MOUTH - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.016 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = 1.06 * radius * np.cos(angle) * back + 0.96 * radius * np.sin(angle) * up      # a slightly lying oval
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.036) for a in angles]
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

    # The fin round the tail: one sheet above the back and one below the belly, piece by piece with the bones.
    ends = (0, *JOINTS, LENGTH)
    for i, name in enumerate(CHAIN):
        for fold, sign in (("dorsal", 1), ("anal", -1)):
            start = FOLD[fold][0][0]
            if start >= ends[i + 1]:
                continue
            extra = {start, start + 0.80} if start > ends[i] else {TAIL_TIP} if i == len(CHAIN) - 1 else {ends[i]}
            places = sorted({place for place in extra | {ends[i], ends[i + 1]} if start <= place <= ends[i + 1]})
            island = [strip for strip, (which, first) in FOLD_STRIPS.items() if which == fold and first <= i][-1]
            x, y = LAYOUT[island]
            first = strip_start(island)
            for a, b in zip(places, places[1:]):
                b_out = b + 0.08 if b in JOINTS else b      # overlap the next piece a little, or the smallest nod would show a slit
                room = 0.030 if b < LENGTH else 0.060
                quad = [(a, -root_of(a)), (b_out, -root_of(b)), (b_out, fold_height(fold, b) + room), (a, fold_height(fold, a) + 0.030)]
                if b == LENGTH:     # the rounded end is cut out by the texture
                    quad[2] = (b, 0.26)
                edge = top if sign > 0 else bot
                model.mesh(name).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (FOLD_ROOM - h) * DENSITY - 1) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=tuple(FOLD_STRIPS), without=("jaw",), tolerance=0.0042)
    return model, pectoral


def strip_start(island):
    fold, first = FOLD_STRIPS[island]
    return JOINTS[first - 1] if first else FOLD[fold][0][0]


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2)


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture.

CROWN, BACK, FLANK, LOW = (72, 75, 90), (84, 88, 106), (112, 119, 140), (146, 153, 170)
PALE, BELLY = (204, 208, 213), (236, 236, 231)
LIP_BLUE, DARK = (158, 167, 187), (38, 39, 48)


def paint_skin(attrs):
    """Plain slate grey with a breath of blue and violet, without scales or pattern; pale only low on the belly."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # The snout has no throat below it, so its own girth says nothing: it takes that of the ring behind the mouth.
    ahead = ring < MOUTH
    t = np.where(ahead, np.interp(k, np.arange(POINTS), Loft.share(section(CORNER))), t)

    colour = ramp(t, [0.0, 0.12, 0.30, 0.50, 0.68], [CROWN, BACK, (97, 102, 122), FLANK, LOW])
    colour = mix(colour, (108, 98, 114), 0.24 * noise(d * 0.6, t * 2.2, 9))       # violet brown clouds, very large and soft

    # The pale belly: from the middle of the cheek on the head, low on the trunk, a narrow stripe under the tail.
    waver = 0.030 * (noise(d * 1.1, t * 0, 5) - 0.5) + 0.020 * (noise(d * 3.4, t * 6, 6) - 0.5)
    border = np.interp(d, [1.4, 2.4, 3.8, 5.2, 9.0, 13.0, 18.0, 23.0], [0.62, 0.64, 0.67, 0.69, 0.71, 0.76, 0.85, 0.97]) + waver
    colour = mix(colour, PALE, 0.70 * step(border - 0.09, border + 0.07, t))
    colour = mix(colour, BELLY, 0.92 * step(border + 0.03, border + 0.20, t))
    colour = mix(colour, (84, 87, 104), 0.55 * step(20.5, 23.3, d))              # the end of the tail is dark all round

    # The lateral line: a faint pale seam with a row of small white pores, closest together in front.
    seam = np.abs(y - (top(d) - 0.47 * (top(d) - bot(d))) - 0.10 * step(7.5, 4.0, d))
    on = step(3.9, 4.4, d) * step(22.5, 20.5, d)
    colour = mix(colour, (144, 150, 168), 0.30 * (seam < 0.022) * on)
    pore = (d / 0.25 - np.floor(d / 0.25)) * 0.25
    colour = mix(colour, (192, 198, 208), 0.45 * (seam < 0.022) * (pore < 0.045) * on * step(16.0, 8.0, d))

    # Bare skin: soft folds of muscle and a very fine grain.
    grain = paintkit.cell_random(xs, ys, 4) - 0.5
    colour *= (1 + 0.080 * (noise(d * 1.5, t * 5, 3) - 0.5) + 0.036 * grain)[..., None]
    # Form: darker under the curve of the flank, a wet sheen along the shoulder.
    colour *= np.interp(t, [0.0, 0.08, 0.22, 0.34, 0.52, 0.72, 0.86, 1.0], [0.95, 0.98, 1.08, 1.05, 1.01, 0.96, 0.98, 1.02])[..., None]
    return paint_head(colour, y, d, k, ring)


def stroke(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def dot(d, y, at, high, half):
    return np.maximum(np.abs(d - at), np.abs(y - high)) < half


def paint_head(colour, y, d, k, ring):
    """What is drawn over the ground: lips, pores, the gill opening, the ring round the eye."""
    side = k > 1.5
    ahead = ring < MOUTH
    lip = along_snout(d, 2)
    # Fine pale specks on crown and cheek.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    specks = paintkit.cell_random(xs, ys, 12) > 0.970
    colour = mix(colour, (150, 155, 170), 0.32 * specks * step(5.2, 3.2, d) * (k < 4.6))
    # The thick upper lip: a blue-grey fold that hangs over the cleft, set off by a crease.
    height = np.interp(d, [0.10, 0.45, 1.10, 1.42], [0.105, 0.150, 0.135, 0.085])
    colour = mix(colour, LIP_BLUE, 0.72 * step(height, height - 0.030, y - lip) * ahead * side)
    colour = mix(colour, DARK, 0.52 * step(0.028, 0.010, np.abs(y - lip - height - 0.008)) * ahead * side * step(0.10, 0.24, d))
    colour = mix(colour, (72, 62, 74), 0.75 * (y < lip + 0.022) * ahead * side * (k < LIP + 0.05))
    # The corner of the mouth, the fold behind it and the pale cheek below.
    corner = along_snout(CORNER, 2)
    colour = mix(colour, (50, 46, 56), 0.80 * stroke(d, y, [(CORNER - 0.1, corner + 0.012), (CORNER + 0.10, corner - 0.020)], 0.014) * (ring >= MOUTH - 0.5) * side)
    colour = mix(colour, (112, 112, 124), 0.55 * stroke(d, y, [(CORNER + 0.10, corner - 0.020), (CORNER + 0.24, corner - 0.095), (CORNER + 0.28, corner - 0.17)], 0.012) * (ring >= MOUTH) * side)
    # Large pores in a row above the lip, and the hind nostril before the eye.
    for at, high in ((0.24, 0.905), (0.45, 0.880), (0.68, 0.855), (0.90, 0.800)):
        colour = mix(colour, (176, 182, 196), 0.50 * dot(d, y, at, high, 0.014) * side)
    colour = mix(colour, (30, 30, 38), 0.75 * dot(d, y, 0.985, 1.065, 0.026) * side)
    # The gill cover swells and ends in a long slit before the pectoral fin.
    slit = [(GILL[0] - 0.05, GILL[1] + 0.30), (GILL[0] + 0.03, GILL[1] + 0.10), (GILL[0] + 0.02, GILL[1] - 0.16), (GILL[0] - 0.08, GILL[1] - 0.40)]
    colour = mix(colour, (132, 137, 152), 0.38 * stroke(d + 0.075, y, slit, 0.030, 0.050) * side)
    colour = mix(colour, (52, 50, 60), 0.55 * stroke(d, y, slit, 0.018, 0.036) * side)
    colour = mix(colour, DARK, 0.75 * stroke(d, y, slit[1:3], 0.013) * side)
    # A shadow under the strong muscles of the jaw, from the eye back.
    colour = mix(colour, (62, 62, 74), 0.14 * stroke(d, y, [(1.75, 1.18), (2.30, 1.12), (2.80, 0.98)], 0.020, 0.060) * side)
    # The eye lies in a shallow hollow.
    socket = np.hypot((d - EYE["d"]) / 1.06, (y - EYE["y"]) / 0.96) / EYE["radius"]
    return mix(colour, (56, 58, 71), 0.44 * step(1.55, 1.18, socket) * (k > 1.0) * (ring < MOUTH + 1))


def paint_jaw(attrs):
    """Pale, with a thick blue-grey lip that is darker at the tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.7, 2.3, 3.0, 4.0], [(166, 175, 194), (168, 176, 192), (188, 193, 203), (218, 220, 220), (236, 236, 231)])
    colour = mix(colour, (122, 128, 148), 0.75 * step(0.70, 0.16, d) * step(5.5, 2.0, k))
    colour *= (1 + 0.06 * (noise(d * 4.5, k * 4, 7) - 0.5))[..., None]
    colour = mix(colour, (104, 107, 122), 0.42 * step(0.34, 0.08, np.abs(k - 1.85)) * step(0.20, 0.40, d))     # crease under the lip
    colour = mix(colour, (200, 203, 208), 0.60 * step(1.20, 1.50, d) * step(3.4, 2.6, k))      # runs into the cheek
    return mix(colour, (78, 76, 90), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """A silver ring, bluish above, round a big black pupil that is a little oval; a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, pupil = np.hypot(a, b), np.hypot(a / 1.06, b / 0.94)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(178, 186, 196), (150, 160, 176), (100, 110, 134)])
    colour = np.where((pupil < 0.70)[..., None], (206, 206, 192), colour)
    colour = np.where((pupil < 0.61)[..., None], (12, 13, 20), colour)
    colour = np.where((radius > 0.88)[..., None], (44, 46, 57), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (232, 238, 244), colour)
    return colour, radius <= 1.12


def paint_fold(attrs, fold):
    """The fin: thin grey skin over fine rays, with the black margin of the species."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    if fold == "dorsal":
        colour = ramp(share, [0.0, 0.5, 1.0], [(98, 103, 122), (124, 131, 151), (142, 149, 168)])
    else:
        front = ramp(share, [0.0, 0.5, 1.0], [(202, 204, 206), (186, 190, 196), (170, 175, 184)])
        behind = ramp(share, [0.0, 0.5, 1.0], [(108, 112, 127), (118, 123, 138), (126, 132, 147)])
        colour = mix(front, behind, step(13.0, 20.0, d))
    slant = (d - 0.55 * h) / 0.125
    colour = mix(colour, colour * 0.84, 0.75 * (slant - np.floor(slant) < 0.30))
    colour *= (1 + 0.06 * (noise(d * 2.2, h * 6, 21) - 0.5))[..., None]
    margin = np.minimum(0.085, 0.42 * high) * step(5.6, 6.4, d)
    colour = mix(colour, (26, 26, 33), 0.92 * (high - h < margin))
    return colour, h <= high


def paint_pectoral(m):
    """Slate grey, paler at the base, darkening to the tip."""
    colour = ramp(m.along, [0.0, 0.30, 0.75, 1.0], [(142, 148, 165), (126, 132, 151), (100, 105, 123), (66, 68, 82)])
    colour = mix(colour, colour * 0.76, 0.60 * (m.ray < 0.0105))
    return colour, m.inside & (m.along <= 1)


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: pale flesh along the lips, darker in the throat, with the close row of small teeth
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 0.80, 0.84, 0.90, 0.93, 1.0],
                                              [(84, 54, 60), (142, 100, 104), (188, 150, 148), (190, 154, 150), (208, 204, 196), (204, 200, 194), (150, 158, 176), (150, 158, 176)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.3, 1.0], [(40, 40, 50), (40, 40, 50), (118, 124, 142), (92, 96, 112)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, (fold, _) in FOLD_STRIPS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, fold)
        colour[mask], alpha[mask] = fin[mask], cut[mask]
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    fin, cut = paint_pectoral(paintkit.FinMap(attrs[..., 0], attrs[..., 1], pectoral.rays))
    colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to the animal's right, in units, at a share of the length.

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
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.90)) for d, w in ((0.15, 0.25), (CORNER, 0.58), (2.95, 0.81))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + 0.22))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Resting near the bottom: a lasting, gentle S that sways a little, the jaw pumping water over the gills.
    idle = animkit.Clip(4.0, 40)

    def rest(s, phase):
        return LENGTH * 0.044 * np.clip((s + 0.05) / 0.45, 0, 1) * np.sin(2 * np.pi * 1.0 * (s - 0.10) + 0.24 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest)
    idle.track("root", "position", lambda phase: (0, -0.040 + 0.020 * animkit.sine(phase, 1, 30), 0))
    pectorals(idle, lambda phase, lag: (0, -2 + 12 * animkit.sine(phase, 2, lag), 9 * animkit.sine(phase, 2, lag + 80)))
    idle.rotate("jaw", lambda phase: (2.0 - 2.0 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising: one and a half waves on the body, about one beat a second for so long an animal.
    swim = follow(animkit.Clip(0.96, 24), wave(0.010, 0.062, 0.68))
    pectorals(swim, lambda phase, lag: (0, 14 + 3 * animkit.sine(phase, 1, lag), 0))
    clips["swim"] = swim

    # Fleeing: three and a half beats a second, the pectoral fins pressed to the body.
    dart = follow(animkit.Clip(0.28, 16), wave(0.014, 0.082, 0.80))
    pectorals(dart, lambda phase, lag: (0, 22, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.6, 48)
    curve = wave(0.034, 0.084, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -7, -8, -8, -8, -7, -6, -5, -4)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.04 - lowest(turns, phase) - 1.13, 0))
    pectorals(flop, lambda phase, lag: (0, 12 + 9 * animkit.sine(phase, 2, lag), 0))
    flop.rotate("jaw", lambda phase: (9 + 7 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # Hunting and gasping, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (32, 0, 0))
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
