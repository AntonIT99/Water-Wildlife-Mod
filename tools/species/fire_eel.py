"""Fire eel (Mastacembelus erythrotaenia): model, texture and animations.

    python tools/species/fire_eel.py            writes the three asset files
    python tools/species/fire_eel.py --layout   writes a texture that shows the layout instead

A spiny eel of 65 cm total length at real size: 16 units to the block, so 10.4 units from the tip of the nostrils to
the end of the tail. It is no true eel, but it bends like one and so has the same chain of bones. Lengths below are
`d`, units behind the tip of the snout; heights are `y` above the entity's origin. It rests on the ground, so the
belly is at 0. Proportions follow photographs of living and freshly caught fish: eye at 7 % of the length, pectoral
fin at 19 %, greatest depth 10 %, soft dorsal and anal fin both from 58 % on. In front of them stands a row of
some thirty short single spines. The fleshy snout reaches far beyond the lower jaw and ends in two nostril tubes.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "fire_eel"
WIDTH, HEIGHT = 512, 256
DENSITY = 70        # texels per unit: a texel is a little less than 1 mm of fish
EYE_DENSITY = 150
LENGTH = 10.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
TAIL_TIP = 10.02    # here the flesh ends and only the fin goes on
OUTLINE = Profile(("top", "bot", "w"), [
    (0.58, 0.500, 0.196, 0.116),
    (0.90, 0.588, 0.140, 0.164),
    (1.30, 0.700, 0.084, 0.214),
    (1.74, 0.812, 0.042, 0.268),
    (1.90, 0.846, 0.034, 0.258),    # the shoulder behind the edge of the gill cover
    (2.30, 0.918, 0.016, 0.296),
    (2.80, 0.976, 0.006, 0.318),
    (3.30, 1.010, 0.002, 0.330),
    (4.40, 1.046, 0.000, 0.336),
    (5.50, 1.050, 0.008, 0.314),
    (6.10, 1.030, 0.045, 0.286),
    (6.70, 0.992, 0.115, 0.244),
    (7.35, 0.930, 0.190, 0.194),
    (8.00, 0.856, 0.248, 0.144),
    (8.60, 0.780, 0.328, 0.102),
    (9.20, 0.696, 0.404, 0.064),
    (TAIL_TIP, 0.574, 0.518, 0.012),
    (LENGTH, 0.546, 0.546, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (2.30, 3.30, 4.40, 5.50, 6.70, 8.00, 9.20)
NECK = 1.55     # the head turns about this point

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. At the corner of the mouth its fifth point is the lip; the
# trunk is a high oval, the tail a slim lens.
MOUTH_SHAPE = np.array([(0.34, 0.040), (0.66, 0.165), (0.90, 0.340), (1.00, 0.540), (0.96, 0.725), (0.76, 0.890), (0.40, 0.975)])
FRONT_SHAPE = np.array([(0.30, 0.030), (0.62, 0.125), (0.89, 0.300), (1.00, 0.520), (0.92, 0.735), (0.68, 0.895), (0.34, 0.978)])
REAR_SHAPE = np.array([(0.28, 0.050), (0.60, 0.170), (0.88, 0.325), (1.00, 0.505), (0.88, 0.690), (0.60, 0.845), (0.28, 0.955)])
SLIM = 7.2      # behind this the tail is so slim that fewer faces show its curve
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
CHIN = 2        # ring where the lower jaw begins: what lies before it is the free snout
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. Its tip droops.
SNOUT = [(0.060, 0.318, 0.258, 0.034), (0.160, 0.366, 0.272, 0.052), (0.280, 0.408, 0.284, 0.070), (0.430, 0.456, 0.284, 0.094)]
SNOUT_SHAPE = np.array([(0.46, 0.050), (0.82, 0.200), (0.98, 0.460), (1.00, 0.740), (0.92, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin.
JAW = [(0.262, 0.044, 0.276, 0.240), (0.340, 0.072, 0.281, 0.220), (0.460, 0.098, 0.280, 0.205), (0.640, 0.124, 0.274, 0.186)]

# Height of the fins above the back and below the belly. They run into each other round the tail.
FOLD = {"dorsal": ([5.98, 6.08, 6.24, 6.50, 7.00, 7.60, 8.20, 8.80, 9.40, 9.80, 10.02, 10.18, 10.30, 10.37, LENGTH],
                   [0.0, 0.070, 0.126, 0.170, 0.214, 0.254, 0.286, 0.304, 0.296, 0.266, 0.234, 0.194, 0.138, 0.078, 0.0]),
        "anal": ([6.05, 6.15, 6.32, 6.60, 7.00, 7.60, 8.20, 8.80, 9.40, 9.80, 10.02, 10.18, 10.30, 10.37, LENGTH],
                 [0.0, 0.040, 0.062, 0.094, 0.138, 0.202, 0.264, 0.298, 0.294, 0.266, 0.234, 0.194, 0.138, 0.078, 0.0])}
FOLD_ROOM = 0.320   # height of its strip on the texture
FOLD_ROOT = 0.045   # how deep it stands in the body

# The single spines before the soft dorsal fin: first and last, how many, how high the longest are.
SPINES, SPINE_COUNT, SPINE_HIGH, SPINE_ROOT = (2.32, 5.96), 31, 0.074, 0.030


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring of the trunk. On the slim tail some points lie together, whose faces then vanish."""
    ahead, behind = np.interp(d, [0.58, 1.10], [1.0, 0.0]), np.interp(d, [4.4, 7.6], [0.0, 1.0])
    shape = MOUTH_SHAPE * ahead + REAR_SHAPE * behind + FRONT_SHAPE * (1 - ahead - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w):
    arch = np.interp(d, [0.28, 0.43], [0.0, 1.0])
    palate = [(0.62 * w, lip - 0.004 + 0.026 * arch, z(d)), (0.32 * w, lip - 0.006 + 0.042 * arch, z(d)), (0, lip - 0.006 + 0.046 * arch, z(d))]
    return np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(0.58, 0.90, 1.30, 1.74, 1.90), (2.30, 2.80), (3.30, 3.85), (4.40, 4.95), (5.50, 6.10), (6.70, 7.35), (8.00, 8.60), (9.20, TAIL_TIP)]
SECOND_STRIP = 4        # the bone it begins with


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


EYE = dict(d=0.745, y=0.402, radius=0.046)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.232, 0.330, z(1.96)])
PECTORAL_ALONG = np.array([0.50, -0.06, 0.86]) / np.linalg.norm([0.50, -0.06, 0.86])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 1), "rear": (2, 98), "dorsal": (2, 193), "anal": (2, 220), "spines": (2, 247.8), "jaw": (404, 2),
          "eye": (404, 30), "mouth": (426, 30), "nostril": (438, 30), "pectoral": (404, 56)}
PATCH = 6       # width of the patch for the inside of the mouth
GUM = 20        # its height
TUBE = 9        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pectoral_fin():
    """A rounded paddle. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(0.250, 0.148), (0.400, 0.150), (0.505, 0.095), (0.540, 0.000), (0.500, -0.096), (0.395, -0.150), (0.245, -0.146)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.066, -0.066, len(tips)), tips)]
    return Fin(rays, [0, 1, 2, 3, 4, 5, 6], pad=0.012, embed=0.05)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.50, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.276, z(0.60)))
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
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between the two strips
            continue
        if CHIN <= i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum((8 - k) / 3, (7 - k) / 3), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # The fleshy tip between the nostrils: the first ring runs out into a short blunt lobe.
    first = every[0]
    lobe = np.array([(0, 0.276, z(0.012)), (0.016, 0.262, z(0.014)), (0, 0.246, z(0.018))])
    place = loft.flat[0]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for ours, theirs in (((0, 2, 3), (0, 1)), ((3, 5), (1, 1)), ((5, 8), (1, 2))):
            corners = [first[ours[0]], first[ours[-1]], lobe[theirs[1]], lobe[theirs[0]]]
            uvs = [place[ours[0]] + (3, 1), place[min(ours[-1], 6)] + (3, 0), place[min(ours[-1], 6)] + (1, 0), place[ours[0]] + (1, 1)]
            body.add([p * flip for p in corners], uvs, inside=(0, 0.285, z(0.06)), island="skin", mirrored=True)

    # The front nostrils: a tube on either side of that lobe, forward, down and a little outward.
    nx, ny = LAYOUT["nostril"]
    base, way, radius = np.array((0.028, 0.286, z(0.075))), np.array((0.030, -0.050, -0.074)), 0.019
    across = unit(np.cross(way, (0.3, 1, 0.2)))
    other = unit(np.cross(way, across))
    foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
    head = [p + way - 0.25 * (p - base) for p in foot]
    for side in (1, -1):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (foot[a], foot[b], head[b], head[a])], [(nx + 1, ny + TUBE - 1), (nx + 4, ny + TUBE - 1), (nx + 4, ny + 1), (nx + 1, ny + 1)],
                     inside=(base + way / 2) * (side, 1, 1), island="nostril", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    for name, joint in zip(CHAIN[1:], JOINTS):
        begin = stretches[name][0]
        ring, reach = every[begin], 0.02 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (section(joint - reach) - (0, centre[1], 0)) * (0.86, 0.95, 1) + (0, centre[1], 0)     # just under the skin before the joint
        around = (0, 2, 3, 4, 6, 8) if joint < 6 else (0, 2, 4, 6, 8)
        for k, m in zip(around, around[1:]):
            uvs = [loft.flat[begin][k] + (reach * DENSITY, 0), loft.flat[begin][k], loft.flat[begin][m], loft.flat[begin][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.012, z(d)), (w, lip, z(d)), (0.96 * w, chin + 0.50 * depth, z(d)), (0.58 * w, chin + 0.10 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin.rings[0][:, 2] += 0.036 * (chin.rings[0][:, 0] / JAW[0][1]) ** 2     # round from above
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (2, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low six-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((MOUTH, 2), (MOUTH + 1, 2), (MOUTH + 1, 4), (MOUTH, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.009 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.018) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Pectoral fins.
    pectoral = pectoral_fin()
    across = unit(np.cross(np.cross(PECTORAL_ALONG, (0.45, 1, 0)), PECTORAL_ALONG))
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, across, DENSITY, LAYOUT["pectoral"], "pectoral",
                        outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    # The row of spines, and the fin round the tail: one sheet above the back and one below the belly, piece by piece
    # with the bones.
    ends = (0, *JOINTS, LENGTH)

    def sheet(island, sign, i, places, high, root, room, x_from):
        x, y = LAYOUT[island]
        edge = top if sign > 0 else bot
        for a, b in zip(places, places[1:]):
            b_out = b + 0.04 if b in JOINTS else b      # overlap the next piece a little, or the smallest nod would show a slit
            quad = [(a, -root(a)), (b_out, -root(b)), (b_out, high(b)), (a, high(a))]
            model.mesh(CHAIN[i]).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - x_from) * DENSITY, y + (room - h) * DENSITY - 1) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    for i in range(len(CHAIN)):
        start, end = max(ends[i], SPINES[0] - 0.02), min(ends[i + 1], SPINES[1] + 0.04)
        if start < end:
            places = sorted({start, end} | {d for d in STATIONS[i] if start < d < end})
            sheet("spines", 1, i, places, lambda d: SPINE_HIGH + 0.012, lambda d: SPINE_ROOT, 0.092, SPINES[0] - 0.02)
        for fold, sign in (("dorsal", 1), ("anal", -1)):
            start = FOLD[fold][0][0]
            if start >= ends[i + 1]:
                continue
            extra = {start, start + 0.30} if start > ends[i] else {TAIL_TIP} if i == len(CHAIN) - 1 else {ends[i]}
            places = sorted(({ends[i]} if start <= ends[i] else set()) | extra | {ends[i + 1]})

            def high(d, fold=fold):     # the rounded end is cut out by the texture
                return 0.165 if d == LENGTH else fold_height(fold, d) + (0.030 if d == TAIL_TIP else 0.014)
            sheet(fold, sign, i, places, high, root_of, FOLD_ROOM, start)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal", "anal"), without=("jaw",), tolerance=0.0035)
    # From afar the lower jaw is part of the skin. It would reach to the tip of the snout, which has to stay free.
    for face in model.far["body"].faces:
        for d, _, lip, _ in SNOUT[:CHIN]:
            face.points = [(px, max(py, lip - 0.006), pz) if abs(pz - z(d)) < 1e-6 else (px, py, pz) for px, py, pz in face.points]
    return model, pectoral


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2 + 0.012)     # above and below the flesh of the tail both halves overlap


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture.

BACK, FLANK, LOWER, BELLY = (62, 50, 44), (84, 66, 56), (96, 76, 64), (128, 104, 88)
DARK = (34, 27, 26)
RED, HEM, RUST = (236, 50, 30), (246, 126, 46), (176, 96, 54)


class Lines:
    """Finds places on the skin by the share of the depth below the back, as they are read from a side view."""

    def __init__(self):
        every, _ = rings()
        self.at = np.linspace(0.06, TAIL_TIP, 700)
        starts = np.array([ring[0, 2] + LENGTH / 2 for ring in every])
        self.shares, self.depths, self.girth = [], [], []
        for d in self.at:
            i = int(np.clip(np.searchsorted(starts, d, side="right") - 1, 0, len(every) - 2))
            if starts[i + 1] == starts[i]:
                i += 1
            way = np.clip((d - starts[i]) / (starts[i + 1] - starts[i]), 0, 1)
            ring = every[i] * (1 - way) + every[i + 1] * way
            last = LIP if d < 0.58 else len(ring) - 1
            self.shares.append(Loft.share(every[i]) * (1 - way) + Loft.share(every[i + 1]) * way)
            self.depths.append(np.maximum.accumulate((ring[0, 1] - ring[:, 1]) / (ring[0, 1] - ring[last, 1])))
            self.girth.append(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])).sum())

    def beside(self, d, t, at, depths):
        """Distance, across the skin and with its sign, of texels from a line given as depths at some lengths."""
        wanted = np.interp(self.at, at, depths)
        middle = [np.interp(v, depth, share) for v, depth, share in zip(wanted, self.depths, self.shares)]
        return (t - np.interp(d, self.at, middle)) * np.interp(d, self.at, self.girth)


# The bright stripe: over the top of the snout, just above the eye, over the cheek and down to the middle of the flank.
MAIN = ([0.06, 0.50, 0.62, 0.72, 0.82, 0.95, 1.20, 1.40, 1.75, 2.20, 3.00, 4.50, 6.50, 9.40],
        [0.14, 0.13, 0.15, 0.225, 0.19, 0.165, 0.18, 0.26, 0.375, 0.42, 0.435, 0.44, 0.42, 0.40])
# The second one, from the corner of the mouth over the lower cheek to the pectoral fin, in pieces.
SECOND = ([0.50, 0.70, 0.84, 1.00, 1.12, 1.30, 1.60, 1.90, 2.60, 6.00, 9.00], [0.86, 0.88, 0.84, 0.83, 0.77, 0.77, 0.70, 0.66, 0.66, 0.66, 0.62])
# The muted ones: depths at 2.2 and at 7 units, first and last length, strength.
MUTED = [(0.13, 0.13, 2.6, 9.3, 0.62), (0.235, 0.215, 2.3, 9.2, 0.70), (0.33, 0.315, 2.7, 9.0, 0.60), (0.545, 0.53, 2.5, 9.1, 0.74),
         (0.77, 0.75, 2.1, 9.0, 0.80), (0.87, 0.85, 1.2, 8.4, 0.70)]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    lines = Lines()
    colour = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.74, 0.88, 1.0], [BACK, (66, 53, 46), (76, 60, 51), FLANK, LOWER, (112, 90, 76), BELLY])
    colour = mix(colour, (66, 51, 46), 0.70 * step(6.0, 8.8, d) * step(0.10, 0.4, t))     # the tail is dark to its lower edge
    colour = mix(colour, (54, 43, 40), 0.55 * step(1.7, 0.9, d))                    # and so is the head
    # Soft clouds, the grain of the tiny scales and the folds of muscle.
    weave = paintkit.cell_random((xs + ys) // 2, (xs - ys) // 3, 4) - 0.5
    colour *= (1 + 0.16 * (noise(d * 2.6, t * 5, 3) - 0.5) + 0.07 * weave * step(1.4, 2.0, d))[..., None]

    # Muted rusty lines between the bright ones, thin and wavy; towards the tail they break up and run into each other.
    loose = step(4.4, 7.4, d)
    for index, (front, hind, start, end, strength) in enumerate(MUTED):
        way = (0.016 + 0.030 * loose) * 2 * (noise(d * 2.6, index * 7.3, 11) - 0.5)
        off = np.abs(lines.beside(d, t, [2.2, 7.0], [front, hind]) + way)
        broken = step(0.22, 0.36, noise(d * (3.0 + index % 3 * 0.4), index * 3.7 + 0.5, 12) + 0.35 * (1 - loose))
        line = step(0.026, 0.010, off) * broken * step(start, start + 0.35, d) * step(end, end - 0.8, d)
        tone = mix(np.broadcast_to(np.array(RUST, float), colour.shape), (206, 122, 58), step(0.70, 0.80, t) * step(5.6, 3.8, d))
        colour = mix(colour, tone, strength * (1 - 0.12 * loose) * line)
    # A red thread on either side of the row of spines.
    thread = np.abs(t * np.interp(d, lines.at, lines.girth) - 0.050)
    colour = mix(colour, (196, 52, 36), 0.85 * step(0.024, 0.012, thread) * step(0.95, 1.10, d) * step(6.2, 5.4, d))

    # The bright stripe, and the row of spots it breaks into on the rear half.
    off = lines.beside(d, t, *MAIN) + 0.010 * (noise(d * 3.5, 1.5, 14) - 0.5) * step(1.2, 1.8, d)
    half = np.interp(d, [0.06, 0.45, 0.65, 0.90, 1.20, 2.0, 2.7, 3.1, 3.35, 3.50, 3.58], [0.008, 0.014, 0.021, 0.030, 0.032, 0.041, 0.034, 0.044, 0.040, 0.026, 0.0])
    half = half * (1 + 0.34 * (noise(d * 4.2, 0.5, 15) - 0.5) * step(1.2, 1.8, d))
    colour = glow(colour, np.abs(off) - half, half > 0.004)
    colour = glow(colour, spots(d, off, 3.60, 9.25, 0.335, (0.112, 0.062), (0.046, 0.030), 21), True)
    # The second one: pieces on the cheek, a line past the pectoral fin, then smaller spots.
    off = lines.beside(d, t, *SECOND)
    half = np.interp(d, [0.50, 0.60, 0.74, 0.785, 0.80, 0.84, 1.08, 1.13, 1.17, 1.22, 1.70, 2.6, 2.84, 2.93], [0.018, 0.026, 0.030, 0.0, 0.0, 0.026, 0.026, 0.0, 0.0, 0.026, 0.032, 0.026, 0.018, 0.0])
    colour = glow(colour, np.abs(off) - half, (d > 0.585) & (half > 0.004))
    colour = glow(colour, spots(d, off, 3.05, 7.6, 0.43, (0.085, 0.045), (0.028, 0.020), 22), True)
    # Low on the throat two short dashes.
    off = np.abs(lines.beside(d, t, [0.8, 1.6], [0.965, 0.93]))
    colour = glow(colour, off - 0.030 * np.sqrt(np.clip(1 - ((d - 1.40) / 0.24) ** 2, 0, 1)), np.abs(d - 1.40) < 0.23)

    # Along the soft fins the flesh passes into their colour, or the tail would stand on them as a wedge.
    root = step(0.16, 0.02, np.minimum(t, 1 - t) * np.interp(d, lines.at, lines.girth)) * step(6.2, 7.2, d)
    colour = mix(colour, (76, 58, 51), 0.9 * np.maximum(root, step(9.2, 9.9, d)))
    # Form: darker where the flank turns under, light on its shoulder.
    colour *= np.interp(t, [0.0, 0.10, 0.28, 0.50, 0.74, 0.90, 1.0], [0.92, 0.97, 1.07, 1.05, 0.96, 0.96, 1.0])[..., None] ** step(9.8, 7.5, d)[..., None]
    line = np.abs(lines.beside(d, t, [2.0, 9.0], [0.49, 0.49]))
    colour = mix(colour, DARK, 0.16 * step(0.020, 0.010, line) * step(2.0, 2.4, d) * step(9.0, 8.4, d))
    return paint_head(colour, y, d, k, ring, t)


def glow(colour, inside, where):
    """Red with an orange hem; `inside` is the distance from the edge, negative within."""
    near = np.where(where, inside, 1.0)
    colour = mix(colour, DARK, 0.45 * step(0.034, 0.012, near))
    colour = mix(colour, HEM, 0.80 * step(0.010, 0.002, near))
    return mix(colour, RED, step(-0.004, -0.013, near))


def spots(d, off, start, end, apart, longs, highs, seed):
    """Distance from the edge of a row of ovals, smaller and smaller towards the tail."""
    cell = np.floor((d - start) / apart)
    middle = start + (cell + 0.5 + 0.22 * (paintkit.cell_random(cell, cell * 0, seed) - 0.5)) * apart
    size = 1 + 0.36 * (paintkit.cell_random(cell, cell * 0 + 1, seed) - 0.5)
    lift = 0.030 * (paintkit.cell_random(cell, cell * 0 + 2, seed) - 0.5)
    share = step(start, end, middle)
    long, high = (longs[0] + (longs[1] - longs[0]) * share) * size, highs[0] + (highs[1] - highs[0]) * share
    away = (np.hypot((d - middle) / long, (off - lift) / high) - 1) * high
    return np.where((d < start) | (middle + long > end), 1.0, away)


def stroke(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, y, d, k, ring, t):
    """What is drawn over the ground: lips, nostrils, the gill opening, the ring round the eye."""
    side = k > 1.5
    # The fleshy snout is paler brown towards its tip, and so is the upper lip.
    red = colour[..., 0] > 150
    colour = mix(colour, (104, 82, 74), 0.62 * step(0.40, 0.05, d) * ~red)
    lip = np.interp(d, [row[0] for row in SNOUT] + [0.58], [row[2] for row in SNOUT] + [float(top(0.58) - MOUTH_SHAPE[4][1] * (top(0.58) - bot(0.58)))])
    ahead = ring < MOUTH + 0.02
    colour = mix(colour, (168, 104, 64), 0.72 * step(0.030, 0.018, y - lip) * ahead * side * step(0.22, 0.32, d))
    colour = mix(colour, (52, 32, 28), 0.70 * stroke(d, y, [(0.56, 0.282), (0.625, 0.270)], 0.007) * (ring >= MOUTH - 0.3) * side)
    # The hind nostril: a pale-rimmed slit half way between the eye and the end of the mouth.
    slit = np.hypot((d - 0.560) / 0.030, (y - 0.404) / 0.016)
    colour = mix(colour, (120, 86, 74), 0.75 * step(1.9, 1.4, slit) * side)
    colour = mix(colour, (24, 18, 18), 0.90 * step(1.15, 0.8, slit) * side)
    # The muscles of the jaw swell behind the eye: a soft light on them and a shade behind.
    cheek = np.hypot((d - 1.02) / 0.22, (y - 0.385) / 0.085)
    colour = mix(colour, (104, 82, 70), 0.42 * step(1.0, 0.3, cheek) * side * ~red)
    colour = mix(colour, DARK, 0.35 * stroke(d, y, [(1.22, 0.54), (1.290, 0.42), (1.27, 0.26), (1.18, 0.18)], 0.010, 0.035) * side * ~red)
    red = colour[..., 0] > 150
    # The gill cover ends in a soft edge, light before and dark behind it, and opens low down before the pectoral fin.
    edge = [(1.70, 0.60), (1.800, 0.50), (1.835, 0.36), (1.80, 0.20), (1.70, 0.10)]
    colour = mix(colour, (112, 88, 76), 0.40 * stroke(d + 0.050, y, edge, 0.014, 0.022) * side * ~red)
    colour = mix(colour, (24, 18, 18), 0.42 * stroke(d, y, edge, 0.006, 0.026) * side * (1 - 0.6 * red))
    colour = mix(colour, (18, 12, 14), 0.75 * stroke(d, y, edge[2:4], 0.007, 0.010) * side * (1 - 0.5 * red))
    # The eye lies in a shallow hollow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (30, 23, 23), 0.65 * step(1.75, 1.30, socket) * (k > 1.0) * (ring < MOUTH + 1.5) * ~red)


def paint_jaw(attrs):
    """Horn-coloured at the tip, orange along the lip, then the red patch at the corner of the mouth; the chin is dusky."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(122, 92, 74), (92, 72, 62), (84, 67, 59), (88, 72, 63)])
    orange = ramp(d, [0.26, 0.34, 0.42, 0.50, 0.60], [(168, 134, 104), (196, 140, 84), (226, 140, 60), (236, 92, 42), RED])
    colour = mix(colour, orange, step(2.35, 2.0, k))
    colour *= (1 + 0.06 * (noise(d * 11, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (120, 66, 48), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """A dark iris with a coppery ring round a round black pupil, an orange rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.8], [(120, 78, 58), (74, 48, 42)])
    colour = np.where((radius < 0.68)[..., None], (182, 112, 66), colour)
    colour = np.where((radius < 0.55)[..., None], (12, 11, 14), colour)
    colour = np.where((radius > 0.90)[..., None], (196, 78, 44), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.12)[..., None], (240, 242, 242), colour)
    return colour, radius <= 1.10


def paint_fold(attrs, fold):
    """The soft fin: dusky skin over fine rays, dark along its margin, with a fire red hem."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    colour = ramp(share, [0.0, 0.45, 0.85, 1.0], [(72, 55, 48), (80, 60, 52), (56, 42, 40), (46, 34, 34)])
    slant = (d - 0.55 * h) / 0.070
    colour = mix(colour, (104, 76, 62), 0.50 * (slant - np.floor(slant) < 0.42) * step(0.96, 0.6, share))
    colour *= (1 + 0.14 * (noise(d * 4, h * 9, 21) - 0.5))[..., None]
    slope = np.hypot(1, np.gradient(FOLD[fold][1], FOLD[fold][0]))
    rim = np.minimum((high - h) / np.interp(d, FOLD[fold][0], slope), LENGTH - d)      # distance from the margin, round the end too
    colour = mix(colour, (168, 48, 34), step(0.052, 0.040, rim))
    colour = mix(colour, (240, 66, 34), step(0.036, 0.028, rim))
    return colour, h <= high


def paint_spines(attrs):
    """Single short spines that lean back, pale with a red foot; nothing between them but a little skin."""
    d, h = attrs[..., 0], attrs[..., 1]
    apart = (SPINES[1] - SPINES[0]) / SPINE_COUNT
    along = (d - SPINES[0]) / apart
    cell = np.floor(along)
    high = SPINE_HIGH * np.interp(cell, [0, 6, SPINE_COUNT - 1], [0.62, 1.0, 1.0])
    foot, share = (along - cell) * apart, h / high
    shape = (foot >= 0.62 * np.maximum(share, 0) * apart * 0.8) & (foot <= (0.44 + 0.30 * np.maximum(share, 0)) * apart) & (share <= 1)
    colour = ramp(share, [0.0, 0.35, 0.75, 1.0], [(176, 50, 36), (206, 74, 46), (222, 132, 84), (232, 186, 140)])
    return colour, (shape | (h < 0.004)) & (cell >= 0) & (cell < SPINE_COUNT)


def paint_pectoral(m):
    """Dark in the middle, with a red root and a broad fire red margin."""
    sides = np.minimum(m.position, 1 - m.position) * (m.count - 1)
    edge = np.minimum((1 - m.along) * 0.46, sides * m.gap + 0.004)
    colour = ramp(m.along, [0.0, 0.16, 0.34, 1.0], [(206, 52, 36), (150, 46, 36), (58, 38, 38), (44, 30, 32)])
    colour = mix(colour, (104, 62, 52), 0.55 * (m.ray < 0.0080) * step(0.2, 0.4, m.along))
    colour = mix(colour, (176, 48, 34), step(0.066, 0.052, edge))
    colour = mix(colour, (242, 72, 38), step(0.046, 0.036, edge))
    return colour, m.inside & (m.along <= 1)


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: pale flesh along the lips, darker in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 0.86, 1.0], [(96, 56, 52), (150, 98, 88), (186, 138, 120), (168, 110, 72), (168, 110, 72)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.35, 1.0], [(58, 42, 40), (58, 42, 40), (150, 120, 106), (100, 78, 70)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (("dorsal", lambda a: paint_fold(a, "dorsal")), ("anal", lambda a: paint_fold(a, "anal")), ("spines", paint_spines)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = painter(attrs)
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


def wave(head, tail, length, cycles=1, bend=1.4):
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
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * high)) for d, w, high in ((0.05, 0.05, 0.12), (0.70, 0.13, 0.25), (1.30, 0.21, 0.40))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + fold_height("dorsal", d)))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Lying on the ground in a lasting S that hardly sways, while the pectoral fins fan and the jaw pumps water over the gills.
    idle = animkit.Clip(3.0, 36)

    def rest(s, phase):
        return LENGTH * 0.048 * np.clip((s + 0.05) / 0.45, 0, 1) * np.sin(2 * np.pi * 1.00 * (s - 0.12) + 0.22 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest)
    pectorals(idle, lambda phase, lag: (0, 2 + 13 * animkit.sine(phase, 2, lag), 8 * animkit.sine(phase, 2, lag + 80)))
    idle.rotate("jaw", lambda phase: (2.5 - 2.5 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.6 lengths a second, like a snake: nearly one and a half waves on the body, one and a half beats a second.
    swim = follow(animkit.Clip(0.68, 24), wave(0.014, 0.076, 0.72))
    pectorals(swim, lambda phase, lag: (0, 19 + 3 * animkit.sine(phase, 1, lag), 0))
    clips["swim"] = swim

    # Fleeing: more than five beats a second, the pectoral fins pressed to the body.
    dart = follow(animkit.Clip(0.18, 16), wave(0.016, 0.090, 0.80))
    pectorals(dart, lambda phase, lag: (0, 28, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.2, 48)
    curve = wave(0.036, 0.088, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -8, -9, -9, -9, -8, -7, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    neck = float(top(NECK) + bot(NECK)) / 2 - 0.50       # how far the neck lies above the pivot of the root: beside it, once on its side
    flop.track("root", "position", lambda phase: (neck, 0.06 - lowest(turns, phase) - 0.50, 0))
    pectorals(flop, lambda phase, lag: (0, 14 + 10 * animkit.sine(phase, 2, lag), 0))
    flop.rotate("jaw", lambda phase: (9 + 7 * animkit.sine(phase, 2, 40), 0, 0))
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
    fish, fin = build()
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar ({sum(len(mesh.faces) for mesh in fish.far.values())} replace {replaced})")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots_ = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots_.min(axis=0), spots_.max(axis=0))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin)))
