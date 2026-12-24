"""Marbled lungfish (Protopterus aethiopicus): model, texture and animations.

    python tools/species/marbled_lungfish.py            writes the three asset files
    python tools/species/marbled_lungfish.py --layout   writes a texture that shows the layout instead

An adult of 120 cm total length at real size: 16 units to the block, so 19.2 units from the tip of the snout to the
point of the tail. Lengths below are `d`, units behind that tip; heights are `y` above the entity's origin. The paired
fins are threads that reach below the belly, so their tips stand at 0 and the belly lies at 0.45. Proportions follow
the plate in "Fishes of the Nile", a second drawing from the side and photographs of living fish: eye at 5 % of the
length, threads at 16 % and 54 %, greatest depth without fins 11 %, the one fin from 40 % of the back round the tail
to 57 % of the belly.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "marbled_lungfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 64
LENGTH = 19.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.35, 1.900, 0.640, 0.670),
    (2.10, 2.110, 0.520, 0.810),
    (2.72, 2.230, 0.480, 0.850),     # the gill cover ends in an edge
    (2.86, 2.255, 0.472, 0.775),
    (4.40, 2.480, 0.450, 0.860),
    (6.60, 2.600, 0.450, 0.930),
    (8.80, 2.600, 0.450, 0.920),
    (11.0, 2.490, 0.490, 0.800),
    (13.2, 2.260, 0.620, 0.600),
    (15.2, 1.950, 0.830, 0.380),
    (17.2, 1.570, 1.090, 0.170),
    (18.6, 1.350, 1.250, 0.040),
    (18.9, 1.300, 1.300, 0.0),
    (19.2, 1.300, 1.300, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (4.40, 6.60, 8.80, 11.0, 13.2, 15.2, 17.2)
NECK = 2.60     # the head turns about this point

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. At the corner of the mouth its fifth point is the lip; the
# trunk is nearly round, the tail a slim lens.
MOUTH_SHAPE = np.array([(0.42, 0.030), (0.76, 0.130), (0.95, 0.320), (1.00, 0.560), (0.965, 0.790), (0.76, 0.925), (0.40, 0.985)])
FRONT_SHAPE = np.array([(0.38, 0.034), (0.71, 0.145), (0.94, 0.320), (1.00, 0.530), (0.93, 0.735), (0.71, 0.890), (0.37, 0.976)])
REAR_SHAPE = np.array([(0.30, 0.050), (0.62, 0.175), (0.90, 0.335), (1.00, 0.510), (0.90, 0.685), (0.62, 0.840), (0.30, 0.955)])
SLIM = 14.0     # behind this the tail is so slim that fewer faces show its curve
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. Blunt, broad and thick-lipped.
SNOUT = [(0.000, 1.370, 0.985, 0.300), (0.220, 1.560, 0.965, 0.480), (0.760, 1.735, 0.920, 0.590)]
SNOUT_SHAPE = np.array([(0.44, 0.035), (0.80, 0.170), (0.98, 0.440), (1.00, 0.730), (0.95, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin.
JAW = [(0.050, 0.265, 1.000, 0.820), (0.260, 0.445, 0.985, 0.715), (0.780, 0.550, 0.940, 0.645), (1.520, 0.655, 0.895, 0.606)]

# Height of the fin above the back and below the belly. They run into each other round the tail.
FOLD = {"dorsal": ([7.70, 8.30, 9.20, 10.4, 11.6, 13.0, 14.4, 15.6, 16.6, 17.4, 18.2, 18.8, 19.2], [0.0, 0.085, 0.190, 0.310, 0.400, 0.450, 0.440, 0.380, 0.290, 0.205, 0.125, 0.075, 0.0]),
        "anal": ([10.90, 11.4, 12.1, 13.0, 14.0, 15.2, 16.2, 17.0, 17.8, 18.4, 18.8, 19.2], [0.0, 0.110, 0.220, 0.310, 0.355, 0.340, 0.280, 0.215, 0.145, 0.100, 0.070, 0.0])}
FOLD_ROOM = 0.52    # height of its strip on the texture
FOLD_ROOT = 0.10    # how deep it stands in the body

# The threads of the right side: the way of each through (x, y, d), with half its breadth and its thickness there.
# The first piece moves with the fin's own bone, the rest with a second one.
THREADS = {
    "pectoral": [((0.56, 1.14, 2.84), 0.105, 0.100), ((1.14, 0.72, 3.66), 0.150, 0.125), ((1.70, 0.27, 4.85), 0.092, 0.085), ((1.86, 0.02, 6.10), 0.0, 0.0)],
    "pelvic": [((0.40, 0.80, 10.20), 0.090, 0.085), ((0.88, 0.45, 10.94), 0.125, 0.105), ((1.28, 0.16, 12.00), 0.078, 0.070), ((1.40, 0.01, 13.05), 0.0, 0.0)],
}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.0, 0.22, 0.76, 1.35], [0.985, 0.965, 0.920, 0.884])


def section(d):
    """Half ring of the trunk. On the slim tail some points lie together, whose faces then vanish."""
    ahead, behind = np.interp(d, [1.35, 2.10], [1.0, 0.0]), np.interp(d, [7.0, 14.0], [0.0, 1.0])
    shape = MOUTH_SHAPE * ahead + REAR_SHAPE * behind + FRONT_SHAPE * (1 - ahead - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w):
    arch = np.interp(d, [0.0, 0.26], [0.2, 1.0])
    palate = [(0.66 * w, lip + 0.045 * arch, z(d)), (0.34 * w, lip + 0.075 * arch, z(d)), (0, lip + 0.085 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    if d < 0.1:     # the snout is round when seen from above
        ring[:, 2] += 0.120 * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(1.35, 2.10, 2.72, 2.86), *((joint,) for joint in JOINTS[:-1]), (JOINTS[-1], 18.6)]
SECOND_STRIP = 5        # the bone it begins with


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


EYE = dict(d=0.980, y=1.455, radius=0.108)
EYE_RIM = 1.25  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 126), "dorsal_1": (222, 126), "dorsal_2": (222, 152), "anal": (2, 224), "jaw": (446, 110),
          "eye": (446, 166), "mouth": (470, 166), "pectoral": (222, 178), "pelvic": (222, 198)}
PATCH = 6       # width of the patch for the inside of the mouth
GUM = 20        # its height


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Thread:
    """A fin that is only a fleshy thread: a slim three-sided rod that tapers to a point, so that it is seen and lit
    from every side. All sides show the same picture; p runs along the thread, q across it."""

    def __init__(self, way):
        self.points = np.array([(x, y, z(d)) for (x, y, d), _, _ in way])
        self.breadth, self.thick = np.array([w[1] for w in way]), np.array([w[2] for w in way])
        steps = np.diff(self.points, axis=0)
        self.p = np.concatenate([[0.0], np.cumsum(np.linalg.norm(steps, axis=1))])
        runs = [unit(s) for s in steps]
        self.runs = [runs[0], *(unit(a + b) for a, b in zip(runs, runs[1:])), runs[-1]]

    def ring(self, i, back=0.0, size=1.0, facing=(0.62, 0.78, 0.0)):
        """Leading edge, trailing edge and ridge at a point of the way, or a little before it."""
        run = self.runs[i]
        across = unit(np.cross(run, facing))
        across = across if across[1] > 0 else -across
        ridge = unit(np.cross(across, run))
        ridge = ridge if ridge[1] > 0 else -ridge
        at = self.points[i] - back * run
        return [at + size * self.breadth[i] * across, at - size * self.breadth[i] * across - 0.4 * size * self.thick[i] * ridge, at + size * self.thick[i] * ridge]

    def add_to(self, root, tip, island, mirror, far=False):
        flip = np.array([-1 if mirror else 1, 1, 1])
        x, y = LAYOUT[island]
        high = self.breadth.max()

        def piece(mesh, a, b, start, end, pa, pb):
            wa, wb = self.breadth[a], self.breadth[b]
            middle = (self.points[a] + self.points[b]) / 2 * flip
            for own, (j, k) in enumerate(((0, 2),) if far else ((0, 2), (2, 1), (1, 0))):
                corners = [(start[j], pa, wa), (end[j], pb, wb), (end[k], pb, -wb), (start[k], pa, -wa)]
                if far:     # one sheet over the whole breadth
                    corners[2:] = [(end[1], pb, -wb), (start[1], pa, -wa)]
                more = dict(outward=np.array([0.96, 0.28, 0.0]) * flip) if far else dict(inside=middle)
                mesh.add([c[0] * flip for c in corners], [(x + 1 + c[1] * DENSITY, y + 1 + (high - c[2]) * DENSITY) for c in corners], island=island,
                         attrs=[(p, q) for _, p, q in corners], mirrored=far or mirror or own > 0, **more)
        if far:         # its one sheet stands steeper, or it would be much brighter than the rod it replaces
            sheet = [self.ring(i, facing=(0.96, 0.28, 0.0)) for i in range(3)]
            piece(root, 0, 1, sheet[0], sheet[1], self.p[0], self.p[1])
            piece(tip, 1, 2, sheet[1], sheet[2], self.p[1], self.p[2])
            piece(tip, 2, 3, sheet[2], [self.points[3]] * 3, self.p[2], self.p[3])
            return
        piece(root, 0, 1, self.ring(0), self.ring(1), self.p[0], self.p[1])
        # The next piece starts a little inside the one before, so that no gap opens when it bends.
        piece(tip, 1, 2, self.ring(1, back=0.07, size=0.90), self.ring(2), self.p[1], self.p[2])
        piece(tip, 2, 3, self.ring(2), [self.points[3]] * 3, self.p[2], self.p[3])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 1.50, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.880, z(1.44)))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    # How far below the widest line a place lies on the skin: the marbling follows this, over the cut in the texture too.
    down = [flat[:, 1] / DENSITY + ring[WIDEST, 1] for flat, ring in zip(loft.flat, every)]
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
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum((8 - k) / 3, (7 - k) / 3), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            attrs = [(*a, down[int(a[4])][int(a[3])]) for a in attrs]
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 3 + 4 * (tip[j][0] / SNOUT[0][3]), min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 1.0)) for j in ring],
                     outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It shows the skin behind the joint once more.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.04 + 0.42 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, 0.96, 1) + centre - (0, 0, reach)
        around = (0, 2, 3, 4, 5, 6, 8) if joint < 10 else (0, 2, 4, 6, 8)
        for k, m in zip(around, around[1:]):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][m], loft.flat[first][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.030, z(d)), (w, lip, z(d)), (0.95 * w, chin + 0.50 * depth, z(d)), (0.64 * w, chin + 0.12 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin.rings[0][:, 2] += 0.110 * (chin.rings[0][:, 0] / JAW[0][1]) ** 2     # round from above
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][max(j, 1)] + chin_corner + (2 + 3 * (chin.rings[0][j][0] / JAW[0][1]), 0) for j in ring],
                    outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low six-sided dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.012 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.042) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The fin round the tail: one sheet above the back and one below the belly, piece by piece with the bones that bend.
    # Bones of its own could only turn away from the body and tear it apart.
    ends = (0, *JOINTS, LENGTH)
    for i, name in enumerate(CHAIN):
        for fold, sign in (("dorsal", 1), ("anal", -1)):
            start = FOLD[fold][0][0]
            if start >= ends[i + 1]:
                continue
            extra = {start} if start > ends[i] else {18.4} if i == len(CHAIN) - 1 else {ends[i]}
            if ends[i] < 12.1 < ends[i + 1]:
                extra |= {12.1}
            places = sorted(extra | {max(start, ends[i]), ends[i + 1]})
            island = "anal" if fold == "anal" else "dorsal_1" if i < SECOND_STRIP else "dorsal_2"
            x, y = LAYOUT[island]
            first = strip_start(island)
            edge = top if sign > 0 else bot
            for a, b in zip(places, places[1:]):
                b_out = b + 0.07 if b in JOINTS else b      # overlap the next piece a little, or the smallest nod would show a slit
                fine = np.linspace(a, b, 40)                # room for an outline that arches between the two places
                room = 0.02 + max(0.0, float(np.max(np.interp(fine, *FOLD[fold]) - np.interp(fine, [a, b], [fold_height(fold, a), fold_height(fold, b)]))))
                quad = [(a, -root_of(a)), (b_out, -root_of(b)), (b_out, fold_height(fold, b) + room), (a, fold_height(fold, a) + room)]
                model.mesh(name).add([(0, float(edge(min(d, b))) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (FOLD_ROOM - h) * DENSITY - 1) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    limbs = {name: Thread(way) for name, way in THREADS.items()}
    for name, parent in (("pectoral", "body"), ("pelvic", "rear")):
        limb = limbs[name]
        for side, sign in (("left", -1), ("right", 1)):
            root = model.bone(f"{name}_{side}", parent, limb.points[0] * (sign, 1, 1))
            limb.add_to(root, model.bone(f"{name}_{side}_2", f"{name}_{side}", limb.points[1] * (sign, 1, 1)), name, side == "left")

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal_1", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0052)
    for name in limbs:      # from afar a thread is a single sheet
        for side in ("left", "right"):
            root, tip_ = model.far[f"{name}_{side}"], model.far[f"{name}_{side}_2"] = Mesh(), Mesh()
            limbs[name].add_to(root, tip_, name, side == "left", far=True)
    return model, limbs


def strip_start(island):
    return {"dorsal_1": FOLD["dorsal"][0][0], "dorsal_2": JOINTS[SECOND_STRIP - 1], "anal": FOLD["anal"][0][0]}[island]


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2)


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture.

# From the middle of the back to the middle of the belly.
GROUND = ([0.00, 0.14, 0.30, 0.46, 0.58, 0.70, 0.82, 1.00],
          [(94, 95, 89), (102, 102, 95), (118, 117, 107), (156, 153, 138), (194, 187, 164), (222, 211, 179), (234, 222, 186), (228, 216, 180)])
FIN = (134, 130, 116)
DARK = (54, 54, 50)


def cells(a, b, size, seed):
    """An irregular net: for each place how far it is from the net's nearest thread (0 on it), and a number of the mesh it lies in."""
    a, b = a / size, b / size
    first, second, chance = np.full(np.shape(a), 9.0), np.full(np.shape(a), 9.0), np.zeros(np.shape(a))
    column, row = np.floor(a), np.floor(b)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            u, v = column + i, row + j
            away = np.hypot(u + 0.5 + 0.8 * (cell_random(u, v, seed) - 0.5) - a, v + 0.5 + 0.8 * (cell_random(u, v, seed + 1) - 0.5) - b)
            nearer = away < first
            second = np.where(nearer, first, np.minimum(second, away))
            chance = np.where(nearer, cell_random(u, v, seed + 2), chance)
            first = np.where(nearer, away, first)
    return second - first, chance


def marbled(colour, d, across, t):
    """A dark skin on which a torn net of pale lines runs between flecks the size of a scale. Below the flecks stand
    apart, as single spots on the pale skin."""
    bend, sway = 0.16 * (noise(d * 3.1, across * 3.1, 31) - 0.5), 0.16 * (noise(d * 3.1, across * 3.1, 32) - 0.5)
    gap, chance = cells(d + bend, (across + sway) * 1.15, 0.205, 11)
    cloud, torn = noise(d * 0.8, across * 1.2, 14), noise(d * 2.3, across * 2.8, 15)
    fleck = step(0.08, 0.36, gap)
    # On back and flank nearly every mesh is dark and many run together; on the belly few are filled.
    share = np.interp(t, [0.0, 0.40, 0.58, 0.72, 0.86, 1.0], [0.95, 0.95, 0.80, 0.46, 0.20, 0.08])
    filled = step(share + 0.20, share - 0.10, chance + 0.60 * (cloud - 0.5))
    joined = step(0.42, 0.66, torn) * step(0.74, 0.50, t)      # where the net is torn the flecks touch
    dark = filled * np.maximum(fleck, 0.80 * joined)
    colour = mix(colour, colour * 0.66, dark * np.interp(t, [0.0, 0.4, 0.7, 1.0], [0.72, 0.84, 0.86, 0.66]))
    colour = colour * (1 + 0.13 * (chance - 0.5) * step(0.85, 0.6, t))[..., None]
    colour = mix(colour, (196, 190, 168), 0.30 * step(0.13, 0.02, gap) * (1 - joined) * step(0.80, 0.60, t))
    return colour * (1 + 0.20 * (cloud - 0.5))[..., None]


def flank_line(d):
    """Height of the lateral line, a groove from the gill opening to the point of the tail."""
    return np.interp(d, [2.6, 3.6, 5.5, 9.0, 12.0, 15.2, 18.6], [1.62, 1.68, 1.70, 1.66, 1.56, 1.42, 1.30])


def paint_skin(attrs):
    x, y, d, k, ring, t, across = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    waver = 0.08 * (noise(d * 1.3, across * 1.5, 5) - 0.5)
    # Towards the tail the pale belly narrows and turns as grey as the flank.
    narrow = np.interp(d, [0.0, 9.5, 12.5, 16.0], [1.0, 1.0, 0.80, 0.55])
    colour = ramp(np.clip((t + waver) * narrow, 0, 1), *GROUND)
    colour = marbled(colour, d, across, t)
    # The groove of the lateral line, with a light upper lip.
    line = y - flank_line(d)
    seen = step(2.7, 3.3, d) * step(18.4, 17.0, d) * (k > 1.5) * (k < 6)
    colour = mix(colour, (56, 55, 50), 0.62 * step(0.040, 0.012, np.abs(line)) * seen)
    colour = mix(colour, (176, 171, 152), 0.24 * step(0.034, 0.010, np.abs(line - 0.055)) * seen)
    # Form: lit back, a soft shade under the curve of the flank.
    colour = colour * np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.86, 1.0], [0.96, 1.00, 1.03, 1.08, 1.04, 1.02, 1.00])[..., None]
    return paint_head(colour, y, d, k, ring, t)


def stroke(d, y, points, half, soft=0.022):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, y, d, k, ring, t):
    """What is drawn over the ground: lips, the grooves of the lateral line, the gill opening, the socket of the eye."""
    side = k > 1.0
    # The cheeks stand upright and get little light, so they are painted lighter than the crown.
    colour = colour * (1 + 0.16 * step(2.9, 2.5, d) * step(0.34, 0.46, t) * step(0.95, 0.80, t))[..., None]
    # The snout is plain and slate grey, only its lip pale.
    colour = mix(colour, (124, 122, 112), 0.65 * step(0.75, 0.15, d))
    lip = mouth(d)
    ahead = (ring < MOUTH + 0.02) & side
    colour = mix(colour, (164, 156, 134), 0.70 * step(0.135, 0.095, y - lip) * ahead)
    colour = mix(colour, DARK, 0.42 * step(0.030, 0.010, np.abs(y - lip - 0.150)) * ahead * step(0.10, 0.35, d))
    colour = mix(colour, (52, 46, 42), 0.75 * (y < lip + 0.026) * ahead * (k < LIP + 0.05))
    # Corner of the mouth and the fold behind it.
    colour = mix(colour, (50, 46, 42), 0.80 * stroke(d, y, [(1.24, 0.895), (1.48, 0.860)], 0.018) * (ring >= MOUTH - 0.3) * side)
    colour = mix(colour, (92, 86, 74), 0.60 * stroke(d, y, [(1.48, 0.860), (1.66, 0.780), (1.72, 0.660)], 0.014) * (ring >= MOUTH) * side)
    # The grooves: one over the eye and back to the gill opening, one that loops under the eye and over the snout,
    # one down the cheek.
    for way in ([(0.14, 1.280), (0.42, 1.490), (0.72, 1.625), (1.10, 1.670), (1.62, 1.640), (2.20, 1.610), (2.78, 1.630)],
                [(0.24, 1.240), (0.46, 1.180), (0.66, 1.250), (0.84, 1.200), (1.10, 1.190), (1.32, 1.310), (1.40, 1.480), (1.42, 1.630)],
                [(1.86, 1.630), (1.98, 1.380), (1.90, 1.130), (1.70, 0.960), (1.36, 0.990), (1.02, 1.080), (0.82, 1.090)]):
        colour = mix(colour, (48, 48, 45), 0.62 * stroke(d, y, way, 0.013) * side)
        colour = mix(colour, (172, 167, 148), 0.20 * stroke(d, y + 0.045, way, 0.010) * side)
    # The gill cover swells and ends in a short slit before the thread.
    slit = [(2.70, 1.440), (2.79, 1.300), (2.80, 1.080), (2.72, 0.900)]
    colour = mix(colour, (190, 182, 158), 0.36 * stroke(d + 0.085, y, slit, 0.030, 0.05) * side)
    colour = mix(colour, (44, 41, 38), 0.66 * stroke(d, y, slit, 0.016) * side)
    # The eye lies in a shallow hollow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (66, 65, 59), 0.62 * step(1.90, 1.25, socket) * side * (ring < MOUTH + 1))


def paint_jaw(attrs):
    """A thick grey lip over a pale, spotted chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.7, 2.3, 3.0, 4.0], [(168, 161, 140), (200, 190, 162), (226, 214, 180), (230, 218, 182), (226, 214, 178)])
    colour = mix(colour, (116, 113, 101), 0.85 * step(0.55, 0.15, d) * step(4.6, 3.0, k))
    gap, chance = cells(d, k * 0.28, 0.22, 41)
    colour = mix(colour, colour * 0.66, 0.85 * step(0.12, 0.34, gap) * (chance < 0.34) * step(1.6, 2.0, k))
    colour = mix(colour, (84, 78, 66), 0.42 * step(0.30, 0.08, np.abs(k - 1.80)) * step(0.15, 0.40, d))     # crease under the lip
    return mix(colour, (70, 62, 54), 0.50 * (k < 1.10))


def paint_eye(attrs):
    """Small and dull: a grey-brown ring round a black pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(150, 136, 104), (132, 119, 90), (104, 94, 73)])
    colour = np.where((radius < 0.55)[..., None], (16, 16, 18), colour)
    colour = np.where((radius > 0.88)[..., None], (56, 53, 47), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.14)[..., None], (214, 220, 218), colour)
    return colour, radius <= 1.12


def paint_fold(attrs, fold):
    """The fin: the skin of the body drawn out thin over fine rays, flecked at its foot, with a darker margin."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    foot = np.array((146, 143, 128) if fold == "dorsal" else (176, 168, 145), float)
    colour = mix(np.broadcast_to(foot, (*d.shape, 3)), FIN, step(0.1, 0.8, share))
    gap, chance = cells(d + 0.3 * h, h, 0.215, 51 if fold == "dorsal" else 61)
    colour = mix(colour, colour * 0.68, 0.75 * step(0.08, 0.36, gap) * step(0.95, 0.35, chance + 0.4 * share))
    slant = (d - 0.70 * h) / 0.112
    colour = mix(colour, colour * 0.84, 0.70 * (slant - np.floor(slant) < 0.30) * step(0.10, 0.35, share))
    colour = colour * (1 + 0.16 * (noise(d * 1.2, h * 2, 21) - 0.5))[..., None]
    colour = mix(colour, (100, 97, 87), 0.60 * (high - h < 0.040))
    return colour, h <= np.maximum(high, 0.03)


def paint_thread(attrs, limb, seed):
    """Dark with pale flecks and half rings, paler towards the point."""
    p, q = attrs[..., 0], attrs[..., 1]
    s = p / limb.p[-1]
    colour = ramp(s, [0.0, 0.4, 1.0], [(160, 156, 138), (182, 176, 155), (204, 196, 170)])
    bar = noise(p * 6.5 + 2.5 * q, q * 0, seed)
    colour = mix(colour, colour * 0.56, 0.85 * step(0.46, 0.60, bar))
    colour = mix(colour, (224, 216, 190), 0.45 * step(0.38, 0.22, bar))
    return mix(colour, (178, 171, 148), 0.35 * step(-0.02, -0.10, q))


def paint(model, limbs):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("pectoral", lambda a: paint_thread(a, limbs["pectoral"], 71)), ("pelvic", lambda a: paint_thread(a, limbs["pelvic"], 72))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: pale flesh along the lips, darker in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 0.80, 0.86, 1.0], [(98, 62, 58), (150, 106, 96), (188, 146, 130), (176, 142, 122), (140, 132, 114), (140, 132, 114)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal_1", "dorsal_2", "anal"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, name.split("_")[0])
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


def threads(clip, movement):
    """`movement(phase, lag, hind, outer)` gives lift, press and roll in degrees of the inner or outer piece of a thread:
    lift raises what trails behind, press lays it to the body, roll raises it sideways. Each of the four has a lag of its own."""
    for name, hind, lags in (("pectoral", False, (0, 180)), ("pelvic", True, (250, 70))):
        for side, sign, lag in (("right", 1, lags[0]), ("left", -1, lags[1])):
            for bone, outer in ((f"{name}_{side}", False), (f"{name}_{side}_2", True)):
                def turn(phase, s=sign, l=lag, o=outer, h=hind):
                    lift, press, roll = movement(phase, l, h, o)
                    return lift, s * press, s * roll
                clip.rotate(bone, turn)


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
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.8)) for d, w in ((0.05, 0.27), (1.35, 0.64), (2.15, 0.80))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + 0.2))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Resting at the bottom in a lasting, gentle curve, its threads on the ground: one after the other lifts a little,
    # feels forward and is set down again.
    idle = animkit.Clip(3.0, 36)

    def rest(s, phase):
        return LENGTH * 0.042 * np.clip((s + 0.05) / 0.5, 0, 1) * np.sin(2 * np.pi * 0.95 * (s - 0.12) + 0.16 * animkit.sine(phase, 1, 90 * s))
    follow(idle, rest)
    idle.track("root", "position", lambda phase: (0, -0.10 + 0.012 * animkit.sine(phase, 1, 30), 0))

    def feel(phase, lag, hind, outer):
        up = max(0.0, animkit.sine(phase, 1, lag))
        if outer:
            return 1 + 5 * up, -7 * animkit.sine(phase, 1, lag + 40), 0
        return 1 + 2 * up, -9 * animkit.sine(phase, 1, lag - 20) - (4 if hind else 8), 3 + 7 * up
    threads(idle, feel)
    idle.rotate("jaw", lambda phase: (1.5 - 1.5 * np.cos(2 * np.pi * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.4 lengths a second with 0.8 beats a second: the whole body behind the head winds like an eel's.
    swim = follow(animkit.Clip(1.25, 30), wave(0.010, 0.070, 0.86, bend=1.2))

    def trail(phase, lag, hind, outer):
        if outer:
            return 2 + 3 * animkit.sine(phase, 1, lag + 100), 4 + 9 * animkit.sine(phase, 1, lag + 70), 0
        return 1 + 4 * animkit.sine(phase, 1, lag + 30), 9 + 8 * animkit.sine(phase, 1, lag), 0
    threads(swim, trail)
    clips["swim"] = swim

    # Fleeing: six beats a second, the threads pressed to the body.
    dart = follow(animkit.Clip(0.1667, 16), wave(0.014, 0.084, 0.96, bend=1.2))
    threads(dart, lambda phase, lag, hind, outer: (4, 5, 0) if outer else (13, 13, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.2, 48)
    curve = wave(0.030, 0.082, 1.0, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -5, -6, -6, -6, -6, -5, -4)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - 1.50, 0))
    threads(flop, lambda phase, lag, hind, outer: (0, 8 + 4 * animkit.sine(phase, 2, lag), 0) if outer else (12, 18 + 5 * animkit.sine(phase, 2, lag), 0))
    flop.rotate("jaw", lambda phase: (8 + 6 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # Hunting and gasping, played on top of the others: only the jaw moves.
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
    fish, fins = build()
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar ({sum(len(mesh.faces) for mesh in fish.far.values())} replace {replaced})")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fins)))
