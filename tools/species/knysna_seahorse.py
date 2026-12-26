"""Knysna seahorse (Hippocampus capensis): model, textures and animations.

    python tools/species/knysna_seahorse.py            writes the four asset files

An adult of 8 cm at real size, measured as biologists do, from the snout to the gill cover, down the trunk and along
the stretched tail: 16 units to the block, so 1.28 units, of which the head is 0.23, the trunk 0.33 and the tail 0.72.
It stands upright on its rolled tail, whose lowest point is y = 0, and is then some 5 cm high.

Built like the long-snouted seahorse, with the same bones and movements, but from its own outline: a short snout, a head
without a crown, a stout trunk with smooth rings and neither spines nor threads. The outline of head and trunk is given
in the picture coordinates of a side view, by lines across the body. The tail is a square tube along a line given by its
heading, cut into five stiff pieces.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import FinMap, mix, noise, ramp, step

NAME = "knysna_seahorse"
WIDTH, HEIGHT = 512, 256
DENSITY = 290        # texels per unit
FINE_DENSITY = 390   # of fins
LENGTH = 1.28


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about_x(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def about_z(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def lean(degrees):
    """Tips the upper end forwards, or swings a tail backwards."""
    return about_x(-degrees)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


# ---------------------------------------------------------------------------------------------
# The tail: heading of its middle line in degrees from straight down towards the back, by distance from the trunk.

TAIL = 0.72
HEADING = (np.array((0, 0.10, 0.25, 0.42, 0.55, 0.68, 0.83, 1)) * TAIL, (-14, -7, -3, -12, -36, -84, -146, -238))
JOINTS = tuple(np.array((0.0, 0.24, 0.444, 0.632, 0.82)) * TAIL)
SEGMENTS = (4, 4, 5, 6, 6)
PIECES = tuple(tuple(np.linspace(a, b, n + 1)) for a, b, n in zip(JOINTS, (*JOINTS[1:], TAIL), SEGMENTS))
FAR_SEGMENTS = (1, 1, 2, 2, 2)
HALF = (np.array((0, 0.10, 0.28, 0.5, 0.7, 0.87, 1)) * TAIL, (0.0480, 0.0420, 0.0355, 0.0300, 0.0235, 0.0155, 0.0065))
TAIL_RINGS = 34
CAP = 0.7                # how far a piece reaches back into the one before, in half widths

SCALE = 1305             # picture points to the unit
MIDDLE = 400             # the picture point that lies at z = 0
TRUNK_END = (440, 640)   # where the tail begins, in the side view


def middle_line():
    fine = np.linspace(0, TAIL, 400)
    heading = np.radians(np.interp(fine, *HEADING))
    steps = np.stack([np.zeros(400), -np.cos(heading), np.sin(heading)], axis=1) * fine[1]
    line = np.cumsum(steps, axis=0) - steps[0]
    lowest = (line[:, 1] - np.interp(fine, *HALF)).min()
    line += (0, -lowest, (TRUNK_END[0] - MIDDLE) / SCALE)
    return fine, heading, line


FINE, COURSE, LINE = middle_line()


def side(px, py):
    """A point of the side view in space, on the plane of symmetry."""
    return np.array([0, LINE[0, 1] + (TRUNK_END[1] - py) / SCALE, (px - MIDDLE) / SCALE])


def tail_frame(s):
    """Point, direction towards the tip and direction of the back."""
    a = np.interp(s, FINE, COURSE)
    return (np.array([0, np.interp(s, FINE, LINE[:, 1]), np.interp(s, FINE, LINE[:, 2])]), np.array([0, -np.cos(a), np.sin(a)]), np.array([0, np.sin(a), np.cos(a)]))


def tail_ring(s, shrink=1.0, back=0.0):
    """Corners: right and left of the back, left and right of the belly."""
    point, along, up = tail_frame(s)
    h = np.interp(s, *HALF) * shrink
    point = point - back * along
    return np.array([point + (x * h, 0, 0) + y * h * up for x, y in ((0.80, 1), (-0.80, 1), (-0.95, -0.92), (0.95, -0.92))])


# ---------------------------------------------------------------------------------------------
# Trunk and head: lines across the body, from the back to the belly, and half widths in picture points.

TRUNK = [((474, 88), (478, 212), 40),  # hidden in the head
         ((552, 106), (512, 250), 50),
         ((604, 144), (503, 282), 57),
         ((638, 200), (478, 322), 64),
         ((653, 262), (440, 370), 73),
         ((647, 326), (400, 420), 80),
         ((629, 390), (364, 464), 84),
         ((604, 446), (349, 510), 82),
         ((580, 500), (356, 552), 76),
         ((553, 552), (372, 588), 69),
         ((529, 602), (380, 608), 62),
         ((506, 650), (380, 628), 64)]
# The edges: two on the back, two along each side, and the keel.
TRUNK_EDGES = ((0.36, 0.0), (0.84, 0.17), (1.0, 0.46), (0.70, 0.83), (0.0, 1.0))  # share of the half width, share of the way down
# Towards its end the trunk takes on the square section of the tail.
SQUARE_EDGES = ((0.80, 0.0), (0.86, 0.17), (0.91, 0.46), (0.95, 0.97), (0.0, 1.0))
SQUARE = {9: 0.2, 10: 0.6, 11: 1.0}
HEAD_TURN = 14           # how much further the head is bent than in the picture
HEAD_JOINT = (522, 118)

HEAD = [((203, 180), (209, 212), 13),
        ((212, 172), (222, 220), 19),
        ((246, 176), (248, 222), 17),
        ((284, 170), (282, 228), 21),
        ((314, 146), (308, 234), 31),
        ((342, 110), (340, 240), 43),
        ((386, 80), (380, 245), 52),
        ((432, 54), (424, 248), 61),
        ((472, 50), (462, 250), 66),
        ((506, 72), (488, 246), 54)]
HEAD_EDGES = ((0.38, 0.0), (0.84, 0.22), (1.0, 0.52), (0.86, 0.80), (0.36, 1.0))


def turned(point):
    pivot = side(*HEAD_JOINT)
    return pivot + lean(HEAD_TURN) @ (np.asarray(point) - pivot)


def crosswise(line, edges, grow=1.0):
    back, belly, width = line
    a, b = side(*back), side(*belly)
    middle = (a + b) / 2
    return np.array([middle + grow * (a + t * (b - a) - middle) + (x * width / SCALE * grow, 0, 0) for x, t in edges])


def trunk_rings():
    # Every other ring stands out a very little more, so that the outline is alive but smooth.
    edges = lambda i: np.array(TRUNK_EDGES) + SQUARE.get(i, 0) * (np.array(SQUARE_EDGES) - TRUNK_EDGES)
    return [crosswise(line, edges(i), 1.0 if i in (0, 11) else 1.014 if i % 2 == 0 else 0.985) for i, line in enumerate(TRUNK)]


def head_rings():
    return [np.array([turned(p) for p in crosswise(line, HEAD_EDGES)]) for line in HEAD]


# ---------------------------------------------------------------------------------------------
# The texture is a set of strips. Each is one row of faces between two lines along the body, laid out straight.

class Atlas:
    """Gives every strip its place, once all sizes are known."""

    def __init__(self):
        self.boxes, self.places = {}, {}

    def ask(self, name, width, height):
        self.boxes[name] = (int(np.ceil(width)) + 4, int(np.ceil(height)) + 4)

    def pack(self):
        x = y = tall = 0
        for name, (w, h) in sorted(self.boxes.items(), key=lambda item: (-item[1][1], -item[1][0], item[0])):
            if x + w > WIDTH:
                x, y, tall = 0, y + tall, 0
            self.places[name] = (x + 2, y + 2)
            x, tall = x + w, max(tall, h)
        self.used = y + tall
        assert self.used <= HEIGHT, f"the texture needs {self.used} rows"


ATLAS = Atlas()
SEEN = set()
LATER = []  # strips to add once the atlas is packed


def strip(mesh, name, first, second, along, across, inside=None, outward=None, density=DENSITY, both=False, own=True):
    """Faces between two lines of points. `along` is a number for each step, `across` one for each line: the painter
    gets them, with the place on the strip in units. `both` mirrors it to the other side."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    middle = (first + second) / 2
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    wide = np.linalg.norm(second - first, axis=1)
    if name not in SEEN:
        ATLAS.ask(name, run[-1] * density, wide.max() * density)
    fresh = name not in SEEN and own
    SEEN.add(name)

    def place():
        x, y = ATLAS.places[name]
        centre = wide.max() / 2
        for i in range(len(first) - 1):
            ends = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
            points = [(first, second)[k][j] for j, k in ends]
            offs = [centre + (k - 0.5) * wide[j] for j, k in ends]
            uvs = [(x + run[j] * density, y + v * density) for (j, _), v in zip(ends, offs)]
            attrs = [(along[j], across[k], run[j], v, wide[j], k, points[n][1], points[n][2]) for n, ((j, k), v) in enumerate(zip(ends, offs))]
            for flip in ((1, -1) if both else (1,)):
                mirror = np.array([flip, 1, 1])
                more = {"outward": np.asarray(outward) * mirror} if outward is not None else {"inside": inside[i] * mirror}
                mesh.add([p * mirror for p in points], uvs, island=name, attrs=attrs, mirrored=not fresh or flip < 0, **more)
    LATER.append(place)


def skin(mesh, name, rings, along, down, density=DENSITY):
    """A tube over half rings: flat across the back, and to the middle line or a flat belly below."""
    rings = np.asarray(rings)
    centre = rings.mean(axis=1) * (0, 1, 1)
    inside = [(a + b) / 2 for a, b in zip(centre, centre[1:])]
    flip = np.array([-1, 1, 1])
    strip(mesh, f"{name}_back", rings[:, 0] * flip, rings[:, 0], along, (0, 0), inside, density=density)
    for k in range(rings.shape[1] - 1):
        strip(mesh, f"{name}_{k}", rings[:, k], rings[:, k + 1], along, (down[k], down[k + 1]), inside, both=True, density=density)
    if rings[0, -1, 0] > 0:
        strip(mesh, f"{name}_belly", rings[:, -1], rings[:, -1] * flip, along, (1, 1), inside, density=density)


def patch(mesh, points, name, outward=None, inside=None):
    """A small face in one plain colour."""
    def place():
        x, y = ATLAS.places[name]
        mesh.add(points, [(x + 2, y + 9), (x + 8, y + 9), (x + 5, y + 2), (x + 3, y + 2)][:len(points)], outward=outward, inside=inside, island=name, mirrored=True)
    LATER.append(place)


# ---------------------------------------------------------------------------------------------
# Fins and eyes.

def fan(count, base, tips):
    """Rays from a straight base, (p, q) points; `tips` gives angle and length by the share of the way."""
    share = np.linspace(0, 1, count)
    foot = np.stack([base * share, np.zeros(count)], axis=1)
    angle, length = np.radians(np.interp(share, *tips[0])), np.interp(share, *tips[1])
    return np.stack([foot, foot + np.stack([np.sin(angle), np.cos(angle)], axis=1) * length[:, None]], axis=1)


FINS = {
    # 17 rays; p runs down the back, q away from it
    "dorsal": Fin(fan(17, 0.104, (((0, 0.5, 1), (-20, 6, 38)), (np.linspace(0, 1, 9), 0.052 + 0.024 * np.sin(np.pi * np.linspace(0, 1, 9))))), (0, 3, 6, 10, 13, 16), pad=0.004, embed=0.016),
    "pectoral": Fin(fan(15, 0.040, (((0, 1), (-28, 34)), ((0, 0.5, 1), (0.040, 0.056, 0.038)))), (0, 7, 14), pad=0.004, embed=0.007),
    "anal": Fin(fan(4, 0.014, (((0, 1), (-5, 22)), ((0, 1), (0.027, 0.022)))), (0, 3), pad=0.004, embed=0.010),
}


def fin(mesh, name, origin, p_axis, q_axis, outward, mirror=False):
    if name not in SEEN:
        ATLAS.ask(name, *FINS[name].size(FINE_DENSITY))
    first = name not in SEEN
    SEEN.add(name)
    LATER.append(lambda: FINS[name].add_to(mesh, origin, p_axis, q_axis, FINE_DENSITY, ATLAS.places[name], name, outward, mirror=mirror, mirrored=not first))


def add_gill(mesh, head):
    """The gill cover, a low shield that stands off the cheek on either side."""
    def skin_at(px, py):
        """The surface of the head at a point of the side view."""
        for a, b, one, two in zip(HEAD, HEAD[1:], head, head[1:]):
            t = (px - (a[0][0] + a[1][0]) / 2) / ((b[0][0] + b[1][0] - a[0][0] - a[1][0]) / 2)
            if 0 <= t <= 1:
                point, ring = turned(side(px, py)), one + t * (two - one)
                return point * (0, 1, 1) + (np.interp(-point[1], -ring[:, 1], ring[:, 0]), 0, 0)
    turns = np.radians(np.arange(6) * 60 + 30)
    rim = [skin_at(GILL[0] + 54 * np.cos(t), GILL[1] + 52 * np.sin(t)) - (0.0012, 0, 0) for t in turns]
    top = [skin_at(GILL[0] + 32 * np.cos(t), GILL[1] + 30 * np.sin(t)) + (0.0015, 0, 0) for t in turns]
    ATLAS.ask("head_gill", 0.105 * DENSITY, 0.105 * DENSITY)
    centre = turned(side(*GILL))

    def place():
        x, y = ATLAS.places["head_gill"]
        for flip in (1, -1):
            for corners in [*[(rim[i], rim[(i + 1) % 6], top[(i + 1) % 6], top[i]) for i in range(6)], (top[0], top[1], top[2], top[3]), (top[3], top[4], top[5], top[0])]:
                mesh.add([p * (flip, 1, 1) for p in corners], [(x + (0.052 + p[2] - centre[2]) * DENSITY, y + (0.052 - p[1] + centre[1]) * DENSITY) for p in corners],
                         outward=(flip, 0, 0), island="head_gill", attrs=[(7, 0.5, 0, 0, 0, 0, p[1], p[2]) for p in corners], mirrored=flip < 0)
    LATER.append(place)


def tail_bone(i):
    return f"tail_{i + 1}"


def add_eye(mesh, right, far=False):
    """A low turret and on it the round eye."""
    centre, normal, ahead, up = EYE
    flip = np.array([1 if right else -1, 1, 1])
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    r = EYE_RADIUS
    disc = [centre + r * w for w in wheel]
    if "eye" not in SEEN:
        ATLAS.ask("eye", 28, 28)
        ATLAS.ask("lid", 34, 10)
    first = "eye" not in SEEN
    SEEN.add("eye"), SEEN.add("lid")

    def place():
        x, y = ATLAS.places["eye"]
        u, v = ATLAS.places["lid"]
        uv = lambda i: (x + 14 - 13.5 * np.cos(turns[i]), y + 14 - 13.5 * np.sin(turns[i]))
        for picks in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7)):
            mesh.add([disc[i] * flip for i in picks], [uv(i) for i in picks], outward=normal * flip, island="eye",
                     attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=not first or far)
        if far:
            return
        foot = [centre - 0.020 * normal + 1.28 * r * w for w in wheel]
        for i in range(8):
            j = (i + 1) % 8
            ends = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
            mesh.add([disc[i] * flip, disc[j] * flip, foot[j] * flip, foot[i] * flip], [(u + 1 + 4 * a, v + 1 + 8 * b) for a, b in ends],
                     inside=(centre - 0.03 * normal) * flip, island="lid", attrs=ends, mirrored=not first)
    LATER.append(place)


EYE_RADIUS = 0.0215


def eye_frame():
    normal = unit((0.95, 0.18, -0.22))
    ahead = np.array([0, 0, -1.0])
    ahead = unit(ahead - normal * np.dot(normal, ahead))
    up = np.cross(normal, ahead)
    return turned(side(356, 152)) + (0.0405, 0, 0), normal, ahead, up if up[1] > 0 else -up


EYE = eye_frame()
GILL = (426, 182)        # middle of the gill cover in the side view


# ---------------------------------------------------------------------------------------------
# What only a male has: the brood pouch below trunk and tail base, by lines from its front to its back with half
# widths, and a low keel under the chest.

POUCH = [((374, 574), (440, 580), 34), ((333, 618), (446, 624), 49), ((313, 680), (446, 684), 57), ((326, 744), (440, 742), 47), ((376, 800), (430, 796), 21)]


def add_pouch(mesh):
    rings = []
    for front, back, width in POUCH:
        f, b = side(*front), side(*back)
        # the last corner lies inside the tail, so that no edge stands open
        rings.append(np.array([b + ahead * (f - b) + (x * width / SCALE, 0, 0) for ahead, x in ((1, 0), (0.86, 0.62), (0.50, 1.0), (0.26, 0.66))]))
    rings = np.array(rings)
    inside = [(a[3] + b[3]) / 2 * (0, 1, 1) for a, b in zip(rings, rings[1:])]
    for k in range(3):
        strip(mesh, f"pouch_{k}", rings[:, k], rings[:, k + 1], range(5), (1 - 0.33 * k, 0.67 - 0.33 * k), inside, both=True)


def add_keel(mesh, trunk):
    rings = []
    for i, height in zip((2, 4, 6, 8), (0.002, 0.012, 0.013, 0.002)):
        edge, beside = trunk[i][4], trunk[i][3]
        rings.append((edge + height * unit(edge - trunk[i][0] * (0, 1, 1)), edge + 0.34 * (beside - edge) - 0.002 * unit(edge - trunk[i][0] * (0, 1, 1))))
    first, second = (np.array([ring[k] for ring in rings]) for k in (0, 1))
    inside = [(trunk[i].mean(axis=0) + trunk[i + 2].mean(axis=0)) / 2 * (0, 1, 1) for i in (2, 4, 6)]
    strip(mesh, "chest", first, second, (2, 4, 6, 8), (1.0, 0.94), inside, both=True)


# ---------------------------------------------------------------------------------------------

DORSAL_LINE = (side(571, 512), side(505, 632))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    trunk, head = trunk_rings(), head_rings()
    body = model.bone("body", "root", side(500, 440))
    skull = model.bone("head", "body", side(*HEAD_JOINT))
    down = [t for _, t in TRUNK_EDGES]

    # The trunk ends in a step down to the tail.
    point, along, _ = tail_frame(0)
    end = (trunk[-1] - trunk[-1].mean(axis=0) * (0, 1, 1)) * (0.70, 0.66, 0.66) + point + 0.020 * along
    skin(body, "trunk", [*trunk, end], [*range(12), 11.5], down)

    skin(skull, "head", head, range(10), [t for _, t in HEAD_EDGES])
    mouth, flip = head[0], np.array([-1, 1, 1])
    for a, b in ((0, 1), (1, 3), (3, 4)):
        patch(skull, [mouth[a], mouth[b], mouth[b] * flip, mouth[a] * flip], "mouth", outward=(0, 0, -1))
    for right in (True, False):
        add_eye(skull, right)
    add_gill(skull, head)
    # In place of a crown there is only a low blunt hump.
    foot = [turned(side(px, py)) + (x, 0, 0) for px, py, x in ((430, 57, 0.019), (496, 70, 0.019), (496, 70, -0.019), (430, 57, -0.019))]
    top = [turned(side(px, py)) + (x, 0, 0) for px, py, x in ((452, 37, 0.010), (482, 40, 0.010), (482, 40, -0.010), (452, 37, -0.010))]
    low = turned(side(462, 80))
    for i in range(4):
        patch(skull, [foot[i], foot[(i + 1) % 4], top[(i + 1) % 4], top[i]], "hump", inside=low)
    patch(skull, top, "hump", outward=(0, 1, 0))

    # Fins.
    base = DORSAL_LINE[1] - DORSAL_LINE[0]
    p_axis = unit(base)
    q_axis = np.cross((1, 0, 0), p_axis)
    q_axis = q_axis if q_axis[2] > 0 else -q_axis
    fin(model.bone("dorsal_fin", "body", DORSAL_LINE[0] + base / 2), "dorsal", DORSAL_LINE[0], p_axis, q_axis, (1, 0, 0))
    root = side(524, 178) + (0.040, 0, 0)
    for name, mirror in (("pectoral_right", False), ("pectoral_left", True)):
        mesh = model.bone(name, "body", root * (-1 if mirror else 1, 1, 1))
        fin(mesh, "pectoral", root + (0, 0.020, 0), (0, -1, 0.08), (0.62, 0.05, 0.80), (1, 0, -0.6), mirror)
    fin(body, "anal", side(384, 578), (0, -0.95, 0.30), (0, -0.35, -0.94), (1, 0, 0))

    # Pouch and keel hang on a bone that only males show.
    model.bone("pouch", "body", side(420, 640))
    model.male["pouch"] = Mesh()
    add_pouch(model.male["pouch"])
    add_keel(model.male["pouch"], trunk)

    # The tail.
    for i, stations in enumerate(PIECES):
        mesh = model.bone(tail_bone(i), "body" if i == 0 else tail_bone(i - 1), tail_frame(JOINTS[i])[0])
        rings = [tail_ring(s) for s in stations]
        h = np.interp(stations[0], *HALF)
        rings.insert(0, tail_ring(stations[0], 0.62, CAP * h))
        add_tail(mesh, i, rings, (stations[0] - 0.012, *stations))
        far = model.far[tail_bone(i)] = Mesh()
        add_far_tail(far, i, stations, np.linspace(stations[0], stations[-1], FAR_SEGMENTS[i] + 1))

    # From afar.
    add_far_skin(model.far.setdefault("body", Mesh()), "trunk", [*trunk, end], [0, 2, 6, 12])
    far = model.far["head"] = Mesh()
    add_far_skin(far, "head", head, [0, 4, 7, 9])
    for right in (True, False):
        add_eye(far, right, far=True)
    ATLAS.ask("hump", 11, 12), ATLAS.ask("mouth", 11, 12)
    ATLAS.pack()
    for place in LATER:
        place()
    return model


def add_tail(mesh, i, rings, along):
    rings = np.asarray(rings)
    centre = rings.mean(axis=1)
    inside = [(a + b) / 2 for a, b in zip(centre, centre[1:])]
    strip(mesh, f"tail_{i}_back", rings[:, 1], rings[:, 0], along, (0, 0), inside)
    strip(mesh, f"tail_{i}_side", rings[:, 0], rings[:, 3], along, (0, 1), inside, both=True)
    strip(mesh, f"tail_{i}_belly", rings[:, 3], rings[:, 2], along, (1, 1), inside)
    if i == 4:
        patch(mesh, list(rings[-1]), "hump", inside=centre[-2])


def lay(name, first, second, density):
    """Where the ends of a strip already laid out are on the texture."""
    middle = (first + second) / 2
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    wide = np.linalg.norm(second - first, axis=1)
    x, y = ATLAS.places[name]
    return lambda j, k: (x + run[j] * density, y + (wide.max() / 2 + (k - 0.5) * wide[j]) * density)


def borrow(mesh, name, first, second, picks, density=DENSITY, both=False, outward=None, inside=None):
    """Fewer and larger faces that show a strip which is there already."""
    a, b = first, second

    def place():
        uv = lay(name, first, second, density)
        for i, j in zip(picks, picks[1:]):
            for flip in ((1, -1) if both else (1,)):
                mirror = np.array([flip, 1, 1])
                more = {"outward": np.asarray(outward) * mirror} if outward is not None else {"inside": (inside[i] + inside[j]) / 2}
                mesh.add([a[i] * mirror, a[j] * mirror, b[j] * mirror, b[i] * mirror], [uv(i, 0), uv(j, 0), uv(j, 1), uv(i, 1)], island=name, mirrored=True, **more)
    LATER.append(place)


def add_far_skin(mesh, name, rings, picks):
    """The same edges with fewer rings."""
    rings = np.asarray(rings)
    centre = rings.mean(axis=1) * (0, 1, 1)
    for k in range(rings.shape[1] - 1):
        borrow(mesh, f"{name}_{k}", rings[:, k], rings[:, k + 1], picks, both=True, inside=centre)
    borrow(mesh, f"{name}_back", rings[:, 0] * (-1, 1, 1), rings[:, 0], picks, inside=centre)


def add_far_tail(mesh, i, stations, picks):
    h = np.interp(stations[0], *HALF)
    rings = np.array([tail_ring(stations[0], 0.62, CAP * h), *[tail_ring(s) for s in stations]])
    chosen = [1 + int(np.argmin(np.abs(np.subtract(stations, s)))) for s in picks]
    centre = rings.mean(axis=1)
    borrow(mesh, f"tail_{i}_side", rings[:, 0], rings[:, 3], chosen, both=True, inside=centre)
    borrow(mesh, f"tail_{i}_back", rings[:, 1], rings[:, 0], chosen, inside=centre)
    borrow(mesh, f"tail_{i}_belly", rings[:, 3], rings[:, 2], chosen, inside=centre)


# ---------------------------------------------------------------------------------------------
# Painting.

DARK, BROWN, FAWN, BEIGE = (62, 50, 34), (116, 97, 62), (162, 139, 92), (208, 186, 136)
SPECK = np.array((40, 31, 22.0))


def ground(y, z, shift, seed=3):
    """Clouds of greenish brown and fawn; y and z are places on the animal, in units."""
    cloud = 0.6 * noise(z / 0.095 + 9, y / 0.095 + 4, seed) + 0.4 * noise(z / 0.040, y / 0.040, seed + 7)
    colour = ramp(0.47 + 1.40 * (cloud - 0.5) + shift, [0.05, 0.36, 0.66, 1.0], [DARK, BROWN, FAWN, BEIGE])
    green = step(0.45, 0.70, noise(y / 0.08 + 3, z / 0.08, seed + 16))
    return mix(colour, colour * (0.86, 0.99, 0.90), 0.8 * green)


def ringed(colour, at, strength):
    """A bony ring at every whole number: a pale ridge, dark grooves between."""
    off = np.abs(at - np.round(at)) * 2
    colour = mix(colour, colour * 0.72, strength * step(0.55, 0.95, off))
    return mix(colour, colour * 1.12 + 10, strength * step(0.38, 0.10, off))


def paint_trunk(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y, z, 0.04 + 0.26 * step(0.74, 1.0, down) - 0.08 * step(0.16, 0, down))
    saddle = step(0.44, 0.62, noise(at / 1.7 + 0.4, down * 2.4 + 2, 15)) * step(1.5, 2.5, at) * step(0.90, 0.72, down)
    colour = mix(colour, colour * 0.62, 0.85 * saddle)
    colour = ringed(colour, at, 0.70 - 0.35 * step(0.7, 1.0, down))
    edge = wide / 2 - np.abs(v - (v.min() + v.max()) / 2)
    return mix(colour, colour * 1.10 + 7, 0.6 * step(0.012, 0.003, edge))


def paint_tail(m, name):
    s, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    belly = 1.0 if name.endswith("belly") else 0.0
    cloud = 0.6 * noise(s / 0.095, down * 1.5, 23) + 0.4 * noise(s / 0.036, down * 3, 24)
    colour = ramp(0.48 + 1.20 * (cloud - 0.5) + 0.12 * belly, [0.05, 0.36, 0.66, 1.0], [DARK, BROWN, FAWN, BEIGE])
    colour = mix(colour, colour * (0.88, 1.0, 0.91), 0.7 * step(0.45, 0.7, noise(s / 0.08 + 7, down, 25)))
    band = step(0.50, 0.70, noise(s / 0.075 + 5, down * 0.8 + 0.5, 29))
    colour = mix(colour, colour * 0.66, 0.8 * band)
    return ringed(colour, s / TAIL * TAIL_RINGS, 0.75)


def paint_head(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y, z, 0.05 + 0.12 * step(4.2, 2.6, at) + 0.16 * step(0.80, 1.0, down), 5)
    colour = mix(colour, colour * 1.10 + 10, 0.8 * step(1.5, 0.8, at))                               # lips
    dy, dz = y - EYE[0][1], z - EYE[0][2]
    from_eye, turn = np.hypot(dy, dz), np.arctan2(dy, dz)
    colour = mix(colour, colour * 0.72, 0.8 * step(0.044, 0.028, from_eye))
    if name in ("head_0", "head_1", "head_2", "head_3", "head_gill"):
        # the gill cover, a swelling with a dark crease behind it, and faint dark lines that radiate from the eye
        gill = turned(side(*GILL))
        cover = np.hypot((y - gill[1]) / 0.050, (z - gill[2]) / 0.044)
        colour = mix(colour, colour * 1.10 + 6, 0.6 * step(0.85, 0.4, cover))
        colour = mix(colour, colour * 0.62, 0.8 * step(0.16, 0.05, np.abs(cover - 1.08)) * step(-0.012, 0.010, z - gill[2]))
        rays = np.abs(((turn / (2 * np.pi) * 11) % 1.0) - 0.5) * 2 * np.pi / 11 * from_eye
        colour = mix(colour, colour * 0.68, 0.4 * (rays < 0.0026) * (from_eye > 0.034) * (from_eye < 0.062))
    return colour


def paint_pouch(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y * 0.7, z * 0.7, 0.14 + 0.14 * step(0.6, 1.0, down), 31)
    return mix(colour, colour * 0.80, 0.8 * step(0.4, 0.1, down)) * (1.10, 1.0, 1.02)


def paint_eye(m, name):
    """Coppery, with a dark round pupil."""
    a, b = m[..., 0], m[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.42, 0.65, 0.9], [(206, 180, 126), (160, 126, 78), (104, 78, 48)])
    lines = np.abs(((turn / (2 * np.pi) * 8) % 1) - 0.5) < 0.17
    colour = mix(colour, (96, 62, 34), 0.6 * lines * (radius > 0.55))
    colour = np.where((radius < 0.45)[..., None], (14, 12, 16), colour)
    colour = np.where((np.hypot(a - 0.20, b - 0.22) < 0.14)[..., None], (236, 238, 232), colour)
    return np.where((radius > 0.88)[..., None], (56, 40, 24), colour)


def paint_lid(m, name):
    turn, v = m[..., 0], m[..., 1]
    colour = ramp(v, [0, 0.25, 1], [(78, 60, 36), (158, 134, 86), (106, 88, 54)])
    return mix(colour, colour * 0.6, 0.6 * (np.abs(turn % 1 - 0.5) < 0.17) * (v > 0.25) * (v < 0.85))


def paint_fin(name, colour, alpha):
    shape = FINS[name]
    x, y = ATLAS.places[name]
    w, h = shape.size(FINE_DENSITY)
    ys, xs = np.mgrid[0:h, 0:w]
    p, q = shape.low[0] + (xs + 0.5) / FINE_DENSITY, shape.high[1] - (ys + 0.5) / FINE_DENSITY
    lie = FinMap(p, q, shape.rays)
    along = lie.along
    ray = step(0.34, 0.14, np.minimum(lie.across, 1 - lie.across))
    if name == "dorsal":
        # with a faint darker stripe near its edge
        tint = ramp(along, [0, 0.35, 0.66, 0.72, 0.84, 0.90, 1], [(120, 102, 65), (152, 134, 92), (166, 149, 106), (124, 106, 70), (120, 102, 67), (168, 152, 108), (182, 166, 124)])
    else:
        tint = ramp(along, [0, 0.5, 1], [(130, 110, 70), (176, 156, 108), (202, 184, 138)])
    tint = mix(tint, tint * 0.78, 0.8 * ray)
    shown = lie.inside & (along < 1.0 - 0.06 * step(0.5, 0.1, np.abs(lie.across - 0.5)))
    foot = (q < 0.003) & (p > shape.rays[0, 0, 0]) & (p < shape.rays[-1, 0, 0])
    shown |= foot
    tint[foot] = (116, 96, 60)
    box = (slice(y, y + h), slice(x, x + w))
    part, wide = paintkit.bleed(tint * shown[..., None], shown, 1)
    colour[box], alpha[box] = part, shown


def scatter(colour, mask, m, name, seed):
    """Fine dark speckles, set on whole texels and clear of the edges of the strip, with a few pale grains between."""
    ys, xs = np.nonzero(mask)
    chance = np.random.default_rng(seed)
    taken = np.zeros_like(mask)
    head = name.startswith("head")
    inner = ~paintkit.grow(~mask, 1)
    apart = 3
    for n in chance.permutation(len(ys))[:int(len(ys) * 0.20)]:
        y, x = ys[n], xs[n]
        if not inner[y, x] or taken[max(0, y - apart):y + apart + 1, max(0, x - apart):x + apart + 1].any():
            continue
        if noise(m[y, x, 6] / 0.030 + 11, m[y, x, 7] / 0.030 + 5, 47) < 0.30 + 0.35 * chance.random():
            continue
        roll = chance.random()
        if roll > 0.80:
            spots, target, strength = [(0, 0), (0, 1), (1, 0), (1, 1)], SPECK, 0.56
        elif roll > 0.20:
            spots, target, strength = [(0, 0), (0, 1)] if roll > 0.5 else [(0, 0)], SPECK, 0.52
        else:
            spots, target, strength = [(0, 0)], np.array((214, 200, 160.0)), 0.45
        for dy, dx in spots:
            if mask[min(y + dy, HEIGHT - 1), min(x + dx, WIDTH - 1)]:
                colour[y + dy, x + dx] = colour[y + dy, x + dx] * (1 - strength) + target * strength
        taken[y, x] = True


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces() + model.male["pouch"].faces
    painters = {"trunk": paint_trunk, "chest": paint_trunk, "tail": paint_tail, "head": paint_head, "pouch": paint_pouch, "eye": paint_eye, "lid": paint_lid}
    for index, name in enumerate(sorted(ATLAS.places)):
        painter = painters.get(name.split("_")[0])
        if painter is None:
            continue
        mask, m = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(m[mask], name)
        if painter not in (paint_eye, paint_lid):
            scatter(part, mask, m, name, 100 + index)
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = wide & ~alpha
        colour[fresh], alpha[fresh] = part[fresh], True
    x, y = ATLAS.places["hump"]
    colour[y:y + 12, x:x + 11], alpha[y:y + 12, x:x + 11] = ramp(np.linspace(0, 1, 12), [0, 0.35, 1], [(134, 118, 76), (112, 99, 62), (98, 88, 55)])[:, None], True
    x, y = ATLAS.places["mouth"]
    colour[y:y + 12, x:x + 11], alpha[y:y + 12, x:x + 11] = (74, 54, 36), True
    for name in FINS:
        paint_fin(name, colour, alpha)
    if male:
        colour = np.clip(colour * (0.90, 0.88, 0.86), 0, 255)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BONES = ("root", "body", "head", "dorsal_fin", "pectoral_left", "pectoral_right", *[tail_bone(i) for i in range(5)])


def animations():
    sine = animkit.sine
    fin_axis = unit(DORSAL_LINE[1] - DORSAL_LINE[0])
    clips = {}

    def flutter(clip, rate, size, wide):
        """`rate` in beats per second. Two keyframes to the beat are the least; at the ends of each stroke."""
        cycles = round(rate * clip.length)
        beat = lambda phase, lag=0: np.cos(2 * np.pi * cycles * phase - np.radians(lag))
        clip.rotate("dorsal_fin", lambda phase: angles(about(fin_axis, size * beat(phase))))
        for name, sign in (("pectoral_left", 1), ("pectoral_right", -1)):
            clip.rotate(name, lambda phase, sign=sign: (0, sign * wide * beat(phase, 0 if rate > 6 else 60), 0))

    def tail(clip, bends, wave, cycles=1.0, lag=45):
        for i, (bend, size) in enumerate(zip(bends, wave)):
            clip.rotate(tail_bone(i), lambda phase, b=bend, a=size, l=lag * i: (b + a * sine(phase, cycles, l), 0, 0.5 * a * sine(phase, cycles, l + 70)))

    def finish(name, clip):
        """Gives each bone a value in every movement, so that the game can blend them."""
        for bone in BONES:
            if "rotation" not in clip.bones.get(bone, {}):
                clip.hold(bone, "rotation", (0, 0, 0))
        for bone in ("root", "body"):
            if "position" not in clip.bones[bone]:
                clip.hold(bone, "position", (0, 0, 0))
        clips[name] = clip

    # Hovering: hardly a sway, only the fins are busy.
    idle = animkit.Clip(3.0, 60)
    idle.rotate("body", lambda phase: (1.6 * sine(phase), 0, 1.4 * sine(phase, 1, 80)))
    idle.track("body", "position", lambda phase: (0, 0.013 * sine(phase, 1, 40), 0))
    idle.rotate("head", lambda phase: (-1.5 + 2.0 * sine(phase, 1, 130), 2.0 * sine(phase, 1, 20), 0))
    tail(idle, (0, 0, -3, -8, -12), (1.2, 1.6, 2.2, 3.5, 5.0))
    flutter(idle, 5, 15, 20)
    finish("idle", idle)

    # Under way: upright, leaning a little ahead, the tail trailing half uncurled.
    swim = animkit.Clip(2.0, 40)
    swim.rotate("body", lambda phase: (17 + 1.2 * sine(phase), 0, 1.0 * sine(phase, 1, 90)))
    swim.track("body", "position", lambda phase: (0, 0.10 + 0.011 * sine(phase, 1, 60), 0))
    swim.rotate("head", lambda phase: (-9 + 1.2 * sine(phase, 1, 150), 0, 0))
    tail(swim, (12, 13, 22, 20, 18), (1.2, 1.8, 2.4, 3.2, 4.0))
    flutter(swim, 10, 17, 20)
    finish("swim", swim)

    # Fleeing: laid forwards, the tail stretched behind.
    dart = animkit.Clip(1.0, 20)
    dart.rotate("body", lambda phase: (45 + 1.5 * sine(phase, 2), 0, 1.5 * sine(phase, 1)))
    dart.rotate("head", lambda phase: (-20 + 1.0 * sine(phase, 2, 120), 0, 0))
    tail(dart, (20, 12, 28, 40, 38), (2.0, 2.6, 3.2, 4.0, 5.0), cycles=2, lag=50)
    flutter(dart, 10, 24, 26)
    finish("dart", dart)

    finish("hold", holding(flutter))

    # Out of the water it lies on its side; the tail curls and uncurls.
    flop = animkit.Clip(2.4, 48)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.hold("root", "position", (-0.43, 0.080, 0))
    flop.rotate("body", lambda phase: (3 * sine(phase), 0, 0))
    flop.rotate("head", lambda phase: (4 * sine(phase, 1, 100), 0, 0))
    curl = lambda phase, late: 0.5 + 0.5 * sine(phase, 1, late)
    for i, (droop, bend, size) in enumerate(((-3, 2, 5), (-1, 6, -8), (0, 12, -14), (1, 14, -24), (1, 16, -36))):
        flop.rotate(tail_bone(i), lambda phase, d=droop, b=bend, a=size, l=25 * i: (b + a * curl(phase, l), 0, d))
    flutter(flop, 2.5, 5, 6)
    finish("flop", flop)
    return clips


def holding(flutter):
    """The tail grips an upright stalk at x = z = 0: its last two pieces lie round it in a ring, near the ground, and do
    not move. The rest is reckoned upwards from there: each piece sways a little more than the one below."""
    clip = animkit.Clip(4.0, 80)
    sine = animkit.sine
    # Twist about the long axis, which turns the curl from upright to level, and bend of each piece.
    twist, bend = (12, 34, 64, 98, 98), (7, 6, 0, -6, -72)
    joints = [tail_frame(s)[0] for s in JOINTS]
    pivot = side(500, 440)
    steady = [about_z(t) @ lean(b) for t, b in zip(twist, bend)]
    ring = [steady[3] @ (tail_frame(s)[0] - joints[3]) for s in np.linspace(JOINTS[3], JOINTS[4], 8)]
    ring += [steady[3] @ (joints[4] - joints[3]) + steady[4] @ (tail_frame(s)[0] - joints[4]) for s in np.linspace(JOINTS[4], TAIL, 8)[1:]]
    ring = np.array(ring)
    grip = np.array([0, 0.05 * LENGTH, 0]) - (ring.min(axis=0) + ring.max(axis=0)) / 2  # where the fourth piece begins
    state = {}

    def solve(phase):
        if phase not in state:
            pitch, roll = sine(phase), sine(phase, 1, 75)
            turns = [about_z(s * 2.4 * roll) @ lean(s * 3.2 * pitch) @ r for s, r in zip((0.75, 0.5, 0.25, 0, 0), steady)]
            body = about_z(2.4 * roll) @ lean(-1 + 3.2 * pitch)
            at = grip
            for i in (2, 1, 0):
                at = at - turns[i] @ (joints[i + 1] - joints[i])
            state[phase] = body, turns, at - body @ (joints[0] - pivot) - pivot
        return state[phase]

    clip.rotate("body", lambda phase: angles(solve(phase)[0]))
    clip.track("body", "position", lambda phase: solve(phase)[2] * (-1, 1, 1))
    for i in range(5):
        clip.rotate(tail_bone(i), lambda phase, i=i: angles((solve(phase)[0] if i == 0 else solve(phase)[1][i - 1]).T @ solve(phase)[1][i]))
    nod = lambda phase: max(0.0, sine(phase, 1, 200)) ** 3
    clip.rotate("head", lambda phase: (-2.5 * sine(phase) + 7 * nod(phase), 3 * sine(phase, 1, 60), 0))
    flutter(clip, 2.5, 9, 14)
    return clip


def check(model):
    for mesh in [*[bone.mesh for bone in model.bones.values()], *model.far.values(), *model.male.values()]:
        for face in mesh.faces:
            uvs = np.asarray(face.uvs)
            assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage([f for f in model.faces() + model.male["pouch"].faces], WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    seahorse = build()
    pouch = len(seahorse.male["pouch"].faces)
    print(f"{len(seahorse.faces())} faces and {pouch} of the male, {seahorse.far_faces()} from afar; {ATLAS.used} rows of the texture used")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", seahorse.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(seahorse, False))
    paintkit.save(ASSETS / f"textures/entity/{NAME}_male.png", *paint(seahorse, True))
    check(seahorse)
