"""Long-snouted seahorse (Hippocampus guttulatus): model, textures and animations.

    python tools/species/long_snouted_seahorse.py            writes the four asset files

An adult of 14 cm at real size, measured as biologists do, from the snout to the gill cover, down the trunk and along
the stretched tail: 16 units to the block, so 2.24 units, of which the head is 0.47, the trunk 0.60 and the tail 1.17.
It stands upright on its loosely curled tail, whose lowest point is y = 0.

Not a fish of the usual plan. The outline of head and trunk is given in the picture coordinates of a side view, by
the lines across the body where its bony rings are. A trunk ring has seven edges and a tail ring four, as in life.
The tail is a square tube along a line given by its heading, cut into five stiff pieces.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import FinMap, cell_random, mix, noise, ramp, step

NAME = "long_snouted_seahorse"
WIDTH, HEIGHT = 512, 256
DENSITY = 170        # texels per unit
FINE_DENSITY = 230   # of fins, filaments and eyes
LENGTH = 2.24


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

TAIL = 1.17
HEADING = ((0, 0.12, 0.25, 0.42, 0.55, 0.74, 0.96, TAIL), (-6, 2, 17, 27, 19, -28, -112, -232))
JOINTS = (0.0, 0.28, 0.52, 0.74, 0.96)
PIECES = ((0.0, 0.10, 0.19, 0.28), (0.28, 0.36, 0.44, 0.52), (0.52, 0.595, 0.67, 0.74), (0.74, 0.80, 0.855, 0.91, 0.96), (0.96, 1.01, 1.06, 1.11, TAIL))
FAR_PIECES = ((0.0, 0.28), (0.28, 0.52), (0.52, 0.63, 0.74), (0.74, 0.85, 0.96), (0.96, 1.06, TAIL))
HALF = ((0, 0.14, 0.35, 0.6, 0.85, 1.05, TAIL), (0.069, 0.063, 0.056, 0.049, 0.039, 0.028, 0.014))
TAIL_RINGS = 37
CAP = 0.7                # how far a piece reaches back into the one before, in half widths

SCALE = 690              # picture points to the unit
TRUNK_END = (486, 718)   # where the tail begins, in the side view


def middle_line():
    fine = np.linspace(0, TAIL, 400)
    heading = np.radians(np.interp(fine, *HEADING))
    steps = np.stack([np.zeros(400), -np.cos(heading), np.sin(heading)], axis=1) * fine[1]
    line = np.cumsum(steps, axis=0) - steps[0]
    lowest = (line[:, 1] - np.interp(fine, *HALF)).min()
    # the knobs on its edges reach a little lower than the tail itself
    line += (0, 0.013 - lowest, (TRUNK_END[0] - 545) / SCALE)
    return fine, heading, line


FINE, COURSE, LINE = middle_line()


def side(px, py):
    """A point of the side view in space, on the plane of symmetry."""
    return np.array([0, LINE[0, 1] + (TRUNK_END[1] - py) / SCALE, (px - 545) / SCALE])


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
# Trunk and head: lines across the body, from the back to the belly, and half widths.

TRUNK = [((602, 234), (588, 342), 0.050),  # hidden in the head
         ((688, 240), (592, 362), 0.068),
         ((722, 295), (570, 376), 0.077),
         ((731, 350), (545, 397), 0.086),
         ((727, 403), (514, 425), 0.094),
         ((714, 455), (478, 462), 0.101),
         ((694, 503), (446, 500), 0.105),
         ((666, 548), (416, 540), 0.106),
         ((634, 590), (396, 582), 0.103),
         ((603, 632), (385, 626), 0.095),
         ((574, 678), (390, 668), 0.084),
         ((540, 727), (424, 706), 0.071)]
# The seven edges: two on the back, one along the middle of each side, two below, and the keel.
TRUNK_EDGES = ((0.42, 0.0), (1.0, 0.36), (0.66, 0.80), (0.0, 1.0))  # share of the half width, share of the way down
HEAD_TURN = 10           # how much further the head is bent than in the picture
HEAD_JOINT = (628, 290)

HEAD = [((306, 343), (330, 384), 0.024),
        ((322, 338), (349, 383), 0.031),
        ((362, 332), (385, 369), 0.023),
        ((401, 319), (425, 359), 0.028),
        ((418, 284), (450, 354), 0.043),
        ((446, 241), (484, 351), 0.057),
        ((500, 215), (524, 354), 0.071),
        ((562, 203), (560, 358), 0.090),
        ((610, 208), (592, 356), 0.095),
        ((648, 226), (608, 350), 0.082)]
HEAD_EDGES = ((0.40, 0.0), (0.94, 0.27), (1.0, 0.60), (0.42, 1.0))


def turned(point):
    pivot = side(*HEAD_JOINT)
    return pivot + lean(HEAD_TURN) @ (np.asarray(point) - pivot)


def crosswise(line, edges, grow=1.0):
    back, belly, width = line
    a, b = side(*back), side(*belly)
    middle = (a + b) / 2
    return np.array([middle + grow * (a + t * (b - a) - middle) + (x * width * grow, 0, 0) for x, t in edges])


def trunk_rings():
    # Every other ring stands out a little more: that gives the outline its knobs.
    return [crosswise(line, TRUNK_EDGES, 1.0 if i in (0, 11) else 1.025 if i % 2 == 0 else 0.985) for i, line in enumerate(TRUNK)]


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


def knob(mesh, foot, tip, radius, name="knob"):
    """A blunt spine of three sides."""
    foot, tip = np.asarray(foot, float), np.asarray(tip, float)
    axis = unit(tip - foot)
    a = unit(np.cross(axis, (0.3, 0.2, 1)))
    b = np.cross(axis, a)
    base = [foot + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians((90, 210, 330))]
    for i in range(3):
        patch(mesh, [base[i], base[(i + 1) % 3], tip], name, inside=foot)


# ---------------------------------------------------------------------------------------------
# Fins and filaments.

def fan(count, base, tips):
    """Rays from a straight base, (p, q) points; `tips` gives angle and length by the share of the way."""
    share = np.linspace(0, 1, count)
    foot = np.stack([base * share, np.zeros(count)], axis=1)
    angle, length = np.radians(np.interp(share, *tips[0])), np.interp(share, *tips[1])
    return np.stack([foot, foot + np.stack([np.sin(angle), np.cos(angle)], axis=1) * length[:, None]], axis=1)


FINS = {
    # 18 rays; p runs down the back, q away from it
    "dorsal": Fin(fan(18, 0.215, (((0, 0.5, 1), (-24, 6, 40)), (np.linspace(0, 1, 9), 0.140 + 0.070 * np.sin(np.pi * np.linspace(0, 1, 9))))), (0, 3, 7, 10, 14, 17), pad=0.008, embed=0.03),
    "pectoral": Fin(fan(15, 0.070, (((0, 1), (-28, 34)), ((0, 0.5, 1), (0.070, 0.098, 0.066)))), (0, 7, 14), pad=0.006, embed=0.012),
    "anal": Fin(fan(4, 0.022, (((0, 1), (-5, 22)), ((0, 1), (0.044, 0.036)))), (0, 3), pad=0.006, embed=0.012),
}


def fin(mesh, name, origin, p_axis, q_axis, outward, mirror=False):
    if name not in SEEN:
        ATLAS.ask(name, *FINS[name].size(FINE_DENSITY))
    first = name not in SEEN
    SEEN.add(name)
    LATER.append(lambda: FINS[name].add_to(mesh, origin, p_axis, q_axis, FINE_DENSITY, ATLAS.places[name], name, outward, mirror=mirror, mirrored=not first))


def card(mesh, name, origin, p_axis, q_axis, width, height, mirror=False):
    """A sheet for a tuft of filaments that stands on the middle of its lower edge."""
    p_axis, q_axis = unit(p_axis), unit(q_axis)
    if name not in SEEN:
        ATLAS.ask(name, width * FINE_DENSITY, height * FINE_DENSITY)
    first = name not in SEEN
    SEEN.add(name)
    flip = np.array([-1 if mirror else 1, 1, 1])

    def place():
        x, y = ATLAS.places[name]
        ends = [(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)]
        mesh.add([(origin + p * width * p_axis + q * height * q_axis) * flip for p, q in ends],
                 [(x + (p + 0.5) * width * FINE_DENSITY, y + (1 - q) * height * FINE_DENSITY) for p, q in ends],
                 outward=np.cross(p_axis, q_axis) * flip, island=name, attrs=[(p * width, q * height) for p, q in ends], mirrored=not first)
    LATER.append(place)


# Tufts: size of the sheet, and each filament as a line of points from its foot, with side branches.
TUFTS = {
    "tuft_crown": (0.24, 0.20, [[(-0.035, 0), (-0.055, 0.08), (-0.105, 0.165)], [(-0.075, 0.115), (-0.115, 0.125)], [(0.0, 0), (0.004, 0.10), (-0.012, 0.19)],
                                [(0.004, 0.10), (0.028, 0.155)], [(0.03, 0), (0.058, 0.075), (0.112, 0.105)], [(0.058, 0.075), (0.080, 0.135)]]),
    "tuft_brow": (0.12, 0.17, [[(0.0, 0), (0.004, 0.07), (-0.022, 0.155)], [(0.002, 0.075), (0.035, 0.125)], [(-0.012, 0.118), (-0.045, 0.135)], [(0.012, 0), (0.030, 0.050)]]),
}
MANE_AT = np.arange(1, 12)
MANE_HEIGHT = np.interp(MANE_AT, (1, 3, 6, 8, 11), (0.150, 0.155, 0.120, 0.075, 0.040))


def tail_bone(i):
    return f"tail_{i + 1}"


def mane_lines(rings, side_=1):
    """Foot and outer edge of the sheet on one edge of the back."""
    foot, tips = [], []
    for i, height in zip(MANE_AT, MANE_HEIGHT):
        ring, before, after = rings[i], rings[max(i - 1, 1)], rings[min(i + 1, 11)]
        out = unit(np.cross(after[0] - before[0], (1, 0, 0)))
        out = out if np.dot(out, ring[0] - ring[3]) > 0 else -out
        direction = unit(out + (0.45, 0, 0))
        foot.append(ring[0] - 0.012 * direction), tips.append(ring[0] + height * direction)
    return np.array(foot), np.array(tips)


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
        foot = [centre - 0.034 * normal + 1.65 * r * w for w in wheel]
        for i in range(8):
            j = (i + 1) % 8
            ends = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
            mesh.add([disc[i] * flip, disc[j] * flip, foot[j] * flip, foot[i] * flip], [(u + 1 + 4 * a, v + 1 + 8 * b) for a, b in ends],
                     inside=(centre - 0.05 * normal) * flip, island="lid", attrs=ends, mirrored=not first)
    LATER.append(place)


EYE_RADIUS = 0.034


def eye_frame():
    normal = unit((0.95, 0.20, -0.22))
    ahead = np.array([0, 0, -1.0])
    ahead = unit(ahead - normal * np.dot(normal, ahead))
    up = np.cross(normal, ahead)
    return turned(side(456, 286)) + (0.066, 0, 0), normal, ahead, up if up[1] > 0 else -up


EYE = eye_frame()


# ---------------------------------------------------------------------------------------------
# The brood pouch of a male: line of its front below trunk and tail base, seen from the side, with half widths.

POUCH = [((404, 660), (480, 668), 0.066), ((380, 718), (490, 722), 0.088), ((368, 774), (494, 776), 0.102), ((384, 836), (500, 830), 0.086), ((446, 896), (506, 880), 0.034)]


def add_pouch(mesh):
    rings = []
    for front, back, width in POUCH:
        f, b = side(*front), side(*back)
        # the last corner lies inside the tail, so that no edge stands open
        rings.append(np.array([b + ahead * (f - b) + (x * width, 0, 0) for ahead, x in ((1, 0), (0.84, 0.60), (0.32, 1.0), (-0.10, 0.52))]))
    rings = np.array(rings)
    inside = [(a[3] + b[3]) / 2 * (0, 1, 1) for a, b in zip(rings, rings[1:])]
    for k in range(3):
        strip(mesh, f"pouch_{k}", rings[:, k], rings[:, k + 1], range(5), (1 - 0.33 * k, 0.67 - 0.33 * k), inside, both=True)


# ---------------------------------------------------------------------------------------------

DORSAL_LINE = (side(620, 604) , side(528, 752))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    trunk, head = trunk_rings(), head_rings()
    body = model.bone("body", "root", side(560, 520))
    skull = model.bone("head", "body", side(*HEAD_JOINT))
    down = [t for _, t in TRUNK_EDGES]

    # The trunk ends in a step down to the tail.
    point, along, _ = tail_frame(0)
    end = (trunk[-1] - trunk[-1].mean(axis=0) * (0, 1, 1)) * (0.80, 0.72, 0.72) + point + 0.022 * along
    skin(body, "trunk", [*trunk, end], [*range(12), 11.5], down)
    foot, tips = mane_lines(trunk)
    strip(body, "mane", foot, tips, MANE_AT, (0, 1), outward=(0.8, 0, 0), both=True, density=FINE_DENSITY)
    keel = np.array([ring[3] for ring in trunk[2:12]])
    ahead = np.array([unit(ring[3] - ring[0] * (0, 1, 1)) for ring in trunk[2:12]])
    strip(body, "keel", (keel - 0.010 * ahead)[::3], (keel + 0.026 * ahead)[::3], range(2, 12)[::3], (0, 1), outward=(1, 0, 0), density=FINE_DENSITY)
    for i in (2, 4, 6, 8, 10):
        for flip in (1, -1):
            for k, size in ((1, 0.026), (2, 0.022)):
                if k == 2 and i == 2:
                    continue
                at = trunk[i][k] * (flip, 1, 1)
                out = unit((at - trunk[i].mean(axis=0) * (0, 1, 1)) * (1.4, 1, 1))
                knob(body, at - 0.008 * out, at + size * out, 0.021)

    skin(skull, "head", head, range(10), [t for _, t in HEAD_EDGES])
    mouth, flip = head[0], np.array([-1, 1, 1])
    for a, b in ((0, 1), (1, 2), (2, 3)):
        patch(skull, [mouth[a], mouth[b], mouth[b] * flip, mouth[a] * flip], "mouth", outward=(0, 0, -1))
    for right in (True, False):
        add_eye(skull, right)
    top = lambda px, py, x=0.0: turned(side(px, py)) + (x, 0, 0)
    for flip in (1, -1):
        knob(skull, top(462, 252, 0.043 * flip), top(452, 218, 0.062 * flip), 0.024)      # above the eye
        knob(skull, top(512, 346, 0.040 * flip), top(516, 372, 0.050 * flip), 0.018)      # on the cheek
    knob(skull, top(420, 288), top(400, 276), 0.018)                                       # on the nose
    # The coronet: a short column that widens to five blunt knobs.
    low, high = top(556, 212), top(562, 178)
    up = unit(high - low)
    front = np.cross((1, 0, 0), up)
    star = [np.cos(t) * front + np.sin(t) * np.array([1, 0, 0]) for t in np.radians(np.arange(5) * 72 + 180)]
    for i in range(5):
        a, b = star[i], star[(i + 1) % 5]
        patch(skull, [low + 0.044 * a, low + 0.044 * b, high + 0.036 * b, high + 0.036 * a], "knob", inside=low)
        knob(skull, high + 0.030 * a - 0.008 * up, high + 0.050 * a + 0.020 * up, 0.022)
    patch(skull, [high + 0.036 * star[i] for i in (0, 1, 2, 3)], "knob", outward=up)
    patch(skull, [high + 0.036 * star[i] for i in (3, 4, 0)], "knob", outward=up)
    for target in (skull, model.far.setdefault("head", Mesh())):
        card(target, "tuft_crown", high + 0.01 * up, -front if front[2] < 0 else front, up, *TUFTS["tuft_crown"][:2])
        if target is skull:
            card(target, "tuft_crown", high + 0.01 * up, (1, 0, 0.35), up, *TUFTS["tuft_crown"][:2])
        for mirror in (False, True):
            card(target, "tuft_brow", top(454, 226, 0.058), (-0.25, 0, 1), (0.42, 1, -0.30), *TUFTS["tuft_brow"][:2], mirror=mirror)

    # Fins.
    base = DORSAL_LINE[1] - DORSAL_LINE[0]
    p_axis = unit(base)
    q_axis = np.cross((1, 0, 0), p_axis)
    q_axis = q_axis if q_axis[2] > 0 else -q_axis
    fin(model.bone("dorsal_fin", "body", DORSAL_LINE[0] + base / 2), "dorsal", DORSAL_LINE[0], p_axis, q_axis, (1, 0, 0))
    root = side(640, 288) + (0.072, 0, 0)
    for name, mirror in (("pectoral_right", False), ("pectoral_left", True)):
        mesh = model.bone(name, "body", root * (-1 if mirror else 1, 1, 1))
        fin(mesh, "pectoral", root + (0, 0.035, 0), (0, -1, 0.08), (0.62, 0.05, 0.80), (1, 0, -0.6), mirror)
    fin(body, "anal", side(426, 696), (0, -0.95, 0.30), (0, -0.35, -0.94), (1, 0, 0))

    # The pouch hangs on a bone that only males show.
    model.bone("pouch", "body", side(470, 720))
    model.male["pouch"] = Mesh()
    add_pouch(model.male["pouch"])

    # The tail.
    for i, stations in enumerate(PIECES):
        mesh = model.bone(tail_bone(i), "body" if i == 0 else tail_bone(i - 1), tail_frame(JOINTS[i])[0])
        rings = [tail_ring(s) for s in stations]
        h = np.interp(stations[0], *HALF)
        rings.insert(0, tail_ring(stations[0], 0.62, CAP * h))
        add_tail(mesh, i, rings, (stations[0] - 0.02, *stations))
        far = model.far[tail_bone(i)] = Mesh()
        add_far_tail(far, i, stations, FAR_PIECES[i])

    # From afar.
    far = model.far["body"] = Mesh()
    kept = [1, 3, 5, 8, 11]
    add_far_skin(far, "trunk", [*trunk, end], kept)
    borrow(far, "mane", foot, tips, [0, 3, 6, 10], FINE_DENSITY, both=True, outward=(0.8, 0, 0))
    far = model.far["head"]
    add_far_skin(far, "head", head, [0, 3, 5, 7, 9])
    for right in (True, False):
        add_eye(far, right, far=True)
    knob(far, low, high + 0.03 * up, 0.05)
    ATLAS.ask("knob", 11, 12), ATLAS.ask("mouth", 11, 12)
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
        last = rings[-1]
        patch(mesh, [last[0], last[1], last[2], last[3]], "knob", inside=centre[-2])
    # small knobs stand along both edges of the back
    edge, out = rings[1:, 0], np.array([unit(r[0] - r[2]) for r in rings[1:]])
    height = 0.030 * np.interp(along[1:], (0, 0.5, TAIL), (1.0, 1.0, 0.45))[:, None]
    strip(mesh, f"spikes_{i}", edge - 0.006 * out, edge + height * out, along[1:], (0, 1), outward=(0.7, 0, 0), both=True, density=FINE_DENSITY)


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

DARK, OLIVE, OCHRE, SAND = (92, 72, 40), (142, 114, 56), (190, 146, 66), (226, 192, 122)
DOT = np.array((240, 230, 200.0))


def ground(y, z, shift, seed=3):
    """Clouds of olive brown and ochre; y and z are places on the animal, in units."""
    cloud = 0.6 * noise(z / 0.17 + 9, y / 0.17 + 4, seed) + 0.4 * noise(z / 0.07, y / 0.07, seed + 7)
    return ramp(0.47 + 1.05 * (cloud - 0.5) + shift, [0.05, 0.36, 0.66, 1.0], [DARK, OLIVE, OCHRE, SAND])


def ringed(colour, at, strength):
    """A bony ring at every whole number: a pale ridge, dark grooves between."""
    off = np.abs(at - np.round(at)) * 2
    colour = mix(colour, colour * 0.70, strength * step(0.55, 0.95, off))
    return mix(colour, colour * 1.13 + 14, strength * step(0.38, 0.10, off))


def paint_trunk(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y, z, 0.05 + 0.30 * step(0.72, 1.0, down) + 0.08 * step(0.12, 0, down) - 0.06 * step(0.2, 0.5, down) * step(0.85, 0.6, down))
    green = step(0.35, 0.65, noise(y / 0.12 + 3, z / 0.12, 19)) * step(0.35, 0.6, down) * step(0.95, 0.75, down)
    colour = mix(colour, colour * (0.90, 1.0, 0.94), 0.7 * green)
    # dark saddles on the flank, over two rings each
    saddle = step(0.42, 0.72, noise(at / 2.3 + 0.4, down * 1.6 + 2, 15)) * step(1.5, 2.5, at) * step(0.10, 0.24, down) * step(0.90, 0.72, down)
    colour = mix(colour, colour * 0.74, 0.8 * saddle)
    colour = ringed(colour, at, 0.80 - 0.30 * step(0.7, 1.0, down))
    edge = np.minimum(np.abs(v - (v.min() + v.max()) / 2 + wide / 2), np.abs(v - (v.min() + v.max()) / 2 - wide / 2))
    return mix(colour, colour * 1.12 + 10, 0.7 * step(0.020, 0.004, edge))


def paint_tail(m, name):
    s, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    belly = 1.0 if name.endswith("belly") else 0.0
    cloud = 0.6 * noise(s / 0.16, down * 1.5, 23) + 0.4 * noise(s / 0.06, down * 3, 24)
    colour = ramp(0.46 + 0.9 * (cloud - 0.5) + 0.14 * belly - 0.05 * step(0.7, 1.1, s), [0.05, 0.36, 0.66, 1.0], [DARK, OLIVE, OCHRE, SAND])
    band = step(0.60, 0.80, noise(s / 0.13 + 5, np.zeros_like(s) + 0.5, 29))
    colour = mix(colour, colour * 0.78, 0.7 * band)
    return ringed(colour, s / TAIL * TAIL_RINGS, 0.85)


def paint_head(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y, z, 0.10 + 0.10 * step(4.2, 2.6, at) + 0.16 * step(0.85, 1.0, down), 5)
    colour = mix(colour, colour * 1.10 + 12, 0.8 * step(1.4, 0.6, at))                               # lips
    centre = EYE[0]
    dy, dz = y - centre[1], z - centre[2]
    from_eye, turn = np.hypot(dy, dz), np.arctan2(dy, dz)
    colour = mix(colour, colour * 0.72, 0.8 * step(0.075, 0.045, from_eye))
    if name in ("head_0", "head_1", "head_2"):
        # the gill cover, a dark swelling with a paler rim, and the fine pale lines that radiate from the eye
        gill = turned(side(578, 292))
        cover = np.hypot((y - gill[1]) / 0.080, (z - gill[2]) / 0.072)
        colour = mix(colour, colour * 0.86, 0.55 * step(1.0, 0.70, cover))
        colour = mix(colour, colour * 1.15 + 14, 0.7 * step(0.16, 0.05, np.abs(cover - 1.08)))
        rays = np.abs(((turn / (2 * np.pi) * 14) % 1.0) - 0.5) * 2 * np.pi / 14 * from_eye
        colour = mix(colour, DOT, 0.62 * (rays < 0.0032) * (from_eye > 0.055) * (from_eye < 0.115) * (noise(from_eye * 60, turn * 3, 8) > 0.36))
    return colour


def paint_pouch(m, name):
    at, down, run, v, wide, k, y, z = (m[..., i] for i in range(8))
    colour = ground(y * 0.6, z * 0.6, 0.13 + 0.14 * step(0.6, 1.0, down), 31)
    return mix(colour, colour * 0.86, 0.8 * step(0.4, 0.1, down))


def paint_eye(m, name):
    """Golden, with fine dark lines that radiate from the round pupil."""
    a, b = m[..., 0], m[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.35, 0.6, 0.9], [(246, 212, 112), (214, 164, 66), (158, 108, 44)])
    lines = np.abs(((turn / (2 * np.pi) * 12) % 1) - 0.5) < 0.17
    colour = mix(colour, (112, 70, 32), 0.75 * lines * (radius > 0.50))
    colour = np.where((radius < 0.40)[..., None], (14, 12, 16), colour)
    colour = np.where((np.hypot(a - 0.20, b - 0.22) < 0.13)[..., None], (244, 246, 240), colour)
    return np.where((radius > 0.88)[..., None], (72, 48, 26), colour)


def paint_lid(m, name):
    turn, v = m[..., 0], m[..., 1]
    colour = ramp(v, [0, 0.25, 1], [(96, 68, 34), (186, 150, 78), (122, 92, 44)])
    return mix(colour, DOT, 0.55 * (np.abs(turn % 1 - 0.5) < 0.17) * (v > 0.25) * (v < 0.85))


def paint_fin(name, colour, alpha):
    shape = FINS[name]
    x, y = ATLAS.places[name]
    w, h = shape.size(FINE_DENSITY)
    ys, xs = np.mgrid[0:h, 0:w]
    p, q = shape.low[0] + (xs + 0.5) / FINE_DENSITY, shape.high[1] - (ys + 0.5) / FINE_DENSITY
    lie = FinMap(p, q, shape.rays)
    along = lie.along
    ray = step(0.30, 0.14, np.minimum(lie.across, 1 - lie.across))
    if name == "dorsal":
        tint = ramp(along, [0, 0.35, 0.72, 0.77, 0.87, 0.91, 1], [(178, 142, 70), (206, 182, 122), (214, 196, 146), (112, 84, 46), (100, 74, 42), (214, 194, 140), (226, 212, 166)])
        spots = (along > 0.12) & (along < 0.62) & (np.floor(along * 9) % 2 == 0)
        tint = mix(tint, tint * 0.80, 0.8 * ray)
        tint = mix(tint, (150, 114, 58), 0.55 * ray * spots)
    else:
        tint = ramp(along, [0, 0.5, 1], [(168, 132, 64), (206, 178, 112), (226, 208, 156)])
        tint = mix(tint, tint * 0.80, 0.8 * ray)
    notch = 1.0 - 0.07 * (1 - np.abs(lie.across - 0.5) * 2 < 0.5) * 0 - 0.06 * step(0.5, 0.1, np.abs(lie.across - 0.5))
    shown = lie.inside & (along < notch)
    foot = (q < 0.004) & (q > -0.05) & (p > shape.rays[0, 0, 0]) & (p < shape.rays[-1, 0, 0])
    shown |= foot
    tint[foot] = (150, 114, 56)
    box = (slice(y, y + h), slice(x, x + w))
    part, wide = paintkit.bleed(tint * shown[..., None], shown, 1)
    colour[box], alpha[box] = part, shown


def draw_line(colour, alpha, points, width, box, foot=(132, 98, 48), tip=(206, 176, 122)):
    """A filament in texels, tapering, dark at its foot and pale at its tip."""
    x0, y0, x1, y1 = box
    ys, xs = np.mgrid[y0:y1, x0:x1]
    distance, t = paintkit.polyline_distance(xs + 0.5, ys + 0.5, points)
    hit = distance < np.interp(t, (0, 0.3, 1), (width, 0.8 * width, 0.62))
    tint = ramp(t, [0, 1], [foot, tip])
    banded = (np.floor(t * 9) % 2 == 0) & (t > 0.25)
    tint = mix(tint, tint * 1.14 + 12, 0.8 * banded)
    colour[y0:y1, x0:x1][hit] = tint[hit]
    alpha[y0:y1, x0:x1] |= hit


def paint_tuft(name, colour, alpha):
    width, height, lines = TUFTS[name]
    x, y = ATLAS.places[name]
    box = (x, y, x + int(width * FINE_DENSITY), y + int(height * FINE_DENSITY))
    for line in lines:
        points = [(x + (p + width / 2) * FINE_DENSITY, y + (height - q) * FINE_DENSITY) for p, q in line]
        draw_line(colour, alpha, points, 2.6 if line[0][1] == 0 else 1.1, box, foot=(146, 110, 54) if line[0][1] == 0 else (170, 134, 78))


def paint_edge(model, name, colour, alpha):
    """Knobs on the edge of a sheet, and on the mane's a filament on most of them."""
    mask, m = paintkit.bake(model.faces(), name, WIDTH, HEIGHT)
    at, across, run, v, wide = (m[..., i] for i in range(5))
    up = across * wide  # height above the foot of the sheet, in units
    x, y = ATLAS.places[name]
    box = (x, y, min(WIDTH, x + ATLAS.boxes[name][0] - 4), min(HEIGHT, y + ATLAS.boxes[name][1] - 4))
    if name.startswith("spikes"):
        ring = at / TAIL * TAIL_RINGS
        size = np.where(np.round(ring) % 2 == 0, 0.95, 0.60) * wide
        off = np.abs(ring - np.round(ring)) * 2
        shown = mask & (up < np.maximum(0.007, size * (1 - 1.15 * off)))
    else:
        big = np.round(at) % 2 == 0
        size = np.where(big, 0.040, 0.026)
        off = np.abs(at - np.round(at)) * 2
        shown = mask & (up < np.maximum(0.013, 0.012 + size * (1 - 1.5 * off) ** 1.0))
    tint = ramp(up / 0.045, [0, 0.4, 1], [(146, 112, 52), (178, 142, 74), (222, 194, 134)])
    colour[shown], alpha[shown] = tint[shown], True
    if name != "mane":
        return
    centre = (box[1] + box[3]) / 2
    for i, height in zip(MANE_AT, MANE_HEIGHT):
        where = mask & (np.abs(at - i) < 0.06)
        if not where.any() or i > 9:
            continue
        u = np.nonzero(where)[1].mean() + (0.8 if i == 1 else 0)
        reach = height * FINE_DENSITY * (0.98 if i % 2 == 0 else 0.72)
        low = centre - (height + 0.012) / 2 * FINE_DENSITY + 2  # the foot of the sheet is on top
        bend = (cell_random(i, 3, 5) - 0.35) * 12
        line = [(u, low), (u + 0.25 * bend, low + 0.55 * reach), (u + bend, low + 0.95 * reach)]
        draw_line(colour, alpha, line, 2.2, box)
        if i % 2 == 0 and height > 0.09:
            draw_line(colour, alpha, [line[1], (u - 0.5 * bend - 4, low + 0.85 * reach)], 1.1, box, foot=(170, 134, 78))


def scatter(colour, mask, m, name, seed):
    """Small white dots, set on whole texels and clear of the edges of the strip; some are drawn out into lines."""
    ys, xs = np.nonzero(mask)
    chance = np.random.default_rng(seed)
    taken = np.zeros_like(mask)
    head, tail = name.startswith("head"), name.startswith("tail")
    inner = ~paintkit.grow(~mask, 1 if head else 2)
    apart = 4 if head else 4 if tail else 5
    order = chance.permutation(len(ys))
    for n in order[:int(len(order) * 0.22)]:
        y, x = ys[n], xs[n]
        if not inner[y, x] or taken[max(0, y - apart):y + apart + 1, max(0, x - apart):x + apart + 1].any():
            continue
        roll = chance.random()
        down = m[y, x, 1]
        if name.startswith("trunk") and down > 0.8 and roll < 0.45:
            continue
        # crosswise dashes on the rings of the flank, else a dot of one, or of two by two texels
        if name in ("trunk_0", "trunk_1") and roll > 0.80:
            spots, strength = [(k, k // 3) for k in range(5)], 0.62
        elif head and roll > 0.82:
            spots, strength = [(k // 2, k) for k in range(4)], 0.62
        elif roll > 0.42:
            spots, strength = [(0, 0), (0, 1), (1, 0), (1, 1)], 0.74
        else:
            spots, strength = [(0, 0), (1, 0)], 0.60
        for dy, dx in spots:
            if mask[min(y + dy, HEIGHT - 1), min(x + dx, WIDTH - 1)]:
                colour[y + dy, x + dx] = colour[y + dy, x + dx] * (1 - strength) + DOT * strength
        taken[y, x] = True


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces() + model.male["pouch"].faces
    for index, name in enumerate(sorted(ATLAS.places)):
        painter = next((p for start, p in (("trunk", paint_trunk), ("tail", paint_tail), ("head", paint_head), ("pouch", paint_pouch), ("eye", paint_eye), ("lid", paint_lid)) if name.startswith(start)), None)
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
    x, y = ATLAS.places["knob"]
    colour[y:y + 12, x:x + 11], alpha[y:y + 12, x:x + 11] = ramp(np.linspace(0, 1, 12), [0, 0.35, 1], [(226, 200, 142), (190, 154, 84), (142, 108, 50)])[:, None], True
    x, y = ATLAS.places["mouth"]
    colour[y:y + 12, x:x + 11], alpha[y:y + 12, x:x + 11] = (104, 72, 44), True
    for name in FINS:
        paint_fin(name, colour, alpha)
    for name in TUFTS:
        paint_tuft(name, colour, alpha)
    for name in ("mane", "keel", *[f"spikes_{i}" for i in range(5)]):
        paint_edge(model, name, colour, alpha)
    if male:
        colour = np.clip(colour * (1.10, 1.07, 0.98) + (4, 3, 0), 0, 255)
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
    idle.track("body", "position", lambda phase: (0, 0.022 * sine(phase, 1, 40), 0))
    idle.rotate("head", lambda phase: (-1.5 + 2.0 * sine(phase, 1, 130), 2.0 * sine(phase, 1, 20), 0))
    tail(idle, (0, -2, -5, -14, -24), (1.2, 1.6, 2.2, 3.5, 5.0))
    flutter(idle, 5, 15, 20)
    finish("idle", idle)

    # Under way: upright, leaning a little ahead, the tail trailing half uncurled.
    swim = animkit.Clip(2.0, 40)
    swim.rotate("body", lambda phase: (17 + 1.2 * sine(phase), 0, 1.0 * sine(phase, 1, 90)))
    swim.track("body", "position", lambda phase: (0, 0.018 * sine(phase, 1, 60), 0))
    swim.rotate("head", lambda phase: (-9 + 1.2 * sine(phase, 1, 150), 0, 0))
    tail(swim, (9, 7, 14, 24, 22), (1.2, 1.8, 2.4, 3.2, 4.0))
    flutter(swim, 10, 17, 20)
    finish("swim", swim)

    # Fleeing: laid forwards, the tail stretched behind.
    dart = animkit.Clip(1.0, 20)
    dart.rotate("body", lambda phase: (45 + 1.5 * sine(phase, 2), 0, 1.5 * sine(phase, 1)))
    dart.rotate("head", lambda phase: (-33 + 1.0 * sine(phase, 2, 120), 0, 0))
    tail(dart, (12, -8, 24, 52, 50), (2.0, 2.6, 3.2, 4.0, 5.0), cycles=2, lag=50)
    flutter(dart, 10, 24, 26)
    finish("dart", dart)

    finish("hold", holding(flutter))

    # Out of the water it lies on its side; the tail curls and uncurls.
    flop = animkit.Clip(2.4, 48)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.hold("root", "position", (-0.75, 0.134, 0))
    flop.rotate("body", lambda phase: (3 * sine(phase), 0, 0))
    flop.rotate("head", lambda phase: (4 * sine(phase, 1, 100), 0, 0))
    curl = lambda phase, late: 0.5 + 0.5 * sine(phase, 1, late)
    for i, (droop, bend, size) in enumerate(((-5, 2, 5), (-2, 3, -10), (0, 4, -16), (2, 6, -26), (2, 8, -40))):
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
    twist, bend = (12, 34, 64, 98, 98), (-5, -24, -38, -46, -92)
    joints = [tail_frame(s)[0] for s in JOINTS]
    pivot = side(560, 520)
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
    print(f"{len(seahorse.faces())} faces and {pouch} of the pouch, {seahorse.far_faces()} from afar; {ATLAS.used} rows of the texture used")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", seahorse.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(seahorse, False))
    paintkit.save(ASSETS / f"textures/entity/{NAME}_male.png", *paint(seahorse, True))
    check(seahorse)
