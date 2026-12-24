"""Peacock mantis shrimp (Odontodactylus scyllarus): model, two textures and animations.

    python tools/species/peacock_mantis_shrimp.py            writes the four asset files
    python tools/species/peacock_mantis_shrimp.py --layout   writes textures that show the layout instead

A grown one, 14 cm from the front of the eyes to the end of the tail fan at real size, 16 units to the block, so 2.24 units.
It stands on the ground, y = 0, on its three pairs of walking legs, with the head end raised as it carries it over the sand.

All measures below are shares of this length: x to the side, y up, and s from the eyes backwards; `place` turns them into units
of the model. What belongs to the head end is given as if the animal were stretched out level, and `raised` lifts it. Parts that
come in pairs are given for the right side. The texture lays itself out: every part is an island, and `pack` finds its place.

The sexes have the same shape. Females are olive to brown, males emerald green.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "peacock_mantis_shrimp"
WIDTH, HEIGHT = 256, 256
SIZE = 2.24
DENSITY = 282           # texels to the length of the animal
TEXEL = 1 / DENSITY
SIDES = (("left", -1), ("right", 1))
STRETCH, FRONT = 1.0500, 0.0591      # bring the raised animal to its length, and the front of its eyes to s = 0


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def place(p):
    x, y, s = p
    return SIZE * np.array([STRETCH * x, STRETCH * y, STRETCH * (s - FRONT) - 0.5])


RAISE = 16              # degrees
NECK = np.array([0, 0.180, 0.325])


def raised(p):
    return NECK + about((1, 0, 0), RAISE) @ (np.asarray(p, float) - NECK)


def flip(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def put(mesh, points, flat, island, side=1, inside=None, outward=None, attrs=None, copy=False):
    """One face. `flat` is its place in the island in texels, `copy` a further user of texels that are painted for another."""
    mesh.add([place(flip(p, side)) for p in points], flat, inside=None if inside is None else place(flip(inside, side)),
             outward=None if outward is None else flip(outward, side), island=island, attrs=attrs, mirrored=copy or side < 0)


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section, from the middle of the back over the shoulder and the flank to the lower edge.

#           s      top    bottom  half width
CARAPACE = [(0.090, 0.236, 0.196, 0.040), (0.185, 0.254, 0.172, 0.073), (0.332, 0.258, 0.140, 0.102)]
#           s of the front and the hind edge, top, bottom, half width at the hind edge
RINGS = {"body": [(0.325, 0.356, 0.250, 0.124, 0.083), (0.356, 0.387, 0.251, 0.122, 0.086), (0.387, 0.420, 0.253, 0.120, 0.091)],
         "tail_1": [(0.420, 0.491, 0.256, 0.118, 0.098), (0.491, 0.562, 0.255, 0.117, 0.101)],
         "tail_2": [(0.562, 0.633, 0.249, 0.116, 0.101), (0.633, 0.704, 0.238, 0.114, 0.099)],
         "tail_3": [(0.704, 0.775, 0.222, 0.110, 0.094), (0.775, 0.838, 0.202, 0.106, 0.083)]}
PIVOTS = {"body": (0, 0.180, 0.390), "head": tuple(NECK), "tail_1": (0, 0.185, 0.424), "tail_2": (0, 0.183, 0.565), "tail_3": (0, 0.176, 0.707), "tail_fan": (0, 0.158, 0.832)}
JOINT = {"tail_1": 0.026, "tail_2": 0.026, "tail_3": 0.026, "body": 0.030}     # how deep a piece reaches into the one before it


def ring(s, top, bottom, half, shell=False):
    high = top - bottom
    if shell:   # the carapace: a flat middle plate, and on either side one that slopes down
        return [(0, top, s), (0.56 * half, top - 0.07 * high, s), (0.93 * half, top - 0.52 * high, s), (half, bottom, s)]
    return [(0, top, s), (0.52 * half, top - 0.07 * high, s), (0.83 * half, top - 0.28 * high, s), (0.98 * half, top - 0.60 * high, s), (0.98 * half, bottom, s)]


def round_the(points):
    """How far each point of a ring is from the middle of the back, along the skin."""
    points = np.array(points)
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])


def add_skin(mesh, front, back, island, pose=lambda p: p, far=False, belly=True):
    """A stretch of skin between two rings, with its underside."""
    last = len(front) - 1
    picked = (0, 2, last) if far else range(last + 1)
    arcs = round_the(front), round_the(back)
    middle = pose((0, (front[0][1] + back[0][1] + front[-1][1] + back[-1][1]) / 4, (front[0][2] + back[0][2]) / 2))
    for k, m in zip(picked, picked[1:]):
        corners = [(0, k), (1, k), (1, m), (0, m)]
        points = [(front, back)[i][j] for i, j in corners]
        flat = [(p[2] * DENSITY, arcs[i][j] * DENSITY) for p, (i, j) in zip(points, corners)]
        attrs = [(p[2], arcs[i][j] / arcs[i][-1], p[0], j) for p, (i, j) in zip(points, corners)]
        for side in (1, -1):
            put(mesh, [pose(p) for p in points], flat, island, side, inside=middle, attrs=attrs, copy=far)
    if belly:
        add_underside(mesh, front[-1], back[-1], island, middle, pose, far)


def add_underside(mesh, front, back, island, middle, pose, copy):
    (x0, y0, s0), (x1, y1, s1) = front, back
    corners = [(x0, y0, s0), (x1, y1, s1), (-x1, y1, s1), (-x0, y0, s0)]
    put(mesh, [pose(p) for p in corners], [(s * DENSITY, x * DENSITY) for x, _, s in corners], f"{island}_belly", inside=middle,
        attrs=[(s, x) for x, _, s in corners], copy=copy)


def tail_rings(bone):
    """The rings of the body: each widens to its hind edge, under which the next one begins."""
    before = None
    result = []
    for name, stretch in RINGS.items():
        for number, (s0, s1, top, bottom, half) in enumerate(stretch):
            if before is None:
                before = (top - 0.004, bottom, half)
            tuck = JOINT[name] if number == 0 else 0.012
            # at a joint it lies deeper, so that it stays inside when the tail is snapped under
            sink, share = (0.020, 0.865) if number == 0 else (0.012, 0.93)
            front = ring(s0 - tuck, before[0] - sink, before[1] + 0.006, before[2] * share)
            result.append((name, front, ring(s1, top, bottom, half)))
            before = (top, bottom, half)
    return [(front, back) for name, front, back in result if name == bone]


def add_body(model):
    head, head_far = model.mesh("head"), model.far["head"]
    shell = [ring(*station, shell=True) for station in CARAPACE]
    for a, b in zip(shell, shell[1:]):
        add_skin(head, a, b, "carapace", raised)
    add_skin(head_far, shell[0], shell[-1], "carapace", raised, far=True)
    # its front, and the small plate that covers the root of the eyes
    a = shell[0]
    face = [a[1], a[3], flip(a[3], -1), flip(a[1], -1)]
    for mesh, copy in ((head, False), (head_far, True)):
        put(mesh, [raised(p) for p in face], [(x * DENSITY, -y * DENSITY) for x, y, _ in face], "face", outward=(0, 0, -1), attrs=[(x, y) for x, y, _ in face], copy=copy)
    plate = [(0.026, 0.240, 0.096), (-0.026, 0.240, 0.096), (-0.013, 0.243, 0.062), (0.013, 0.243, 0.062)]
    put(head, [raised(p) for p in plate], [(x * DENSITY, s * DENSITY) for x, _, s in plate], "plate", outward=(0, 1, 0), attrs=[(x, s) for x, _, s in plate])
    for bone in RINGS:
        pieces = tail_rings(bone)
        for front, back in pieces:
            add_skin(model.mesh(bone), front, back, "tail", belly=False)
        first, last = pieces[0][0], pieces[-1][1]     # the rings of a bone share one underside
        add_underside(model.mesh(bone), first[-1], last[-1], "tail", place((0, 0.19, (first[0][2] + last[0][2]) / 2)), lambda p: p, False)
        add_skin(model.far[bone], pieces[0][0], pieces[-1][1], "tail", far=True)


# ---------------------------------------------------------------------------------------------
# Tubes and leaves

class Tube:
    """A limb or a knob: rings of `count` corners along a path. Around it the texture runs from the top (0) over the outer
    side (a quarter) and the lower one (half) back to the top (1)."""

    def __init__(self, name, path, radii, count, up=(0, 1, 0), cap=False, start=0.0, turn=0.0):
        self.name, self.count, self.cap = name, count, cap
        self.path = [np.asarray(p, float) for p in path]
        self.radii, self.turn = radii, turn
        self.up = np.asarray(up, float)
        self.at = [start]
        for a, b in zip(self.path, self.path[1:]):
            self.at.append(self.at[-1] + np.linalg.norm(b - a))
        self.rows = max(3, round(DENSITY * max(2 * np.pi * np.hypot(a, b) / np.sqrt(2) for a, b in radii)))

    def edge(self, i, share):
        along = unit(self.path[min(i + 1, len(self.path) - 1)] - self.path[max(i - 1, 0)])
        up = unit(self.up - along * np.dot(self.up, along))
        out = np.cross(along, up)
        if out[0] < 0:
            out = -out
        angle = 2 * np.pi * share
        across, high = self.radii[i]
        return self.path[i] + across * np.sin(angle) * out + high * np.cos(angle) * up

    def add_to(self, mesh, side=1, count=None, picked=None, copy=False, cap=None):
        count = count or self.count
        picked = picked or range(len(self.path))
        shares = [(k + self.turn) / count for k in range(count + 1)]
        cap = self.cap if cap is None else cap
        for i, j in zip(picked, picked[1:]):
            middle = (self.path[i] + self.path[j]) / 2
            for a, b in zip(shares, shares[1:]):
                corners = [(i, a), (j, a), (j, b), (i, b)]
                points = [self.edge(r, q) for r, q in corners]
                put(mesh, points, [(self.at[r] * DENSITY, q * self.rows) for r, q in corners], self.name, side, inside=middle,
                    attrs=[(self.at[r], q, *p) for (r, q), p in zip(corners, points)], copy=copy)
        if cap:
            i = picked[-1]
            outward = self.path[i] - self.path[picked[-2]]
            rim = [self.edge(i, q) for q in shares[:-1]]
            along = unit(outward)
            right = unit(np.cross(along, self.up))
            over = np.cross(right, along)
            for piece in ([rim] if count < 5 else [rim[:4], [*rim[3:], rim[0]]]):
                put(mesh, piece, [((p - self.path[i]) @ right * DENSITY, -((p - self.path[i]) @ over) * DENSITY) for p in piece], f"{self.name}_cap", side,
                    outward=outward, attrs=[(self.at[i], 0.25, *p) for p in piece], copy=copy)
        return self

    def sheet(self, mesh, side=1, wide=1.0, turn=0.0, picked=None):
        """All that is left of it from afar: one strip that shows its outer half."""
        picked = picked or (0, len(self.path) - 1)
        for i, j in zip(picked, picked[1:]):
            points = [self.path[r] + wide * (self.edge(r, q) - self.path[r]) for r, q in ((i, turn), (j, turn), (j, turn + 0.5), (i, turn + 0.5))]
            put(mesh, points, [(self.at[r] * DENSITY, q * self.rows) for r, q in ((i, 0.05), (j, 0.05), (j, 0.5), (i, 0.5))], self.name, side, outward=(1, 0.3, 0), copy=True)


def add_leaf(mesh, name, foot, along, across, length, low, high, fold=0.0, side=1, copy=False, outward=(0, 1, 0), lift=0.0):
    """A sheet from `foot`, `length` long, from `low` to `high` across, whose outline the texture cuts out. With `fold` its
    midrib stands higher than its edges."""
    foot, along = np.asarray(foot, float), unit(along)
    across = np.asarray(across, float)
    across = unit(across - along * np.dot(across, along))
    normal = np.cross(along, across)
    normal = normal if np.dot(normal, outward) > 0 else -normal
    for a, b in (((low, 0), (0, high)) if fold else ((low, high),)):
        corners = [(0, a), (length, a), (length, b), (0, b)]
        points = [foot + p * along + q * across + (lift + (fold if q == 0 else 0)) * normal for p, q in corners]
        put(mesh, points, [(p * DENSITY, -q * DENSITY) for p, q in corners], name, side, outward=outward, attrs=corners, copy=copy)


def add_thread(mesh, name, points, widths, side, lean=25, start=0.0, copy=False):
    """A strip along points with a fixed number of rows, so that it never gets thinner than a texel. It leans, so that it shows
    from the side and from above."""
    points = [np.array(p, float) for p in points]
    at, edges = [start], []
    for a, b in zip(points, points[1:]):
        at.append(at[-1] + np.linalg.norm(b - a))
    for i, (p, width) in enumerate(zip(points, widths)):
        along = unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
        across = about(along, lean) @ unit(np.array([0, 1.0, 0.01]) - along * np.dot(along, (0, 1.0, 0.01)))
        edges.append((p + 0.5 * width * across, p - 0.5 * width * across))
    for i in range(len(points) - 1):
        flat = [(at[i], 0), (at[i + 1], 0), (at[i + 1], 1), (at[i], 1)]
        put(mesh, [edges[i][0], edges[i + 1][0], edges[i + 1][1], edges[i][1]], [(a * DENSITY, 2 * b) for a, b in flat], name, side, outward=(0, 1, 0.01), attrs=flat, copy=copy)
    return at[-1]


# ---------------------------------------------------------------------------------------------
# Head end, in the level position

EYE_ROOT, EYE_WAY = np.array([0.011, 0.224, 0.074]), unit((0.52, 0.80, -0.42))
STALK = Tube("stalk", [raised(EYE_ROOT + a * EYE_WAY) for a in (-0.004, 0.032)], [(0.0130, 0.0130), (0.0215, 0.0215)], 4, up=(0, 0, -1))
EYE = Tube("eye", [raised(EYE_ROOT + a * EYE_WAY) for a in (0.025, 0.042, 0.060, 0.076)], [(0.0205, 0.0205), (0.0280, 0.0280), (0.0265, 0.0265), (0.0140, 0.0140)], 6, up=(0, 0, -1), cap=True)
BROW = Tube("brow", [raised(p) for p in ((0, 0.215, 0.105), (0, 0.216, 0.055))], [(0.026, 0.022), (0.017, 0.016)], 4, cap=True, turn=0.5)
FEELER = Tube("feeler", [raised(p) for p in ((0.014, 0.206, 0.070), (0.052, 0.214, 0.040), (0.098, 0.232, 0.012))], [(0.0095, 0.0095), (0.0080, 0.0080), (0.0055, 0.0055)], 3)
WHIPS = [[(0.096, 0.233, 0.013), (0.150, 0.262, -0.022), (0.218, 0.284, -0.045)], [(0.096, 0.231, 0.013), (0.145, 0.236, -0.030), (0.200, 0.226, -0.078)],
         [(0.096, 0.232, 0.013), (0.148, 0.246, -0.004)]]
SHOULDER = Tube("shoulder", [raised(p) for p in ((0.026, 0.196, 0.100), (0.062, 0.196, 0.088))], [(0.018, 0.016), (0.0135, 0.012)], 3)
FEELER_2 = [raised(p) for p in ((0.058, 0.190, 0.082), (0.088, 0.136, 0.038), (0.088, 0.036, 0.040))]
PADDLE = {"foot": raised((0.058, 0.200, 0.088)), "along": (0.80, -0.36, 0.56), "across": (0.10, 0.90, 0.42), "length": 0.172, "low": -0.043, "high": 0.034}

# The raptorial claw: the arm runs forwards under the carapace, the hand is folded back beneath it, and at its end is the club.
ARM = Tube("arm", [raised(p) for p in ((0.060, 0.148, 0.342), (0.068, 0.146, 0.215), (0.046, 0.155, 0.098), (0.040, 0.149, 0.074))],
           [(0.013, 0.020), (0.026, 0.034), (0.020, 0.025), (0, 0)], 5)
WRIST = raised((0.043, 0.136, 0.092))
HAND = Tube("hand", [raised(p) for p in ((0.043, 0.141, 0.086), (0.047, 0.119, 0.120), (0.058, 0.103, 0.226))], [(0.013, 0.012), (0.0165, 0.0170), (0.0140, 0.0145)], 4, turn=0.5)
CLUB = Tube("club", [raised(p) for p in ((0.057, 0.104, 0.208), (0.059, 0.096, 0.236), (0.058, 0.099, 0.262))], [(0.013, 0.013), (0.0225, 0.0245), (0.012, 0.013)], 5, cap=True)
SPIKE = [raised(p) for p in ((0.052, 0.084, 0.226), (0.046, 0.096, 0.125))]

# Three of the small jaw legs on each side: an arm that hangs down, and a round hand folded back from its end.
JAW_LEGS = [((0.020, 0.165, 0.130), (0.030, 0.098, 0.092), (0.024, 0.062, 0.122)), ((0.030, 0.160, 0.165), (0.043, 0.086, 0.132), (0.035, 0.046, 0.164)),
            ((0.034, 0.155, 0.205), (0.040, 0.074, 0.180), (0.032, 0.036, 0.214))]


def jaw_leg(number):
    a, b, c = (raised(p) for p in JAW_LEGS[number])
    back = b - 0.006 * unit(c - b)
    return (Tube("jaw_arm", [a, b], [(0.0080, 0.0085), (0.0085, 0.0090)], 3, up=(0, 0, -1)),
            Tube("jaw_hand", [back, 0.45 * b + 0.55 * c, c], [(0.0080, 0.0085), (0.0115, 0.0145), (0.003, 0.003)], 3, up=(0, 0, 1)))


def add_head(model):
    head, head_far = model.mesh("head"), model.far["head"]
    BROW.add_to(head)
    BROW.add_to(head_far, copy=True, cap=False)
    for word, side in SIDES:
        eye = model.bone(f"eye_{word}", "head", place(flip(raised(EYE_ROOT), side)))
        eye_far = model.far[f"eye_{word}"] = Mesh()
        STALK.add_to(eye, side)
        EYE.add_to(eye, side)
        EYE.add_to(eye_far, side, count=4, picked=(0, 2), copy=True)
        STALK.sheet(eye_far, side)
        small = model.bone(f"antennules_{word}", "head", place(flip(FEELER.path[0], side)))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        FEELER.add_to(small, side)
        FEELER.sheet(small_far, side, 1.1)
        for i, points in enumerate(WHIPS):
            points = [raised(p) for p in points]
            add_thread(small, "whip", points, (0.0075, 0.0070, 0.0060), side, copy=i > 0)
            if i < 2:
                add_thread(small_far, "whip", [points[0], points[-1]], (0.0095, 0.0085), side, copy=True)
        scale = model.bone(f"antenna_{word}", "head", place(flip(SHOULDER.path[0], side)))
        scale_far = model.far[f"antenna_{word}"] = Mesh()
        SHOULDER.add_to(scale, side)
        end = add_thread(scale, "feeler_2", FEELER_2, (0.0095, 0.0080, 0.0060), side, lean=50)
        add_thread(scale_far, "feeler_2", FEELER_2, (0.0105, 0.0095, 0.0085), side, lean=50, copy=True)
        # lit from behind it shines green, lit from above orange: two sheets back to back
        add_leaf(scale, "paddle_front", **PADDLE, fold=0.010, side=side, outward=(0.1, -0.3, -1))
        add_leaf(scale, "paddle_back", **PADDLE, fold=-0.006, side=side, outward=(-0.1, 0.3, 1))
        add_leaf(scale_far, "paddle_front", **PADDLE, side=side, outward=(0.1, -0.3, -1), copy=True)
        arm = model.bone(f"claw_{word}", "head", place(flip(ARM.path[0], side)))
        hand = model.bone(f"claw_{word}_hand", f"claw_{word}", place(flip(WRIST, side)))
        arm_far, hand_far = model.far[f"claw_{word}"], model.far[f"claw_{word}_hand"] = Mesh(), Mesh()
        ARM.add_to(arm, side)
        HAND.add_to(hand, side)
        CLUB.add_to(hand, side)
        add_thread(hand, "spike", SPIKE, (0.016, 0.004), side, lean=50)
        ARM.add_to(arm_far, side, count=3, picked=(0, 1, 3), copy=True, cap=False)
        HAND.sheet(hand_far, side, 1.2, picked=(1, 2))
        CLUB.sheet(hand_far, side, 1.6, picked=(0, 1, 2))
        jaws = model.bone(f"maxillipeds_{word}", "head", place(flip(raised((0.028, 0.160, 0.165)), side)))
        jaws_far = model.far[f"maxillipeds_{word}"] = Mesh()
        for number in range(3):
            upper, lower = jaw_leg(number)
            upper.add_to(jaws, side, copy=number != 1)
            lower.add_to(jaws, side, copy=number != 1)
            if number != 1:
                upper.sheet(jaws_far, side, 1.2)
                lower.sheet(jaws_far, side, 1.3)


# ---------------------------------------------------------------------------------------------
# Legs

#        hip                    knee                   foot
LEGS = {1: ((0.046, 0.140, 0.342), (0.098, 0.126, 0.326), (0.128, 0.000, 0.286)),
        2: ((0.049, 0.139, 0.372), (0.106, 0.126, 0.374), (0.142, 0.000, 0.378)),
        3: ((0.052, 0.138, 0.403), (0.102, 0.126, 0.422), (0.132, 0.000, 0.472))}


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.points = [np.array(p) for p in LEGS[number]]
        self.hip, self.knee, self.foot = (place(flip(p, side)) for p in self.points)
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How thigh and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = min(np.linalg.norm(way), 0.999 * (self.thigh + self.shin))
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        return self.turned(knee, far * e - knee, n)

    def turned(self, thigh, shin, hinge):
        return frame(thigh, hinge) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, hinge) @ frame(self.foot - self.knee, self.hinge).T

    def point(self, thigh, shin):
        """The same when both pieces point in these directions, given for the right side."""
        thigh, shin = flip(thigh, self.side), flip(shin, self.side)
        return self.turned(thigh, shin, np.cross(thigh, shin))

    def add_to(self, model):
        hip, knee, foot = self.points
        upper = Tube("leg_upper", [hip - 0.012 * unit(knee - hip), knee + 0.003 * unit(knee - hip)], [(0.0105, 0.0125), (0.0075, 0.0085)], 3)
        lower = Tube("leg_lower", [knee, 0.45 * knee + 0.55 * foot, foot], [(0.0090, 0.0090), (0.0070, 0.0070), (0.0035, 0.0035)], 3, up=(1, 0.3, 0))
        top, low = model.bone(self.name, "body", self.hip), model.bone(f"{self.name}_lower", self.name, self.knee)
        top_far, low_far = model.far[self.name], model.far[f"{self.name}_lower"] = Mesh(), Mesh()
        upper.add_to(top, self.side, copy=self.number != 1)
        lower.add_to(low, self.side, copy=self.number != 1, picked=(0, 2))
        upper.sheet(top_far, self.side)
        points = [knee, foot]
        wide = np.array([0, 0.25, 1.0])
        put(low_far, [points[0] - 0.007 * wide, points[1] - 0.004 * wide, points[1] + 0.004 * wide, points[0] + 0.007 * wide],
            [(p * DENSITY, q * lower.rows) for p, q in ((0, 0.05), (lower.at[-1], 0.05), (lower.at[-1], 0.5), (0, 0.5))], "leg_lower", self.side, outward=(1, 0, 0), copy=True)


#              bone      s      y
PLEOPODS = {1: ("tail_1", 0.452, 0.122), 2: ("tail_1", 0.522, 0.121), 3: ("tail_2", 0.594, 0.119), 4: ("tail_2", 0.665, 0.117), 5: ("tail_3", 0.735, 0.113)}


def add_pleopods(model):
    for number, (bone, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", bone, place((0, y, s)))
        far = model.far[f"pleopods_{number}"] = Mesh()
        for _, side in SIDES:
            shape = {"foot": (0.070, y + 0.004, s), "along": (0.16, -1.0, 0.42), "across": (-0.10, 0.35, 1.0), "length": 0.094, "low": -0.036, "high": 0.040}
            add_leaf(mesh, "pleopod", **shape, fold=0.007, side=side, outward=(1, 0, 0), copy=number > 1)
            add_leaf(far, "pleopod", **shape, side=side, outward=(1, 0, 0), copy=True)


STEM = Tube("fan_stem", [(0.046, 0.146, 0.806), (0.090, 0.128, 0.872)], [(0.018, 0.016), (0.022, 0.014)], 4, turn=0.5)
BLADE = 1.4     # how much larger the paddles are than the measures in `paint_blade`
BLADES = {"blade_inner": {"foot": (0.064, 0.136, 0.840), "along": (0.26, -0.66, 0.74), "across": (1.0, -0.50, 0), "length": 0.150 * BLADE, "low": -0.032 * BLADE, "high": 0.034 * BLADE},
          "blade_outer": {"foot": (0.084, 0.142, 0.8488), "along": (0.60, -0.64, 0.72), "across": (1.0, -0.62, 0), "length": 0.168 * BLADE, "low": -0.037 * BLADE, "high": 0.039 * BLADE}}
#                 s      height of the middle, the shoulder and the edge; half width
TELSON = [(0.822, (0.197, 0.186, 0.116), 0.080), (0.892, (0.190, 0.178, 0.116), 0.083), (0.958, (0.146, 0.142, 0.122), 0.066)]


def add_tail_fan(model):
    fan, far = model.mesh("tail_fan"), model.far["tail_fan"]

    def telson(mesh, stations, picked, copy):
        for (s0, y0, h0), (s1, y1, h1) in zip(stations, stations[1:]):
            for a, b in zip(picked, picked[1:]):
                corners = [(s0, a, y0, h0), (s1, a, y1, h1), (s1, b, y1, h1), (s0, b, y0, h0)]
                shares = (0, 0.66, 1)
                points = [(shares[k] * h, y[k], s) for s, k, y, h in corners]
                for side in (1, -1):
                    put(mesh, points, [(s * DENSITY, x * DENSITY) for x, _, s in points], "telson", side, outward=(0.3, 1, 0), attrs=[(s, x) for x, _, s in points], copy=copy)
        for (s0, y0, h0), (s1, y1, h1) in zip(stations, stations[1:]):      # below it is closed as far as the teeth
            s1 = min(s1, 0.936)
            corners = [(h0, y0[2], s0), (h1, y1[2], s1), (-h1, y1[2], s1), (-h0, y0[2], s0)]
            put(mesh, corners, [(s * DENSITY, x * DENSITY) for x, _, s in corners], "telson_belly", outward=(0, -1, 0), attrs=[(s, x) for x, _, s in corners], copy=copy)
    telson(fan, TELSON, (0, 1, 2), False)
    telson(far, TELSON[::2], (0, 2), True)
    for _, side in SIDES:
        STEM.add_to(fan, side)
        for name, blade in BLADES.items():
            add_leaf(fan, name, **blade, fold=0.006, side=side)
            add_leaf(far, name, **blade, side=side, copy=True)


def pack(model):
    """Gives every island its place on the texture: the tallest first, in rows."""
    boxes = {}
    faces = [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]
    for face in faces:
        uvs = np.array(face.uvs)
        low, high = boxes.get(face.island, (uvs.min(axis=0), uvs.max(axis=0)))
        boxes[face.island] = np.minimum(low, uvs.min(axis=0)), np.maximum(high, uvs.max(axis=0))
    corner, x, y, tall = {}, 1, 1, 0
    for name in sorted(boxes, key=lambda n: (-np.ceil(boxes[n][1][1] - boxes[n][0][1]), n)):
        low, high = boxes[name]
        size = np.ceil(high - low).astype(int) + 3
        if x + size[0] > WIDTH:
            x, y, tall = 1, y + tall, 0
        corner[name] = np.array([x + 1, y + 1]) - low
        x, tall = x + size[0], max(tall, size[1])
    assert y + tall <= HEIGHT, f"the parts need a texture {y + tall} high"
    for face in faces:
        face.uvs = [tuple(np.array(uv) + corner[face.island]) for uv in face.uvs]
    return y + tall


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    for name, parent in (("body", "root"), ("head", "body"), ("tail_1", "body"), ("tail_2", "tail_1"), ("tail_3", "tail_2"), ("tail_fan", "tail_3")):
        model.bone(name, parent, place(PIVOTS[name]))
        model.far[name] = Mesh()
    add_body(model)
    add_head(model)
    for _, side in SIDES:
        for number in LEGS:
            Leg(number, side).add_to(model)
    add_pleopods(model)
    add_tail_fan(model)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

class Look:
    """The colours in which the sexes differ."""

    def __init__(self, back, mid, light, low, edge, shell, shell_light, spot, net, fan, ridge, arm, scale, eyespot):
        self.back, self.mid, self.light, self.low, self.edge = back, mid, light, low, edge
        self.shell, self.shell_light, self.spot, self.net, self.fan, self.ridge, self.arm, self.scale, self.eyespot = shell, shell_light, spot, net, fan, ridge, arm, scale, eyespot


FEMALE = Look(back=(92, 84, 58), mid=(122, 114, 76), light=(164, 156, 106), low=(150, 146, 112), edge=(140, 60, 34), shell=(148, 124, 66), shell_light=(188, 168, 112),
              spot=(88, 52, 26), net=(232, 226, 200), fan=(44, 104, 98), ridge=(150, 160, 78), arm=(140, 116, 48),
              scale=[(196, 188, 92), (146, 164, 34), (116, 146, 22)], eyespot=(20, 14, 24))
MALE = Look(back=(18, 100, 68), mid=(24, 126, 90), light=(52, 158, 116), low=(60, 160, 140), edge=(156, 48, 34), shell=(64, 128, 48), shell_light=(110, 164, 72),
            spot=(20, 62, 34), net=(186, 238, 206), fan=(14, 124, 112), ridge=(126, 186, 70), arm=(112, 136, 44),
            scale=[(226, 176, 96), (244, 150, 66), (236, 120, 48)], eyespot=(150, 52, 30))
RED, DEEP_RED, ORANGE, WHITE, NAVY, RIM = (188, 30, 34), (112, 24, 30), (232, 96, 34), (240, 232, 214), (18, 16, 44), (44, 92, 236)
EDGES = [back for stretch in RINGS.values() for _, back, *_ in stretch]
FRONTS = [front for stretch in RINGS.values() for front, *_ in stretch]


def lifted(panel, light):
    """How much lighter each panel between two corners of a ring is painted. The row at a crease shows on both, so it lies in between."""
    number = np.clip(np.floor(panel), 0, len(light) - 1).astype(int)
    before = np.array(light)[np.maximum(number - 1, 0)]
    return (before + (np.array(light)[number] - before) * step(-0.07, 0.07, panel - number))[..., None]


def paint_tail(attrs, look):
    s, q = attrs[..., 0], attrs[..., 1]
    piece = np.clip(np.searchsorted(EDGES, s), 0, len(EDGES) - 1)
    front, back = np.array(FRONTS)[piece], np.array(EDGES)[piece]
    t = np.clip((s - front) / (back - front), 0, 1)
    cloud = noise(s * 40, q * 7, 3)
    colour = ramp(q + 0.12 * (cloud - 0.5), [0, 0.35, 0.75, 1], [look.back, look.mid, look.mid, look.low])
    # each ring is lightest in its middle, and lies in the shadow of the one before it
    colour = mix(colour, look.light, 0.75 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 1.5 * (0.55 + 0.6 * (cloud - 0.3)))
    colour = colour * (1 - 0.34 * step(0.28, 0.0, t) * (back - front > 0.05) - 0.20 * step(0.3, 0.0, t) * (back - front <= 0.05))[..., None]
    colour = mix(colour, look.back, 0.45 * step(0.5, 0.8, s))
    # the steeper a panel stands, the less light it gets: a lighter tone makes up for it, so that the section looks round
    colour = colour * lifted(attrs[..., 3], (1.0, 1.04, 1.24, 1.66))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * 48), 5)
    colour = colour * (0.965 + 0.07 * grain)[..., None]
    # the last ring already has the green and the ridges of the tail fan
    last = piece == len(EDGES) - 1
    ridges = mix(np.full((*s.shape, 3), np.array(look.fan, float)), look.ridge, 0.8 * step(0.35, 0.9, np.cos(q * 2 * np.pi * 3.5)) * step(0.05, 0.3, t))
    colour = mix(colour, ridges * (0.72 + 0.28 * step(0, 0.35, t))[..., None], 1.0 * last)
    colour = mix(colour, look.fan, 0.45 * (piece == len(EDGES) - 2) * step(0.2, 1, t))
    # a dark spot on either flank of the rings of the tail
    for i in range(4, 8):
        at = FRONTS[i] + 0.55 * (EDGES[i] - FRONTS[i])
        colour = mix(colour, (26, 26, 26), 0.85 * step(3.0, 1.7, np.hypot(s - at, (q - 0.60) * 0.19) * DENSITY))
    line = step(1.6, 0.9, (back - s) * DENSITY)
    colour = mix(colour, np.array(look.edge) * 0.7, 0.55 * step(3.2, 2.0, (back - s) * DENSITY))
    colour = mix(colour, look.edge, line)
    return mix(colour, (214, 206, 178), 0.55 * step(0.945, 0.975, q) * (1 - line))


# The dark patches on the side of the carapace: s, height above its lower edge, radius. They grow until they nearly meet, and
# what stays free between them is the pale net.
PATCHES = [(0.106, 0.012, 0.016), (0.112, 0.036, 0.013), (0.138, 0.014, 0.018), (0.146, 0.046, 0.019), (0.170, 0.008, 0.012), (0.180, 0.034, 0.020), (0.184, 0.064, 0.010),
           (0.206, 0.012, 0.017), (0.213, 0.044, 0.013), (0.232, 0.028, 0.010), (0.234, 0.007, 0.009),
           (0.282, 0.012, 0.012), (0.292, 0.036, 0.012), (0.310, 0.012, 0.016), (0.318, 0.040, 0.011)]


def paint_carapace(attrs, look):
    s, q, x = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    girth = np.interp(s, (0.09, 0.185, 0.332), (0.066, 0.123, 0.174))
    cloud = noise(s * 26, q * girth * 26, 11)
    colour = mix(np.full((*s.shape, 3), np.array(look.shell, float)), look.shell_light, step(0.45, 0.8, cloud))
    colour = mix(colour, look.back, 0.45 * step(0.30, 0.0, q) * step(0.15, 0.3, s))
    colour = colour * (0.965 + 0.07 * cell_random(np.floor(s * DENSITY), np.floor(q * girth * DENSITY), 13))[..., None]
    # the furrow between the middle plate and the one at the side
    colour = mix(colour, np.array(look.shell) * 0.62, 0.7 * step(1.3, 0.5, np.abs(q - 0.44) * girth * DENSITY) * (s > 0.10))
    height = (1 - q) * girth
    first, second = np.sort([np.hypot(s - at, height - up) - radius for at, up, radius in PATCHES], axis=0)[:2] * DENSITY
    first = first + 1.2 * (noise(s * 90, height * 90, 17) - 0.5)
    side = q > 0.45
    colour = mix(colour, look.net, 0.92 * step(2.7, 1.7, first) * side)
    colour = mix(colour, np.array(look.spot) * (0.85 + 0.45 * noise(s * 60, height * 60, 19))[..., None], step(1.2, 0.7, first) * step(0.7, 1.4, second - first) * side)
    colour = colour * lifted(attrs[..., 3], (1.0, 1.0, 1.35))      # the steep lower part gets little light
    colour = mix(colour, look.net, 0.85 * step(1.5, 0.9, (1 - q) * girth * DENSITY))
    return mix(colour, look.edge, 0.8 * step(1.8, 0.9, (0.332 - s) * DENSITY))


def paint_belly(attrs, look):
    s, x = attrs[..., 0], np.abs(attrs[..., 1])
    colour = mix(np.full((*s.shape, 3), (190, 166, 140.0)), (164, 134, 112), noise(s * 50, x * 40, 23))
    front = step(0.20, 0.16, s)     # the mouth parts between the claws
    colour = mix(colour, mix(np.full((*s.shape, 3), (214, 214, 206.0)), (92, 132, 150), step(0.45, 0.65, noise(s * 70, x * 90, 25))), front)
    colour = mix(colour, (72, 40, 36), 0.8 * front * step(0.007, 0.003, x))
    for at in EDGES:
        colour = mix(colour, (112, 62, 52), 0.55 * step(1.6, 0.6, np.abs(s - at) * DENSITY))
    return colour


def paint_face(attrs, look):
    """The white and blue shield over the mouth."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (60, 112, 140.0)), (222, 226, 222), step(0.218, 0.208, y))
    return mix(colour, (70, 48, 44), step(0.024, 0.030, x))


BLUE, PALE_BLUE = (32, 128, 164), (116, 178, 200)


def paint_plate(attrs, look):
    return mix(np.full((*attrs.shape[:-1], 3), np.array(look.shell, float) * 0.85), (54, 142, 140), step(0.082, 0.072, attrs[..., 1]))


def paint_brow(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(np.full((*p.shape, 3), np.array(BLUE, float)), PALE_BLUE, 0.7 * step(0.55, 0.8, noise(p * 120, a * 9, 29)))


def paint_stalk(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.016, 0.037), [(36, 112, 156), (34, 132, 170), (40, 158, 180)])
    return mix(colour, PALE_BLUE, 0.5 * step(0.6, 0.85, noise(p * 140, a * 7, 31)))


EYE_LENGTH = EYE.at[-1]


def paint_eye(attrs, look):
    """Pale pink facets, across them the narrow band with which it sees colours, and the dark points that follow whoever looks."""
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.012, 0.030, EYE_LENGTH), [(134, 98, 120), (172, 132, 150), (202, 168, 182), (190, 150, 168)])
    middle = 0.0285
    colour = mix(colour, (136, 98, 118), 0.75 * (np.abs(p - middle) * DENSITY < 2.1))
    colour = mix(colour, (72, 48, 66), 0.8 * (np.abs(np.abs(p - middle) * DENSITY - 1.55) < 0.55))
    for at in (1 / 12, 3 / 12):  # ahead and outwards
        colour = mix(colour, (44, 28, 46), 0.8 * (np.abs(p - middle) * DENSITY < 3.6) * (np.abs(a - at) * EYE.rows < 1.0))
    return mix(colour, (40, 150, 176), step(0.0085, 0.0055, p))


def paint_eye_cap(attrs, look):
    return np.full((*attrs.shape[:-1], 3), (184, 144, 164.0))


def paint_feeler(attrs, look):
    """Blue at the root, then olive and orange with pale joints."""
    p = attrs[..., 0]
    end = FEELER.at[-1]
    colour = ramp(p / end, (0, 0.36, 0.42, 0.72, 1), [(40, 122, 164), (62, 146, 172), (152, 146, 48), (212, 146, 36), (222, 92, 32)])
    for at in (0.20, 0.39, 0.70):
        colour = mix(colour, (224, 222, 190), 0.8 * (np.abs(p / end - at) * end * DENSITY < 1.3))
        colour = mix(colour, (120, 66, 30), 0.6 * (np.abs(p / end - at - 0.045) * end * DENSITY < 0.8))
    return colour


def paint_whip(attrs, look):
    p = attrs[..., 0]
    return ramp(p, (0, 0.04, 0.16), [(214, 84, 34), (178, 42, 34), (130, 26, 34)]) * np.where(np.floor(p * DENSITY / 2) % 2 == 0, 1.05, 0.94)[..., None]


def paint_feeler_2(attrs, look):
    p = attrs[..., 0]
    colour = np.where((np.floor(p * DENSITY / 4) % 2 == 0)[..., None], np.array((230, 220, 190.0)), np.array((158, 132, 52.0)))
    return mix(colour, (162, 34, 34), step(0.066, 0.074, p))


def mottled(p, a, rows, ground, seed, scale=62, share=0.5):
    """White that breaks up into round marks, as on the claws."""
    cloud = noise(p * scale * 1.1, a * rows / DENSITY * scale, seed)
    return mix(np.full((*p.shape, 3), np.array(ground, float)), WHITE, step(share - 0.05, share + 0.05, cloud))


def paint_shoulder(attrs, look):
    return mottled(attrs[..., 0], attrs[..., 1], SHOULDER.rows, (72, 130, 156), 37, 90, 0.42)


def paint_arm(attrs, look):
    """Olive behind, where the carapace covers it, and white with brown marks in front."""
    p, a = attrs[..., 0], attrs[..., 1]
    share = p / ARM.at[-1]
    olive = mix(np.full((*p.shape, 3), np.array(look.arm, float)), np.array(look.arm) * 0.66, step(0.30, 0.55, np.abs(a - 0.0)) * step(0.70, 0.45, a))
    front = mottled(p, a, ARM.rows, (156, 78, 34), 41, 66, 0.44)
    colour = mix(olive, front, step(0.40, 0.52, share + 0.14 * (noise(p * 60, a * 6, 43) - 0.5)))
    return mix(colour, (204, 74, 36), 0.55 * step(0.92, 1.0, share))


def paint_hand(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (214, 84, 32.0)), (146, 104, 36), step(0.36, 0.18, np.minimum(a, 1 - a)))
    marks = np.zeros(p.shape)
    for along, around in ((0.030, 0.20), (0.062, 0.28), (0.094, 0.20), (0.125, 0.27)):
        marks = np.maximum(marks, step(3.2, 2.0, np.hypot((p - along) * DENSITY, (a - around) * HAND.rows)))
    return mix(colour, WHITE, 0.9 * marks)


def paint_club(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.022, 0.056), [(214, 86, 34), (228, 62, 30), (246, 128, 84)])
    colour = mix(colour, (250, 216, 190), 0.75 * step(4.2, 2.2, np.hypot((p - 0.030) * DENSITY, (a - 0.20) * CLUB.rows)))
    return mix(colour, (158, 30, 28), 0.6 * step(0.14, 0.05, np.abs(a - 0.55)))


def paint_spike(attrs, look):
    return ramp(attrs[..., 0], (0, 0.05, 0.10), [(206, 48, 32), (226, 112, 72), (244, 206, 178)])


def paint_jaw_arm(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = np.full((*p.shape, 3), (134, 72, 36.0))
    for at in (0.026, 0.050, 0.072):
        colour = mix(colour, WHITE, 0.85 * step(2.6, 1.6, np.abs(p - at) * DENSITY))
    return colour


def paint_jaw_hand(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.012, 0.026, 0.046), [(122, 66, 34), (120, 50, 28), (170, 40, 30), (222, 44, 34)])
    return mix(colour, (226, 200, 160), 0.7 * step(2.2, 1.4, np.hypot((p - 0.014) * DENSITY, (a - 0.25) * 18)))


def paint_leg_upper(attrs, look):
    p = attrs[..., 0]
    return mix(ramp(p, (0, 0.03, 0.07), [(150, 128, 84), (128, 66, 46), DEEP_RED]), (216, 200, 168), 0.6 * step(2.0, 1.2, np.abs(p - 0.040) * DENSITY))


def paint_leg_lower(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.05, 0.10, 0.125), [(118, 26, 30), (142, 30, 32), (164, 36, 36), (196, 52, 44)])
    return mix(colour, (78, 16, 24), 0.55 * step(1.6, 0.8, np.abs(p - 0.062) * DENSITY))


def oval(p, q, at, across, long, wide):
    return np.hypot((p - at) / long, (q - across) / wide)


def fringed(p, q, at, across, long, wide):
    """The outline of a blade with a fringe of bristles: every other row of texels reaches further."""
    angle = np.arctan2((q - across) / wide, (p - at) / long)
    teeth = np.floor(angle * (long + wide) * DENSITY / 2.0) % 2
    return oval(p, q, at, across, long, wide) < 0.95 + 0.05 * teeth


def paint_paddle(attrs, look, front):
    p, q = attrs[..., 0], attrs[..., 1]
    r = oval(p, q, 0.092, -0.004, 0.078, 0.036)
    foot = (np.abs(q) < 0.0085) & (p < 0.05)
    shape = fringed(p, q, 0.092, -0.004, 0.078, 0.036) | foot
    if front:
        colour = ramp(p, (0.01, 0.05, 0.12), look.scale)
    else:
        colour = ramp(p, (0.01, 0.05, 0.10, 0.14), [(150, 150, 56), (228, 160, 62), (240, 152, 66), (220, 96, 40)])
    grain = noise(p * 30, (q + 0.3 * p) * 170, 47)
    colour = colour * (0.94 + 0.12 * grain)[..., None]
    colour = mix(colour, look.eyespot, step(1.12, 0.94, oval(p, q, 0.126, -0.007, 0.026, 0.019)))
    colour = mix(colour, (206, 58, 34), step(0.66, 0.76, r))
    colour = mix(colour, (176, 24, 40), step(0.78, 0.90, r) * (p > 0.03))
    return mix(colour, (224, 222, 200), step(0.030, 0.018, p)), shape


def paint_pleopod(attrs, look):
    p, q = attrs[..., 0], attrs[..., 1]
    stem = (p < 0.040) & (np.abs(q - 0.001) < 0.0185)
    shape = stem | fringed(p, q, 0.053, 0.002, 0.039, 0.034)
    colour = mix(np.full((*p.shape, 3), (142, 34, 38.0)), (110, 26, 36), noise(p * 80, q * 80, 53))
    r = oval(p, q, 0.054, 0.001, 0.0225, 0.0150)
    colour = mix(colour, RIM, step(1.12, 1.0, r) * step(-0.012, 0.004, q + 0.25 * (p - 0.05)))
    colour = mix(colour, NAVY, step(0.90, 0.78, r))
    colour = mix(colour, (206, 198, 168), step(0.030, 0.024, p) * stem)
    return mix(colour, (120, 110, 74), 0.8 * step(0.010, 0.004, p) * stem), shape


def paint_stem(attrs, look):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(ramp(p, (0, 0.04, 0.09), [look.fan, (86, 176, 172), (214, 232, 226)]), look.ridge, 0.5 * step(0.10, 0.04, np.abs(a - 0.12)))


def paint_blade(attrs, look, outer):
    p, q = attrs[..., 0] / BLADE, attrs[..., 1] / BLADE
    if not outer:
        shape = fringed(p, q, 0.080, 0.001, 0.069, 0.032) | ((np.abs(q) < 0.014) & (p < 0.05))
        colour = mix(np.full((*p.shape, 3), np.array(RED, float)), (150, 22, 42), step(0.5, 0.95, oval(p, q, 0.080, 0.001, 0.069, 0.032)))
        r = oval(p, q, 0.082, 0.001, 0.040, 0.0165)
        colour = mix(colour, RIM, step(1.17, 1.04, r))
        colour = mix(colour, NAVY, step(1.0, 0.86, r))
        return mix(colour, look.fan, step(0.036, 0.020, p)), shape
    # two pieces, one behind the other; the outer edge of the first bears a row of pale spines
    shape = fringed(p, q, 0.126, -0.002, 0.041, 0.033) | (oval(p, q, 0.062, 0.002, 0.062, 0.033) < 1) | ((np.abs(q) < 0.016) & (p < 0.04))
    colour = mix(np.full((*p.shape, 3), np.array(RED, float)), (146, 22, 42), step(0.6, 1.0, oval(p, q, 0.120, 0, 0.050, 0.034)))
    r = oval(p, q, 0.056, -0.006, 0.040, 0.0155)
    colour = mix(colour, RIM, step(1.17, 1.04, r))
    colour = mix(colour, NAVY, step(1.0, 0.86, r))
    r = oval(p, q, 0.133, -0.002, 0.0215, 0.0160)
    colour = mix(colour, RIM, step(1.24, 1.08, r))
    colour = mix(colour, NAVY, step(1.0, 0.86, r))
    spines = (q > 0.013) & (p > 0.018) & (p < 0.108)
    pale = np.where((np.floor((p + 0.4 * q) * DENSITY / 2) % 2 == 0)[..., None], np.array((234, 232, 236.0)), np.array((210, 178, 194.0)))
    colour = mix(colour, pale, 1.0 * spines)
    return mix(colour, (150, 206, 204), step(0.030, 0.016, p)), shape


def paint_telson(attrs, look):
    """A plate with long ridges that end in teeth."""
    s, x = attrs[..., 0], np.abs(attrs[..., 1])
    half = np.interp(s, [station[0] for station in TELSON], [station[2] for station in TELSON])
    share = x / half
    lines = (0.0, 0.33, 0.66, 0.97)
    near = np.min([np.abs(share - at) for at in lines], axis=0) * half * DENSITY
    ends = np.interp(share, (0, 0.16, 0.33, 0.50, 0.66, 0.82, 0.97), (0.956, 0.940, 0.957, 0.936, 0.950, 0.928, 0.940))
    colour = np.full((*s.shape, 3), np.array(look.fan, float))
    colour = mix(colour, np.array(look.fan) * 0.70, 0.8 * step(2.0, 5.0, near))
    colour = colour * (1 + 0.35 * step(0.64, 0.70, share))[..., None]      # the steep sides get little light
    colour = mix(colour, look.ridge, 0.60 * step(1.7, 0.7, near) * step(0.840, 0.856, s))
    colour = mix(colour, (222, 160, 70), 0.75 * step(2.5, 1.0, np.abs(s - 0.846) * DENSITY) * step(2.3, 1.2, near))
    colour = mix(colour, (20, 40, 62), 0.6 * step(0.012, 0.0, ends - s) * step(1.0, 2.0, near))
    return colour, s < ends


SOLID = {"tail": paint_tail, "carapace": paint_carapace, "tail_belly": paint_belly, "telson_belly": paint_belly, "carapace_belly": paint_belly, "face": paint_face, "plate": paint_plate, "brow": paint_brow,
         "brow_cap": paint_brow, "stalk": paint_stalk, "eye": paint_eye, "eye_cap": paint_eye_cap, "feeler": paint_feeler, "whip": paint_whip, "feeler_2": paint_feeler_2,
         "shoulder": paint_shoulder, "arm": paint_arm, "hand": paint_hand, "club": paint_club, "club_cap": paint_club,
         "spike": paint_spike, "jaw_arm": paint_jaw_arm, "jaw_hand": paint_jaw_hand, "leg_upper": paint_leg_upper, "leg_lower": paint_leg_lower, "fan_stem": paint_stem}
CUT = {"paddle_front": lambda m, look: paint_paddle(m, look, True), "paddle_back": lambda m, look: paint_paddle(m, look, False), "pleopod": paint_pleopod,
       "blade_inner": lambda m, look: paint_blade(m, look, False), "blade_outer": lambda m, look: paint_blade(m, look, True), "telson": paint_telson}


def paint(model, look):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (SOLID | CUT).items():
        # from the tail to the head, because what a ring of the tail hides under the one before it must not paint over that one
        mask, attrs = paintkit.bake(model.faces()[::-1], island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask], look)
            fresh = shape
        else:
            part[mask] = painter(attrs[mask], look)
            part, shape = paintkit.bleed(part, mask, 1)
            fresh = mask | (shape & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= shape
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"
    assert {face.island for face in model.faces()} == set(SOLID | CUT), "parts without a painter, or painters without a part"
    front = min(p[2] for name in ("eye_left", "head") for face in model.mesh(name).faces for p in face.points) / SIZE
    # the paddles are cut out of larger sheets, so their round end counts and not the corner of the sheet
    blade = BLADES["blade_outer"]
    along, foot = unit(blade["along"]), np.array(blade["foot"])
    across = unit(np.array(blade["across"]) - along * np.dot(along, blade["across"]))
    back = max(place(foot + BLADE * ((0.126 + 0.041 * np.cos(a)) * along + (0.033 * np.sin(a) - 0.002) * across))[2] for a in np.linspace(0, 2 * np.pi, 73)) / SIZE
    assert abs(front + 0.5) < 0.002 and abs(back - 0.5) < 0.002, f"it reaches from {front:.4f} to {back:.4f}: adjust STRETCH by {1 / (back - front):.4f}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand or legs point.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def bend(degrees):
    """What lies behind the pivot goes down, what lies before it goes up."""
    return about((1, 0, 0), degrees)


def swing(side, outwards=0.0, up=0.0):
    """Turns something that sticks out sideways: its end backwards, and up."""
    return about((0, -side, 0), outwards) @ about((0, 0, side), up)


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.head = np.eye(3)
        self.tail = (0, 0, 0, 0)    # how far tail_1 to tail_3 and the fan are bent down, in degrees
        self.twist = 0              # how far the fan is turned about its length, shared among three joints, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.eyes, self.antennules, self.antennae, self.claws, self.hands, self.jaws = {}, {}, {}, {}, {}, {}
        self.pleopods = [0] * 5     # how far each pair is swung forwards


def rotations(pose, legs):
    result = {"body": pose.turn, "head": pose.head}
    for name, degrees in zip(("tail_1", "tail_2", "tail_3", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    for name in ("tail_2", "tail_3", "tail_fan"):
        result[name] = result[name] @ about((0, 0, 1), pose.twist / 3)
    pivot = place(PIVOTS["body"])
    for leg in legs:
        key = leg.number, leg.side
        if key in pose.legs:
            thigh, shin = leg.point(*pose.legs[key])
            result[leg.name] = thigh            # these are given in the space of the body
        else:
            hip = pivot + SIZE * pose.shift + pose.turn @ (leg.hip - pivot)
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(key, (0, 0, 0)), float), hip)
            result[leg.name] = pose.turn.T @ thigh
        result[f"{leg.name}_lower"] = thigh.T @ shin
    for word, side in SIDES:
        for bone, turns in ((f"eye_{word}", pose.eyes), (f"antennules_{word}", pose.antennules), (f"antenna_{word}", pose.antennae), (f"claw_{word}", pose.claws),
                            (f"claw_{word}_hand", pose.hands), (f"maxillipeds_{word}", pose.jaws)):
            result[bone] = turns.get(side, np.eye(3))
    for number, degrees in enumerate(pose.pleopods, 1):
        result[f"pleopods_{number}"] = bend(-degrees)
    return result


def make_clip(length, steps, pose_at, root=((0, 0, 0), (0, 0, 0))):
    clip = animkit.Clip(length, steps)
    legs = [Leg(number, side) for _, side in SIDES for number in LEGS]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs)
        return cache[phase]
    clip.hold("root", "rotation", root[0])
    clip.hold("root", "position", [SIZE * v for v in root[1]])
    clip.track("body", "position", lambda phase: SIZE * at(phase)[0].shift * (-1, 1, 1))
    for bone in at(0.0)[1]:
        before = []

        def steady(phase, bone=bone, before=before):
            """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
            value = angles(at(phase)[1][bone])
            if before:
                value = value - 360 * np.round((value - before[0]) / 360)
            before[:] = [value]
            return value
        clip.rotate(bone, steady)
    return clip


PACE = 0.4                      # body lengths per second over the ground
STRIDE_TIME, ON_GROUND = 0.40, 0.62
STRIDE = PACE * STRIDE_TIME * ON_GROUND


def glances(phase, looks):
    """An eye that jumps from one direction to the next and holds each for a while: (moment, roll, pitch)."""
    times = [0.0]
    values = [looks[-1][1:]]
    for at, *look in looks:
        times += [at, at + 0.05]
        values += [values[-1], look]
    values = np.array([*values, values[-1]], float)
    return [np.interp(phase, [*times, 1.0], values[:, i]) for i in range(2)]


LOOKS = {1: ((0.08, 12, -14), (0.30, -10, 16), (0.52, 18, 8), (0.78, -6, -20)), -1: ((0.02, -8, 14), (0.21, 16, -8), (0.44, 4, -24), (0.66, -12, 10), (0.88, 10, 20))}


def look_about(pose, phase, share=1.0):
    """Each eye for itself: one never knows what the other is looking at."""
    for _, side in SIDES:
        roll, pitch = glances(phase, LOOKS[side])
        pose.eyes[side] = about((0, 0, -1), side * share * roll) @ bend(share * pitch)


def animations():
    sine = animkit.sine
    clips = {}

    def beat(phase, cycles, reach, forward=0.0):
        """The swimming legs strike one after the other, the last pair first; quick stroke back, slower return."""
        result = []
        for number in range(5):
            at = 2 * np.pi * (cycles * phase + 0.17 * number)
            result.append(forward + reach * np.sin(at + 0.45 * np.sin(at)))
        return result

    def feel(pose, phase, reach=1.0, inwards=0.0, up=0.0, folded=0.0):
        """Feelers and paddles sway; `folded` lays the paddles against the flanks."""
        for _, side in SIDES:
            pose.antennules[side] = swing(side, inwards + 7 * reach * sine(phase, 1, 70 * side), up + 6 * reach * sine(phase, 2, 40 + 80 * side))
            pose.antennae[side] = swing(side, folded + 4 * reach * sine(phase, 1, 100 + 50 * side), -0.25 * folded + 5 * reach * sine(phase, 1, 30 + 60 * side))

    def fold_legs(pose, phase, cycles=1, sway=0.05):
        for _, side in SIDES:
            for number in LEGS:
                off = sway * sine(phase, cycles, 60 * number + 90 * (side > 0))
                pose.legs[number, side] = (0.62, -0.42 + off, 0.45 + 0.1 * number), (0.10, -0.34 + off, 1.0)

    def idle(phase):
        """On the spot, the head end high, the eyes everywhere."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1), 0.004 * sine(phase, 2, 40), 0])
        pose.turn = bend(1.2 * sine(phase, 1, 60))
        pose.head = bend(2 + 2.5 * sine(phase, 1, 30)) @ about((0, 1, 0), 3 * sine(phase, 1, 100))
        pose.tail = 0.8 * sine(phase, 1, 90), 1.0 * sine(phase, 1, 120), 1.2 * sine(phase, 1, 150), -7 + 1.5 * sine(phase, 1, 180)
        look_about(pose, phase)
        feel(pose, phase)
        for _, side in SIDES:
            pose.claws[side] = bend(1.5 * sine(phase, 1, 50 * side))
            pose.hands[side] = bend(2 + 2 * sine(phase, 2, 50 * side))
            pose.jaws[side] = bend(-3 + 7 * sine(phase, 3, 90 + 80 * side))
        pose.pleopods = beat(phase, 3, 13, -4)
        return pose
    clips["idle"] = make_clip(4.0, 96, idle)

    def rest(phase):
        """Lower and quieter, now and then an eye moves."""
        pose = Pose()
        pose.shift = np.array([0, -0.012 + 0.002 * sine(phase, 1), 0])
        pose.turn = bend(-0.5 + 0.6 * sine(phase, 1, 60))
        pose.head = bend(-4 + 1.0 * sine(phase, 1, 30))
        pose.tail = 1 + 0.5 * sine(phase, 1, 90), 0.6 * sine(phase, 1, 120), 0.8 * sine(phase, 1, 150), -7 + 1.2 * sine(phase, 1, 180)
        look_about(pose, phase, 0.7)
        feel(pose, phase, 0.6, folded=12)
        for _, side in SIDES:
            pose.jaws[side] = bend(-6 + 3 * sine(phase, 2, 90 * side))
        pose.pleopods = beat(phase, 3, 7, -10)
        return pose
    clips["rest"] = make_clip(5.0, 100, rest)

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1), 0.002 * sine(phase, 2, 90), 0])
        pose.turn = bend(0.8 * sine(phase, 2, 30))
        pose.head = bend(-1 + 1.0 * sine(phase, 2, 80))
        pose.tail = 0.6 * sine(phase, 1), 0.8 * sine(phase, 1, 40), 1.0 * sine(phase, 1, 80), -3 + 1.5 * sine(phase, 1, 120)
        for _, side in SIDES:
            for number in LEGS:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.04 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[number, side] = (0, 0.030 * lift, along * STRIDE / 2)
            pose.eyes[side] = bend(4 * sine(phase, 1, 90 * side))
            pose.jaws[side] = bend(-5 + 3 * sine(phase, 1, 90 * side))
        feel(pose, phase, 0.35, folded=6)
        pose.pleopods = beat(phase, 1, 14, -8)
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 40, crawl)

    def swim(strokes, reach, folded):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.004 * sine(phase, 1), 0])
            pose.turn = bend(1.0 * sine(phase, 1, 60))
            pose.head = bend(-RAISE + 1.0 * sine(phase, 1, 20))
            pose.tail = -1 + 0.8 * sine(phase, 1, 60), -2 + 1.0 * sine(phase, 1, 90), -2 + 1.4 * sine(phase, 1, 120), -14 + 3 * sine(phase, 1, 150)
            fold_legs(pose, phase)
            look_about(pose, phase, 0.35)
            feel(pose, phase, 0.4, inwards=folded, folded=folded)
            for _, side in SIDES:
                pose.jaws[side] = bend(-30 + 2 * sine(phase, 1, 60 * side))
            pose.pleopods = beat(phase, strokes, reach, -8)
            return pose
        return pose_at
    clips["swim"] = make_clip(1.2, 72, swim(5, 34, 14))
    clips["dart"] = make_clip(0.6, 48, swim(5, 42, 24))

    def snap(phase, beats):
        """The tail: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl, late = snap(phase, 2), snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.06 + 0.18 * curl, 0.03 * curl])     # it throws itself up, so that the tail does not strike the ground
        pose.turn = bend(-4 + 12 * curl)
        pose.head = bend(-RAISE + 6 * curl)
        pose.tail = -3 + 20 * curl, -5 + 26 * curl, -6 + 28 * curl, -18 + 62 * curl
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                pose.legs[number, side] = (0.55, -0.50 + sway, -0.75), (0.10, -0.30 + sway, -1.0)
            pose.antennules[side] = swing(side, -22 + 5 * late, 4 * late)
            pose.antennae[side] = swing(side, -30 + 6 * late, 5 * late)
            pose.jaws[side] = bend(-22 + 4 * late)
        pose.pleopods = [28 + 8 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    def flop(phase):
        """On its side, the right one below; now and then the tail snaps and throws the animal up a little."""
        pose = Pose()
        curl = max(bump(phase, 0.10, 0.24), bump(phase, 0.24, 0.38), 0.7 * bump(phase, 0.70, 0.84))
        hop = max(bump(phase, 0.12, 0.30), bump(phase, 0.26, 0.44), 0.7 * bump(phase, 0.72, 0.90))
        pose.shift = np.array([-0.045 * hop, 0, 0])
        pose.turn = about((0, -1, 0), 4) @ bend(8 * curl)     # the broad fan holds the hind end up a little
        pose.twist = -28
        pose.head = bend(-8 - 8 * curl)
        pose.tail = 4 + 22 * curl, 8 + 30 * curl, 8 + 30 * curl, 4 + 26 * curl
        look_about(pose, phase, 0.5)
        for _, side in SIDES:
            low = side > 0
            for number in LEGS:
                kick = 0.16 * sine(phase, 3, 70 * number + 40 * side)
                back = (number - 2) * 0.35
                pose.legs[number, side] = (0.10 if low else 0.45, -0.9, back + kick), (0.0 if low else 0.10, -1.0, back + 0.15 - kick)
            pose.antennules[side] = swing(side, 0, (62 if low else 24) + 3 * sine(phase, 1, 60 * side))
            pose.antennae[side] = swing(side, 62 if low else 10, (-34 if low else -20) + 4 * sine(phase, 2, 60 * side))
            pose.jaws[side] = bend(-4 + 9 * sine(phase, 4, 90 * side))
        pose.pleopods = [-10 + 14 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.180, 0.116, 0)))

    # The strike. It plays on top of the other movements and is blended in within two ticks, so it moves nothing but the claws.
    # Each part turns about one axis, or the blend would lead the club astray.
    gape = animkit.Clip(1.0, 4)
    for word, side in SIDES:
        gape.hold(f"claw_{word}", "rotation", angles(bend(2)))
        gape.hold(f"claw_{word}", "position", SIZE * STRETCH * np.array([0, 0.002, -0.030]))
        gape.hold(f"claw_{word}_hand", "rotation", angles(bend(154)))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    shrimp = build()
    rows = pack(shrimp)
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar; {rows} of {HEIGHT} rows of the texture used")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.4, 0.3, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for end, look in (("", FEMALE), ("_male", MALE)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{end}.png", *(layout_picture(shrimp) if args.layout else paint(shrimp, look)))
    check(shrimp)
