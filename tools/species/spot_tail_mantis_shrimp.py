"""Spot-tail mantis shrimp (Squilla mantis): model, texture and animations.

    python tools/species/spot_tail_mantis_shrimp.py            writes the three asset files
    python tools/species/spot_tail_mantis_shrimp.py --layout   writes a texture that shows the layout instead

A grown one, 15 cm from the front of the eyes to the end of the tail fan at real size, 16 units to the block, so 2.4 units.
It stands on the ground, y = 0, on its three pairs of thin walking legs, with the back slightly arched and the head end raised.

All measures below are shares of this length: x to the side, y up, and s from the eyes backwards; `place` turns them into units
of the model. What belongs to the head end is given as if the animal were stretched out level, and `raised` lifts it. Parts that
come in pairs are given for the right side. The texture lays itself out: every part is an island, and `pack` finds its place.

The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "spot_tail_mantis_shrimp"
WIDTH, HEIGHT = 256, 256
SIZE = 2.4
DENSITY = 294           # texels to the length of the animal
TEXEL = 1 / DENSITY
SIDES = (("left", -1), ("right", 1))
STRETCH, FRONT = 1.0754, 0.0656     # bring the raised animal to its length, and the front of its eyes to s = 0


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


RAISE = 13              # degrees
NECK = np.array([0, 0.190, 0.290])


def raised(p):
    return NECK + about((1, 0, 0), RAISE) @ (np.asarray(p, float) - NECK)


def flip(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def put(mesh, points, flat, island, side=1, inside=None, outward=None, attrs=None, copy=False):
    """One face. `flat` is its place in the island in texels, `copy` a further user of texels that are painted for another."""
    mesh.add([place(flip(p, side)) for p in points], flat, inside=None if inside is None else place(flip(inside, side)),
             outward=None if outward is None else flip(outward, side), island=island, attrs=attrs, mirrored=copy or side < 0)


# ---------------------------------------------------------------------------------------------
# Body, flatter than it is wide. Each ring is the right half of a section, from the middle of the back over the shoulder and the
# flank to the lower edge.

#           s      top    bottom  half width
CARAPACE = [(0.102, 0.224, 0.196, 0.036), (0.170, 0.236, 0.186, 0.060), (0.298, 0.238, 0.170, 0.085)]
#           s of the front and the hind edge, top, bottom, half width at the hind edge. The last four rings of the thorax lie free.
RINGS = {"body": [(0.285, 0.330, 0.227, 0.153, 0.062), (0.330, 0.370, 0.228, 0.153, 0.066), (0.370, 0.413, 0.231, 0.154, 0.071), (0.413, 0.460, 0.236, 0.155, 0.076)],
         "tail_1": [(0.460, 0.527, 0.243, 0.158, 0.083), (0.527, 0.594, 0.249, 0.161, 0.088)],
         "tail_2": [(0.594, 0.661, 0.250, 0.162, 0.091), (0.661, 0.728, 0.246, 0.159, 0.092)],
         "tail_3": [(0.728, 0.795, 0.237, 0.153, 0.090), (0.795, 0.848, 0.222, 0.147, 0.082)]}
PIVOTS = {"body": (0, 0.190, 0.390), "head": tuple(NECK), "tail_1": (0, 0.196, 0.464), "tail_2": (0, 0.202, 0.598), "tail_3": (0, 0.199, 0.732), "tail_fan": (0, 0.182, 0.842)}
JOINT = {"tail_1": 0.024, "tail_2": 0.024, "tail_3": 0.024, "body": 0.028}     # how deep a piece reaches into the one before it


def ring(s, top, bottom, half, shell=False):
    high = top - bottom
    if shell:   # the carapace: a middle plate between two ridges, and on either side a wing that slopes down
        return [(0, top, s), (0.50 * half, top - 0.05 * high, s), (0.84 * half, top - 0.46 * high, s), (half, bottom, s)]
    return [(0, top, s), (0.52 * half, top - 0.06 * high, s), (0.84 * half, top - 0.27 * high, s), (0.96 * half, top - 0.64 * high, s), (half, bottom, s)]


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
        attrs = [(p[2], arcs[i][j] / arcs[i][-1], p[0], j, arcs[i][j]) for p, (i, j) in zip(points, corners)]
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
        add_skin(head, a, b, "carapace", raised, belly=False)
    add_skin(head_far, shell[0], shell[-1], "carapace", raised, far=True, belly=False)
    # the underside of the head lies deeper than the edge of the wings, between the claws
    front, back = (0.030, 0.176, 0.102), (0.050, 0.150, 0.300)
    for mesh, copy in ((head, False), (head_far, True)):
        add_underside(mesh, front, back, "carapace", raised((0, 0.2, 0.2)), raised, copy)
        for side in (1, -1):
            wall = [front, back, (0.060, 0.186, 0.300), (0.036, 0.200, 0.102)]
            put(mesh, [raised(p) for p in wall], [(p[2] * DENSITY, q * DENSITY) for p, q in zip(wall, (0.030, 0.030, 0, 0))], "cheek", side, outward=(1, 0, 0),
                attrs=[(p[2], q) for p, q in zip(wall, (0.030, 0.030, 0, 0))], copy=copy)
    # its front, and the small movable plate that covers the root of the eyes
    a = shell[0]
    face = [a[1], (0.030, 0.176, 0.102), (-0.030, 0.176, 0.102), flip(a[1], -1)]
    for mesh, copy in ((head, False), (head_far, True)):
        put(mesh, [raised(p) for p in face], [(x * DENSITY, -y * DENSITY) for x, y, _ in face], "face", outward=(0, 0, -1), attrs=[(x, y) for x, y, _ in face], copy=copy)
    plate = [(0.019, 0.228, 0.112), (-0.019, 0.228, 0.112), (-0.009, 0.228, 0.080), (0.009, 0.228, 0.080)]
    put(head, [raised(p) for p in plate], [(x * DENSITY, s * DENSITY) for x, _, s in plate], "plate", outward=(0, 1, 0), attrs=[(x, s) for x, _, s in plate])
    for bone in RINGS:
        pieces = tail_rings(bone)
        for front, back in pieces:
            add_skin(model.mesh(bone), front, back, "tail", belly=False)
        first, last = pieces[0][0], pieces[-1][1]     # the rings of a bone share one underside
        add_underside(model.mesh(bone), first[-1], last[-1], "tail", place((0, 0.20, (first[0][2] + last[0][2]) / 2)), lambda p: p, False)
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

    def edge(self, i, share, swell=1.0):
        along = unit(self.path[min(i + 1, len(self.path) - 1)] - self.path[max(i - 1, 0)])
        up = unit(self.up - along * np.dot(self.up, along))
        out = np.cross(along, up)
        if out[0] < 0:
            out = -out
        angle = 2 * np.pi * share
        across, high = np.multiply(self.radii[i], swell)
        return self.path[i] + across * np.sin(angle) * out + high * np.cos(angle) * up

    def add_to(self, mesh, side=1, count=None, picked=None, copy=False, cap=None, swell=1.0):
        """With fewer corners it gets thinner; `swell` makes up for that."""
        count = count or self.count
        picked = picked or range(len(self.path))
        shares = [(k + self.turn) / count for k in range(count + 1)]
        cap = self.cap if cap is None else cap
        for i, j in zip(picked, picked[1:]):
            middle = (self.path[i] + self.path[j]) / 2
            for a, b in zip(shares, shares[1:]):
                corners = [(i, a), (j, a), (j, b), (i, b)]
                points = [self.edge(r, q, swell) for r, q in corners]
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

    def cap_start(self, mesh, side=1):
        """Closes the other end too."""
        rim = [self.edge(0, (k + self.turn) / self.count) for k in range(self.count)]
        outward = self.path[0] - self.path[1]
        right = unit(np.cross(outward, self.up))
        over = np.cross(right, unit(outward))
        for piece in ([rim] if self.count < 5 else [rim[:4], [*rim[3:], rim[0]]]):
            flat = [((p - self.path[0]) @ right * DENSITY, -((p - self.path[0]) @ over) * DENSITY) for p in piece]
            put(mesh, piece, flat, f"{self.name}_foot", side, outward=outward, attrs=[(0.0, 0.25, *p) for p in piece])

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

EYE_ROOT, EYE_WAY = np.array([0.012, 0.216, 0.092]), unit((0.70, 0.42, -0.56))
STALK = Tube("stalk", [raised(EYE_ROOT + a * EYE_WAY) for a in (-0.006, 0.040)], [(0.0085, 0.0085), (0.0120, 0.0120)], 4, up=(0, 0, -1))
# The eye sits across the end of its stalk, long and two-lobed
EYE_AXIS = unit((0.10, 0.96, -0.24))
EYE_AT = EYE_ROOT + 0.047 * EYE_WAY + 0.006 * EYE_AXIS
EYE = Tube("eye", [raised(EYE_AT + a * EYE_AXIS) for a in (-0.0270, -0.0160, 0.0, 0.0160, 0.0270)],
           [(0.0080, 0.0080), (0.0155, 0.0155), (0.0140, 0.0140), (0.0155, 0.0155), (0.0080, 0.0080)], 6, up=(0, 0, -1), cap=True)
BROW = Tube("brow", [raised(p) for p in ((0, 0.206, 0.115), (0, 0.209, 0.072))], [(0.026, 0.017), (0.019, 0.012)], 4, cap=True, turn=0.5)
FEELER = Tube("feeler", [raised(p) for p in ((0.011, 0.203, 0.088), (0.040, 0.208, 0.034), (0.080, 0.222, -0.034))], [(0.0085, 0.0085), (0.0068, 0.0068), (0.0045, 0.0045)], 3)
WHIPS = [[(0.079, 0.222, -0.032), (0.128, 0.258, -0.082), (0.198, 0.282, -0.120)], [(0.079, 0.221, -0.032), (0.112, 0.224, -0.100), (0.150, 0.212, -0.176)],
         [(0.079, 0.222, -0.032), (0.120, 0.240, -0.066)]]
SHOULDER = Tube("shoulder", [raised(p) for p in ((0.026, 0.194, 0.112), (0.058, 0.192, 0.096))], [(0.016, 0.014), (0.0125, 0.0110)], 3)
FEELER_2 = [raised(p) for p in ((0.056, 0.188, 0.092), (0.078, 0.150, 0.040), (0.086, 0.074, 0.030), (0.080, 0.010, 0.062))]
PADDLE = {"foot": raised((0.056, 0.193, 0.094)), "along": (0.62, -0.42, 0.72), "across": (0.10, 0.90, 0.42), "length": 0.158, "low": -0.028, "high": 0.024}

# The raptorial claw: the thick arm runs forwards under the carapace, the flat hand is folded back beneath it, and from the hind
# end of the hand the toothed blade is folded forwards into the groove between the two.
ARM = Tube("arm", [raised(p) for p in ((0.056, 0.168, 0.306), (0.066, 0.160, 0.225), (0.062, 0.156, 0.135), (0.050, 0.150, 0.096))],
           [(0.010, 0.012), (0.018, 0.029), (0.016, 0.026), (0.008, 0.012)], 5, cap=True)
WRIST = raised((0.056, 0.138, 0.104))
HAND = Tube("hand", [raised(p) for p in ((0.056, 0.142, 0.092), (0.061, 0.118, 0.122), (0.065, 0.107, 0.210), (0.064, 0.107, 0.276), (0.063, 0.110, 0.300))],
            [(0.010, 0.011), (0.0140, 0.0235), (0.0150, 0.0315), (0.0125, 0.0255), (0.006, 0.012)], 6, up=(-0.42, 1, 0), cap=True)
KNUCKLE = raised((0.056, 0.126, 0.280))
BLADE_ALONG, BLADE_TEETH = raised((0.056, 0.139, 0.140)) - KNUCKLE, raised((0, -1, 0)) - raised((0, 0, 0))

# Three of the small jaw legs on each side, hidden between the claws: an arm that hangs down, and a round hand folded back from its end.
JAW_LEGS = [((0.016, 0.180, 0.135), (0.024, 0.126, 0.100), (0.018, 0.098, 0.126)), ((0.024, 0.176, 0.165), (0.034, 0.112, 0.138), (0.026, 0.080, 0.166)),
            ((0.026, 0.172, 0.205), (0.030, 0.104, 0.182), (0.022, 0.072, 0.212))]


def jaw_leg(number):
    a, b, c = (raised(p) for p in JAW_LEGS[number])
    back = b - 0.005 * unit(c - b)
    return (Tube("jaw_arm", [a, b], [(0.0065, 0.0070), (0.0068, 0.0072)], 3, up=(0, 0, -1)),
            Tube("jaw_hand", [back, 0.45 * b + 0.55 * c, c], [(0.0065, 0.0070), (0.0100, 0.0125), (0.003, 0.003)], 3, up=(0, 0, 1)))


def add_head(model):
    head, head_far = model.mesh("head"), model.far["head"]
    BROW.add_to(head)
    BROW.add_to(head_far, copy=True, cap=False)
    for word, side in SIDES:
        eye = model.bone(f"eye_{word}", "head", place(flip(raised(EYE_ROOT), side)))
        eye_far = model.far[f"eye_{word}"] = Mesh()
        STALK.add_to(eye, side)
        EYE.add_to(eye, side)
        EYE.cap_start(eye, side)
        EYE.add_to(eye_far, side, count=4, picked=(0, 2, 4), copy=True, cap=False, swell=1.18)
        STALK.sheet(eye_far, side)
        small = model.bone(f"antennules_{word}", "head", place(flip(FEELER.path[0], side)))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        FEELER.add_to(small, side)
        FEELER.sheet(small_far, side, 1.1)
        for i, points in enumerate(WHIPS):
            points = [raised(p) for p in points]
            add_thread(small, "whip", points, (0.0068, 0.0062, 0.0052), side, copy=i > 0)
            if i < 2:
                add_thread(small_far, "whip", [points[0], points[-1]], (0.0090, 0.0080), side, copy=True)
        scale = model.bone(f"antenna_{word}", "head", place(flip(SHOULDER.path[0], side)))
        scale_far = model.far[f"antenna_{word}"] = Mesh()
        SHOULDER.add_to(scale, side)
        add_thread(scale, "feeler_2", FEELER_2, (0.0088, 0.0078, 0.0066, 0.0055), side, lean=50)
        add_thread(scale_far, "feeler_2", [FEELER_2[i] for i in (0, 2, 3)], (0.0100, 0.0090, 0.0080), side, lean=50, copy=True)
        add_leaf(scale, "paddle", **PADDLE, fold=0.006, side=side, outward=(1, 0.4, -0.6))
        add_leaf(scale_far, "paddle", **PADDLE, side=side, outward=(1, 0.4, -0.6), copy=True)
        arm = model.bone(f"claw_{word}", "head", place(flip(ARM.path[0], side)))
        hand = model.bone(f"claw_{word}_hand", f"claw_{word}", place(flip(WRIST, side)))
        blade = model.bone(f"claw_{word}_blade", f"claw_{word}_hand", place(flip(KNUCKLE, side)))
        arm_far, hand_far = model.far[f"claw_{word}"], model.far[f"claw_{word}_hand"] = Mesh(), Mesh()
        blade_far = model.far[f"claw_{word}_blade"] = Mesh()
        ARM.add_to(arm, side)
        HAND.add_to(hand, side)
        HAND.cap_start(hand, side)
        ARM.add_to(arm_far, side, count=3, picked=(0, 1, 3), copy=True, cap=False, swell=1.15)
        HAND.add_to(hand_far, side, count=4, picked=(0, 2, 4), copy=True, cap=False, swell=1.15)
        reach = np.linalg.norm(BLADE_ALONG)
        for mesh, copy in ((blade, False), (blade_far, True)):
            shape = {"foot": KNUCKLE - 0.004 * unit(BLADE_ALONG), "along": BLADE_ALONG, "across": BLADE_TEETH, "length": reach + 0.006, "low": -0.019, "high": 0.042}
            add_leaf(mesh, "blade", **shape, fold=0 if copy else 0.004, side=side, outward=(1, 0, 0), copy=copy)
        jaws = model.bone(f"maxillipeds_{word}", "head", place(flip(raised((0.026, 0.172, 0.165)), side)))
        jaws_far = model.far[f"maxillipeds_{word}"] = Mesh()
        for number in range(3):
            upper, lower = jaw_leg(number)
            upper.add_to(jaws, side, copy=number != 1)
            lower.add_to(jaws, side, copy=number != 1)
            if number == 2:
                upper.sheet(jaws_far, side, 1.2)
                lower.sheet(jaws_far, side, 1.3)


# ---------------------------------------------------------------------------------------------
# Legs

#        hip                    knee                   foot
LEGS = {1: ((0.048, 0.164, 0.342), (0.098, 0.128, 0.322), (0.122, 0.000, 0.276)),
        2: ((0.052, 0.164, 0.386), (0.108, 0.130, 0.382), (0.138, 0.000, 0.372)),
        3: ((0.056, 0.165, 0.432), (0.108, 0.130, 0.446), (0.132, 0.000, 0.478))}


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
        upper = Tube("leg_upper", [hip - 0.012 * unit(knee - hip), knee + 0.003 * unit(knee - hip)], [(0.0090, 0.0110), (0.0066, 0.0076)], 3)
        lower = Tube("leg_lower", [knee, 0.45 * knee + 0.55 * foot, foot], [(0.0076, 0.0076), (0.0062, 0.0062), (0.0036, 0.0036)], 3, up=(1, 0.3, 0))
        top, low = model.bone(self.name, "body", self.hip), model.bone(f"{self.name}_lower", self.name, self.knee)
        top_far, low_far = model.far[self.name], model.far[f"{self.name}_lower"] = Mesh(), Mesh()
        upper.add_to(top, self.side, copy=self.number != 1)
        lower.add_to(low, self.side, copy=self.number != 1, picked=(0, 2))
        # the thin second branch of the leg
        twig = [knee + (-0.004, -0.004, 0.002), 0.62 * knee + 0.38 * foot + (0.004, 0, 0.013), 0.36 * knee + 0.64 * foot + (0.006, 0, 0.020)]
        add_thread(low, "twig", twig, (0.0068, 0.0060, 0.0050), self.side, lean=60, copy=self.number != 1)
        upper.sheet(top_far, self.side)
        points = [knee, foot]
        wide = np.array([0, 0.25, 1.0])
        put(low_far, [points[0] - 0.007 * wide, points[1] - 0.004 * wide, points[1] + 0.004 * wide, points[0] + 0.007 * wide],
            [(p * DENSITY, q * lower.rows) for p, q in ((0, 0.05), (lower.at[-1], 0.05), (lower.at[-1], 0.5), (0, 0.5))], "leg_lower", self.side, outward=(1, 0, 0), copy=True)


#              bone      s      y
PLEOPODS = {1: ("tail_1", 0.486, 0.160), 2: ("tail_1", 0.554, 0.163), 3: ("tail_2", 0.621, 0.165), 4: ("tail_2", 0.688, 0.163), 5: ("tail_3", 0.755, 0.158)}


def add_pleopods(model):
    for number, (bone, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", bone, place((0, y, s)))
        far = model.far[f"pleopods_{number}"] = Mesh()
        for _, side in SIDES:
            shape = {"foot": (0.064, y + 0.004, s), "along": (0.10, -1.0, 0.34), "across": (-0.30, 0.30, 1.0), "length": 0.106, "low": -0.026, "high": 0.034}
            add_leaf(mesh, "pleopod", **shape, fold=0.006, side=side, outward=(1, 0, 0), copy=number > 1)
            add_leaf(far, "pleopod", **shape, side=side, outward=(1, 0, 0), copy=True)


STEM = Tube("fan_stem", [(0.052, 0.180, 0.822), (0.096, 0.164, 0.874)], [(0.018, 0.015), (0.017, 0.012)], 4, turn=0.5)
BLADES = {"fork": {"foot": (0.082, 0.160, 0.862), "along": (0.20, -0.34, 0.90), "across": (1.0, -0.3, 0), "length": 0.112, "low": -0.016, "high": 0.016},
          "blade_inner": {"foot": (0.080, 0.163, 0.860), "along": (0.42, -0.46, 0.80), "across": (1.0, -0.50, 0), "length": 0.140, "low": -0.022, "high": 0.022},
          "blade_outer": {"foot": (0.092, 0.166, 0.866), "along": (0.74, -0.46, 0.72), "across": (1.0, -0.62, 0), "length": 0.180, "low": -0.030, "high": 0.030}}
#                 s      height of the middle, the shoulder and the edge; half width
TELSON = [(0.836, (0.215, 0.205, 0.170), 0.078), (0.902, (0.202, 0.192, 0.162), 0.084), (1.004, (0.162, 0.158, 0.146), 0.072)]


def add_tail_fan(model):
    fan, far = model.mesh("tail_fan"), model.far["tail_fan"]

    def telson(mesh, stations, picked, copy):
        for (s0, y0, h0), (s1, y1, h1) in zip(stations, stations[1:]):
            for a, b in zip(picked, picked[1:]):
                corners = [(s0, a, y0, h0), (s1, a, y1, h1), (s1, b, y1, h1), (s0, b, y0, h0)]
                shares = (0, 0.70, 1)
                points = [(shares[k] * h, y[k], s) for s, k, y, h in corners]
                for side in (1, -1):
                    put(mesh, points, [(s * DENSITY, x * DENSITY) for x, _, s in points], "telson", side, outward=(0.3, 1, 0), attrs=[(s, x) for x, _, s in points], copy=copy)
        (s0, y0, h0), (s1, y1, h1) = stations[0], stations[-1]      # below it is closed as far as the teeth
        share = (0.938 - s0) / (s1 - s0)
        s1, h1, low = 0.938, 0.074, y0[2] + share * (y1[2] - y0[2]) - 0.002
        corners = [(h0, y0[2] - 0.004, s0), (h1, low, s1), (-h1, low, s1), (-h0, y0[2] - 0.004, s0)]
        put(mesh, corners, [(s * DENSITY, x * DENSITY) for x, _, s in corners], "telson_belly", outward=(0, -1, 0), attrs=[(s, x) for x, _, s in corners], copy=copy)
    telson(fan, TELSON, (0, 1, 2), False)
    telson(far, TELSON[::2], (0, 2), True)
    for _, side in SIDES:
        STEM.add_to(fan, side)
        for name, blade in BLADES.items():
            add_leaf(fan, name, **blade, fold=0.005 if name != "fork" else 0, side=side)
            if name != "fork":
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

BACK, MID, LIGHT, FLANK, LOW = (180, 146, 126), (198, 166, 146), (224, 202, 182), (232, 208, 190), (246, 230, 216)
PATCH, EDGE, AMBER, WINE = (158, 92, 78), (104, 44, 40), (206, 162, 84), (92, 32, 36)
SHELL, SHELL_WING, WHITE, CREAM, YELLOW = (184, 150, 130), (222, 198, 176), (238, 232, 222), (238, 222, 190), (228, 180, 76)
SPOT = (52, 14, 30)
GIRTHS = [round_the(back)[-1] for bone in RINGS for _, back in tail_rings(bone)]
EDGES = [back for stretch in RINGS.values() for _, back, *_ in stretch]
FRONTS = [front for stretch in RINGS.values() for front, *_ in stretch]


def flat_colour(like, colour):
    return np.full((*like.shape, 3), np.array(colour, float))


def lifted(panel, light):
    """How much lighter each panel between two corners of a ring is painted. The row at a crease shows on both, so it lies in between."""
    number = np.clip(np.floor(panel), 0, len(light) - 1).astype(int)
    before = np.array(light)[np.maximum(number - 1, 0)]
    return (before + (np.array(light)[number] - before) * step(-0.07, 0.07, panel - number))[..., None]


def lift(colour, panel, light):
    """Applies it without bleaching the colour where it would get brighter than white."""
    colour = colour * lifted(panel, light)
    return colour * np.minimum(1, 250 / colour.max(axis=-1, keepdims=True))


def paint_tail(attrs):
    s, q, arc = attrs[..., 0], attrs[..., 1], attrs[..., 4]
    piece = np.clip(np.searchsorted(EDGES, s), 0, len(EDGES) - 1)
    front, back = np.array(FRONTS)[piece], np.array(EDGES)[piece]
    t = np.clip((s - front) / (back - front), 0, 1)
    girth = np.array(GIRTHS)[piece]
    cloud = noise(s * 34, q * 6, 3)
    colour = ramp(q + 0.10 * (cloud - 0.5), [0, 0.30, 0.58, 0.80, 1], [BACK, MID, FLANK, FLANK, LOW])
    # each ring is lightest in its middle, as if light went through it, and lies in the shadow of the one before it
    colour = mix(colour, LIGHT, 0.65 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 1.5 * (0.5 + 0.7 * (cloud - 0.3)))
    colour = colour * (1 - 0.24 * step(0.26, 0.0, t))[..., None]
    # the brownish pink clouds of the back: one in the middle and one on either side, across the hind half of each ring
    tail = s > 0.46
    side = step(0.055, 0.025, np.abs(q - 0.27)) * step(0.28, 0.45, t) * step(0.98, 0.86, t)
    middle = step(0.13, 0.08, q) * step(0.35, 0.5, t) * step(0.90, 0.78, t)
    colour = mix(colour, PATCH, (0.50 * np.maximum(side, middle) * tail + 0.30 * step(0.45, 0.2, q) * ~tail) * (0.55 + 0.75 * cloud))
    dots = cell_random(np.floor(s * DENSITY), np.floor(q * girth * DENSITY), 7) > 0.955
    colour = mix(colour, PATCH, 0.45 * dots * step(0.62, 0.5, q))
    # two of the rings bear a dark bar
    for number in (5, 8):
        at = FRONTS[number] + 0.60 * (EDGES[number] - FRONTS[number])
        colour = mix(colour, WINE, 0.72 * step(0.20, 0.13, q) * step(2.6, 1.6, np.abs(s - at) * DENSITY))
    # fine keels run along the back, and a pale one along the lower flank
    for at, strength in ((0.17, 0.40), (0.42, 0.45), (0.64, 0.35)):
        # straight along each ring: the upper two beside the middle, the lowest beside the edge
        near = (at * girth - arc if at < 0.5 else arc * (1 / np.maximum(q, 1e-3) - 1) - (1 - at) * girth) * DENSITY
        colour = mix(colour, LIGHT, 0.8 * strength * ((near >= 0.5) & (near < 1.5)))
        colour = mix(colour, (142, 82, 62), strength * (np.abs(near) < 0.5) * step(0.12, 0.25, t))
    colour = lift(colour, attrs[..., 3], (1.0, 1.02, 1.10, 1.24))
    colour = colour * (0.975 + 0.05 * cell_random(np.floor(s * DENSITY), np.floor(q * 48), 5))[..., None]
    gap = (back - s) * DENSITY
    colour = mix(colour, AMBER, 0.55 * ((gap >= 2) & (gap < 3)))
    colour = mix(colour, mix(flat_colour(s, EDGE), (142, 92, 66), step(0.55, 0.85, q)), np.where(gap < 1, 0.92, 0.62) * (gap < 2))
    return mix(colour, WHITE, 0.75 * step(0.93, 0.965, q))


def paint_carapace(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    first, last = CARAPACE[0][0], CARAPACE[-1][0]
    girth = np.interp(s, [c[0] for c in CARAPACE], [round_the(ring(*c, shell=True))[-1] for c in CARAPACE])
    cloud = noise(s * 26, q * girth * 26, 11)
    colour = ramp(q, (0, 0.40, 0.46, 0.8, 1), [SHELL, SHELL, SHELL_WING, SHELL_WING, WHITE])
    colour = mix(colour, LIGHT, 0.5 * step(0.40, 0.75, cloud))
    colour = colour * (0.975 + 0.05 * cell_random(np.floor(s * DENSITY), np.floor(q * girth * DENSITY), 13))[..., None]
    # the stomach shines through the middle plate, dark red-brown
    colour = mix(colour, PATCH, 0.80 * step(1.0, 0.55, np.hypot((s - 0.185) / 0.046, q / 0.17)))
    colour = mix(colour, PATCH, 0.45 * step(0.250, 0.285, s) * step(0.44, 0.2, q))
    # ridges along it: one in the middle, forked in front, one at the edge of the middle plate, one on the wing
    ridge = np.abs(q * girth - np.interp(s, (first, 0.135, 0.165, last), (0.012, 0.005, 0, 0))) * DENSITY
    colour = mix(colour, WINE, 0.60 * step(1.1, 0.6, ridge))
    for at, tone in ((0.215, 0.50), (0.435, 0.78), (0.70, 0.40)):
        colour = mix(colour, WINE, tone * step(1.0, 0.55, np.abs(q - at) * girth * DENSITY) * step(first + 0.004, first + 0.012, s) * (step(0.285, 0.270, s) if at != 0.435 else 1))
    # the furrow across the neck
    colour = mix(colour, (140, 84, 66), 0.55 * step(1.3, 0.6, np.abs(s - 0.232 - 0.05 * q) * DENSITY) * (q < 0.44))
    colour = lift(colour, attrs[..., 3], (1.0, 1.06, 1.16))
    colour = mix(colour, AMBER, 0.6 * step(1.7, 1.0, (1 - q) * girth * DENSITY))
    return mix(colour, (150, 92, 60), 0.85 * step(1.9, 1.1, (last - s) * DENSITY))


def paint_belly(attrs):
    s, x = attrs[..., 0], np.abs(attrs[..., 1])
    colour = mix(flat_colour(s, (222, 208, 196)), (204, 180, 168), noise(s * 50, x * 40, 23))
    colour = mix(colour, (176, 130, 112), 0.7 * step(0.29, 0.27, s) * step(0.006, 0.002, x))
    for at in EDGES:
        colour = mix(colour, (168, 122, 104), 0.55 * step(1.6, 0.6, np.abs(s - at) * DENSITY))
    return colour


def paint_cheek(attrs):
    return mix(flat_colour(attrs[..., 0], (222, 200, 184)), (186, 146, 128), step(0.35, 0.75, noise(attrs[..., 0] * 60, attrs[..., 1] * 60, 27)))


def paint_face(attrs):
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    return mix(mix(flat_colour(x, (206, 176, 160)), (234, 224, 212), step(0.206, 0.196, y)), (150, 96, 80), step(0.004, 0.001, x))


def paint_plate(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    return mix(flat_colour(x, (196, 154, 132)), WINE, 0.45 * step(0.106, 0.110, s))


def paint_brow(attrs):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(flat_colour(p, (196, 164, 156)), (222, 202, 194), step(0.45, 0.7, noise(p * 110, a * 9, 29)))


def paint_stalk(attrs):
    p = attrs[..., 0]
    return ramp(p, (0, 0.022, 0.040, 0.046), [(196, 162, 156), (218, 194, 188), (226, 214, 196), (168, 160, 110)])


EYE_LENGTH = EYE.at[-1]


def paint_eye(attrs):
    """Golden green facets in two lobes, between them the narrow band, and the dark points that follow whoever looks."""
    p, a = attrs[..., 0], attrs[..., 1]
    t = p / EYE_LENGTH
    colour = ramp(t, (0, 0.22, 0.5, 0.78, 1), [(190, 190, 84), (240, 236, 132), (222, 220, 112), (250, 246, 150), (206, 206, 100)])
    # it shimmers: brighter towards the front, greener behind
    colour = mix(colour, (164, 188, 104), 0.45 * step(0.25, 0.45, np.minimum(a, 1 - a)))
    colour = mix(colour, (244, 246, 176), 0.55 * step(0.14, 0.07, np.abs(a - 0.10)) * step(0.16, 0.26, t) * step(0.86, 0.76, t))
    colour = mix(colour, (128, 128, 52), 0.85 * (np.abs(t - 0.5) * EYE_LENGTH * DENSITY < 1.1))
    for at in (0.27, 0.73):
        colour = mix(colour, (22, 22, 20), 0.95 * step(2.3, 1.5, np.hypot((t - at) * EYE_LENGTH * DENSITY, (a - 0.17) * EYE.rows)))
    return mix(colour, (34, 34, 28), step(0.875, 0.93, t))


def paint_eye_cap(attrs):
    return flat_colour(attrs[..., 0], (40, 40, 32))


def paint_eye_foot(attrs):
    return flat_colour(attrs[..., 0], (196, 198, 92))


def paint_feeler(attrs):
    """Three long glassy joints with brown rings between them."""
    p = attrs[..., 0]
    end = FEELER.at[-1]
    colour = ramp(p / end, (0, 0.5, 1), [(214, 184, 172), (222, 196, 182), (212, 178, 158)])
    for at in (0.30, 0.64, 0.96):
        colour = mix(colour, (134, 76, 62), 0.75 * (np.abs(p / end - at) * end * DENSITY < 1.2))
    return colour


def paint_whip(attrs):
    p = attrs[..., 0]
    return ramp(p, (0, 0.06, 0.17), [(188, 134, 112), (196, 144, 120), (214, 172, 148)]) * np.where(np.floor(p * DENSITY / 3) % 2 == 0, 1.05, 0.93)[..., None]


def paint_feeler_2(attrs):
    p = attrs[..., 0]
    colour = ramp(p, (0, 0.07, 0.2), [(240, 234, 226), (236, 226, 214), (226, 206, 180)])
    return mix(colour, (172, 128, 108), 0.7 * (np.abs(p - 0.066) * DENSITY < 1.3))


def paint_shoulder(attrs):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(flat_colour(p, (224, 202, 186)), (190, 148, 128), step(0.45, 0.7, noise(p * 90, a * 7, 37)))


def paint_arm(attrs):
    """Pale and faintly pink with a yellow lower edge and an orange wrist."""
    p, a = attrs[..., 0], attrs[..., 1]
    share = p / ARM.at[-1]
    colour = mix(flat_colour(p, (232, 200, 180)), (244, 224, 204), step(0.35, 0.75, noise(p * 40, a * 5, 41)))
    colour = mix(colour, (204, 152, 130), 0.6 * step(0.14, 0.04, np.minimum(a, 1 - a)))
    colour = mix(colour, (242, 208, 132), 0.7 * step(0.12, 0.05, np.abs(a - 0.44)))
    colour = colour * (1 + 0.10 * step(0.12, 0.2, a) * step(0.5, 0.4, a))[..., None]
    return mix(colour, (222, 150, 64), 0.8 * step(0.86, 0.94, share))


def paint_hand(attrs):
    """A big flat plate, whitish like porcelain, yellow at both ends."""
    p, a = attrs[..., 0], attrs[..., 1]
    share = p / HAND.at[-1]
    colour = ramp(np.minimum(a, 1 - a) * 2, (0, 0.35, 0.65, 1), [(240, 226, 196), (250, 244, 230), (244, 236, 216), (228, 212, 186)])
    colour = mix(colour, (250, 250, 244), 0.6 * step(1.0, 0.5, np.hypot((share - 0.55) / 0.30, (a - 0.22) / 0.12)))
    colour = mix(colour, (226, 206, 180), 0.45 * step(0.55, 0.8, noise(p * 42, a * 6, 43)))
    # the comb of tiny pegs along the upper edge, against which the blade closes
    pegs = step(0.075, 0.045, np.minimum(a, 1 - a)) * step(0.22, 0.28, share)
    colour = mix(colour, np.where((np.floor(p * DENSITY / 2) % 2 == 0)[..., None], np.array((250, 248, 240.0)), np.array((200, 172, 146.0))), 0.85 * pegs)
    colour = mix(colour, YELLOW, 0.75 * step(0.90, 0.97, share))
    return mix(colour, (226, 154, 62), 0.75 * step(0.10, 0.04, share))


TEETH = (0.040, 0.060, 0.080, 0.099, 0.117)     # how far from its joint each tooth stands; the tip of the blade is the sixth


def paint_blade(attrs):
    """A curved blade with long, sharp teeth, each longer than the one before it."""
    p, q = attrs[..., 0], attrs[..., 1]
    end = np.linalg.norm(BLADE_ALONG) + 0.011
    middle = -0.009 + 0.75 * np.clip(p - 0.075, 0, 1) ** 1.35       # it curves over at its end
    half = np.interp(p, (0, 0.016, 0.07, 0.12, end), (0.0070, 0.0092, 0.0078, 0.0056, 0.0012))
    shape = np.abs(q - middle) < half
    tooth = np.zeros(p.shape, bool)
    for i, at in enumerate(TEETH):
        long = 0.020 + 0.0034 * i
        down = (q - middle) / long      # 0 at the blade, 1 at the point; the teeth lean towards the tip
        tooth |= (down > 0) & (down < 1) & (np.abs(p - at - 0.012 * down) < 0.0050 * (1 - down) + 0.0016)
    colour = ramp(p, (0, 0.02, 0.06, end), [(238, 180, 88), (250, 230, 188), (252, 246, 232), (254, 252, 246)])
    colour = mix(colour, (212, 186, 164), 0.6 * step(0.3, 0.9, (middle - q) / half) * shape)
    return mix(colour, (252, 248, 242), 1.0 * tooth * ~shape), shape | tooth


def paint_jaw_arm(attrs):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(flat_colour(p, (228, 212, 198)), (190, 152, 134), 0.7 * step(0.55, 0.8, noise(p * 90, a * 6, 45)))


def paint_jaw_hand(attrs):
    p, a = attrs[..., 0], attrs[..., 1]
    return mix(flat_colour(p, (240, 230, 216)), (214, 176, 132), 0.8 * step(0.030, 0.038, p))


def paint_leg_upper(attrs):
    p = attrs[..., 0]
    return mix(ramp(p, (0, 0.03, 0.07), [(222, 202, 186), (236, 228, 218), (242, 238, 232)]), (196, 164, 148), 0.6 * step(1.8, 1.0, np.abs(p - 0.040) * DENSITY))


def paint_leg_lower(attrs):
    p = attrs[..., 0]
    colour = ramp(p, (0, 0.05, 0.10, 0.135), [(244, 240, 234), (238, 230, 222), (246, 242, 236), (232, 216, 196)])
    return mix(colour, (196, 164, 148), 0.6 * step(1.5, 0.8, np.abs(p - 0.088) * DENSITY))


def paint_twig(attrs):
    return ramp(attrs[..., 0], (0, 0.03, 0.09), [(226, 212, 200), (236, 230, 222), (240, 236, 230)])


def oval(p, q, at, across, long, wide):
    return np.hypot((p - at) / long, (q - across) / wide)


def fringed(p, q, at, across, long, wide, deep=0.10):
    """The outline of a blade with a fringe of bristles: every other row of texels reaches further."""
    angle = np.arctan2((q - across) / wide, (p - at) / long)
    teeth = np.floor(angle * (long + wide) * DENSITY / 2.0) % 2
    return oval(p, q, at, across, long, wide) < 1 - deep + deep * teeth


def paint_paddle(attrs):
    """The scale of the second feeler: a long glassy oval with a yellowish rib and a fringe."""
    p, q = attrs[..., 0], attrs[..., 1]
    foot = (np.abs(q) < 0.0075) & (p < 0.05)
    shape = fringed(p, q, 0.092, -0.002, 0.065, 0.0255, 0.14) | foot
    r = oval(p, q, 0.092, -0.002, 0.065, 0.0255)
    colour = mix(flat_colour(p, (226, 208, 186)), (244, 230, 214), noise(p * 34, (q + 0.3 * p) * 150, 47))
    colour = mix(colour, (204, 176, 156), 0.7 * step(0.82, 0.92, r))
    inner = oval(p, q, 0.090, 0.000, 0.050, 0.0155)
    colour = mix(colour, (252, 244, 220), 0.9 * step(0.24, 0.12, np.abs(inner - 1.0)))
    colour = mix(colour, (222, 190, 148), 0.5 * step(0.8, 0.5, inner))
    return mix(colour, (214, 178, 152), step(0.040, 0.026, p)), shape


def paint_pleopod(attrs):
    """Two white, feathery leaves on one stem."""
    p, q = attrs[..., 0], attrs[..., 1]
    stem = (p < 0.046) & (np.abs(q - 0.002) < 0.0070 + 0.12 * np.clip(p, 0, 0.04))
    front, back = oval(p, q, 0.068, -0.0105, 0.037, 0.0140), oval(p, q, 0.064, 0.0150, 0.036, 0.0160)
    shape = stem | fringed(p, q, 0.068, -0.0105, 0.037, 0.0140, 0.09) | fringed(p, q, 0.064, 0.0150, 0.036, 0.0160, 0.09)
    colour = mix(flat_colour(p, (248, 242, 238)), (226, 210, 204), step(0.55, 0.95, np.minimum(front, back)))
    colour = mix(colour, (250, 248, 246), 0.8 * step(1.7, 0.9, np.abs(np.where(front < back, q + 0.0105, q - 0.0150)) * DENSITY) * (p > 0.04))
    colour = mix(colour, (186, 164, 160), 0.7 * step(0.12, 0.05, np.abs(front - back)) * (p > 0.040))
    return mix(colour, mix(flat_colour(p, (242, 238, 234)), (212, 186, 176), step(0.012, 0.004, p)), 1.0 * stem * (p < 0.042)), shape


def paint_stem(attrs):
    p, a = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.04, 0.075), [(196, 146, 124), (212, 168, 144), (216, 176, 140)])
    return mix(colour, AMBER, 0.75 * step(0.08, 0.03, np.minimum(np.abs(a - 0.12), np.abs(a - 0.38))))


def paint_fork(attrs):
    """The two unequal spines that the stem sends out between the blades."""
    p, q = attrs[..., 0], attrs[..., 1]
    shape = np.zeros(p.shape, bool)
    for across, end, wide in ((-0.006, 0.108, 0.0075), (0.0075, 0.078, 0.0060)):
        shape |= (np.abs(q - across) < wide * np.clip((end - p) / 0.055, 0, 1) + 0.0006) & (p < end)
    colour = ramp(p, (0, 0.05, 0.075, 0.11), [(204, 158, 134), (212, 170, 140), (230, 188, 96), (240, 214, 130)])
    return colour, shape


def paint_fan(attrs, outer):
    p, q = attrs[..., 0], attrs[..., 1]
    if not outer:
        shape = fringed(p, q, 0.078, 0, 0.060, 0.0205, 0.18) | ((np.abs(q) < 0.010) & (p < 0.05))
        r = oval(p, q, 0.078, 0, 0.060, 0.0205)
        colour = mix(flat_colour(p, (214, 184, 166)), (228, 194, 110), 0.85 * step(0.66, 0.80, r))
        colour = mix(colour, (112, 92, 112), 0.85 * step(1.1, 0.8, oval(p, q, 0.086, 0.001, 0.042, 0.0080)))
        return mix(colour, (208, 162, 138), step(0.034, 0.020, p)), shape
    # two pieces, one behind the other; the outer edge of the first bears a row of yellow spines, the second is a paddle
    shaft = np.interp(p, (0, 0.02, 0.07, 0.108), (0.0105, 0.0150, 0.0165, 0.0135))
    spines = (q > 0) & (p > 0.030) & (p < 0.110) & (q < shaft + 0.0075) & (np.floor((p - 0.5 * q) * DENSITY / 2) % 2 == 0)
    tip = oval(p, q, 0.137, 0.000, 0.040, 0.0225)
    shape = ((np.abs(q) < shaft) & (p < 0.108)) | spines | fringed(p, q, 0.137, 0.000, 0.040, 0.0225, 0.16)
    colour = mix(flat_colour(p, (208, 162, 140)), (222, 186, 160), noise(p * 60, q * 60, 57))
    colour = mix(colour, (96, 60, 76), 0.85 * step(1.1, 0.8, oval(p, q, 0.066, 0.0035, 0.034, 0.0072)))
    colour = mix(colour, (228, 190, 104), 0.7 * step(0.0035, 0.0015, np.abs(q + shaft - 0.002)) * (p < 0.105))
    blade = mix(flat_colour(p, (226, 206, 128)), (190, 176, 112), step(0.78, 0.95, tip))
    blade = mix(blade, (72, 56, 62), 0.92 * step(1.1, 0.85, oval(p, q, 0.137, 0.000, 0.0265, 0.0105)))
    colour = np.where((p > 0.108)[..., None], blade, colour)
    colour = mix(colour, (232, 190, 84), 0.9 * (np.abs(p - 0.107) * DENSITY < 1.4))
    return mix(colour, (242, 206, 106), 1.0 * spines * (q > shaft)), shape


def paint_telson(attrs):
    """The broad plate with a ridge in the middle, spines along its edge, and the mark of the species: two eye spots."""
    s, x = attrs[..., 0], np.abs(attrs[..., 1])
    half = np.interp(s, [station[0] for station in TELSON], [station[2] for station in TELSON])
    share = x / half
    # six strong spines at the hind edge, tiny teeth between them, and a bay on either side
    ends = np.interp(share, (0, 0.07, 0.15, 0.22, 0.38, 0.52, 0.60, 0.66, 0.80, 0.93, 1.0), (0.968, 0.976, 1.002, 0.978, 0.971, 0.975, 0.992, 0.966, 0.950, 0.974, 0.934))
    comb = (np.floor(x * DENSITY / 2) % 2 == 0) * 0.0045
    ends = np.where((share > 0.22) & (share < 0.52), ends + comb, ends)
    shape = (s < ends) & ((share < 0.965) | (s < 0.880) | (np.abs(s - 0.915) < 0.008))
    colour = mix(flat_colour(s, (182, 140, 120)), (160, 110, 96), step(0.900, 0.960, s))
    colour = mix(colour, (206, 160, 136), 0.7 * step(0.45, 0.7, noise(s * 40, x * 40, 61)))
    # rows of pits run back from the spots
    colour = mix(colour, (140, 84, 76), 0.35 * step(0.905, 0.915, s) * step(0.965, 0.955, s) * (np.floor(x * DENSITY / 1.5) % 3 == 0) * (share < 0.7))
    colour = mix(colour, (128, 66, 64), 0.55 * step(0.022, 0.010, ends - s) * step(0.0035, 0.006, ends - s))
    colour = mix(colour, (210, 176, 146), 0.6 * step(1.8, 1.0, np.abs(share - 0.86) * half * DENSITY))
    colour = colour * (1 + 0.10 * step(0.68, 0.74, share))[..., None]
    spot = oval(s, x, 0.881, 0.0178, 0.0220, 0.0160)
    ring_ = oval(s, x, 0.881, 0.0155, 0.0295, 0.0262)
    colour = mix(colour, (246, 240, 230), step(1.04, 0.94, ring_))
    colour = mix(colour, SPOT, step(1.10, 0.95, spot))
    colour = mix(colour, (112, 34, 44), 0.45 * step(0.62, 0.35, oval(s, x, 0.875, 0.0205, 0.0190, 0.0120)))
    colour = mix(colour, (222, 160, 84), 0.95 * step(1.05, 0.75, x * DENSITY))
    tips = np.min([np.abs(share - at) for at in (0.15, 0.60, 0.93)], axis=0) * half * DENSITY
    colour = mix(colour, (238, 194, 92), 0.95 * step(0.020, 0.010, ends - s) * step(2.4, 1.4, tips))
    colour = mix(colour, (232, 210, 176), 0.8 * step(0.006, 0.003, ends - s) * step(1.6, 2.6, tips))
    return mix(colour, AMBER, 0.75 * step(2.2, 1.2, np.abs(s - 0.8505) * DENSITY)), shape


SOLID = {"tail": paint_tail, "carapace": paint_carapace, "cheek": paint_cheek, "tail_belly": paint_belly, "telson_belly": paint_belly, "carapace_belly": paint_belly, "face": paint_face,
         "plate": paint_plate, "brow": paint_brow, "brow_cap": paint_brow, "stalk": paint_stalk, "eye": paint_eye, "eye_cap": paint_eye_cap, "eye_foot": paint_eye_foot, "feeler": paint_feeler,
         "whip": paint_whip, "feeler_2": paint_feeler_2, "shoulder": paint_shoulder, "arm": paint_arm, "arm_cap": paint_arm, "hand": paint_hand, "hand_cap": paint_hand, "hand_foot": paint_hand, "jaw_arm": paint_jaw_arm,
         "jaw_hand": paint_jaw_hand, "leg_upper": paint_leg_upper, "leg_lower": paint_leg_lower, "twig": paint_twig, "fan_stem": paint_stem}
CUT = {"paddle": paint_paddle, "pleopod": paint_pleopod, "blade": paint_blade, "fork": paint_fork, "blade_inner": lambda m: paint_fan(m, False), "blade_outer": lambda m: paint_fan(m, True),
       "telson": paint_telson}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (SOLID | CUT).items():
        # from the tail to the head, because what a ring of the tail hides under the one before it must not paint over that one
        mask, attrs = paintkit.bake(model.faces()[::-1], island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask])
            fresh = shape
        else:
            part[mask] = painter(attrs[mask])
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


def reach_of(model, bones, alpha):
    """The first and the last s that these bones cover with visible texels."""
    seen = []
    for name in bones:
        for face in model.mesh(name).faces:
            points, uvs = np.array(face.points), np.array(face.uvs)
            for corners in ((0, 1, 2), (0, 2, 3))[:len(points) - 2]:
                for a in np.linspace(0, 1, 61):
                    share = np.stack([np.full(61, a), np.linspace(0, 1 - a, 61), 1 - a - np.linspace(0, 1 - a, 61)], axis=1)
                    uv = np.clip((share @ uvs[list(corners)]).astype(int), 0, WIDTH - 1)
                    seen.append((share @ points[list(corners)])[alpha[uv[:, 1], uv[:, 0]], 2])
    seen = np.concatenate(seen) / SIZE
    return seen.min(), seen.max()


def check(model, alpha):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"
    assert {face.island for face in model.faces()} == set(SOLID | CUT), "parts without a painter, or painters without a part"
    front, back = reach_of(model, ("eye_left", "head", "tail_fan"), alpha)
    assert abs(front + 0.5) < 0.003 and abs(back - 0.5) < 0.003, f"it reaches from {front:.4f} to {back:.4f}: STRETCH {STRETCH / (back - front):.4f}, FRONT {FRONT + (front + 0.5) / STRETCH:.4f}"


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


TILT, DEPTH = 34, -0.412       # how the body stands in the burrow, in degrees and shares of its length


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
            pose.antennae[side] = swing(side, 62 if low else 10, (-52 if low else -20) + 4 * sine(phase, 2, 60 * side))
            pose.jaws[side] = bend(-4 + 9 * sine(phase, 4, 90 * side))
        pose.pleopods = [-10 + 14 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.180, 0.116, 0)))

    def buried(phase):
        """In the mouth of its burrow: the body stands aslant in the ground, only the eyes, the brow and the feelers look out."""
        pose = Pose()
        pose.shift = np.array([0.0015 * sine(phase, 1), DEPTH + 0.0025 * sine(phase, 1, 40), 0])
        pose.turn = bend(TILT + 0.8 * sine(phase, 1, 60))
        pose.head = bend(4 + 1.0 * sine(phase, 1, 30))
        pose.tail = 3 + 0.5 * sine(phase, 1, 90), 4, 4, 0
        fold_legs(pose, phase, sway=0.02)
        look_about(pose, phase)
        for _, side in SIDES:
            flick = bump(phase, 0.16, 0.26) if side > 0 else bump(phase, 0.62, 0.72)
            pose.antennules[side] = swing(side, 10 + 4 * sine(phase, 1, 70 * side), 6 + 5 * sine(phase, 2, 40 + 80 * side)) @ bend(-20 + 22 * flick)
            pose.antennae[side] = swing(side, 16 + 3 * sine(phase, 1, 100 + 50 * side), 24 + 3 * sine(phase, 1, 30 + 60 * side))
            pose.jaws[side] = bend(-5 + 3 * sine(phase, 2, 90 * side))
        pose.pleopods = beat(phase, 3, 12, -4)
        return pose
    clips["buried"] = make_clip(4.0, 96, buried)

    # The strike. It plays on top of the other movements and is blended in within two ticks, so it moves nothing but the claws.
    # Each part turns about one axis, or the blend would lead the spears astray. The hand swings out under the arm, and from
    # its end the blade unfolds.
    gape = animkit.Clip(1.0, 4)
    for word, side in SIDES:
        gape.hold(f"claw_{word}", "rotation", angles(bend(6)))
        gape.hold(f"claw_{word}", "position", SIZE * STRETCH * np.array([0, 0.004, -0.030]))
        gape.hold(f"claw_{word}_hand", "rotation", angles(bend(168)))
        gape.hold(f"claw_{word}_blade", "rotation", angles(bend(162)))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shrimp = build()
    rows = pack(shrimp)
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar; {rows} of {HEIGHT} rows of the texture used")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.4, 0.3, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    colour, alpha = paint(shrimp)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shrimp) if args.layout else (colour, alpha)))
    check(shrimp, alpha)
