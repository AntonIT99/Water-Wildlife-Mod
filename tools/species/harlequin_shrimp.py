"""Harlequin shrimp (Hymenocera picta): model, texture and animations.

    python tools/species/harlequin_shrimp.py            writes the three asset files
    python tools/species/harlequin_shrimp.py --layout   writes a texture that shows the layout instead

A grown one, 4 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 0.64 units.
It stands on the ground, y = 0, on its last three pairs of legs, the abdomen humped and the tail fan tucked down, as it does in
life. The second pair of legs carries the flat claws, the third maxillipeds are the four white lobes before the mouth, and the
antennules are the striped plates and white flags on the head.

All measures below are shares of the length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import mix, noise, polyline_distance, ramp, segment_distance, step

NAME = "harlequin_shrimp"
WIDTH, HEIGHT = 256, 224
SIZE = 0.64
DENSITY = 200           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))
UP, AHEAD, ACROSS = (0, 1, 0), (0, 0, -1), (1, 0, 0)
FLIP = np.diag([-1.0, 1.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def add(mesh, island, points, uvs, attrs, side=1, far=False, shared=False, **facing):
    """A face given for the right side; the left one shows the same texels."""
    if "outward" in facing:
        facing["outward"] = np.array(facing["outward"], float) * (side, 1, 1)
    if "inside" in facing:
        facing["inside"] = place(*(np.array(facing["inside"], float) * (side, 1, 1)))
    mesh.add([place(*(np.array(p, float) * (side, 1, 1))) for p in points], uvs, island=island, attrs=attrs, mirrored=side < 0 or far or shared, **facing)


# ---------------------------------------------------------------------------------------------
# Body. A ring runs from the middle of the back down to the free edge of the shell, whose plates hang lower than the belly.
# The rings turn with the bend of the abdomen.

#        back: s, y      edge: s, y      half width
HEAD = [((0.085, 0.485), (0.100, 0.300), 0.052), ((0.160, 0.560), (0.150, 0.225), 0.106), ((0.265, 0.562), (0.260, 0.205), 0.136), ((0.376, 0.482), (0.352, 0.250), 0.112)]
TAIL_1 = [((0.364, 0.474), (0.345, 0.235), 0.103), ((0.440, 0.566), (0.440, 0.180), 0.124), ((0.560, 0.640), (0.538, 0.200), 0.124)]
TAIL_2 = [((0.550, 0.631), (0.533, 0.210), 0.115), ((0.685, 0.612), (0.636, 0.272), 0.098), ((0.785, 0.508), (0.716, 0.340), 0.062), ((0.838, 0.390), (0.780, 0.328), 0.036)]
PIVOTS = {"body": (0, 0.38, 0.27), "tail_1": (0, 0.46, 0.36), "tail_2": (0, 0.54, 0.555), "tail_fan": (0, 0.365, 0.795)}
DOWN, OUT = (0, 0.09, 0.34, 0.68, 1.0), (0, 0.60, 0.97, 1.0, 0.84)
CORNER, BELLY = (2, 4), (2, 112)


def ring(station):
    (s0, y0), (s1, y1), half = station
    return np.array([(o * half, y0 + d * (y1 - y0), s0 + d * (s1 - s0)) for d, o in zip(DOWN, OUT)])


def girth(points):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def stretch(stations, start):
    """Where each ring lies along the texture: the mean of the ways along the back and along the flank."""
    rings = [ring(s) for s in stations]
    way = [0.5 * (np.linalg.norm(b[0] - a[0]) + np.linalg.norm(b[2] - a[2])) for a, b in zip(rings, rings[1:])]
    return [(r, girth(r), a) for r, a in zip(rings, start + np.concatenate([[0], np.cumsum(way)]))]


SKINS = {"body": stretch(HEAD, 0.0)}
SKINS["tail_1"] = stretch(TAIL_1, SKINS["body"][-1][2] + 0.02)
SKINS["tail_2"] = stretch(TAIL_2, SKINS["tail_1"][-1][2] + 0.02)


def on_skin(a, g):
    return CORNER[0] + a * DENSITY, CORNER[1] + g * DENSITY


def add_skin(mesh, name, picked=None, far=False):
    rings = [SKINS[name][i] for i in picked or range(len(SKINS[name]))]
    lines = (0, 2, 4) if far else (0, 1, 2, 3, 4)
    for (r0, g0, a0), (r1, g1, a1) in zip(rings, rings[1:]):
        middle = (0, *((r0[2] + r1[2]) / 2)[1:])
        for k, m in zip(lines, lines[1:]):
            attrs = [(a0, g0[k], g0[-1]), (a1, g1[k], g1[-1]), (a1, g1[m], g1[-1]), (a0, g0[m], g0[-1])]
            for side in (1, -1):
                add(mesh, "body", [r0[k], r1[k], r1[m], r0[m]], [on_skin(*t[:2]) for t in attrs], attrs, side, far, inside=middle)
        if not far:  # the belly, between the plates
            low = [0.75 * r[3] + 0.25 * r[4] for r in (r0, r1)]
            if r0 is SKINS[name][0][0] and name != "body":     # it reaches into the piece before, so that no gap opens
                low[0] = low[0] * (0.93, 1, 1) + (0, 0.008, -0.055)
            flat = [(low[0][0], a0), (low[1][0], a1), (-low[1][0], a1), (-low[0][0], a0)]
            points = [(x, low[i][1], low[i][2]) for (x, _), i in zip(flat, (0, 1, 1, 0))]
            add(mesh, "belly", points, [(BELLY[0] + a * DENSITY, BELLY[1] + 26 + x * DENSITY) for x, a in flat], flat, outward=(0, -1, 0))


def add_collar(mesh, name, before):
    """The front of a tail piece, hidden inside the piece before it until the tail bends."""
    r, g, a = SKINS[name][0]
    (r0, _, _), (r1, _, _) = SKINS[before][-2:]
    inner = r1 + min(1, 0.055 / np.linalg.norm(r1[2] - r0[2])) * (r0 - r1)
    core = inner[2] * (0, 1, 1)
    front = core + (0.70 if name == "tail_2" else 0.84) * (inner - core)
    for k in (0, 1, 2, 3) if name == "tail_2" else (0, 1, 2):
        for side in (1, -1):
            uvs = [on_skin(a + 0.004, g[k]), on_skin(a + 0.030, g[k]), on_skin(a + 0.030, g[k + 1]), on_skin(a + 0.004, g[k + 1])]
            add(mesh, "body", [front[k], r[k], r[k + 1], front[k + 1]], uvs, None, side, shared=True, inside=core)


# ---------------------------------------------------------------------------------------------
# Flat parts, each with a picture of its own: corner on the texture, first p, last q.

SHEETS = {"claw": ((203, 4), (0.0, -0.125)), "crest": ((4, 168), (-0.005, 0.600)), "face": ((203, 104), (0, 0)), "plate": ((62, 168), (0, 0.032)), "flag": ((106, 168), (0, 0.040)),
          "telson": ((152, 168), (0, 0.022)), "uropod": ((152, 178), (0, 0.030)), "pleopod": ((206, 146), (0, 0.030)), "lobe": ((226, 104), (-0.070, -0.075))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    if name == "claw":    # stands upright on the texture
        return x + (q - q0) * DENSITY, y + (p - p0) * DENSITY
    if name == "lobe":
        return x + (p - p0) * DENSITY, y + (q - q0) * DENSITY
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


def add_flat(mesh, name, points, flat, side=1, far=False, shared=False, **facing):
    add(mesh, name, points, [spot(name, p, q) for p, q in flat], flat, side, far, shared, **facing)


CREST_AT, CREST_LOW = (0.0, 0.06, 0.11, 0.18, 0.27), (0.455, 0.462, 0.480, 0.540, 0.545)
CREST_TOP = (0.480, 0.533, 0.566, 0.592, 0.566)


def add_crest(mesh, far=False):
    """The rostrum: a high, thin, toothed crest that comes down between the eyes."""
    cuts = (0.0, 0.11, 0.27) if not far else (0.0, 0.15)
    for a, b in zip(cuts, cuts[1:]):
        flat = [(a, np.interp(a, CREST_AT, CREST_TOP) + 0.004), (b, np.interp(b, CREST_AT, CREST_TOP) + 0.004), (b, np.interp(b, CREST_AT, CREST_LOW)), (a, np.interp(a, CREST_AT, CREST_LOW))]
        for side in (1, -1):    # a sheet for each side; the keel broadens towards its foot, which also catches the light
            foot = [np.interp(s, (0, 0.11, 0.27), (0.008, 0.036, 0.040)) for s in (b, a)]
            add_flat(mesh, "crest", [(x, y, s) for (s, y), x in zip(flat, (0.0005, 0.0005, *foot))], flat, side, far=far, outward=(1, 0.2, 0))


def add_leaf(mesh, name, foot, along, across, spans, side, far=False, shared=False, turn=0.0, **facing):
    """A sheet from `foot` on: `spans` are (p, low, high); each piece after the first is turned by `turn` degrees around its fold."""
    at, along = np.array(foot, float), unit(along)
    across = unit(np.array(across, float) - along * np.dot(across, along))
    for (p0, l0, h0), (p1, l1, h1) in zip(spans, spans[1:]):
        end = at + (p1 - p0) * along
        add_flat(mesh, name, [at + l0 * across, end + l1 * across, end + h1 * across, at + h0 * across], [(p0, l0), (p1, l1), (p1, h1), (p0, h0)], side, far, shared, **facing)
        at, along = end, about(across, turn) @ along


PLATE_ROOT, PLATE_WAY, PLATE = np.array([0.026, 0.455, 0.040]), unit((0.07, 0.92, -0.38)), 0.165
FLAG_ROOT = PLATE_ROOT + (PLATE - 0.012) * PLATE_WAY


def add_antennule(mesh, side, far=False):
    """The broad striped stem, folded lengthwise like a gutter, and the white flag it carries."""
    out, over = unit((1.0, -0.05, 0.42)), np.array([0, 0.012, -0.012])
    for low, high in ((-0.029, 0.0), (0.0, 0.029)) if not far else ((-0.027, 0.027),):
        flat = [(0, low), (PLATE, low), (PLATE, high), (0, high)]
        points = [PLATE_ROOT + p * PLATE_WAY + q * (0.78 if p == 0 else 1.0) * out + (over if q == 0 else 0) for p, q in flat]
        add_flat(mesh, "plate", points, flat, side, far, outward=UP)
    spans = ((0, -0.016, 0.016), (0.085, -0.036, 0.036), (0.185, -0.037, 0.037)) if not far else ((0, -0.016, 0.016), (0.180, -0.038, 0.038))
    add_leaf(mesh, "flag", FLAG_ROOT, (0.50, 0.86, -0.02), (0.50, -0.25, 0.83), spans, side, far, turn=-16, outward=UP)


# Threads and limbs: strips with a fixed number of rows on the texture.
STRIPS = {"antenna": (4, 211, 2), "leg_upper": (4, 204, 3), "leg_lower": (52, 204, 3), "arm": (122, 204, 3), "small": (70, 211, 2), "stalk": (150, 211, 4)}


def on_strip(name, p, q):
    x, y, rows = STRIPS[name]
    return x + p * DENSITY, y + q * rows


def add_limb(mesh, name, points, sizes, over, side=1, sheets=2, start=0.0, far=False, shared=False):
    """A limb along points: two sheets make a roof that is seen from every side, three a closed tube, one a ribbon."""
    points = [np.array(p, float) for p in points]
    for i, (a, b) in enumerate(zip(points, points[1:])):
        along = unit(b - a)
        up = unit(np.array(over, float) - along * np.dot(over, along))
        cross = np.cross(along, up)
        corners = {1: (0, 180), 2: (125, 0, -125), 3: (0, 120, 240, 360)}[sheets]
        length = np.linalg.norm(b - a)
        flat = [(start, 0), (start + length, 0), (start + length, 1), (start, 1)]
        for n, (t0, t1) in enumerate(zip(corners, corners[1:])):
            (d0, d1) = (np.cos(np.radians(t)) * up + np.sin(np.radians(t)) * cross for t in (t0, t1))
            quad = [a + sizes[i] * d0, b + sizes[i + 1] * d0, b + sizes[i + 1] * d1, a + sizes[i] * d1]
            add(mesh, name, quad, [on_strip(name, *f) for f in flat], flat, side, far, shared or n > 0, outward=d0 + d1 if sheets > 1 else UP)
        start += length


EYE_ROOT, EYE_TIP = np.array([0.030, 0.462, 0.072]), np.array([0.112, 0.502, 0.036])
EYE_CORNER = (240, 142)     # 8 wide: the stalk from the root to the swollen end, below it the end itself


def add_eye(mesh, side, far=False):
    """The eyes sit on the ends of thick stalks that stand out like horns."""
    axis = unit(EYE_TIP - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(4) * 90 + 45)
    x, y = EYE_CORNER
    rows = [(EYE_ROOT, 0.017, 0), (EYE_ROOT + 0.62 * (EYE_TIP - EYE_ROOT), 0.017, 11), (EYE_TIP, 0.0215, 17)]
    circles = [[c + r * (np.cos(t) * a + np.sin(t) * b) for t in turns] for c, r, _ in rows]
    middle = (EYE_ROOT + EYE_TIP) / 2
    for i in (0, 2) if not far else (0,):
        j = i + 1 if not far else 2
        for n in range(4) if not far else (0, 2):
            if not far and i == 2:
                break
            m = (n + 1) % 4
            add(mesh, "eye", [circles[i][n], circles[i][m], circles[j][m], circles[j][n]],
                [(x, y + rows[i][2]), (x + 8, y + rows[i][2]), (x + 8, y + rows[j][2]), (x, y + rows[j][2])], None, side, shared=True, inside=middle)
    if not far:
        for n in range(4):
            m = (n + 1) % 4
            add(mesh, "eye", [circles[1][n], circles[1][m], circles[2][m], circles[2][n]], [(x, y + 11), (x + 8, y + 11), (x + 8, y + 17), (x, y + 17)], None, side, shared=True, inside=middle)
    add(mesh, "eye", circles[2], [(x, y + 18), (x + 8, y + 18), (x + 8, y + 26), (x, y + 26)], None, side, shared=True, outward=axis)


#        middle                 the way it faces        size
LOBES = (((0.052, 0.366, 0.020), (0.34, 0.26, -0.90), 0.062), ((0.047, 0.280, 0.002), (0.28, -0.12, -0.95), 0.056))


def add_lobes(mesh, side, far=False):
    """The third maxillipeds, whose joints are swollen into white shields before the mouth."""
    for centre, facing, size in LOBES:
        facing = unit(facing)
        right = unit(np.cross((0, 1, 0), facing)) * -1
        up = np.cross(facing, right)
        up = up if up[1] > 0 else -up

        def point(p, q, high):
            return np.array(centre) + p * right + q * up + high * facing
        # long straight inner edges, so that left and right close the face between them
        turns = np.radians((38, 90, 142, 218, 270, 322))
        rim = [(1.16 * size * np.cos(t), 1.18 * size * np.sin(t)) for t in turns]
        if far:
            for half in (rim[:4], rim[3:] + rim[:1]):
                add_flat(mesh, "lobe", [point(p, q, 0.012) for p, q in half], half, side, True, outward=facing)
            continue
        for i in range(6):
            flat = [rim[i], rim[(i + 1) % 6], (0.004, 0.004)]
            add_flat(mesh, "lobe", [point(*flat[0], 0), point(*flat[1], 0), point(*flat[2], 0.42 * size)], flat, side, shared=size < 0.055, outward=facing)


# ---------------------------------------------------------------------------------------------
# Limbs.

#        hip                    knee                   foot
LEGS = {3: ((0.075, 0.262, 0.185), (0.215, 0.275, 0.120), (0.285, 0.000, 0.075)),
        4: ((0.078, 0.255, 0.245), (0.240, 0.290, 0.265), (0.325, 0.000, 0.295)),
        5: ((0.072, 0.262, 0.300), (0.205, 0.292, 0.415), (0.275, 0.000, 0.510))}
FIRST = ((0.050, 0.262, 0.115), (0.125, 0.425, 0.005), (0.080, 0.345, -0.125))
ARM = ((0.060, 0.255, 0.140), (0.178, 0.290, 0.085), (0.196, 0.405, 0.005))

# The claw: a broad thin shield. p runs from the wrist to the tips, q from the outer edge (-) to the inner one (+).
CLAW_WAY = unit((0.10, -0.76, -0.64))
CLAW_FACE = unit(np.array([0.66, 0.42, -0.62]) - CLAW_WAY * np.dot((0.66, 0.42, -0.62), CLAW_WAY))
CLAW_IN = np.cross(CLAW_FACE, CLAW_WAY)
CLAW_IN = CLAW_IN if CLAW_IN[0] < 0 else -CLAW_IN
WRIST = (0.045, -0.045)
CLAW_AT = np.array(ARM[2]) - WRIST[0] * CLAW_WAY - WRIST[1] * CLAW_IN
#        p      outer    inner   bulge
CLAW = [(0.000, -0.080, 0.050, 0.004), (0.075, -0.121, 0.106, 0.030), (0.215, -0.123, 0.127, 0.036), (0.345, -0.108, 0.112, 0.024), (0.440, -0.062, 0.050, 0.004)]


def claw_point(p, q, high=0.0):
    return CLAW_AT + p * CLAW_WAY + q * CLAW_IN + high * CLAW_FACE


def add_claw(mesh, side, far=False):
    """Domed in front, almost flat behind; both faces show the same picture."""
    stations = CLAW if not far else [CLAW[0], CLAW[2], CLAW[4]]
    shares = (0, 0.30, 0.68, 1) if not far else (0, 0.5, 1)
    for (p0, l0, h0, b0), (p1, l1, h1, b1) in zip(stations, stations[1:]):
        for u, v in zip(shares, shares[1:]):
            flat = [(p0, l0 + u * (h0 - l0)), (p1, l1 + u * (h1 - l1)), (p1, l1 + v * (h1 - l1)), (p0, l0 + v * (h0 - l0))]
            bulges = [b * (w not in (0, 1)) for b, w in zip((b0, b1, b1, b0), (u, u, v, v))]
            add_flat(mesh, "claw", [claw_point(*f, b) for f, b in zip(flat, bulges)], flat, side, far, outward=CLAW_FACE)
        flat = [(p0, l0), (p1, l1), (p1, h1), (p0, h0)]
        add_flat(mesh, "claw", [claw_point(*f, -0.002) for f in flat], flat, side, far, True, outward=-CLAW_FACE)


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.hip, self.knee, self.foot = (place(*(np.array(p) * (side, 1, 1))) for p in LEGS[number])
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
        thigh, shin = np.array(thigh, float) * (self.side, 1, 1), np.array(shin, float) * (self.side, 1, 1)
        return self.turned(thigh, shin, np.cross(thigh, shin))


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def add_legs(model, word, side):
    for number, (hip, knee, foot) in LEGS.items():
        hip, knee, foot = (np.array(p) for p in (hip, knee, foot))
        name = f"leg_{word}_{number}"
        upper = model.bone(name, "body", place(*(hip * (side, 1, 1))))
        lower = model.bone(f"{name}_lower", name, place(*(knee * (side, 1, 1))))
        upper_far, lower_far = model.far[name], model.far[f"{name}_lower"] = Mesh(), Mesh()
        root, reach = hip - 0.025 * unit(knee - hip), knee - 0.006 * unit(foot - knee)
        for meshes, far in (((upper, lower), False), ((upper_far, lower_far), True)):
            shared = number != 4
            add_limb(meshes[0], "leg_upper", [root, knee], (0.0145, 0.0130), (0, 1, 0), side, 2 if not far else 1, far=far, shared=shared)
            add_limb(meshes[1], "leg_lower", [reach, foot], (0.0125, 0.0070), (1, 0.4, 0), side, 2, far=far, shared=shared)


#            bone, where it hangs
PLEOPODS = {1: ("tail_1", (0.050, 0.225, 0.410)), 2: ("tail_1", (0.052, 0.215, 0.465)), 3: ("tail_1", (0.052, 0.225, 0.515)), 4: ("tail_2", (0.046, 0.262, 0.580)), 5: ("tail_2", (0.036, 0.305, 0.645))}
FAN_WAY = unit((0, -0.70, 0.71))


def add_tail_fan(mesh, far=False):
    across = unit(np.cross((1.0, 0, 0), FAN_WAY))
    across = across if across[1] > 0 else -across
    root = np.array(PIVOTS["tail_fan"]) + 0.010 * across - 0.030 * FAN_WAY
    if not far:
        for side in (1, -1):    # the telson, a narrow roof over the blades
            flat = [(0, 0), (0.240, 0), (0.240, 0.006), (0, 0.021)]
            add_flat(mesh, "telson", [root + p * FAN_WAY + (q, 0, 0) + (0.018 - 0.045 * p - 0.5 * q) * across for p, q in flat], flat, side, outward=across + (0.5, 0, 0))
    for side in (1, -1):
        for number, (turn, drop, length) in enumerate(((0.16, 0.000, 0.96), (0.40, -0.010, 1.0))):
            if far and number == 0:
                continue
            add_leaf(mesh, "uropod", root + (0.012, 0, 0) + drop * across, FAN_WAY + (turn, 0, 0), np.array((1.0, 0, 0)) - 0.55 * across, ((0, -0.022, 0.022), (0.305 * length, -0.029, 0.029)),
                     side, far, number == 0, outward=across)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    parents = {"body": "root", "tail_1": "body", "tail_2": "tail_1", "tail_fan": "tail_2"}
    for name, parent in parents.items():
        model.bone(name, parent, place(*PIVOTS[name]))
        model.far[name] = Mesh()
    body = model.mesh("body")
    for name, picked in (("body", (0, 1, 3)), ("tail_1", (0, 2)), ("tail_2", (0, 1, 3))):
        add_skin(model.mesh(name), name)
        add_skin(model.far[name], name, picked, far=True)
    add_collar(model.mesh("tail_1"), "tail_1", "body")
    add_collar(model.mesh("tail_2"), "tail_2", "tail_1")
    add_tail_fan(model.mesh("tail_fan"))
    add_tail_fan(model.far["tail_fan"], far=True)
    snout = SKINS["body"][0][0]
    for k, m in ((0, 2), (2, 4)):   # the face behind the mouthparts
        for mesh, far in ((body, False), (model.far["body"], True)):
            corners = [snout[k], snout[m], snout[m] * (-1, 1, 1), snout[k] * (-1, 1, 1)]
            flat = [(0.055 + x, 0.49 - y) for x, y, _ in corners]
            add(mesh, "face", corners, [(203 + p * DENSITY, 104 + q * DENSITY) for p, q in flat], flat, far=far, outward=(0, 0, -1))
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_crest(mesh, far)
        for _, side in SIDES:
            add_eye(mesh, side, far)
    for word, side in SIDES:
        mirror = np.array([side, 1, 1])
        feeler = model.bone(f"antennule_{word}", "body", place(*(PLATE_ROOT * mirror)))
        add_antennule(feeler, side)
        far = model.far[f"antennule_{word}"] = Mesh()
        add_antennule(far, side, True)
        antenna = model.bone(f"antenna_{word}", "body", place(*(np.array([0.045, 0.430, 0.070]) * mirror)))
        add_limb(antenna, "antenna", [(0.045, 0.430, 0.070), (0.180, 0.575, -0.080)], (0.0060, 0.0045), (0, 1, 0.3), side, 1)
        model.far[f"antenna_{word}"] = Mesh()
        jaw = model.bone(f"maxilliped_{word}", "body", place(*(np.array([0.045, 0.300, 0.105]) * mirror)))
        add_lobes(jaw, side)
        add_limb(jaw, "stalk", [(0.036, 0.330, 0.110), (0.046, 0.268, 0.006)], (0.030, 0.026), UP, side)
        far = model.far[f"maxilliped_{word}"] = Mesh()
        add_lobes(far, side, True)
        name = f"leg_{word}_1"
        add_limb(model.bone(name, "body", place(*(np.array(FIRST[0]) * mirror))), "small", FIRST, (0.0095, 0.0085, 0.0065), (0.6, 0.5, 0.3), side)
        far = model.far[name] = Mesh()
        add_limb(far, "small", FIRST, (0.011, 0.010, 0.008), (0.6, 0.5, 0.3), side, 1, far=True)
        name = f"leg_{word}_2"
        upper = model.bone(name, "body", place(*(np.array(ARM[0]) * mirror)))
        add_limb(upper, "arm", ARM, (0.0175, 0.0185, 0.0200), (0, 1, 0.2), side, 3)
        far = model.far[name] = Mesh()
        add_limb(far, "arm", ARM, (0.0175, 0.0185, 0.0200), (0.3, 1, 0.2), side, 1, far=True)
        lower = model.bone(f"{name}_lower", name, place(*(np.array(ARM[2]) * mirror)))
        add_claw(lower, side)
        far = model.far[f"{name}_lower"] = Mesh()
        add_claw(far, side, True)
        add_legs(model, word, side)
    for number, (parent, (x, y, s)) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        for _, side in SIDES:
            add_leaf(mesh, "pleopod", (x, y, s), (0.10, -1.0, 0.45), (0.5, 0, 1.0), ((0, -0.026, 0.026), (0.080, -0.026, 0.026)), side, shared=number > 1, outward=(1, 0, 0))
        far = model.far[f"pleopods_{number}"] = Mesh()
        if number in (2, 4):
            add_leaf(far, "pleopod", (0, y, s), (0, -1.0, 0.45), (0, 0, 1.0), ((0, -0.026, 0.026), (0.080, -0.026, 0.026)), 1, True, outward=(1, 0, 0))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. The blotches are few, large and clear: a mauve heart, a blue rim, and a thin yellowish halo around it on the shell.

SHELL, SHADE, HALO = (243, 238, 232), (214, 204, 210), (240, 222, 168)
HEART, MAUVE, RIM = (124, 84, 116), (100, 62, 104), (50, 42, 112)
CLAW_TONES = (50, 60, 138), (122, 78, 118), (174, 122, 146)
BAND, WHITE = (40, 56, 134), (240, 240, 242)

#          s      y      half length, half height, tilt, how three-cornered, where its corners point; seen from the left
SPOTS = [(0.232, 0.508, 0.062, 0.066, 20, 0.16, 40), (0.272, 0.318, 0.080, 0.078, 0, 0.13, 200), (0.104, 0.392, 0.040, 0.100, 0, 0.08, 0), (0.366, 0.440, 0.042, 0.062, 0, 0.10, 90),
         (0.468, 0.468, 0.086, 0.062, -35, 0.16, 10), (0.402, 0.310, 0.050, 0.062, 10, 0.18, 70), (0.500, 0.602, 0.066, 0.050, 0, 0.14, 100), (0.512, 0.335, 0.058, 0.070, -20, 0.20, 150),
         (0.440, 0.205, 0.060, 0.034, 0, 0.05, 0), (0.612, 0.480, 0.056, 0.072, 15, 0.20, 250), (0.590, 0.290, 0.050, 0.060, 25, 0.14, 30), (0.638, 0.622, 0.050, 0.044, 0, 0.12, 60),
         (0.708, 0.525, 0.044, 0.060, -20, 0.16, 120), (0.690, 0.375, 0.050, 0.060, 0, 0.18, 330), (0.772, 0.475, 0.034, 0.050, 0, 0.12, 0), (0.815, 0.365, 0.040, 0.060, 0, 0.0, 0)]


def locate(s, y):
    """Where a point seen from the side lies on the skin: along and around."""
    best = None
    for rings in SKINS.values():
        for (r0, g0, a0), (r1, g1, a1) in zip(rings, rings[1:]):
            for u in np.linspace(0, 1, 25):
                for k in range(4):
                    for v in np.linspace(0, 1, 13):
                        p = (1 - u) * ((1 - v) * r0[k] + v * r0[k + 1]) + u * ((1 - v) * r1[k] + v * r1[k + 1])
                        away = np.hypot(p[2] - s, p[1] - y)
                        if best is None or away < best[0] - 1e-9:
                            best = away, (1 - u) * a0 + u * a1, (1 - u) * ((1 - v) * g0[k] + v * g0[k + 1]) + u * ((1 - v) * g1[k] + v * g1[k + 1])
    return best[1:]


def blotched(colour, p, q, spots, seed=1, wobble=0.034, tones=(RIM, MAUVE, HEART), gap=0.016):
    """Paints uneven blotches (p, q, half length, half height, tilt, three-cornered, phase). Where two come close, a strip of
    shell stays between them, and their sides grow straight there, as on the animal."""
    nearest, second = np.full(p.shape, 9.0), np.full(p.shape, 9.0)
    for cp, cq, rp, rq, tilt, corner, phase in ((*s, 0, 0, 0)[:7] for s in spots):
        c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
        x, y = ((p - cp) * c + (q - cq) * s) / rp, ((q - cq) * c - (p - cp) * s) / rq
        way = np.arctan2(y, x) - np.radians(phase)
        depth = (np.hypot(x, y) / (1 + corner * np.cos(3 * way) + 0.5 * corner * np.cos(2 * way + 1)) - 1) * min(rp, rq)
        second = np.minimum(second, np.maximum(nearest, depth))
        nearest = np.minimum(nearest, depth)
    depth = np.maximum(nearest, (gap - second + nearest) / 2)
    depth = depth + wobble * (0.7 * noise(p * 17, q * 17, seed) + 0.3 * noise(p * 45, q * 45, seed + 1) - 0.5)
    colour = mix(colour, HALO, 0.55 * step(0.016, 0.004, depth))
    inside = ramp(-depth, (0.005, 0.012, 0.045), tones)
    return mix(colour, inside, step(0.0025, -0.0025, depth))


def paint_body(attrs):
    a, g, whole = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    q = g / whole
    colour = ramp(q + 0.10 * (noise(a * 14, g * 14, 3) - 0.5), (0, 0.35, 0.75, 1.0), [(246, 242, 234), SHELL, (232, 224, 224), (214, 200, 208)])
    # soft shadows behind the carapace and where each ring of the abdomen slips under the one before
    for name in ("tail_1", "tail_2"):
        start = SKINS[name][0][2]
        for at in ((start, SKINS[name][1][2]) if name == "tail_1" else (start, SKINS[name][1][2], SKINS[name][2][2])):
            colour = mix(colour, (170, 152, 172), 0.55 * step(0.022, 0.0, a - at) * (a >= at - 0.002))
    colour = mix(colour, (226, 176, 158), 0.45 * step(0.045, 0.0, a) * step(0.95, 0.6, q))
    colour = blotched(colour, a, g, [(*locate(s, y), *rest) for s, y, *rest in SPOTS])
    # the free edge of the abdomen's plates is cut into broad round lobes
    tail = SKINS["tail_1"][0][2] - 0.015
    lobes = np.zeros_like(a)
    for name in ("tail_1", "tail_2"):
        for (_, _, a0), (_, _, a1) in zip(SKINS[name], SKINS[name][1:]):
            share = (a - a0) / (a1 - a0)
            lobes = np.where((share >= 0) & (share <= 1), 0.060 * (1 - np.sqrt(np.clip(1 - np.abs(2 * share - 1) ** 3, 0, 1))), lobes)
    left = whole - g
    colour = mix(colour, (250, 246, 244), 0.6 * (a > tail) * step(0.016, 0.006, left - lobes))
    return colour, (a < tail) | (left >= lobes)


def paint_belly(attrs):
    x, a = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (222, 206, 208.0)), (196, 172, 184), noise(x * 30, a * 30, 31))
    return mix(colour, (176, 150, 170), 0.6 * step(0.012, 0.0, x))


def paint_face(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    return mix(np.full((*p.shape, 3), (240, 218, 206.0)), (226, 190, 176), noise(p * 60, q * 60, 5))


def paint_crest(attrs):
    s, y = attrs[..., 0], attrs[..., 1]
    top = np.interp(s, CREST_AT, CREST_TOP)
    teeth = 0.014 * (1 - ((s - 0.012) / 0.021) % 1) * (s < 0.20) * (s > 0.012)
    shape = (y < top - 0.013 + teeth) & (y > np.interp(s, CREST_AT, CREST_LOW) - 0.01) & (s >= 0)
    colour = mix(np.full((*s.shape, 3), (255, 226, 204.0)), (255, 248, 238), step(0.08, 0.20, s))
    colour = mix(colour, (244, 178, 146), 0.6 * step(0.045, 0.015, y - np.interp(s, CREST_AT, CREST_LOW)) * step(0.17, 0.10, s))
    return mix(colour, (244, 234, 228), 0.8 * (y > top - 0.012)), shape


#         p      q       half length, half width
PATCHES = [(0.185, 0.052, 0.074, 0.056, 25, 0.18, 60), (0.150, -0.080, 0.044, 0.034, 10, 0.16, 20), (0.345, 0.020, 0.044, 0.052, 0, 0.16, 100), (0.255, -0.074, 0.034, 0.030, 0, 0.14, 0),
           (0.058, -0.074, 0.018, 0.017), (0.285, 0.112, 0.036, 0.022), (0.075, 0.085, 0.024, 0.020)]


def paint_claw(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    outer = np.interp(p, (0, 0.03, 0.075, 0.215, 0.345, 0.41, 0.435), (-0.050, -0.090, -0.108, -0.110, -0.096, -0.074, -0.040))
    inner = np.interp(p, (0, 0.02, 0.075, 0.15, 0.215, 0.28, 0.345, 0.39, 0.42, 0.435), (0.026, 0.062, 0.100, 0.116, 0.119, 0.116, 0.101, 0.075, 0.042, 0.010))
    spines = 0.011 * (1 - ((p - 0.02) / 0.052) % 1) * (p > 0.02) * (p < 0.33)
    inner = inner - 0.004 * (0.5 + 0.5 * np.cos(p * 2 * np.pi / 0.07))
    shape = (q > outer - spines) & (q < inner)
    colour = ramp((q + 0.12) / 0.24 + 0.2 * (noise(p * 16, q * 16, 12) - 0.5), (0, 0.5, 1), [(236, 230, 236), (246, 240, 232), (244, 236, 230)])
    colour = mix(colour, (226, 158, 146), 0.75 * step(0.050, 0.010, np.hypot(p - 0.075, (q - 0.020) * 0.8)))
    colour = blotched(colour, p, q, PATCHES, 17, 0.030, CLAW_TONES)
    # a pale shine in the middle of the largest blotches, which are swollen
    for cp, cq, r in ((0.190, 0.052, 0.030), (0.348, 0.016, 0.022)):
        colour = mix(colour, (232, 192, 196), 0.70 * step(r, 0.2 * r, np.hypot(p - cp, q - cq)))
    # the small movable finger at the outer edge near the tip, with a blue end
    away, _ = segment_distance(p, q, (0.285, -0.060), (0.425, -0.044))
    colour = mix(colour, (136, 108, 128), 0.8 * step(0.0055, 0.0025, away))
    colour = mix(colour, BAND, 0.85 * step(0.352, 0.366, p) * (q < np.interp(p, (0.285, 0.425), (-0.060, -0.044))))
    edge = np.minimum(q - outer + spines, inner - q)
    return mix(colour, (252, 248, 246), 0.6 * step(0.011, 0.004, edge) * (p < 0.35)), shape


def paint_plate(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    half = np.interp(p, (0, 0.03, 0.12, 0.155, 0.165), (0.020, 0.026, 0.028, 0.024, 0.012))
    wave = np.sin(2 * np.pi * (p + 0.007 * np.sin(q * 230) + 0.006 * noise(p * 40, q * 70, 3)) / 0.0215)
    colour = mix(np.full((*p.shape, 3), (238, 214, 182.0)), (178, 104, 66), 0.85 * step(-0.15, 0.35, wave) * step(0.158, 0.135, p))
    colour = mix(colour, (168, 92, 70), 0.55 * step(0.045, 0.0, p))
    return mix(colour, (248, 240, 232), 0.75 * step(0.007, 0.002, half - np.abs(q))), np.abs(q) < half


def paint_flag(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    half = np.interp(p, (0, 0.03, 0.075, 0.115, 0.150, 0.165, 0.174), (0.009, 0.011, 0.024, 0.0345, 0.0340, 0.026, 0.012))
    colour = mix(np.full((*p.shape, 3), (236, 206, 182.0)), (248, 246, 246), step(0.060, 0.095, p))
    for at, across in ((0.020, 0.0), (0.040, 0.003), (0.058, -0.004), (0.072, 0.007), (0.088, -0.013), (0.098, 0.006), (0.118, -0.008), (0.120, 0.018)):
        colour = mix(colour, (184, 96, 66), 0.8 * step(0.0075, 0.0045, np.hypot(p - at, q - across)))
    return mix(colour, (214, 212, 226), 0.6 * step(0.0045, 0.001, np.abs(q)) * (p > 0.12)), np.abs(q) < half


def paint_lobe(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    r = np.hypot(p, q * 1.1)
    colour = ramp(r, (0, 0.008, 0.015, 0.021, 0.027, 0.036), [(250, 226, 214), (246, 206, 194), (216, 124, 114), (222, 140, 126), (248, 222, 212), (253, 249, 244)])
    away = np.hypot(np.abs(p) - 0.034, q + 0.040)
    colour = mix(colour, (232, 172, 158), 0.55 * step(0.011, 0.005, away))
    return colour


def leaf(p, q, length, half, foot):
    share = np.clip(p / length, 0, 1)
    return (p < length) & (np.abs(q) < half * np.minimum(1, foot + 3.0 * share) * np.sqrt(1 - share ** 5))


def paint_uropod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(SHELL, float)), SHADE, 0.7 * step(0.0045, 0.0015, np.abs(q)))
    colour = mix(colour, (206, 128, 104), 0.65 * step(0.032, 0.012, np.abs(p - 0.165)))
    colour = blotched(colour, p, q, [(0.050, 0.004, 0.036, 0.019), (0.278, 0.0, 0.038, 0.030)], 23, 0.008)
    return colour, leaf(p, q, 0.302, 0.0275, 0.45)


def paint_telson(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(SHELL, float)), SHADE, step(0.004, 0.018, q))
    return blotched(colour, p, q, [(0.040, 0.0, 0.036, 0.030), (0.230, 0.0, 0.030, 0.030)], 29, 0.006)


def paint_pleopod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = np.full((*p.shape, 3), (240, 224, 222.0))
    colour = mix(colour, (198, 158, 176), 0.6 * step(0.005, 0.002, np.abs(q)))
    return mix(colour, MAUVE, 0.6 * step(0.048, 0.068, p)), leaf(p, q, 0.079, 0.023, 0.35)


def paint_limb(attrs, bands, soft=0.004, dark=BAND):
    """White with broad dark blue bands (from, to)."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(WHITE, float)), (208, 206, 222), 0.7 * q)
    for a, b in bands:
        inside = np.minimum(p - a, b - p)
        colour = mix(colour, mix(np.full((*p.shape, 3), np.array(dark, float)), (78, 92, 164), 0.6 * step(0.3, 0.0, q)), step(-soft / 2, soft / 2, inside))
    return colour


def paint_antenna(attrs):
    p = attrs[..., 0]
    return ramp(p, (0, 0.12, 0.28), [(226, 190, 176), (240, 232, 230), (246, 244, 248)])


SOLID = {"belly": paint_belly, "face": paint_face, "lobe": paint_lobe, "telson": paint_telson, "antenna": paint_antenna, "stalk": lambda m: mix(np.full((*m.shape[:-1], 3), (236, 206, 194.0)), (246, 238, 232), step(0.03, 0.09, m[..., 0])),
         "leg_upper": lambda m: paint_limb(m, ((0.040, 0.078), (0.108, 0.160))), "leg_lower": lambda m: paint_limb(m, ((0.030, 0.092), (0.128, 0.205), (0.232, 0.292))),
         "arm": lambda m: paint_limb(m, ((0.055, 0.095),), dark=(104, 70, 128)), "small": lambda m: paint_limb(m, ((0.070, 0.115), (0.160, 0.200), (0.262, 0.300)), dark=(150, 74, 92))}
CUT = {"body": paint_body, "claw": paint_claw, "crest": paint_crest, "plate": paint_plate, "flag": paint_flag, "uropod": paint_uropod, "pleopod": paint_pleopod}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(18), (0, 5, 10, 13, 17), [(222, 214, 216), (240, 240, 244), (244, 244, 248), (214, 210, 218), (232, 196, 178)])
    colour[y - 1:y + 18, x - 1:x + 9] = rows[[0, *range(18)]][:, None]
    ys, xs = np.mgrid[0:9, -1:9]
    away = np.hypot(xs - 3.5, ys - 3.5)
    colour[y + 18:y + 27, x - 1:x + 9] = ramp(away, (0, 1.3, 2.2, 3.2, 4.4), [(72, 54, 66), (104, 74, 78), (206, 146, 118), (236, 214, 200), (242, 238, 238)])
    alpha[y - 1:y + 27, x - 1:x + 9] = True
    for island, painter in (SOLID | CUT).items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask])
            if island == "body":    # its seams must not show gaps; only the lower edge is cut
                cut = mask & ~shape
                part, shape = paintkit.bleed(part, mask, 2)
                shape &= ~paintkit.grow(cut, 1) | (mask & ~cut)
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


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs.tolist()}"
    if count.max() > 1:
        ys, xs = np.nonzero(count > 1)
        raise AssertionError(f"{len(ys)} texels are claimed by two parts, x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand or legs point.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def bend(degrees):
    """What lies behind the pivot goes down, what lies before it goes up."""
    return about((1, 0, 0), degrees)


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


class Pose:
    """Turns of the paired parts are given for the right side; the left one mirrors them."""

    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0)           # how far tail_1, tail_2 and the fan are bent down, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.arms = {}                  # by side: turns of arm and claw
        self.first, self.antennules, self.antennae, self.jaws = {}, {}, {}, {}
        self.pleopods = [0] * 5         # how far each pair is swung forwards


def rotations(pose, legs):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    pivot = place(*PIVOTS["body"])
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
        def own(matrix, side=side):
            return matrix if side > 0 else FLIP @ matrix @ FLIP
        arm, claw = pose.arms.get(side, (np.eye(3), np.eye(3)))
        result[f"leg_{word}_2"], result[f"leg_{word}_2_lower"] = own(arm), own(claw)
        for name, turns in ((f"leg_{word}_1", pose.first), (f"antennule_{word}", pose.antennules), (f"antenna_{word}", pose.antennae), (f"maxilliped_{word}", pose.jaws)):
            result[name] = own(turns.get(side, np.eye(3)))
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


STRIDE_TIME, ON_GROUND = 0.60, 0.62
STRIDE = 0.4 * STRIDE_TIME * ON_GROUND      # at 0.4 body lengths per second


def animations():
    sine = animkit.sine
    clips = {}

    def beat(phase, cycles, reach, forward=0.0):
        """The swimming legs strike one after the other, the last pair first; quick stroke back, slower return."""
        swing = []
        for number in range(5):
            at = 2 * np.pi * (cycles * phase + 0.17 * number)
            swing.append(forward + reach * np.sin(at + 0.45 * np.sin(at)))
        return swing

    def flick(phase, side, cycles, reach):
        """The antennules wave slowly and flick in between."""
        sway = reach * sine(phase, cycles, 80 * side)
        return about(ACROSS, sway) @ about(AHEAD, 0.8 * reach * sine(phase, cycles, 50 + 70 * side))

    def hang(phase, fold, cycles=1):
        """Legs in the water; `fold` 0 lets them hang loosely, 1 lays them along the belly."""
        legs = {}
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.06 * (1 - 0.6 * fold) * sine(phase, cycles, 50 * number + 90 * (side > 0))
                back = (number - 3) * 0.30
                legs[number, side] = (0.70 - 0.40 * fold, -0.25 - 0.10 * fold + sway, -0.45 + back + 0.35 * fold), (0.22 - 0.14 * fold, -0.80 + 0.35 * fold + sway, 0.25 + 0.65 * fold + 0.5 * back)
        return legs

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.075 + 0.012 * sine(phase, 1), 0.004 * sine(phase, 1, 90)])
        pose.turn = bend(5 + 1.5 * sine(phase, 1, 60))
        pose.tail = -2 + 1.0 * sine(phase, 1, 90), -4 + 2 * sine(phase, 1, 120), -6 + 2 * sine(phase, 1, 150)
        pose.legs = hang(phase, 0.25)
        pose.pleopods = beat(phase, 4, 20, 4)
        for _, side in SIDES:
            pose.arms[side] = about(ACROSS, 2 * sine(phase, 1, 60 * side)), about(ACROSS, 3 * sine(phase, 1, 40 + 60 * side)) @ about(UP, 2 * sine(phase, 1, 90 * side))
            pose.antennules[side] = flick(phase, side, 2, 6)
            pose.antennae[side] = about(ACROSS, 6 * sine(phase, 1, 90 * side))
            pose.first[side] = about(ACROSS, 4 * sine(phase, 1, 70 * side))
            pose.jaws[side] = about(ACROSS, 2 * sine(phase, 2, 90 * side))
        return pose
    clips["idle"] = make_clip(2.5, 60, idle)

    def rest(phase):
        """It stands and sways, waves its claws in turn, and the plates and flags on its head never keep still."""
        pose = Pose()
        pose.shift = np.array([0.008 * sine(phase, 1), 0.005 * sine(phase, 2, 40), 0.004 * sine(phase, 1, 100)])
        pose.turn = about(AHEAD, 1.5 * sine(phase, 1)) @ bend(0.8 * sine(phase, 1, 60))
        pose.tail = 1.0 * sine(phase, 1, 90), 1.6 * sine(phase, 1, 120), 2.0 * sine(phase, 1, 150)
        for _, side in SIDES:
            lift = bump(phase, *((0.08, 0.44) if side > 0 else (0.55, 0.92)))
            pose.arms[side] = about(ACROSS, 6 * lift) @ about(UP, -4 * lift), about(ACROSS, 16 * lift + 1.5 * sine(phase, 1, 90 * side))
            other = sine(phase, 5, 90 + 180 * (side > 0))
            pose.jaws[side] = about(ACROSS, 2.5 * other)
            pose.first[side] = about(ACROSS, 5 * sine(phase, 3, 90 * side)) @ about(UP, 4 * sine(phase, 2, 60 * side))
            pose.antennules[side] = flick(phase, side, 3, 7)
            pose.antennae[side] = about(ACROSS, 9 * sine(phase, 2, 90 * side))
        up = bump(phase, 0.46, 0.55)
        pose.feet[4, 1] = (0.01 * up, 0.035 * up, 0)
        pose.pleopods = [-8 + 3 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(4.0, 96, rest)

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase, 1), 0.004 * sine(phase, 2, 90), 0])
        pose.turn = bend(0.8 * sine(phase, 2, 30))
        pose.tail = 0.8 * sine(phase, 1), 1.2 * sine(phase, 1, 40), 1.6 * sine(phase, 1, 80)
        for _, side in SIDES:
            for number in LEGS:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.05 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[number, side] = (0, 0.045 * lift, along * STRIDE / 2)
            pose.arms[side] = about(ACROSS, 2.5 * sine(phase, 1, 90 * side)), about(ACROSS, 3 + 3 * sine(phase, 1, 40 + 90 * side))
            pose.first[side] = about(ACROSS, 4 * sine(phase, 1, 90 * side))
            pose.antennules[side] = flick(phase, side, 1, 4)
            pose.antennae[side] = about(ACROSS, 4 * sine(phase, 1, 90 * side))
            pose.jaws[side] = about(ACROSS, 1.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [-8 + 3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 40, crawl)

    def swim(strokes, reach, tilt):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.02 + 0.006 * sine(phase, 1), 0])
            pose.turn = bend(tilt + 1.2 * sine(phase, 1, 60))
            pose.tail = -4 + 1.0 * sine(phase, 1, 60), -9 + 1.5 * sine(phase, 1, 90), -18 + 3 * sine(phase, 1, 120)
            pose.legs = hang(phase, 1.0)
            pose.pleopods = beat(phase, strokes, reach, 2)
            for _, side in SIDES:
                pose.arms[side] = about(ACROSS, -4 + 1.5 * sine(phase, 1, 60 * side)), about(ACROSS, 14 + 2 * sine(phase, 1, 90 * side))
                pose.first[side] = about(ACROSS, 2 * sine(phase, 1, 70 * side))
                pose.antennules[side] = about(ACROSS, 30 + 3 * sine(phase, 1, 60 * side))   # laid back by the water
                pose.antennae[side] = about(ACROSS, 30 + 4 * sine(phase, 1, 90 * side))
            return pose
        return pose_at
    clips["swim"] = make_clip(1.0, 60, swim(5, 32, 3))
    clips["dart"] = make_clip(0.6, 48, swim(5, 38, 0))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.04 + 0.05 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 10 * curl)
        pose.tail = -4 + 18 * curl, -9 + 36 * curl, -20 + 50 * late
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                pose.legs[number, side] = (0.30 + 0.08 * number, -0.30 + sway, -0.9), (0.10, -0.40 + sway, -1.0)
            pose.arms[side] = about(ACROSS, 4 * late), about(ACROSS, 22 - 5 * late)
            pose.antennules[side] = about(ACROSS, -28 + 5 * late)       # the water comes from behind
            pose.antennae[side] = about(ACROSS, -18 + 5 * late)
        pose.pleopods = [-20 - 8 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    def flop(phase):
        """On its side, the right one below; now and then the tail snaps and throws the animal up a little."""
        pose = Pose()
        curl = max(bump(phase, 0.10, 0.24), bump(phase, 0.24, 0.38), 0.7 * bump(phase, 0.70, 0.84))
        hop = max(bump(phase, 0.12, 0.30), bump(phase, 0.26, 0.44), 0.7 * bump(phase, 0.72, 0.90))
        pose.shift = np.array([-0.05 * hop, 0, 0])
        pose.turn = bend(6 * curl)
        pose.tail = -4 + 18 * curl, -8 + 38 * curl, -10 + 40 * curl
        for _, side in SIDES:
            for number in LEGS:
                kick = 0.12 * sine(phase, 3, 70 * number + 40 * side)
                out = 0.10 if side > 0 else 0.45
                back = (number - 3) * 0.45
                pose.legs[number, side] = (out, -0.60, -0.6 + back + kick), (0.02 if side > 0 else 0.15, -0.80, -0.2 + back - kick)
            below = side > 0
            pose.arms[side] = about(UP, 30 if below else 0) @ about(AHEAD, -22 if below else 12) @ about(ACROSS, 3 * sine(phase, 2, 90 * side)), about(UP, 0 if below else 10) @ about(ACROSS, 3 * sine(phase, 2, 60 * side))
            pose.antennules[side] = about(AHEAD, (-16 if below else 6) + 3 * sine(phase, 2, 60 * side))
            pose.antennae[side] = about(AHEAD, -40 if below else 0)
        pose.pleopods = [-10 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.36, 0.158, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shrimp = build()
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.2, 0.2, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shrimp) if args.layout else paint(shrimp)))
    check_layout(shrimp)
