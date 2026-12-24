"""Japanese spider crab (Macrocheira kaempferi): model, texture and animations.

    python tools/species/japanese_spider_crab.py            writes the asset files
    python tools/species/japanese_spider_crab.py --layout   writes a texture that shows the layout instead

One with a carapace 30 cm wide at real size, 16 units to the block, so 4.8 units. It stands on the ground, y = 0, high on
its long legs, with the front of the body tilted up and the claws hanging bent before it.

All measures below are shares of the width of the carapace. The body is described lying level: x to the side, y up, and z
backwards from the root of the two horns; `place` tilts and lifts it. Outline and limbs were measured on a mounted male and a
young one, both seen from above, and an old picture of a male beside a man: a shell 1.18 long without its horns, first legs of 3.2
widths, claws of 4.7 in a large male, which then spans ten. The parts of a leg are, from the body: a short white stalk and the
long arm (merus), the wrist (carpus), the shin (propodus) and a pointed, curved claw (dactylus). Wrist, shin and claw are one stiff
piece here. The animations say where feet, body and claws are; `Leg.solve` finds the joints, so that a foot on the ground stays
where it is while the body moves over it.

Females and young have claws shorter than their legs, and a broad tail folded below the body. The bones `great_claw_…` are the
male's and carry faces only on their children `_male`, while the `_male` children of the bones `claw_…` are empty and hide hers.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "japanese_spider_crab"
WIDTH, HEIGHT = 512, 512
SIZE = 4.8                  # width of the carapace in units
DENSITY = 150               # texels to the width of the carapace
MIDDLE, LEVEL = 0.59, 0.30  # the point of the body that it turns about
LIFT, PITCH = 1.20, 20      # how high that point is above the ground, and how far the front is tilted up


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


REST = about((1, 0, 0), PITCH)


def place(x, y, z):
    """From the body lying level to where it is in the model."""
    return SIZE * (REST @ np.array([x, y - LEVEL, z - MIDDLE]) + (0, LIFT, 0))


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.375, 0.030), "horn": (0.075, 0.372, 0.020), "socket_in": (0.112, 0.360, 0.110), "socket_out": (0.180, 0.345, 0.165),
       "temple": (0.215, 0.330, 0.235), "cheek": (0.296, 0.310, 0.300), "notch": (0.276, 0.302, 0.385), "shoulder": (0.420, 0.285, 0.480),
       "wide": (0.500, 0.265, 0.670), "flank": (0.478, 0.245, 0.860), "rear": (0.365, 0.225, 1.030), "corner": (0.190, 0.210, 1.140), "back": (0, 0.205, 1.180)}
DOME = {"m0": (0, 0.490, 0.105), "m1": (0.090, 0.471, 0.130), "m2": (0.170, 0.480, 0.235), "m3": (0.212, 0.464, 0.345), "m4": (0.365, 0.516, 0.520),
        "m5": (0.432, 0.503, 0.690), "m6": (0.395, 0.445, 0.870), "m7": (0.265, 0.380, 1.030), "m8": (0, 0.354, 1.095),
        "a0": (0, 0.646, 0.270), "a1": (0.125, 0.600, 0.300), "b0": (0, 0.568, 0.500), "b1": (0.105, 0.510, 0.470),
        "c1": (0.235, 0.672, 0.600), "c2": (0.255, 0.639, 0.800), "d0": (0, 0.542, 0.640), "d1": (0.070, 0.536, 0.640), "e0": (0, 0.536, 0.880)}
RIM_TO_DOME = ["m0", "m1", "m1", "m2", "m2", "m3", "m3", "m4", "m5", "m6", "m7", "m7", "m8"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a1", "m3 b1 a1", "a0 a1 b1 b0", "m3 m4 c1", "m3 c1 b1", "m4 m5 c1", "m5 m6 c2", "m5 c2 c1", "b0 b1 d1 d0",
         "b1 c1 d1", "d1 c1 c2", "d1 c2 e0 d0", "m6 m7 c2", "m7 m8 e0 c2"]

# Below: the flank draws in to the feet of the legs, then follows the breastplate.
BELOW = {"u0": (0, 0.270, 0.085), "u1": (0.140, 0.262, 0.130), "u2": (0.232, 0.225, 0.300), "u3": (0.372, 0.165, 0.510), "u4": (0.420, 0.140, 0.690),
         "u5": (0.300, 0.115, 0.980), "u6": (0, 0.115, 1.110),
         "v0": (0, 0.060, 0.200), "v1": (0.130, 0.065, 0.220), "v2": (0.215, 0.045, 0.400), "v3": (0.265, 0.025, 0.640), "v4": (0.170, 0.030, 0.930),
         "v5": (0, 0.030, 0.990), "w": (0, 0.005, 0.600)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u2", "u2", "u2", "u3", "u4", "u4", "u5", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the cheeks
FRONT_WALLS = 5

#          foot in the middle          tip                    half width of the foot
SPINES = [((0.128, 0.385, 0.090), (0.150, 0.455, 0.015), 0.022),    # over the eye
          ((0.186, 0.350, 0.190), (0.238, 0.392, 0.070), 0.028),    # behind the eye, the largest after the horns
          ((0.285, 0.325, 0.300), (0.365, 0.365, 0.262), 0.028), ((0.400, 0.320, 0.480), (0.478, 0.360, 0.445), 0.026),
          ((0.476, 0.310, 0.650), (0.560, 0.345, 0.635), 0.026), ((0.462, 0.300, 0.840), (0.540, 0.330, 0.860), 0.024),
          ((0.330, 0.568, 0.560), (0.366, 0.661, 0.545), 0.026), ((0.215, 0.652, 0.600), (0.225, 0.756, 0.590), 0.026), ((0.255, 0.626, 0.780), (0.272, 0.726, 0.795), 0.026)]
MIDDLE_SPINES = [((0, 0.626, 0.270), (0, 0.734, 0.255), 0.026), ((0, 0.529, 0.840), (0, 0.631, 0.860), 0.026)]
HORN = [((0.050, 0.400, 0.060), 0.040), ((0.074, 0.452, -0.075), 0.026), ((0.140, 0.505, -0.200), 0)]

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (103, 22), (209, 20), (301, 3)
CENTRE = np.array([0, 0.28, 0.60])

# The same from afar.
FAR_RIM = [(0, 0.375, 0.010), (0.112, 0.362, 0.060), (0.300, 0.310, 0.300), (0.428, 0.285, 0.480), (0.505, 0.265, 0.680), (0.420, 0.235, 0.970), (0, 0.205, 1.180)]
FAR_DOME = {"a0": (0, 0.646, 0.270), "a1": (0.170, 0.555, 0.300), "c1": (0.250, 0.678, 0.610), "c2": (0.255, 0.626, 0.820), "d0": (0, 0.555, 0.610), "e0": (0, 0.536, 0.880)}
FAR_RIM_TO_DOME = ["a0", "a0", "a1", "c1", "c1", "c2", "e0"]
FAR_CROWN = ["a0 a1 c1 d0", "d0 c1 c2 e0"]


def unrolled(names, partners, inner):
    """Where the points of the rim lie on a picture seen from above: pushed outwards, so that the steep side is not squeezed."""
    result = {}
    for name, partner in zip(names, partners):
        rim, root = np.array(names[name]), np.array(inner[partner])
        flat = (rim - root)[[0, 2]]
        size = max(np.linalg.norm(flat), 1e-6)
        result[tuple(names[name])] = root[[0, 2]] + flat / size * np.linalg.norm(rim - root)
    return result


OUTER = {"top": unrolled(RIM, RIM_TO_DOME, DOME), "below": unrolled(RIM, RIM_TO_BELOW, BELOW)}


def body_uv(island, point):
    x, y, z = point
    if island == "front":
        return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.39 - y) * DENSITY
    flat = OUTER[island].get((abs(x), y, z))
    if flat is not None:
        x, z = flat[0] * (np.sign(x) or 1), flat[1]
    corner = TOP_CORNER if island == "top" else BELOW_CORNER
    return corner[0] + (x if island == "top" else abs(x)) * DENSITY, corner[1] + z * DENSITY


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=REST @ direction, island=island,
                 attrs=[(*p, *np.divide(body_uv(island, p), DENSITY)) for p in there], mirrored=far or (side < 0 and island != "top"))


PATCHES = {"eye": (354, 4, 14, 10), "stalk": (354, 17, 14, 6), "feeler": (372, 4, 4, 26), "spine": (380, 4, 12, 22), "horn": (396, 4, 14, 40)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def add_spine(mesh, foot, tip, half):
    """A pyramid with three sides, one edge towards the front."""
    foot, tip = np.array(foot), np.array(tip)
    along = unit(tip - foot)
    ahead = unit(np.array([0, 0, -1.0]) - along * -along[2]) if abs(along[2]) < 0.8 else unit(np.array([0, 1.0, 0]) - along * along[1])
    across = np.cross(along, ahead)
    ring = [foot + 1.25 * half * (np.cos(t) * ahead + np.sin(t) * across) for t in np.radians([0, 120, 240])]
    for i in range(3):
        points = [ring[i], ring[(i + 1) % 3], tip]
        mesh.add([place(*p) for p in points], patch("spine", [(0, 0), (1, 0), (0.5, 1)]), inside=place(*(foot + 0.3 * (tip - foot))), island="spine", mirrored=True)


def add_horn(mesh, side, far=False):
    """One of the two long, curved horns of the brow: a tube with three sides that ends in a point."""
    centres = [np.array(p) * (side, 1, 1) for p, _ in HORN]
    rings = []
    for (_, half), centre, way in zip(HORN, centres, (centres[1] - centres[0], centres[2] - centres[0], None)):
        if way is None:
            rings.append([centre] * 3)
            continue
        along = unit(way)
        over = unit(np.array([0, 1.0, 0]) - along * along[1])
        rings.append([centre + half * (np.cos(t) * over + np.sin(t) * np.cross(along, over)) for t in np.radians([0, 120, 240])])
    spots = [0, 0.5, 1]
    if far:
        rings, spots = [rings[0], rings[2]], [0, 1]
    for i in range(len(rings) - 1):
        middle = np.mean([*rings[i], *rings[i + 1]], axis=0)
        for k in range(3):
            m = (k + 1) % 3
            points = [rings[i][k], rings[i][m], rings[i + 1][m], rings[i + 1][k]]
            mesh.add([place(*p) for p in points], patch("horn", [(0, spots[i]), (1, spots[i]), (1, spots[i + 1]), (0, spots[i + 1])]), inside=place(*middle), island="horn", mirrored=True)


def rim_plate(i):
    rim = list(RIM.values())
    return [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]]


# The steep plates from the eye to the shoulder would be squeezed on the picture of the top. Each has a flat one of its own:
# the plate by its place on the rim, and the corners of the box for the right and the left side.
STEEP = {2: ((302, 62), (380, 98)), 3: ((302, 98), (356, 98)), 4: ((302, 134), (356, 134)), 5: ((302, 172), (356, 172)), 6: ((410, 402), (460, 402))}


def laid_flat(points):
    """The corners of a plate on a plane, with the true distances from the first two of them, in texels from the corner of its box."""
    p = [np.array(q, dtype=float) for q in points]
    base = np.linalg.norm(p[1] - p[0])
    flat = [(0.0, 0.0), (base, 0.0)]
    for q in p[2:]:
        a, b = np.linalg.norm(q - p[0]), np.linalg.norm(q - p[1])
        x = (a * a - b * b + base * base) / (2 * base)
        flat.append((x, np.sqrt(max(a * a - x * x, 0))))
    flat = np.array(flat) * DENSITY
    return flat - flat.min(axis=0)


def add_steep_plate(mesh, i):
    points = rim_plate(i)
    for side, corner in zip((1, -1), STEEP[i]):
        there = [np.array(p) * (side, 1, 1) for p in points]
        mesh.add([place(*p) for p in there], [tuple(uv) for uv in laid_flat(points) + corner], outward=REST @ (np.mean(there, axis=0) - CENTRE),
                 island="steep", attrs=[(*p, 0, 0) for p in there], mirrored=False)


def under_the_far_shell():
    """The far shell uses the picture of the top also where the near one has its steep plates elsewhere: these are only painted."""
    mesh = Mesh()
    for i in STEEP:
        add_plate(mesh, "top", rim_plate(i))
    return mesh.faces


def add_body(mesh):
    rim = list(RIM.values())
    for i in range(len(rim) - 1):
        if i in STEEP:
            add_steep_plate(mesh, i)
        else:
            add_plate(mesh, "top", rim_plate(i))
        add_plate(mesh, "front" if i < FRONT_WALLS else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for side in (1, -1):
        add_horn(mesh, side)
        for foot, tip, half in SPINES:
            add_spine(mesh, np.array(foot) * (side, 1, 1), np.array(tip) * (side, 1, 1), half)
        foot = np.array([0.095, 0.325, 0.060])  # the feelers, beside the horns
        points = [foot, foot + (0.018, 0.010, 0), foot + (0.050, 0.090, -0.330)]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)
    for spine in MIDDLE_SPINES:
        add_spine(mesh, *spine)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[FAR_RIM_TO_DOME[i + 1]], FAR_DOME[FAR_RIM_TO_DOME[i]]], far=True)
    for names in FAR_CROWN:
        add_plate(mesh, "top", [FAR_DOME[n] for n in names.split()], far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], below[1], below[0]], far=True)
    for i, end, a, b in ((2, 4, 1, 1), (4, 6, 1, 3)):
        add_plate(mesh, "below", [FAR_RIM[i], FAR_RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)
    for side in (1, -1):
        add_horn(mesh, side, far=True)


# The tail folded under the breastplate: distance from the front, half width, how thick it is in the middle.
TAILS = {"her": [(0.370, 0.070, 0.014), (0.500, 0.185, 0.026), (0.760, 0.215, 0.030), (0.970, 0.130, 0.020)],
         "his": [(0.390, 0.045, 0.014), (0.500, 0.095, 0.024), (0.760, 0.125, 0.026), (0.970, 0.110, 0.018)]}
TAIL_CORNERS = {"her": (412, 86), "his": (456, 86)}


def breast(x, z):
    """The height of the breastplate there."""
    for names in BELLY[1:]:
        points = [np.array(BELOW[n]) for n in names.split()]
        for a, b, c in zip(points[:1] * 2, points[1:], points[2:]):
            sides = np.array([(b - a)[[0, 2]], (c - a)[[0, 2]]]).T
            p, q = np.linalg.solve(sides, np.array([x - a[0], z - a[2]]))
            if min(p, q, 1 - p - q) > -1e-9:
                return (a + p * (b - a) + q * (c - a))[1]
    raise ValueError(f"no breastplate at {x}, {z}")


def add_tail(mesh, look):
    x0, y0 = TAIL_CORNERS[look]
    for (z0, w0, m0), (z1, w1, m1) in zip(TAILS[look], TAILS[look][1:]):
        for side in (1, -1):
            points = [(0, breast(0, z0) - m0, z0), (0, breast(0, z1) - m1, z1), (side * w1, breast(w1, z1) - 0.010, z1), (side * w0, breast(w0, z0) - 0.010, z0)]
            mesh.add([place(*p) for p in points], [(x0 + abs(p[0]) * DENSITY, y0 + (p[2] - 0.35) * DENSITY) for p in points], outward=REST @ np.array([0, -1.0, 0]),
                     island=f"{look}_tail", attrs=points, mirrored=side < 0)


EYE_ROOT, EYE_TIP = np.array([0.128, 0.340, 0.130]), np.array([0.212, 0.372, 0.020])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, standing in its socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians([20, 110, 200, 290])]
    rings = [ring(0, 0.022), ring(0.62, 0.030)]
    middle = (foot + tip) / 2
    for i in range(4):
        j = (i + 1) % 4
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
        mesh.add([rings[1][i], rings[1][j], tip], patch("eye", [(0, 1), (1, 1), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs: tubes with five sides, an edge above and a flat side below.

CORNERS = np.radians([90, 18, -54, -126, 162])
ACROSS = [(0, 0.4), (0.4, 0.8), (0.8, 1.0), (0.8, 0.4), (0.4, 0)]   # from the upper edge (0) to the lower side (1) on the texture


def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * np.sin(t) * up + wide * np.cos(t) * side for t in CORNERS])


def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False, whole=False):
    """Skin over rings of five corners. `spots` says how far along the limb each ring lies on the texture; across, the picture
    runs from the upper edge to the lower side, the same on both flanks, or if `whole` with a picture for each flank, the second
    one at negative places. From afar three sides are enough."""
    sides = [(k, (k + 1) % 5, ACROSS[k]) for k in range(5)] if not far else [(0, 2, (0, 0.8)), (2, 3, (0.8, 1.0)), (3, 0, (0.8, 0))]
    if whole:
        sides = [(k, m, (-a, -b) if m == 0 or k == 3 and not far else (a, b)) for k, m, (a, b) in sides]
        corner = corner[0], corner[1] + 0.8 * breadth
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k, m, across in sides:
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            mesh.add([rings[r][c] for r, c, _ in ends], [(corner[0] + spots[r] * DENSITY, corner[1] + q * breadth) for r, _, q in ends], inside=middle,
                     island=island, attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or (k > 2 and not whole) or far))


#        hip on the body         heading of arm and shin, arm, wrist, shin, claw, height of the knee, half thickness
LEGS = {1: ((0.330, 0.150, 0.500), -27, -18, (1.44, 0.44, 0.88, 0.38), 1.420, 0.078),
        2: ((0.365, 0.140, 0.640), -5, -3, (1.40, 0.43, 0.88, 0.38), 1.385, 0.076),
        3: ((0.340, 0.130, 0.780), 20, 23, (1.20, 0.38, 0.76, 0.35), 1.230, 0.070),
        4: ((0.250, 0.120, 0.910), 48, 52, (0.98, 0.31, 0.64, 0.32), 1.030, 0.062)}
BENDS = (17, 9, 24)     # how far shin, claw and the tip of the claw are turned inwards from the part before
LOOKS = {1: 1, 2: 2, 3: 1, 4: 2}     # the third leg has the picture of the first, and the last that of the second
LEG_ROWS, LEG_BREADTH = {1: 218, 2: 283}, 33


def heading(degrees):
    """From the crab's right (0) towards its tail (90)."""
    return np.array([np.cos(np.radians(degrees)), 0, np.sin(np.radians(degrees))])


class Leg:
    def __init__(self, number, side):
        hip, out, on, (arm, wrist, shin, claw), knee, thick = LEGS[number]
        self.number, self.side, self.thick = number, side, thick
        self.arm, self.parts = arm, (wrist, shin, 0.5 * claw, 0.5 * claw)
        # the lower leg in the plane of the knee: along the line from knee to foot, and how far outside it
        turn = np.radians(-np.cumsum((0, *BENDS)))
        flat = np.concatenate([[(0, 0)], np.cumsum([(l * np.cos(t), l * np.sin(t)) for l, t in zip(self.parts, turn)], axis=0)])
        chord = flat[-1] / np.linalg.norm(flat[-1])
        self.path = np.stack([flat @ chord, flat @ (-chord[1], chord[0])], axis=1)
        flip = np.array([side, 1, 1])
        self.hip = place(*hip)
        rise = SIZE * knee - self.hip[1]
        thigh, lower = SIZE * arm, SIZE * self.path[-1, 0]
        self.knee = self.hip + np.sqrt(thigh ** 2 - rise ** 2) * heading(out) + (0, rise, 0)
        self.foot = self.knee + np.sqrt(lower ** 2 - self.knee[1] ** 2) * heading(on) - (0, self.knee[1], 0)
        self.hip, self.knee, self.foot = self.hip * flip, self.knee * flip, self.foot * flip
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How arm and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = np.linalg.norm(way)
        assert far < 0.999 * (self.thigh + self.shin), f"{self.name} cannot reach its foot"
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        return self.turned(knee, far * e - knee, n)

    def fold(self, hip, out, rise, on, lift=0.0):
        """The same when the arm points to `out` and rises by some degrees, and the shin leads towards `on` down to `lift` above the ground."""
        up = np.sin(np.radians(rise))
        thigh = self.thigh * (np.sqrt(1 - up ** 2) * heading(out) + (0, up, 0))
        low = min(hip[1] + thigh[1] - SIZE * lift, 0.97 * self.shin)
        shin = np.sqrt(self.shin ** 2 - low ** 2) * heading(on) - (0, low, 0)
        thigh, shin = thigh * (self.side, 1, 1), shin * (self.side, 1, 1)
        return self.turned(thigh, shin, np.cross(thigh, shin))

    def turned(self, thigh, shin, hinge):
        return frame(thigh, hinge) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, hinge) @ frame(self.foot - self.knee, self.hinge).T

    def rings(self):
        """The arm from its stalk to the knee; then a narrow end that stays inside the arm however the knee bends, wrist, shin and claw."""
        t = SIZE * self.thick
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if np.dot(out, a) > 0 else -out     # the side of the bow
        up = np.array([0, 1.0, 0])
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, t * h, t * w) for share, h, w in ((-0.03, 0.80, 0.80), (0.15, 0.92, 0.88), (0.985, 1.10, 1.02))]
        points = [self.knee + SIZE * (p * b + q * out) for p, q in self.path]
        ways = [unit(q - p) for p, q in zip(points, points[1:])]

        def over(way):
            return np.cross(self.hinge, way) * np.sign(np.dot(np.cross(self.hinge, b), out))
        wrist, shin, claw, tip = ways
        lower = [section(self.knee - 0.55 * t * wrist, wrist, over(wrist), 0.66 * t, 0.62 * t),
                 section(self.knee + 0.45 * t * wrist, unit(a + 2 * wrist), over(wrist), 1.06 * t, 0.98 * t),
                 section(points[1], unit(wrist + shin), over(unit(wrist + shin)), 1.10 * t, 1.02 * t),
                 section(points[1] + 0.85 * t * shin, shin, over(shin), 0.84 * t, 0.78 * t),
                 section(points[2], unit(shin + claw), over(unit(shin + claw)), 0.64 * t, 0.60 * t),
                 section(points[3], unit(claw + tip), over(unit(claw + tip)), 0.36 * t, 0.32 * t),
                 np.repeat([points[4]], 5, axis=0)]
        arm, w, s, c = LEGS[LOOKS[self.number]][3]
        c = c / 2
        spots = (0.0, 0.10, 0.07 + w, 0.07 + w + 0.07, 0.07 + w + s, 0.07 + w + s + c, 0.07 + w + s + 2 * c)
        return (upper, (0.0, 0.18 * arm, 1.015 * arm)), (lower, spots)


def add_leg(model, leg):
    look = LOOKS[leg.number]
    first, row = leg.side > 0 and look == leg.number, LEG_ROWS[look]
    (upper, high), (lower, low) = leg.rings()
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    there = (2, row), (228, row)
    add_tube(thigh, f"upper_{look}", upper, high, there[0], LEG_BREADTH, first, whole=True)
    add_tube(shin, f"lower_{look}", lower, low, there[1], LEG_BREADTH, first, whole=True)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, f"upper_{look}", [upper[0], upper[2]], (high[0], high[2]), there[0], LEG_BREADTH, False, far=True, whole=True)
    add_tube(shin, f"lower_{look}", [lower[1], lower[4], lower[6]], (low[1], low[4], low[6]), there[1], LEG_BREADTH, False, far=True, whole=True)


# A claw: arm and wrist are one piece, the long hand with its fixed finger another, the movable finger the third.
class Build:
    """Joints and measures of a claw of one sex: directions of arm, wrist and hand with their lengths, half thickness of
    the arm; hand and fingers: along, upper and lower edge, half thickness."""

    def __init__(self, bone, look, arm, wrist, hand, up, thick, palm, fixed, fixed_tip, moving, moving_tip, arm_corner, hand_corners, breadth):
        self.bone, self.look, self.thick = bone, look, thick
        self.arm, self.carpus, self.along, self.up = arm[1] * unit(arm[0]), wrist[1] * unit(wrist[0]), unit(hand), up
        self.lengths = arm[1], wrist[1]
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip = palm, fixed, fixed_tip, moving, moving_tip
        self.arm_corner, self.hand_corners, self.arm_breadth = arm_corner, hand_corners, breadth
        self.top = max(p[1] for p in (*palm, *moving)) + 0.01
        self.length = fixed_tip[0]


SHOULDER = (0.250, 0.165, 0.375)
FEMALE = Build("claw", "her", ((0.66, 0.34, -0.67), 0.74), ((-0.10, -0.12, -1), 0.24), (-0.60, -0.68, -0.42), (0, 0.45, -1), 0.050,
               [(-0.020, 0.044, -0.042, 0.040), (0.290, 0.052, -0.048, 0.044), (0.580, 0.062, -0.056, 0.046)],
               [(0.570, -0.004, -0.055, 0.029), (0.750, -0.026, -0.052, 0.021)], (0.910, -0.016),
               [(0.555, 0.060, 0.004, 0.029), (0.750, 0.058, 0.018, 0.021)], (0.900, 0.002), (328, 350), {"out": (350, 50), "in": (350, 68)}, 24)
MALE = Build("great_claw", "his", ((0.66, 0.57, -0.56), 1.64), ((0.04, -0.10, -1), 0.50), (-0.44, -0.67, -0.58), (0, 0.45, -1), 0.088,
             [(-0.030, 0.076, -0.072, 0.066), (0.950, 0.086, -0.080, 0.074), (1.960, 0.118, -0.106, 0.086)],
             [(1.940, -0.010, -0.104, 0.054), (2.300, -0.050, -0.098, 0.038)], (2.620, -0.032),
             [(1.910, 0.115, 0.008, 0.054), (2.300, 0.110, 0.034, 0.038)], (2.600, 0.004), (2, 350), {"out": (2, 420), "in": (2, 457)}, 36)


class Claw:
    def __init__(self, side, build):
        self.side, self.build = side, build
        self.flip = np.array([side, 1, 1])
        self.shoulder = place(*SHOULDER)
        self.elbow = self.shoulder + SIZE * build.arm
        self.wrist = self.elbow + SIZE * build.carpus
        self.along = build.along
        self.up = unit(np.array(build.up) - self.along * np.dot(build.up, self.along))
        self.out = np.cross(self.along, self.up)  # away from the other claw
        if self.out[0] < 0:
            self.out = -self.out
        self.name = f"{build.bone}_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, up, and towards its outer face."""
        return (self.wrist + SIZE * (a * self.along + b * self.up + c * self.out)) * self.flip

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return self.along * self.flip, self.up * self.flip

    def reach(self):
        """The direction of the arm from shoulder to elbow."""
        return self.build.arm * self.flip


def add_claw(model, claw):
    b_, male = claw.build, claw.build is MALE
    first = claw.side > 0
    names = [claw.name, f"{claw.name}_hand", f"{claw.name}_finger"]
    pivots = claw.shoulder * claw.flip, claw.wrist * claw.flip, claw.at(b_.moving[0][0] + 0.03, 0.5 * b_.moving[0][1], 0)
    arm, hand, finger = (model.bone(name, parent, pivot) for name, parent, pivot in zip(names, ["body", *names[:2]], pivots))
    if male:  # hers have no such claws, and the bones themselves stay empty
        arm, hand, finger = (model.male.setdefault(name, Mesh()) for name in names)
    else:
        for name in names:
            model.male[name] = Mesh()
    t = SIZE * b_.thick
    a, b = unit(b_.arm), unit(b_.carpus)
    up, knee = np.array([0, 1.0, 0]), unit(a + b)
    rings = [section(claw.shoulder - 0.4 * t * a, a, up, 0.82 * t, 0.82 * t), section(claw.shoulder + 0.17 * (claw.elbow - claw.shoulder), a, up, 0.90 * t, 0.88 * t),
             section(claw.elbow - 0.45 * t * a, unit(3 * a + b), up, 1.10 * t, 1.05 * t), section(claw.elbow + 0.6 * t * knee, knee, up, 1.20 * t, 1.12 * t), section(claw.wrist + 0.35 * t * b, b, up, 1.02 * t, 0.98 * t)]
    rings = [r * claw.flip for r in rings]
    l0, l1 = b_.lengths
    spots = (0.0, 0.18 * l0, 0.98 * l0, l0 + 0.10 * l1, l0 + l1)
    island = f"{b_.look}_arm"
    add_tube(arm, island, rings, spots, b_.arm_corner, b_.arm_breadth, first, whole=True)

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.45 * half, thick), (at, mid - 0.45 * half, thick), (at, low, 0), (at, mid - 0.45 * half, -thick), (at, mid + 0.45 * half, -thick)]

    def diamond(at, top, low, thick, lean=0.5):
        return [(at, top, 0), (at, low + lean * (top - low), thick), (at, low, 0), (at, low + lean * (top - low), -thick)]

    def seen(points):
        """Drawn on the texture as seen from the side on which it lies."""
        look = "out" if np.mean(points, axis=0)[2] > 0 else "in"
        x, y = b_.hand_corners[look]
        return [claw.at(*p) for p in points], [(x + 5 + p * DENSITY, y + (b_.top - q) * DENSITY * 0.88) for p, q, _ in points], f"{b_.look}_hand_{look}"

    def skin(mesh, rings_, far=False, inner=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                space, uvs, name = seen(points)
                mesh.add(space, uvs, inside=middle, island=name, attrs=[(*p, float(inner)) for p in points], mirrored=far or not first)

    palm = [hexagon(*p) for p in b_.palm]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        space, uvs, name = seen(points)
        hand.add(space, [(u - 1.5, v) for u, v in uvs], outward=claw.along * claw.flip, island=name, mirrored=True)
    skin(hand, [diamond(*p) for p in b_.fixed] + [[(*b_.fixed_tip, 0)] * 4])
    skin(finger, [diamond(*p) for p in b_.moving] + [[(*b_.moving_tip, 0)] * 4], inner=True)
    if male:
        return  # drawn like this from afar too

    far_arm, far_hand, far_finger = (model.far.setdefault(name, Mesh()) for name in names)
    add_tube(far_arm, island, [rings[0], rings[3], rings[4]], (spots[0], spots[3], spots[4]), b_.arm_corner, b_.arm_breadth, False, far=True, whole=True)

    def wedge(at, top, low, thick):
        return [(at, top, 0), (at, (top + low) / 2, thick), (at, low, -0.6 * thick)]
    skin(far_hand, [wedge(*b_.palm[0]), wedge(*b_.palm[2]), [(*b_.fixed_tip, 0)] * 3], far=True)
    for thick in (0.030, -0.030):
        space, uvs, name = seen([(0.52, 0.060, 0), (*b_.moving_tip, 0), (0.60, 0.004, thick)])
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=name, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, LEVEL, MIDDLE)     # what the body turns about


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_body(body)
    model.far["body"] = Mesh()
    add_far_body(model.far["body"])
    add_tail(model.bone("tail", "body", place(0, 0.04, 1.0)), "her")
    model.far["tail"], model.male["tail"] = Mesh(), Mesh()
    add_tail(model.male["tail"], "his")
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*(EYE_ROOT * (side, 1, 1)))), side)
        model.far[f"eye_{name}"] = Mesh()
        add_eye(model.far[f"eye_{name}"], side, far=True)
    for _, side in SIDES:
        for build_ in (FEMALE, MALE):
            add_claw(model, Claw(side, build_))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

SHELL = [(134, 42, 24), (172, 62, 32), (202, 84, 42), (222, 112, 60), (234, 148, 92)]
RED, ORANGE, CREAM, WHITE = (176, 56, 30), (218, 98, 44), (240, 214, 172), (244, 236, 220)


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def knobs(u, v, cell, seed, share=1.0):
    """Knobs scattered over a surface, one in most cells of a loose grid: how much of a knob is here, and of the shade behind it."""
    best, shade = np.zeros(np.shape(u)), np.zeros(np.shape(u))
    iu, iv = np.floor(u / cell), np.floor(v / cell)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            a, b = iu + du, iv + dv
            x = (a + 0.5 + 0.55 * (cell_random(a, b, seed) - 0.5)) * cell
            y = (b + 0.5 + 0.55 * (cell_random(a, b, seed + 1) - 0.5)) * cell
            size = cell * (0.15 + 0.17 * cell_random(a, b, seed + 2)) * (cell_random(a, b, seed + 3) < share)
            size = np.maximum(size, 1e-6)
            best = np.maximum(best, step(1.25 * size, 0.55 * size, np.hypot(u - x, v - y)))
            shade = np.maximum(shade, step(2.0 * size, 1.0 * size, np.hypot(u - x, v - y - 0.25 * cell)))
    return best, shade * (1 - best)


def cell_random_3d(a, b, c, seed):
    return cell_random(a + 157 * c, b + 311 * c, seed)


def noise_3d(p, size, seed):
    """Smooth noise in space, 0 to 1: unlike noise on the texture it is not drawn out where the shell is steep."""
    p = np.asarray(p) / size + 50
    low = np.floor(p)
    part = p - low
    part = part * part * (3 - 2 * part)
    total = 0
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod([part[..., k] if corner[k] else 1 - part[..., k] for k in range(3)], axis=0)
        total = total + weight * cell_random_3d(*(low[..., k] + corner[k] for k in range(3)), seed)
    return total


def knobs_3d(p, cell, seed, share, smallest=0.20, greatest=0.44):
    """Round knobs of different sizes in space, cut by the surface: how much of a knob is here, and of the shade below it.
    `share` is how many of the cells have one, and may differ from place to place."""
    p = np.asarray(p) / cell + 50
    low = np.floor(p)
    best, shade = np.zeros(p.shape[:-1]), np.zeros(p.shape[:-1])
    for step_ in np.ndindex(3, 3, 3):
        at = [low[..., k] + step_[k] - 1 for k in range(3)]
        middle = np.stack([at[k] + 0.5 + 0.7 * (cell_random_3d(*at, seed + k) - 0.5) for k in range(3)], axis=-1)
        size = smallest + (greatest - smallest) * cell_random_3d(*at, seed + 3) ** 2
        there = cell_random_3d(*at, seed + 4) < share
        best = np.maximum(best, there * step(size, 0.70 * size, np.linalg.norm(p - middle, axis=-1)))
        shade = np.maximum(shade, there * step(1.5 * size, 0.8 * size, np.linalg.norm(p - middle + (0, 0.22, 0), axis=-1)))
    return best, shade * (1 - best)


def paint_top(attrs):
    """Brick red to orange, with a dark furrow around the heart-shaped swelling of the stomach and down between the two big ones
    of the gills. From the shoulder down it breaks up into patches and knobs on cream."""
    x, y, z = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.030 * (noise(x * 14 + 30, z * 14, 5) - 0.5)
    cloud = 0.55 * noise(x * 6 + 20, z * 6 + 9, 11) + 0.45 * noise(x * 14 + 40, z * 14, 12)
    stomach = step(0.20, 0.04, np.hypot(side, 0.8 * (z - 0.30)))
    gills = step(0.27, 0.05, np.hypot(side - 0.26, 0.8 * (z - 0.70)))
    tone = 0.42 + 0.75 * (cloud - 0.5) + 0.20 * np.maximum(stomach, gills)
    colour = ramp(tone, [0.08, 0.30, 0.50, 0.72, 0.95], SHELL)
    for points, width, depth in (([(0.215, 0.330), (0.185, 0.400), (0.115, 0.470), (0.070, 0.540), (0.055, 0.640), (0.075, 0.740), (0.120, 0.830)], 0.052, 0.55),
                                 ([(0.185, 0.400), (0.260, 0.405), (0.330, 0.420)], 0.040, 0.42), ([(0, 0.530), (0.070, 0.540)], 0.035, 0.40),
                                 ([(0.110, 0.150), (0.150, 0.230), (0.215, 0.330)], 0.034, 0.35)):
        colour = mix(colour, (98, 30, 20), depth * line(side + wobble, z + wobble, points, width))
    place_ = attrs[..., :3]
    above = y - np.interp(z, (0, 0.30, 0.48, 0.97, 1.18), (0.37, 0.31, 0.285, 0.235, 0.205))     # over the edge of the shell
    ragged = 0.50 * (noise_3d(place_, 0.090, 311) - 0.5) + 0.95 * (noise_3d(place_, 0.034, 312) - 0.5)
    shoulder = 0.180 - 0.16 * step(0.30, 0.08, z) + 0.05 * step(0.80, 1.05, z)
    cover = step(-0.05, 0.05, (above - shoulder) / 0.30 + ragged)      # 1: red, 0: cream
    high = step(-0.02, 0.26, above)
    cream = mix(np.full((*x.shape, 3), (247, 234, 208)), (232, 206, 166), noise_3d(place_, 0.09, 313))
    patches = step(0.80, 0.85, 0.75 * noise_3d(place_, 0.055, 314) + 0.35 * noise_3d(place_, 0.026, 315))
    colour = mix(cream, colour, cover * (1 - 0.85 * patches))
    bright = 1 - cover * (1 - patches)
    knob, shade = knobs_3d(place_, 0.044, 321, 0.62 + 0.38 * high, 0.28, 0.56)
    more, below = knobs_3d(place_ + 0.021, 0.036, 341, 0.30 + 0.45 * high, 0.30, 0.52)
    knob, shade = np.maximum(knob, more), np.maximum(shade, below) * (1 - np.maximum(knob, more))
    colour = mix(colour, (112, 34, 20), 0.30 * shade * (1 - bright))
    colour = mix(colour, (176, 120, 80), 0.40 * shade * bright)
    rust = mix(np.full((*x.shape, 3), (206, 96, 48)), (166, 66, 34), noise_3d(place_, 0.05, 316))
    colour = mix(colour, mix(np.full((*x.shape, 3), (236, 146, 92)), rust, bright), (0.42 + 0.46 * bright) * knob)
    colour = mix(colour, (172, 62, 34), 0.35 * step(0.14, 0.05, z))      # the brow
    grain = cell_random(np.floor(x * DENSITY + 200), np.floor(z * DENSITY + 90 * y), 37)
    return colour + ((grain > 0.88) * 10.0 - (grain < 0.12) * 7.0)[..., None]


def paint_below(attrs):
    """Yellowish white; furrows between the plates of the breast, and a warty flank with a wash of orange along the edge."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (240, 226, 196)), (224, 202, 162), noise(x * 10, z * 10, 51))
    flat = step(0.13, 0.09, y)
    for at in (0.470, 0.600, 0.730, 0.850):  # plates, one for each pair of limbs
        colour = mix(colour, (168, 138, 100), 0.55 * flat * line(x, z, [(0.10, at + 0.02), (0.30, at - 0.01)], 0.014))
    wall = step(0.13, 0.20, y)
    knob, shade = knobs_3d(attrs[..., :3], 0.046, 331, 0.65, 0.26, 0.50)
    colour = mix(colour, (178, 132, 96), 0.35 * shade * wall)
    colour = mix(colour, mix(np.full((*x.shape, 3), (232, 190, 142)), (196, 88, 46), step(0.13, 0.22, y)), 0.80 * knob * wall)
    grain = cell_random(np.floor(z * DENSITY), np.floor(y * DENSITY + 99 * x), 55)
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_tail(attrs, her):
    x, z = np.abs(attrs[..., 0]), attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (246, 234, 206)), (230, 206, 166), noise(x * 12, z * 12, 57))
    for at in (0.46, 0.54, 0.62, 0.70, 0.79, 0.88):
        colour = mix(colour, (170, 134, 94), 0.60 * step(0.013, 0.004, np.abs(z - at - 0.25 * x * x / (0.21 if her else 0.12))))
    stations = np.array(TAILS["her" if her else "his"])
    half = np.interp(z, stations[:, 0], stations[:, 1])
    return mix(colour, (150, 112, 76), 0.55 * step(0.018, 0.004, half - x))


def paint_front(attrs):
    """The face: two tall outer jaws with a dark gap between them, orange at their upper ends; pale cheeks; the shadow of the sockets."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (240, 220, 186)), (220, 184, 140), noise(x * 14, y * 14, 61))
    knob, shade = knobs(x + 5, y + 5, 0.055, 67, 0.8)
    cheek = step(0.14, 0.18, x)
    colour = mix(mix(colour, (170, 110, 72), 0.4 * shade * cheek), (212, 104, 58), 0.65 * knob * cheek)
    doors = (x < 0.118) & (y < 0.255)
    colour = mix(colour, (246, 232, 204), 0.80 * doors)
    colour = mix(colour, (202, 92, 48), 0.80 * doors * step(0.185, 0.235, y + 0.05 * (noise(x * 25, y * 25, 64) - 0.5)))
    gap = np.interp(y, (0.060, 0.150, 0.210, 0.245), (0.038, 0.026, 0.012, 0.004))   # opens downwards
    colour = mix(colour, (84, 34, 24), 0.90 * step(gap + 0.006, gap - 0.006, x) * (y < 0.250))
    for points, width, depth in (([(0.118, 0.060), (0.124, 0.215), (0.100, 0.255), (0.045, 0.262), (0, 0.250)], 0.012, 0.70),
                                 ([(0.030, 0.182), (0.070, 0.196), (0.120, 0.190)], 0.010, 0.50), ([(0.092, 0.060), (0.096, 0.180)], 0.008, 0.30),
                                 ([(0.140, 0.110), (0.20, 0.180), (0.27, 0.215)], 0.016, 0.45)):
        colour = mix(colour, (104, 48, 30), depth * line(x, y, points, width))
    brow = step(0.285, 0.330, y + 0.03 * (noise(x * 30, y * 30, 62) - 0.5))
    colour = mix(colour, (188, 78, 42), 0.75 * brow)
    return mix(colour, (70, 26, 20), 0.80 * step(0.060, 0.030, np.hypot(x - 0.145, y - 0.335)))  # the eye's socket


def paint_limb(s, q, seed, length, joints, bands, bold):
    """Brick red above with few cream marks, nearly pure cream below, and cream rings at the joints. q: 0 at the upper edge, 1 or -1 below.
    `bold` is how much of the upper side is red."""
    across, q = q, np.abs(q)
    cloud = 0.6 * noise(s * 9 + 3, across * 3, seed) + 0.4 * noise(s * 22, across * 6, seed + 1)
    red = ramp(cloud, [0.15, 0.45, 0.80], [(154, 46, 27), (180, 58, 32), (206, 84, 42)])
    white = mix(np.full((*s.shape, 3), WHITE), CREAM, 0.6 * step(0.35, 0.75, noise(s * 7, across * 2, seed + 2)))
    edge = bold - q + 0.20 * (noise(s * 7 + 9, across * 2.2, seed + 3) - 0.5) + 0.20 * (noise(s * 19, across * 6, seed + 4) - 0.5)
    for at, width in bands:
        edge = edge - 0.75 * step(width, 0.35 * width, np.abs(s - at + 0.05 * (noise(across * 5, at * 9, seed + 5) - 0.5)))
    cover = step(-0.035, 0.035, edge)
    colour = mix(white, red, cover)
    blotch = step(0.80, 0.85, noise(s * 13 + 40, across * 4.5, seed + 6))
    colour = mix(colour, (244, 218, 180), 0.80 * blotch * cover)
    specks = step(0.74, 0.80, noise(s * 26 + 11, across * 8, seed + 7)) * (1 - cover) * step(bold + 0.22, bold + 0.08, q)
    colour = mix(colour, (214, 112, 62), 0.60 * specks)
    colour = colour * (1.03 - 0.16 * step(0.55, 1.0, q))[..., None]
    thorns = cell_random(np.floor(s * 48), np.floor(across * 15), seed + 8) > 0.93
    colour = mix(colour, (232, 156, 106), 0.36 * thorns * cover)
    for at, width, strength in joints:   # pale skin at a joint, with a dark crease
        colour = mix(colour, (244, 226, 196), strength * step(width, 0.45 * width, np.abs(s - at)))
        colour = mix(colour, (132, 66, 44), 0.55 * step(0.014, 0.005, np.abs(s - at)))
    return colour


#        bands of the arm, bands of the shin after its joint, how far the red reaches down
MARKS = {1: ((), (0.62,), 0.52), 2: ((0.94,), (), 0.49)}


def paint_upper(attrs, number):
    s, q = attrs[..., 0], attrs[..., 1]
    arm = LEGS[number][3][0]
    colour = paint_limb(s, q, 101 + 20 * number, arm, ((0.18 * arm, 0.035, 0.8), (1.015 * arm, 0.085, 0.95)), [(a, 0.05) for a in MARKS[number][0]], MARKS[number][2])
    stalk = step(0.23 * arm, 0.18 * arm, s + 0.06 * (noise(q * 6, s * 9, number) - 0.5))
    return mix(colour, (240, 228, 206), 0.97 * stalk * step(0.012, 0.02, np.abs(s - 0.18 * arm)))


def paint_lower(attrs, number):
    s, q = attrs[..., 0], attrs[..., 1]
    _, wrist, shin, claw = LEGS[number][3]
    joint, ankle, end = 0.07 + wrist, 0.07 + wrist + shin, 0.07 + wrist + shin + claw
    colour = paint_limb(s, q, 111 + 20 * number, end, ((0.02, 0.080, 0.95), (joint, 0.070, 0.95), (ankle, 0.055, 0.90)), [(joint + a, 0.05) for a in MARKS[number][1]], MARKS[number][2] + 0.03)
    claws = ramp((s - ankle) / claw, [0.0, 0.25, 0.55, 0.80, 1.0], [(232, 190, 130), (222, 164, 92), (190, 122, 62), (92, 54, 38), (44, 30, 28)])
    claws = claws * (1.04 - 0.14 * np.abs(q))[..., None]
    return mix(colour, claws, step(ankle + 0.02, ankle + 0.06, s))


def paint_arm(attrs, build):
    s, q = attrs[..., 0], attrs[..., 1]
    l0, l1 = build.lengths
    bands = [(0.62 * l0, 0.05 * l0)]
    colour = paint_limb(s, q, 201 if build is MALE else 221, l0 + l1, ((0.18 * l0, 0.035, 0.8), (0.99 * l0, 0.07, 0.95), (l0 + l1, 0.05, 0.9)), bands, 0.50 if build is MALE else 0.40)
    if build is FEMALE:
        colour = mix(colour, (250, 222, 178), 0.20)
    return mix(colour, (242, 230, 208), 0.97 * step(0.26 * l0, 0.18 * l0, s) * step(0.012, 0.02, np.abs(s - 0.18 * l0)))


def paint_hand(attrs, outer, build):
    """White to cream, with red blotches along the upper edge that fade towards the ivory fingers."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size, knuckle = build.length, build.palm[2][0]
    at, top, low, _ = np.transpose(build.palm)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = step(0.0, 1.0, (b - low) / (top - low))
    seed = 71 if outer else 171
    colour = mix(np.full((*a.shape, 3), WHITE), (236, 212, 174), noise(a * 8, b * 12, seed))
    cloud = noise(a * 9, b * 12, seed + 1)
    red = ramp(cloud, [0.2, 0.5, 0.8], [(170, 54, 30), (202, 78, 38), (224, 114, 58)])
    edge = height - (0.52 if outer else 0.66) + 0.55 * (noise(a * 6 + 5, b * 7, seed + 2) - 0.5) + 0.30 * (noise(a * 17, b * 19, seed + 3) - 0.5) - 0.5 * step(0.62 * knuckle, 0.98 * knuckle, a)
    edge = edge - 0.55 * step(0.12, 0.05, np.abs((a / knuckle * 3.3 + 0.5) % 1.0 - 0.5) + 0.10 * (noise(b * 14, a * 5, seed + 5) - 0.5))
    if build is FEMALE:     # paler than his
        edge, red = edge - 0.14, mix(red, (250, 214, 166), 0.22)
    colour = mix(colour, red, 0.95 * step(-0.04, 0.04, edge))
    specks = step(0.70, 0.78, noise(a * 26, b * 26, seed + 4)) * step(1.0 * knuckle, 0.7 * knuckle, a)
    colour = mix(colour, (212, 112, 66), 0.55 * specks)
    fingers = step(knuckle - 0.01 * size, knuckle + 0.05 * size, a)
    ivory = ramp((a - knuckle) / (size - knuckle), [0, 0.4, 0.9, 1], [(236, 196, 142), (246, 234, 208), (250, 244, 230), (226, 200, 164)])
    colour = mix(colour, ivory, fingers)
    colour = colour * (0.90 + 0.12 * step(0.0, 0.35, height))[..., None]
    # the gap between the fingers, with blunt teeth along both edges
    cut = np.interp(a, (build.fixed[0][0], build.fixed[1][0], size), (build.fixed[0][1], build.fixed[1][1], build.fixed_tip[1]))
    over = np.interp(a, (build.moving[0][0], build.moving[1][0], build.moving_tip[0]), (build.moving[0][2], build.moving[1][2], build.moving_tip[1]))
    near = np.where(a > knuckle, np.where(moving, np.abs(b - over), np.abs(b - cut)), 1)
    colour = mix(colour, (176, 120, 80), 0.50 * step(0.022, 0.010, near) * (np.floor(a * 30) % 2 == 0))
    colour = mix(colour, (146, 78, 50), 0.45 * step(0.016, 0.005, np.abs(a - knuckle)))
    return mix(colour, (244, 226, 196), 0.7 * step(0.050, 0.01, a))


def painters():
    result = {"top": paint_top, "steep": paint_top, "below": paint_below, "front": paint_front, "her_tail": lambda m: paint_tail(m, True), "his_tail": lambda m: paint_tail(m, False)}
    for number in LEG_ROWS:
        result[f"upper_{number}"] = lambda m, n=number: paint_upper(m, n)
        result[f"lower_{number}"] = lambda m, n=number: paint_lower(m, n)
    for build_ in (FEMALE, MALE):
        result[f"{build_.look}_arm"] = lambda m, b=build_: paint_arm(m, b)
        for look in ("out", "in"):
            result[f"{build_.look}_hand_{look}"] = lambda m, look=look, b=build_: paint_hand(m, look == "out", b)
    return result


def every_face(model):
    return model.faces() + [face for mesh in model.male.values() for face in mesh.faces] + under_the_far_shell()


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 10), [0, 0.5, 0.8, 1], [(74, 66, 60), (40, 34, 34), (30, 26, 28), (96, 70, 56)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(236, 214, 178), (214, 150, 100)]),
             "feeler": ramp(np.linspace(0, 1, 26), [0, 1], [(206, 104, 60), (238, 206, 168)]),
             "spine": ramp(np.linspace(0, 1, 22), [0, 0.35, 0.8, 1], [(190, 74, 38), (222, 112, 58), (242, 196, 146), (246, 218, 178)]),
             "horn": ramp(np.linspace(0, 1, 40), [0, 0.3, 0.75, 1], [(182, 68, 36), (214, 104, 54), (238, 188, 138), (240, 214, 176)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 5:y + 7, x + 6:x + 8] = (150, 146, 140)  # a glint, so that the eye does not look like a hole
    faces = every_face(model)
    for island, painter in painters().items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = every_face(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, near {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: where the body is and how it is turned from its rest, where each foot
# stands, and where arms and hands point. `rotations` makes from it what each bone does relative to its parent.

def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}    # how far each foot is from its resting place, in shares of the carapace
        self.folded = {}  # or how a leg is folded: see `Leg.fold`
        self.arms = {}    # for each claw how arm and hand are turned on the body, and how far the finger is open
        self.eyes = {}


def rotations(pose, legs, claws):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        hip = BODY + SIZE * pose.shift + pose.turn @ (leg.hip - BODY)
        if leg.name in pose.folded:
            thigh, shin = leg.fold(hip, *pose.folded[leg.name])
        else:
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    for claw in claws:
        arm, hand, gape = pose.arms.get(claw.name, (np.eye(3), np.eye(3), 0))
        along, up = claw.axes()
        result[claw.name], result[f"{claw.name}_hand"] = arm, arm.T @ hand
        result[f"{claw.name}_finger"] = about(np.cross(along, up), gape)
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
    return result


def make_clip(length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    legs, claws = [Leg(number, side) for _, side in SIDES for number in LEGS], both_claws()
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs, claws)
        return cache[phase]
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


def both_claws():
    return [Claw(side, build_) for build_ in (FEMALE, MALE) for _, side in SIDES]


def aim(claw, arm, hand, up, wrist=(0, 0, -1)):
    """Turns that point arm and hand in these directions, given for the right side in the space of the body at rest. The
    wrist, which is bent away from the arm, turns as far as it can towards `wrist`."""
    along, over = claw.axes()
    f = claw.flip
    first = frame(np.array(arm) * f, np.array(wrist) * f) @ frame(claw.reach(), claw.build.carpus * f).T
    second = frame(np.array(hand) * f, np.array(up) * f) @ frame(along, over).T
    return first, second


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


# Legs of a crab that is held and lies down: heading of the arm, its rise, heading of the shin.
FOLDED = {1: (-24, 42, -38), 2: (-2, 45, -12), 3: (22, 42, 44), 4: (50, 38, 82)}
STRIDE_TIME, ON_GROUND = 2.0, 0.62
STRIDE = STRIDE_TIME * ON_GROUND        # at one carapace width per second
STEP_ORDER = {(1, 1): 0.0, (1, 2): 0.5, (1, 3): 0.12, (1, 4): 0.62, (-1, 1): 0.56, (-1, 2): 0.06, (-1, 3): 0.68, (-1, 4): 0.18}
DRAWN_IN = {1: 0.12, 2: 0.14, 3: 0.14, 4: 0.16}     # how much closer to the body the feet are than when standing


def animations():
    sine = animkit.sine
    claws = both_claws()
    clips = {}

    def nudge(claw, arm_turn, hand_turn, gape, hand_lift=0.0):
        """Small movements from the resting place: arm and hand turned outwards, the hand raised, the finger opened."""
        side = claw.side
        arm = about((0, -side, 0), arm_turn)
        hand = arm @ about(np.cross(claw.axes()[0], (0, 1, 0)), hand_lift) @ about((0, -side, 0), hand_turn)
        return arm, hand, gape

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0.020 * sine(phase), 0.018 * sine(phase, 2, 40), 0.012 * sine(phase, 1, 100)])
        pose.turn = tilt(1.2 * sine(phase, 1, 60), 0.8 * sine(phase, 1, 20))
        pick, feel, tap = bump(phase, 0.08, 0.46), bump(phase, 0.50, 0.90), bump(phase, 0.42, 0.62)
        for claw in claws:
            pose.arms[claw.name] = nudge(claw, 2 * pick, -4 * pick, 14 * pick + 3 * feel, 9 * pick) if claw.side > 0 else nudge(claw, 1.5 * feel, 4 * feel, 12 * feel, 6 * feel)
        early = bump(phase, 0.02, 0.22)
        pose.feet = {"leg_right_2": (0.12 * tap, 0.16 * tap, -0.06 * tap), "leg_left_4": (0, 0.10 * early, 0.06 * early), "leg_left_1": (-0.05 * feel, 0.12 * feel, -0.06 * feel)}
        pose.eyes = {1: tilt(0, 12 * bump(phase, 0.30, 0.42)), -1: tilt(0, -10 * bump(phase, 0.70, 0.80))}
        return pose
    clips["idle"] = make_clip(6.0, 48, idle)

    def walk(way):
        """Sideways, to the left (-1) or right (1), stalking. A foot on the ground stays there, so under the body it moves back;
        neighbouring feet, and the two of a pair, take turns."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.014 * sine(phase, 2, 30), 0.022 * sine(phase, 2, 90) - 0.02, 0])
            pose.turn = tilt(1.0 * sine(phase), way * 1.5 + 1.0 * sine(phase, 1, 90))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + STEP_ORDER[side, number]) % 1.0
                    if at < ON_GROUND:
                        along, lift = 1 - 2 * at / ON_GROUND, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, lift = -np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (way * along * STRIDE / 2 - side * DRAWN_IN[number], 0.26 * lift, 0)
                pose.eyes[side] = tilt(0, 5 * way)
            for claw in claws:
                swing = 1.8 * sine(phase, 1, 90 * claw.side)
                pose.arms[claw.name] = nudge(claw, swing - (8 if claw.build is FEMALE else 0), 1 + swing, 3, 5 + 1.5 * sine(phase, 2, 60))
            return pose
        return pose_at
    clips["walk_left"], clips["walk_right"] = (make_clip(STRIDE_TIME, 50, walk(way)) for way in (-1, 1))

    def threat(phase):
        pose = Pose()
        breath = sine(phase)
        pose.shift = np.array([0.016 * sine(phase, 1, 90), 0.10 + 0.014 * breath, 0.06])
        pose.turn = tilt(14 + 1.2 * breath, 0)
        for claw in claws:
            wave = sine(phase, 1, 60 + 50 * claw.side)
            first, second = aim(claw, (0.84, 0.36 + 0.03 * wave, -0.40), (0.55, 0.66 + 0.04 * wave, -0.45), (-0.60, 0.30, -0.70), (0, 0.55, -0.80))
            pose.arms[claw.name] = first, second, 24 + 4 * wave
        return pose
    clips["threat"] = make_clip(3.4, 32, threat)

    def flop(phase):
        pose = Pose()
        pose.shift = np.array([0.010 * sine(phase), -0.825 + 0.010 * sine(phase, 2), 0])
        pose.turn = tilt(-10 + 1.2 * sine(phase, 1, 60), 1.5 * sine(phase))
        for name, side in SIDES:
            for number in LEGS:
                start = (0.21 * number + 0.45 * (side > 0)) % 1.0
                kick = np.sin(np.pi * np.clip(((phase - start) % 1.0) / 0.45, 0, 1)) ** 2
                grope = sine(phase, 2, 80 * number + 150 * (side > 0))
                out, rise, on = FOLDED[number]
                pose.folded[f"leg_{name}_{number}"] = out + 5 * grope, rise + 16 * kick, on + 14 * kick * (1 if number > 2 else -1) + 4 * grope, 0.45 * kick
        for claw in claws:
            wave, snap = sine(phase, 1, 90 + 70 * claw.side), bump(phase, 0.3 + 0.15 * claw.side, 0.6 + 0.15 * claw.side)
            first, second = aim(claw, (0.66, 0.40 + 0.05 * wave, -0.64), (-0.30 + 0.06 * wave, 0.08 + 0.06 * wave, -0.95), (0.1, 1, 0))
            pose.arms[claw.name] = first, second, 4 + 16 * snap
        return pose
    clips["flop"] = make_clip(3.0, 40, flop)
    return clips


def measures(model):
    """Span and height of the standing pose in shares of the carapace, for the report on the console."""
    for name, own in (("female", {}), ("male", model.male)):
        points = np.array([p for n, b in model.bones.items() for f in own.get(n, b.mesh).faces for p in f.points]) / SIZE
        low, high = points.min(axis=0), points.max(axis=0)
        print(name, "x", low[0].round(2), high[0].round(2), "y", low[1].round(2), high[1].round(2), "z", low[2].round(2), high[2].round(2))
    points = np.array([p for f in model.mesh("body").faces for p in f.points]) / SIZE
    print("body top", points[:, 1].max().round(2), "bottom", points[:, 1].min().round(2), "mouth", (place(0, 0.16, 0.14) / SIZE).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    crab = build()
    hers, his = sum(len(b.mesh.faces) for b in crab.bones.values()), sum(len(crab.male.get(n, b.mesh).faces) for n, b in crab.bones.items())
    print(f"{hers} faces, {crab.far_faces()} from afar; a male {his}, {sum(len(crab.male.get(n, crab.far.get(n, b.mesh)).faces) for n, b in crab.bones.items())} from afar")
    measures(crab)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(3.4, 1.7, 0.7)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    # One skin holds the claws of both, but the game asks for a texture of his own wherever the sexes differ.
    skin = layout_picture(crab) if args.layout else paint(crab)
    for end in ("", "_male"):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{end}.png", *skin)
    check_layout(crab)
