"""Giant cuttlefish (Sepia apama): model, textures and animations.

    python tools/species/giant_cuttlefish.py            writes the four asset files
    python tools/species/giant_cuttlefish.py --layout   writes a texture that shows the layout instead

A large adult with a mantle of 40 cm, 6.4 units, and 10.7 units from its hind end to the tips of the arms.

Bones, clips and place in the game are those of common_cuttlefish.py, so everything here is written down for a mantle of
2.88 units as there, and `enlarge` brings it to its real size at the very end. What differs is the animal: a flatter, broader mantle
with a wide waving fin, a high head with flaps of skin over the eyes, massive arms that hang down like a trunk, and the
lowest pair spread into a banner on each side.

All that is a large male in display. Females have shorter, slimmer arms without a banner and are mottled instead of barred. The bones of the
arms therefore carry her arms and, in their `_male` children, his; both sexes' arms lie in the same place on the texture, as each has one of its own.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "giant_cuttlefish"
WIDTH, HEIGHT = 512, 256
SIZE = 6.4 / 2.88        # from the units everything is written in to those of the game
DENSITY = 62             # texels per unit: a texel is about 2 mm of cuttlefish
ARM_DENSITY = 60
EYE_DENSITY = 125
TENTACLE_DENSITY = 48    # when it is shot out
CORNER = {"mantle": (3, 3), "fin": (210, 3), "arm_1": (210, 64), "arm_2": (302, 64), "arm_3": (210, 118), "arm_4": (302, 116), "tentacle": (210, 194),
          "banner": (210, 222), "rim": (320, 222), "lid": (393, 3), "funnel": (393, 53), "eye": (393, 100), "flap": (423, 100), "mouth": (393, 125), "head": (440, 3)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def table(rows):
    """Linear between rows, the first column being the place: gives a function that returns the other columns."""
    rows = np.asarray(rows, float)
    return lambda at: np.array([np.interp(at, rows[:, 0], rows[:, i]) for i in range(1, rows.shape[1])])


def add_tube(mesh, rings, along, middle, island, attrs, far=False, sides=(1,), closed_by=None, density=DENSITY):
    """A skin over rings of points, unrolled around the point `middle` of each ring. `along` says where on the texture
    a ring lies, in units; points before or behind their ring's middle lie there as well. `attrs(ring, point, arc)`."""
    flats, arcs = [], []
    for ring, u in zip(rings, along):
        steps = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
        arc = np.concatenate([[0.0], np.cumsum(steps)])
        centre = np.interp(middle, np.arange(len(arc)), arc)
        arcs.append(arc - centre)
        flats.append(np.stack([(u + ring[:, 2] - ring[int(middle), 2] if closed_by is None else np.full(len(ring), u)) * density, (arc - centre) * density], axis=1))
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
        for k in range(len(rings[0]) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in sides:
                flip = (side, 1, 1)
                mesh.add([rings[a][b] * flip for a, b in corners], [flats[a][b] for a, b in corners], inside=inside * flip, island=island,
                         attrs=[attrs(a, b, arcs[a][b]) for a, b in corners], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Mantle. Half width, top, bottom and the height of its greatest width, where the fins are hinged.

MANTLE_AT = (-0.40, -0.12, 0.25, 0.70, 1.15, 1.55, 1.90, 2.18, 2.34, 2.40)
MANTLE_ROWS = np.array([
    (-0.40, 0.620, 0.845, 0.085, 0.34),
    (-0.12, 0.680, 0.872, 0.052, 0.32),
    (0.25, 0.715, 0.878, 0.040, 0.30),
    (0.70, 0.705, 0.845, 0.040, 0.29),
    (1.15, 0.640, 0.775, 0.060, 0.29),
    (1.55, 0.525, 0.680, 0.100, 0.29),
    (1.90, 0.380, 0.575, 0.165, 0.32),
    (2.18, 0.230, 0.490, 0.235, 0.35),
    (2.34, 0.115, 0.435, 0.295, 0.370),
    (2.40, 0.040, 0.398, 0.345, 0.370),
])
MANTLE = table(MANTLE_ROWS)
MANTLE_TURNS = (0, 24, 48, 72, 95, 132, 180)


def oval(z, w, top, bottom, widest, turns, power=0.86):
    """Points of a ring from the belly up the left side, over the back and down the right side."""
    half = []
    for t in np.radians(turns):
        c = np.cos(t)
        half.append((w * np.sin(t) ** power, widest + (top - widest if c > 0 else widest - bottom) * np.sign(c) * abs(c) ** 0.95, z))
    half = np.array(half)
    half[0, 0] = half[-1, 0] = 0.0
    return np.concatenate([half[:0:-1] * (-1, 1, 1), half])


def mantle_ring(z, turns=MANTLE_TURNS):
    ring = oval(z, *MANTLE(z), turns)
    # The front edge of the back is drawn out to a blunt point over the neck; that of the belly is cut out for the funnel.
    lead = np.interp(z, (-0.40, 0.25), (1.0, 0.0)) ** 1.5
    x = np.abs(ring[:, 0]) / ring[:, 0].max()
    above = ring[:, 1] > MANTLE(z)[3]
    ring[:, 2] += lead * np.where(above, -0.25 * (1 - x) ** 0.8, 0.07 * (1 - x))
    return ring


def add_mantle(mesh, far=False):
    stations = MANTLE_AT if not far else (-0.40, 0.25, 1.15, 1.90, 2.40)
    turns = MANTLE_TURNS if not far else (0, 48, 95, 180)
    rings = [mantle_ring(z, turns) for z in stations]
    middle = len(turns) - 1
    fine = [np.interp(z, MANTLE_AT, mantle_along()) for z in stations]
    # the point over the neck lies ahead of its ring, so that rings are placed by their sides
    along = [u + ring[middle, 2] - z for u, ring, z in zip(fine, rings, stations)]
    add_tube(mesh, rings, along, middle, "mantle",
             lambda i, k, arc: (*rings[i][k], arc), far)
    if not far:  # the edge turns in to the neck
        inner = head_ring(-0.12, len(turns) * 2 - 1) * (0.97, 1, 1)
        outer = rings[0]
        for k in range(len(outer) - 1):
            points = [outer[k], outer[k + 1], inner[k + 1], inner[k]]
            uvs = [(k * 4, 0), (k * 4 + 4, 0), (k * 4 + 4, 8), (k * 4, 8)]
            mesh.add(points, uvs, outward=(0, 0, -1), island="rim", attrs=[(outer[k][1], v / 8) for _, v in uvs])


@functools.cache
def mantle_along():
    """Where the rings lie on the texture: spaced by the way over the skin, or the rounded end would be smeared."""
    rings = [mantle_ring(z) for z in MANTLE_AT]
    way = [np.linalg.norm(b - a, axis=1)[2:-2].mean() for a, b in zip(rings, rings[1:])]
    return np.concatenate([[0.0], np.cumsum(way)])


# ---------------------------------------------------------------------------------------------
# Fins: one skirt along each side, hinged at the greatest width of the mantle, cut into four pieces that overlap.

HINGE = table([  # z of the hinge, direction of the ray from the side (0) to the rear (90), width of the fin
    (0.00, -0.38, 0, 0.08),
    (0.05, -0.22, 0, 0.180),
    (0.20, 0.20, 0, 0.265),
    (0.40, 0.78, 3, 0.320),
    (0.60, 1.30, 12, 0.390),
    (0.76, 1.72, 24, 0.440),
    (0.88, 2.04, 38, 0.420),
    (0.95, 2.22, 52, 0.330),
    (1.00, 2.33, 68, 0.200),
])
CUTS = (0.0, 0.26, 0.51, 0.75, 1.0)
OVERLAP = 0.022
DROOP = 0.34   # an undisturbed fin hangs a little


def fin_point(s, share, extra=0.02):
    z, turn, width = HINGE(s)
    w, _, _, y = MANTLE(z)
    out = np.array([np.cos(np.radians(turn)), 0, np.sin(np.radians(turn))])
    q = -0.05 + share * (width + extra + 0.05)
    wave = 0.085 * np.sin(2 * np.pi * 2.1 * s + 0.4) * np.clip(q / 0.3, 0, 1)
    return np.array([w * 0.985, y + 0.005, z]) + q * out + (0, wave - DROOP * max(q, 0) ** 1.2, 0), q


def add_fin(mesh, piece, side, far=False):
    a, b = CUTS[piece], CUTS[piece + 1]
    columns = np.linspace(max(a - OVERLAP, 0), min(b + OVERLAP, 1), 2 if far else 5)
    if piece == 3 and not far:
        columns = np.array([a - OVERLAP, 0.84, 0.93, 1.0])
    shares = (0.0, 1.0) if far else (0.0, 0.55, 1.0)
    for s, t in zip(columns, columns[1:]):
        for low, high in zip(shares, shares[1:]):
            # from afar the sheet is cut straight, so it needs more room for the outline
            room = 0.06 if far else 0.02
            corners = [fin_point(s, low, room), fin_point(t, low, room), fin_point(t, high, room), fin_point(s, high, room)]
            points = [p * (side, 1, 1) for p, _ in corners]
            attrs = [(place, q) for place, (_, q) in zip((s, t, t, s), corners)]
            mesh.add(points, [(p[2] * DENSITY, p[0] * DENSITY) for p, _ in corners], outward=(0, 1, 0), island="fin", attrs=attrs, mirrored=far or side == -1)


def fin_frame(piece):
    """Pivot in the hinge, its direction and the direction of the fin, for the right side; and the length of the piece."""
    a, b = CUTS[piece], CUTS[piece + 1]
    start, end = fin_point(a, 0)[0], fin_point(b, 0)[0]
    hinge = unit((end - start) * (1, 0, 1))
    pivot = fin_point((a + b) / 2, 0.05 / 0.3)[0]
    return pivot, hinge, np.array([hinge[2], 0, -hinge[0]]), np.linalg.norm(end - start)


# ---------------------------------------------------------------------------------------------
# Head, eyes and funnel.

HEAD_AT = (-0.12, -0.45, -0.70, -0.94, -1.12, -1.24)
HEAD = table([
    (-1.24, 0.330, 0.680, 0.180, 0.44),
    (-1.12, 0.440, 0.780, 0.115, 0.44),
    (-0.94, 0.545, 0.880, 0.075, 0.45),
    (-0.70, 0.590, 0.920, 0.085, 0.46),
    (-0.45, 0.565, 0.880, 0.100, 0.44),
    (-0.12, 0.450, 0.710, 0.140, 0.42),
])
EYE, EYE_AXIS = np.array([0.440, 0.710, -0.78]), unit((1, 0.16, -0.18))
DOME = ((0.02, 0.310, 0.255), (0.125, 0.220, 0.185), (0.180, 0.112, 0.090))  # out along the axis, radius along the head and upright


def head_ring(z, count=11):
    return oval(z, *HEAD(z), np.linspace(0, 180, (count + 1) // 2), 0.80)


def add_head(mesh, far=False):
    stations = HEAD_AT if not far else (-0.35, -0.80, -1.10)
    rings = [head_ring(z, 7 if far else 11) for z in stations]
    add_tube(mesh, rings, stations, len(rings[0]) // 2, "head", lambda i, k, arc: (*rings[i][k], arc), far)
    if not far:
        ring, z = rings[-1], HEAD_AT[-1]
        centre = np.array([0, 0.43, z - 0.03])
        for k in range(0, 10, 2):
            points = [centre, ring[k], ring[k + 1], ring[k + 2]]
            mesh.add(points, [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth", attrs=[(p[0], p[1] - 0.43) for p in points])


def add_eye(mesh, side, far=False):
    ahead = unit(np.array([0, 0, -1.0]) - EYE_AXIS * EYE_AXIS[2] * -1)
    up = np.cross(ahead, EYE_AXIS)
    up *= np.sign(up[1])
    count = 4 if far else 8
    turns = np.radians(np.arange(count) * 360 / count + 22.5)
    rings, reach = [], []
    for out, a, b in (DOME if not far else (DOME[0], DOME[2])):
        rings.append([EYE + out * EYE_AXIS + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns])
    way = [0.120, 0.120 + 0.130, 0.120 + 0.130 + 0.150]
    reach = {3: way[::-1], 2: (way[2], way[0])}[len(rings)]
    flat = lambda r, k: (-np.cos(turns[k]) * reach[r] * DENSITY, -np.sin(turns[k]) * reach[r] * DENSITY)
    flip = np.array([side, 1, 1])
    for r in range(len(rings) - 1):
        for k in range(count):
            m = (k + 1) % count
            corners = [(r, k), (r, m), (r + 1, m), (r + 1, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [flat(i, j) for i, j in corners], inside=(EYE - 0.1 * EYE_AXIS) * flip, island="lid",
                     attrs=[(reach[i] * np.cos(turns[j]), reach[i] * np.sin(turns[j]), rings[i][j][1], rings[i][j][2]) for i, j in corners], mirrored=far or side == -1)
    out, a, b = DOME[2]
    disc = lambda j: (np.cos(turns[j]), np.sin(turns[j]))
    place = lambda c, s: (-c * a * EYE_DENSITY, -s * b * EYE_DENSITY)
    centre = EYE + (out + 0.022) * EYE_AXIS
    if far:
        mesh.add([p * flip for p in rings[-1]], [place(*disc(k)) for k in range(4)], outward=EYE_AXIS * flip, island="eye", mirrored=True)
        return
    for k in range(0, 8, 2):
        points = [centre] + [rings[2][(k + j) % 8] for j in range(3)]
        spots = [(0, 0)] + [disc((k + j) % 8) for j in range(3)]
        mesh.add([p * flip for p in points], [place(*s) for s in spots], outward=EYE_AXIS * flip, island="eye", attrs=spots, mirrored=side == -1)


FLAPS = (  # over the eye: along the head, height, width; the last two are on the crown
    (-0.16, 0.105, 0.135), (0.00, 0.150, 0.165), (0.15, 0.095, 0.125))
CROWN = ((0.20, -0.50, 0.095, 0.125), (0.17, -0.90, 0.080, 0.110))


def add_flap(mesh, foot, up, across, height, width, side, first):
    """A ragged leaf of skin that stands up; all show the same few texels."""
    foot, up, across = np.asarray(foot, float), unit(up), unit(across)
    spots = [(-1, 0), (1, 0), (1, 1), (-1, 1)]
    points = [(foot + across * a * width / 2 + up * (h * height - 0.03 * (h == 0))) * (side, 1, 1) for a, h in spots]
    mesh.add(points, [((a + 1) * 5.5, 14 * (1 - h)) for a, h in spots], outward=(side, 0, 0), island="flap", attrs=spots, mirrored=not first)


def add_flaps(mesh, side):
    ahead = unit(np.array([0, 0, -1.0]) + EYE_AXIS * EYE_AXIS[2])
    up = np.cross(ahead, EYE_AXIS)
    up *= np.sign(up[1])
    _, a, b = DOME[0]
    for n, (at, height, width) in enumerate(FLAPS):
        foot = EYE + 0.05 * EYE_AXIS + at * ahead + up * (0.93 * b * np.sqrt(1 - (at / a) ** 2) - 0.012)
        # turned a little, so that they are seen from ahead as well
        add_flap(mesh, foot, up + 0.25 * EYE_AXIS + at * ahead, ahead + 0.7 * EYE_AXIS, height, width, side, side == 1 and n == 0)
    for x, z, height, width in CROWN:
        w, top, _, widest = HEAD(z)
        y = widest + (top - widest) * np.sqrt(1 - (x / w) ** 2)
        add_flap(mesh, (x, y - 0.03, z), (0.3, 1, 0.15), (0.6, 0, 1), height, width, side, False)


FUNNEL = ((-0.18, 0.16, 0.140, 0.085), (-0.55, 0.115, 0.115, 0.075), (-0.88, 0.090, 0.075, 0.060))  # z, height, half width, half height


def add_funnel(mesh, far=False):
    rings = []
    for z, y, a, b in (FUNNEL if not far else FUNNEL[::2]):
        turns = np.radians(np.linspace(-90, 270, 4 if far else 7))
        rings.append(np.stack([a * np.cos(turns), y + b * np.sin(turns), np.full(len(turns), z)], axis=1))
    add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(rings[0]) - 1) / 2, "funnel", lambda i, k, arc: (rings[i][k][2], arc, rings[i][k][1]), far)
    if not far:
        ring = rings[-1] * (0.98, 1, 1) + (0, 0, 0.025)
        for four in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add([ring[k] for k in four], [(60 + 4 * (n in (1, 2)), 4 * (n > 1)) for n in range(4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms: sectors of a bundle, whose middle, half width and heights above and below the middle change to the front.

BUNDLE = table([
    (-2.42, 0.125, 0.130, 0.090, 0.075),
    (-2.22, 0.215, 0.285, 0.205, 0.150),
    (-1.95, 0.318, 0.395, 0.305, 0.235),
    (-1.66, 0.405, 0.455, 0.360, 0.300),
    (-1.36, 0.455, 0.485, 0.375, 0.335),
    (-1.16, 0.468, 0.500, 0.390, 0.340),
    (-0.94, 0.470, 0.485, 0.380, 0.330),
])
ARM_AT = (-0.94, -1.36, -1.66, -1.95, -2.22)
ARM_JOINT = 2
SETBACK = 0.09      # the tip reaches back into the arm by this much, which closes the joint when it bends
ARMS = {            # from the middle of the top round to the middle of the belly: points of the outside (degrees, share of the bundle), tip
    1: (((0, 0.98), (10, 1.03), (29, 1.04), (38, 0.94)), -2.36),
    2: (((38, 0.94), (47, 1.03), (62, 1.03), (70, 0.94)), -2.40),
    3: (((70, 0.94), (79, 1.03), (95, 1.03), (104, 0.94)), -2.40),
    4: (((104, 0.96), (120, 1.06), (148, 1.15), (180, 0.96)), -2.37),
}
HOLLOW = 0.36


def sector(z, degrees, share):
    y, w, above, below = BUNDLE(z)
    t = np.radians(degrees)
    return np.array([w * share * np.sin(t), y + share * np.cos(t) * (above if np.cos(t) > 0 else below), z])


def arm_ring(arm, z, slim=1.0):
    outside, _ = ARMS[arm]
    middle = (outside[0][0] + outside[3][0]) / 2
    inner = sector(z, middle, HOLLOW)
    apart = np.interp(z, (-2.40, -2.0), (0.88, 1.0))  # the arms part a little towards their tips
    ring = np.array([inner] + [sector(z, middle + (t - middle) * apart, r) for t, r in outside] + [inner])
    return ring.mean(axis=0) + (ring - ring.mean(axis=0)) * (slim, slim, 1)


def arm_tip(arm):
    outside, z = ARMS[arm]
    return sector(z, (outside[0][0] + outside[3][0]) / 2, 0.55)


def slender(ring):
    """Her arms: his, drawn together around the middle of the bundle and a tenth shorter. Where they leave the head they are alike."""
    ring = np.array(ring, float)
    for point in ring:
        middle, way = BUNDLE(point[2])[0], step(-0.94, -1.40, point[2])
        size = 0.95 - 0.13 * way
        point[:] = point[0] * size, middle + (point[1] - middle) * size, -0.94 + (point[2] + 0.94) * 0.90
    return ring


def add_arm(base, tip, arm, side, far=False, male=False):
    end = np.array([arm_tip(arm)] * 6)
    joint = ARM_AT[ARM_JOINT]
    first = [arm_ring(arm, z) for z in ((ARM_AT[0], joint) if far else ARM_AT[:ARM_JOINT + 1])]
    second = [arm_ring(arm, joint + SETBACK, 0.97)] + ([] if far else [arm_ring(arm, z) for z in ARM_AT[ARM_JOINT + 1:]]) + [end]
    pick = [0, 1, 3, 4, 5] if far and arm == 4 else [0, 1, 4, 5] if far else list(range(6))
    for mesh, rings in ((base, first), (tip, second)):
        rings = [ring[pick] if male else slender(ring[pick]) for ring in rings]

        def attrs(i, k, arc, rings=rings):
            ring = rings[i]
            half = np.linalg.norm(ring[1:-1] - ring[[2] + list(range(1, len(ring) - 2))], axis=1)[1:].sum() / 2
            return ring[k][2], arc, max(half, 0.004), ring[k][1]
        # the ends of the unrolled skin are the edge inside the bundle, its middle is the middle of the outside
        add_tube(mesh, rings, [ring[0, 2] for ring in rings], (len(pick) - 1) / 2, f"arm_{arm}", attrs, far, sides=(side,), closed_by="flat", density=ARM_DENSITY)


# The lowest arms carry a broad web, which hangs down beside them like a banner and hides them from the side.
BANNER = table([  # z, how far it hangs down
    (-2.40, 0.020), (-2.22, 0.105), (-1.95, 0.200), (-1.66, 0.275), (-1.40, 0.310), (-1.16, 0.300), (-0.94, 0.225), (-0.80, 0.110),
])
BANNER_CUTS = ((-0.80, -1.08, -1.38, -1.69), (-1.63, -1.98, -2.40))
BANNER_LEAN = np.radians(24)


def banner_point(z, share, room=0.03):
    root = sector(min(z, -0.94), 103, 1.02)
    root[0] += 0.10 * step(-0.94, -0.80, z)  # over the cheek
    down = share * (BANNER(z)[0] + room)
    wave = 0.045 * np.sin(2 * np.pi * z / 0.80) * share
    return np.array([root[0], root[1], z]) + down * np.array([np.sin(BANNER_LEAN), -np.cos(BANNER_LEAN), 0]) + (wave, 0, 0), down


def add_banner(mesh, part, side):
    cuts = BANNER_CUTS[part]
    for a, b in zip(cuts, cuts[1:]):
        corners = [(a, 0), (b, 0), (b, 1), (a, 1)]
        placed = [banner_point(z, share) for z, share in corners]
        mesh.add([p * (side, 1, 1) for p, _ in placed], [(z * ARM_DENSITY, down * ARM_DENSITY) for (z, _), (_, down) in zip(corners, placed)],
                 outward=(side, 0, 0), island="banner", attrs=[(z, down) for (z, _), (_, down) in zip(corners, placed)], mirrored=side == -1)


def arm_pivot(arm):
    outside, _ = ARMS[arm]
    return sector(-1.12, (outside[0][0] + outside[3][0]) / 2, 0.70)


def tip_pivot(arm):
    outside, _ = ARMS[arm]
    return sector(ARM_AT[ARM_JOINT] + 0.02, (outside[0][0] + outside[3][0]) / 2, 0.72)


# Tentacles, as they are when shot out: distance from the root, half width, half height. In the model they are shrunk.
TENTACLE = ((0.0, 0.050, 0.050), (2.75, 0.036, 0.036), (3.02, 0.105, 0.055), (3.34, 0.085, 0.045), (3.62, 0.008, 0.008))
STRETCH = np.array([3.6, 3.6, 5.4])
TENTACLE_ROOT = np.array([0.030, 0.440, -1.20])


def add_tentacle(mesh, side, far=False):
    turns = np.radians((45, 135, 225, 315, 405)) if not far else np.radians((90, 210, 330, 450))
    parts = TENTACLE if not far else (TENTACLE[0], TENTACLE[1], TENTACLE[2], TENTACLE[4])
    for (d, a, b), (e, c, f) in zip(parts, parts[1:]):
        for k in range(len(turns) - 1):
            corners = [(d, a, b, k), (e, c, f, k), (e, c, f, k + 1), (d, a, b, k + 1)]
            points, uvs, attrs = [], [], []
            for along, w, h, j in corners:
                points.append((TENTACLE_ROOT + np.array([w * 1.41 * np.cos(turns[j]), h * 1.41 * np.sin(turns[j]), -along]) / STRETCH) * (side, 1, 1))
                uvs.append((along * TENTACLE_DENSITY, 6 * j))
                attrs.append((along, j / (len(turns) - 1)))
            mesh.add(points, uvs, inside=(TENTACLE_ROOT - (0, 0, (d + e) / 2 / STRETCH[2])) * (side, 1, 1), island="tentacle", attrs=attrs, mirrored=far or side == -1)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    far = model.far
    add_mantle(model.bone("body", "root", BODY))
    far["body"] = Mesh()
    add_mantle(far["body"], True)
    for side, word in ((1, "right"), (-1, "left")):
        for piece in range(4):
            name = f"fin_{word}_{piece + 1}"
            add_fin(model.bone(name, "body", fin_frame(piece)[0] * (side, 1, 1)), piece, side)
            far[name] = Mesh()
            add_fin(far[name], piece, side, True)
    add_funnel(model.bone("funnel", "body", FUNNEL_PIVOT))
    far["funnel"] = Mesh()
    add_funnel(far["funnel"], True)
    head = model.bone("head", "body", HEAD_PIVOT)
    far["head"] = Mesh()
    add_head(head)
    add_head(far["head"], True)
    for side in (1, -1):
        add_eye(head, side)
        add_flaps(head, side)
        add_eye(far["head"], side, True)
    for side, word in ((1, "right"), (-1, "left")):
        for arm in ARMS:
            name = f"arm_{word}_{arm}"
            base = model.bone(name, "head", arm_pivot(arm) * (side, 1, 1))
            tip = model.bone(f"{name}_tip", name, tip_pivot(arm) * (side, 1, 1))
            add_arm(base, tip, arm, side)
            far[name], far[f"{name}_tip"] = Mesh(), Mesh()
            add_arm(far[name], far[f"{name}_tip"], arm, side, True)
            his = model.male[name], model.male[f"{name}_tip"] = Mesh(), Mesh()
            add_arm(*his, arm, side, male=True)
            if arm == 4:
                for part, mesh in enumerate(his):
                    add_banner(mesh, part, side)
    for side, word in ((1, "right"), (-1, "left")):
        name = f"tentacle_{word}"
        add_tentacle(model.bone(name, "head", TENTACLE_ROOT * (side, 1, 1)), side)
        far[name] = Mesh()
        add_tentacle(far[name], side, True)
    place(model)
    enlarge(model)
    return model


def enlarge(model):
    for bone in model.bones.values():
        bone.pivot = tuple(c * SIZE for c in bone.pivot)
    for face in model.faces() + [face for meshes in (model.far, model.male) for mesh in meshes.values() for face in mesh.faces]:
        face.points = [tuple(c * SIZE for c in point) for point in face.points]


def place(model):
    """Moves every part to its corner of the texture; until now each has texture coordinates of its own."""
    hers, afar, his = model.faces(), faces_of(model.far), faces_of(model.male)
    for own, all_of_them in ((hers, hers + afar), (his, his)):
        low = {}
        for face in own:
            low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
        low["hole"] = np.array((60, 0))
        for face in all_of_them:
            shift = np.subtract(CORNER.get(face.island, HOLE), low[face.island])
            face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


def faces_of(meshes):
    return [face for mesh in meshes.values() for face in mesh.faces]


def seen(model, male):
    """The faces of one sex, seen from near."""
    return [face for name, bone in model.bones.items() for face in (model.male.get(name, bone.mesh) if male else bone.mesh).faces]


HOLE = (380, 224)                 # a dark patch for the opening of the funnel
BODY = (0, 0.42, 0.40)
HEAD_PIVOT = (0, 0.42, -0.36)
FUNNEL_PIVOT = (0, 0.17, -0.36)


# ---------------------------------------------------------------------------------------------
# Painting.

RED = [(62, 26, 34), (96, 42, 44), (134, 60, 54), (166, 86, 68), (200, 132, 104)]
PURPLE = [(44, 27, 40), (74, 42, 54), (110, 62, 66), (142, 86, 80), (180, 126, 108)]
PALE = np.array((214, 200, 206.0))
WHITE = np.array((232, 234, 236.0))
INK = np.array((44, 28, 40.0))
TEAL = np.array((72, 142, 146.0))


def clouds(x, y, seed, shift=0.0, colours=RED):
    """Mottled skin at a place on it, in units, with the grain of its colour cells."""
    tone = 0.55 * noise(x / 0.34 + 9, y / 0.34 + 4, seed) + 0.30 * noise(x / 0.15, y / 0.15, seed + 3) + 0.15 * noise(x / 0.05, y / 0.05, seed + 6)
    colour = ramp(0.5 + 1.5 * (tone - 0.5) + shift, [0.08, 0.30, 0.5, 0.70, 0.95], colours)
    grain = cell_random(np.floor(x * DENSITY), np.floor(y * DENSITY), seed + 9)
    return colour * (0.95 + 0.10 * grain)[..., None]


def blots(x, y, size, seed):
    """Clouds with ragged edges, 0..1, that do not show the grid they are made on."""
    x, y = x / size, y / size
    u = 0.8 * x + 0.6 * y + 0.9 * noise(x * 1.7, y * 1.7, seed + 1)
    v = -0.6 * x + 0.8 * y + 0.9 * noise(x * 1.7 + 9, y * 1.7, seed + 2)
    return 0.72 * noise(u, v, seed) + 0.28 * noise(u * 3.1, v * 3.1, seed + 3)


def meeting(z, along, across, male):
    """The plain red in which the arms and the head meet, so that no edge shows there; and how much of it."""
    colour = clouds(along, across, 90, 0.0) * 0.35 + np.array((146, 68, 54.0) if male else (130, 76, 64.0)) * 0.65
    return colour, 0.9 * step(-1.36, -1.12, z) * step(-0.72, -0.94, z)


def mottled(x, y, seed, shift=0.0):
    """Her everyday skin: reddish brown and purple clouds with cream patches, dark blotches and a fine pale grain."""
    colour = mix(clouds(x, y, seed, shift), clouds(x, y, seed, shift, PURPLE), 0.30 + 0.60 * step(0.35, 0.65, noise(x / 0.5, y / 0.5, seed + 11)))
    colour = mix(colour, (172, 124, 96), 0.55 * step(0.50, 0.60, blots(x + 13, y + 20, 0.26, seed + 13)))
    colour = mix(colour, (212, 186, 158), 0.62 * step(0.59, 0.69, blots(x + 13, y + 20, 0.26, seed + 13)))
    colour = mix(colour, (62, 34, 42), 0.62 * step(0.59, 0.67, blots(x + 31, y + 7, 0.24, seed + 17)))
    return mix(colour, (226, 208, 190), 0.30 * specks(0.8 * x + 0.6 * y, 0.8 * y - 0.6 * x, 0.062, 0.45, seed + 19, 0.18))


def dashes(along, across, seed, share=0.6, size=(0.082, 0.085), thick=0.013):
    """Short white wrinkles that run across the arms and the head, bent and scattered, 0..1."""
    column = across / size[1] + 0.35 * noise(along / 0.13, across / 0.3, seed + 6)
    j = np.floor(column)
    beside = column - j - 0.5
    row = along / size[0] + cell_random(j, j * 0 + 7, seed + 4) + 0.7 * noise(across / 0.07, along / 0.16, seed + 5)
    i = np.floor(row)
    row = row - i - 0.5 + (cell_random(i, j, seed + 2) - 0.5) * 0.5 + (cell_random(i, j, seed + 3) - 0.5) * 0.9 * beside
    length = 0.15 + 0.36 * cell_random(i, j, seed + 1)
    line = step(thick * 1.4, thick * 0.6, np.abs(row) * size[0]) * step(length + 0.10, length - 0.05, np.abs(beside))
    return line * (cell_random(i, j, seed) < share)


def specks(x, y, size, share, seed, radius=0.24):
    """Scattered small dots, 0..1."""
    x, y = x / size, y / size
    ix, iy = np.floor(x), np.floor(y)
    near = np.hypot(x - ix - 0.3 - 0.4 * cell_random(ix, iy, seed), y - iy - 0.3 - 0.4 * cell_random(ix, iy, seed + 1))
    radius = radius * (0.65 + 0.75 * cell_random(ix, iy, seed + 3))
    return (cell_random(ix, iy, seed + 2) < share) * step(radius + 0.08, radius - 0.04, near)


@functools.cache
def stripes_field():
    """Irregular stripes that fork and end, as skin makes them: each spot follows its near neighbours and shuns those farther off.
    Rounded at every step, so that the picture is the same on every machine."""
    rows, columns = 240, 280  # around the girth, along the body
    iy, ix = np.mgrid[0:rows, 0:columns]
    field = cell_random(ix, iy, 77) - 0.5

    def blur(values, sigma, axis):
        reach = int(np.ceil(2.5 * sigma))
        weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
        weights = np.round(weights / weights.sum(), 6)
        return sum(w * np.roll(values, k, axis) for k, w in zip(range(-reach, reach + 1), weights))

    for _ in range(28):
        near = blur(blur(field, 1.0, 1), 2.0, 0)
        wide = blur(blur(field, 2.1, 1), 2.9, 0)
        field = np.round(np.clip(7.0 * (near - wide), -1, 1), 5)
    return field


def stripes(z, arc):
    """The field on the mantle, -1..1: white stripes above, dark ones below. They run from the sides inwards and forwards."""
    lean = 0.30 + 0.70 * step(0.35, -0.55, z) + 0.30 * step(1.1, 2.2, z)
    u = z - lean * (np.abs(arc) - 0.7) + 0.16 * (noise(z * 3.5, arc * 3.5, 5) - 0.5)
    field = stripes_field()
    column = np.clip((u + 1.1) * DENSITY, 0, 278.99)
    row = np.clip((arc + 1.8) * DENSITY, 0, 238.99)
    c, r = column.astype(int), row.astype(int)
    fc, fr = column - c, row - r
    return ((field[r, c] * (1 - fc) + field[r, c + 1] * fc) * (1 - fr) + (field[r + 1, c] * (1 - fc) + field[r + 1, c + 1] * fc) * fr)


def belly(x, y, z, seed):
    colour = mix(np.broadcast_to(PALE, (*x.shape, 3)), (190, 200, 208), 0.7 * noise(x * 3, z * 2.2, seed))
    colour = mix(colour, (206, 172, 184), 0.55 * step(0.50, 0.8, noise(x * 2.6 + 5, z * 2.6, seed + 1)))
    return mix(colour, (142, 98, 112), 0.25 * specks(z, x, 0.10, 0.4, seed + 2, 0.16))


def paint_mantle(attrs, male):
    x, y, z, arc = (attrs[..., i] for i in range(4))
    hinge = np.interp(z, MANTLE_ROWS[:, 0], MANTLE_ROWS[:, 4])
    side = np.abs(arc)
    edge = np.interp(z, (-0.4, 0.2, 1.0, 1.6, 2.0, 2.4), (0.98, 1.06, 1.00, 0.80, 0.56, 0.13))  # way from the back to the fins
    share = side / edge
    field = stripes(z, arc)
    outer = step(0.30, 0.85, share + 0.25 * (noise(z * 4, arc * 4, 12) - 0.5))
    colour = mix(clouds(z, arc, 21, 0.06), clouds(z, arc, 21, -0.02, PURPLE), 0.45 + 0.50 * outer)
    # broad bars across the back, dark and pale by turns
    bar = np.sin(2 * np.pi * (z + 0.16 * side + 0.34 * (noise(z * 2.2, arc * 2.2, 14) - 0.5)) / 0.58)
    colour = mix(colour, INK, 0.62 * step(0.10, 0.60, bar))
    colour = mix(colour, (196, 136, 112), 0.42 * step(-0.35, -0.85, bar) * (1 - 0.5 * outer))
    pale = blots(z + 13, arc + 20, 0.24, 34)
    colour = mix(colour, (216, 190, 176), 0.55 * step(0.60, 0.68, pale) * (1 - outer))
    # the fine white net of wrinkles, clearest towards the fins
    colour = mix(colour, (206, 208, 214), (0.16 + 0.54 * outer) * step(0.20, 0.75, field))
    colour = mix(colour, INK, 0.30 * outer * step(-0.3, -0.8, field))
    if not male:
        colour = mottled(z, arc, 21)
        # the ghost of the net towards the fins, and dark spots in pairs along the back
        colour = mix(colour, (206, 190, 184), 0.24 * outer * step(0.30, 0.75, field))
        spot = np.hypot((z - np.array([0.30, 0.95, 1.50])[:, None]) / 1.4, side - np.array([0.27, 0.24, 0.16])[:, None]).min(axis=0)
        colour = mix(colour, (54, 30, 38), 0.72 * step(0.085, 0.045, spot + 0.05 * (noise(z * 9, arc * 9, 16) - 0.5)))
    # a broken white line where the fins begin, with a breath of blue
    above = y - hinge - 0.045
    colour = mix(colour, (112, 170, 184), (0.45 if male else 0.20) * step(0.065, 0.02, np.abs(above)))
    colour = mix(colour, WHITE, (0.92 if male else 0.60) * step(0.024, 0.012, np.abs(above)) * (noise(z / 0.045, arc * 0 + 3, 61) > 0.34))
    under = belly(x, y, z, 71)
    colour = mix(colour, under, step(0.0, -0.10, y - hinge + 0.05 * (noise(z * 6, arc * 6, 3) - 0.5)))
    # the edge over the neck is darker above and pale at the very rim
    front = z - np.interp(np.abs(x), (0, 0.620), (-0.65, -0.40))
    return mix(colour, colour * 0.78, 0.8 * step(0.07, 0.0, front) * (y > hinge))


def paint_head(attrs, male):
    x, y, z, arc = (attrs[..., i] for i in range(4))
    colour = clouds(z, arc, 121, 0.03)
    colour = mix(colour, (206, 146, 118), 0.45 * step(0.58, 0.66, blots(z + 7, arc + 5, 0.18, 41)))
    colour = mix(colour, (72, 32, 38), 0.45 * step(0.57, 0.65, blots(z + 17, arc + 9, 0.20, 42)))
    if not male:
        colour = mottled(z, arc, 121, 0.03)
    top = step(0.45, 0.75, y)
    colour = mix(colour, (74, 34, 42), 0.35 * top * step(-0.94, -0.70, z))
    colour = mix(colour, (222, 216, 220), (0.70 if male else 0.30) * dashes(z, arc, 43, 0.62) * step(0.35, 0.5, y))
    colour = mix(colour, WHITE, 0.75 * specks(z, arc, 0.12, 0.35, 44, 0.13) * step(0.62, 0.45, y))
    # the cheek turns to purple and blue-green below, where the banner begins
    cheek = step(0.50, 0.28, y + 0.08 * (noise(z * 5, y * 5, 15) - 0.5))
    colour = mix(colour, mix(clouds(z, arc, 122, 0.05, PURPLE), TEAL if male else (188, 150, 130), 0.35), (0.75 if male else 0.60) * cheek)
    plain, amount = meeting(z, z, arc, male)
    colour = mix(colour, plain, amount * (1 - cheek))
    return mix(colour, belly(x, y, z, 73), step(0.24, 0.13, y))


def paint_lid(attrs, male):
    a, b, y, z = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = mix(clouds(z, y + a, 131, 0.02), (150, 70, 54), 0.35) if male else mix(mottled(z, y + a, 131, 0.02), (134, 82, 70), 0.25)
    colour = mix(colour, WHITE, 0.6 * specks(a, b, 0.12, 0.30, 47, 0.12) * step(0.20, 0.24, radius))
    ring = step(0.27, 0.16, radius)
    colour = mix(colour, (64, 26, 32), 0.70 * ring * step(-0.10, 0.06, b + 0.35 * np.abs(a)))
    return mix(colour, (214, 170, 146), 0.75 * step(0.185, 0.150, radius) * step(-0.02, -0.09, b))


def paint_eye(attrs, male):
    """The upper lid hangs down over a pupil shaped like a W; below it the silvery white of the eye."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    wave = 0.17 * np.cos(np.pi * a / 0.50)           # two hanging lobes, a point between them
    lower = -0.34 + wave + 0.85 * np.maximum(np.abs(a) - 0.50, 0) ** 1.2 * 2.2
    upper = -0.02 + wave * 0.9 + 1.3 * np.maximum(np.abs(a) - 0.45, 0) ** 1.1
    colour = ramp(b, [-1, -0.45, 0.1], [(140, 142, 160), (206, 212, 220), (196, 202, 212)])
    lid = ramp(b, [-0.1, 0.4, 1.0], [(188, 160, 156), (140, 78, 66), (84, 36, 38)])
    colour = np.where((b > upper)[..., None], lid, colour)
    colour = np.where(((b > upper) & (b < upper + 0.09) & (np.abs(a) < 0.70))[..., None], (206, 186, 184), colour)
    colour = np.where(((b <= upper) & (b >= lower) & (np.abs(a) < 0.80))[..., None], (14, 11, 18), colour)
    return np.where((radius > 0.90)[..., None], (70, 34, 40), colour)


def paint_arm(attrs, male, arm):
    z, v, half, y = (attrs[..., i] for i in range(4))
    share = v / half
    outside = np.abs(share) < 1.04
    s = -z
    colour = clouds(z, v, 200 + 10 * arm, 0.04)
    line = lambda at, width: step(width, width * 0.4, np.abs(share - at) * half)
    # from red above to ochre below, dusky purple towards the tips
    if not male:
        colour = mottled(z, v, 200 + 10 * arm, 0.05)
    colour = mix(colour, (170, 118, 66), (1.0 if male else 0.35) * {1: 0.0, 2: 0.10, 3: 0.32, 4: 0.40}[arm] * (0.6 + 0.8 * noise(s * 4, v * 4 + arm, 46)))
    colour = mix(colour, (86, 42, 58), 0.45 * step(1.70, 2.35, s))
    colour = mix(colour, (214, 150, 116), (0.42 if male else 0.24) * step(0.42, 0.0, np.abs(share + 0.05)))
    colour = mix(colour, (70, 28, 36), 0.55 * step(0.62, 0.92, np.abs(share)))
    colour = mix(colour, (224, 214, 218), (0.72 if male else 0.26) * dashes(s, v, 49 + arm, 0.66) * step(0.95, 0.80, np.abs(share)) * step(2.30, 2.15, s))
    colour = mix(colour, (226, 206, 204), (0.65 if male else 0.35) * step(0.91, 0.98, np.abs(share)) * step(1.35, 1.75, s) * outside)
    if arm == 4:  # the lowest pair turns pale on the underside
        colour = mix(colour, PALE, 0.70 * step(0.35, 0.85, share))
    plain, amount = meeting(z, z, v, male)
    colour = mix(colour, plain, amount * (0.4 if arm == 4 else 1))
    # the inside: pale, with rows of suckers
    inner = np.broadcast_to(np.array((204, 168, 164.0)), colour.shape)
    across = (np.abs(v) - half) / 0.065
    sucker = np.hypot((across % 1) - 0.5, ((s / 0.073 + 0.5 * np.floor(across)) % 1) - 0.5)
    inner = mix(inner, (234, 214, 206), 0.8 * step(0.42, 0.30, sucker))
    inner = mix(inner, (160, 116, 116), 0.5 * step(0.20, 0.10, sucker))
    return np.where(outside[..., None], colour, inner)


def paint_banner(attrs, male):
    """Blue-green to ochre, with dark bars edged in white behind and ringed white dots in front."""
    z, down = attrs[..., 0], attrs[..., 1]
    length = np.maximum(BANNER(z)[0], 0.01)
    share = down / length
    colour = ramp(-z + 0.10 * (noise(z * 5, down * 5, 5) - 0.5), [0.85, 1.25, 1.65, 2.3], [(84, 96, 128), (82, 146, 146), (148, 158, 98), (150, 104, 84)])
    colour = colour * (0.90 + 0.18 * noise(z / 0.09, down / 0.07, 7))[..., None]
    root = step(0.30, 0.0, share)
    colour = mix(colour, (140, 66, 58), 0.80 * root)
    bar = (z + 0.22 * down + 0.05 * noise(z * 6, down * 6, 9)) / 0.112
    apart = np.abs(bar - np.floor(bar) - 0.5) * 0.112
    reach = step(0.12, 0.22, share) * step(0.88, 0.76, share) * step(-1.72, -1.60, z)
    broken = noise(z / 0.112, down / 0.09, 13) > 0.30
    colour = mix(colour, (214, 230, 226), 0.80 * step(0.044, 0.034, apart) * reach * broken)
    colour = mix(colour, (38, 40, 58), 0.90 * step(0.024, 0.014, apart) * reach * broken)
    dots = step(-1.55, -1.66, z) * step(0.12, 0.25, share)
    colour = mix(colour, (72, 56, 60), 0.55 * specks(z, down, 0.088, 0.95, 17, 0.36) * dots)
    colour = mix(colour, WHITE, 0.90 * specks(z, down, 0.088, 0.95, 17, 0.15) * dots)
    return mix(colour, (236, 242, 242), 0.95 * step(0.034, 0.022, length - down))


def paint_flap(attrs, male):
    across, height = attrs[..., 0], attrs[..., 1]
    colour = ramp(height, [0.0, 0.5, 1.0], [(128, 58, 52), (150, 72, 60), (190, 122, 100)])
    return mix(colour, (96, 38, 40), 0.55 * step(0.30, 0.10, np.abs(across)) * step(0.85, 0.5, height))


def flap_outline(attrs):
    """A blunt, crooked leaf of skin with a small lobe behind."""
    across, height = attrs[..., 0], attrs[..., 1]
    left = np.interp(height, (0, 0.30, 0.50, 0.58, 0.80, 1.0), (0.80, 0.98, 0.85, 0.42, 0.40, 0.10))
    right = np.interp(height, (0, 0.40, 0.75, 1.0), (0.80, 0.70, 0.62, 0.40))
    return (across > -left) & (across < right), height < 0.10


def paint_fin(attrs, male):
    s, q = attrs[..., 0], attrs[..., 1]
    width = HINGE(s)[2]
    share = q / width
    colour = ramp(share, [0.0, 0.30, 0.70, 1.0], [(82, 50, 60), (116, 78, 70), (134, 104, 80), (104, 128, 122)])
    if not male:
        colour = mix(colour, (164, 128, 108), 0.45 * step(0.45, 0.70, noise(s * 9 + 4, q * 6, 11)))
    colour = colour * (0.92 + 0.16 * noise(s * 40, q * 14, 7))[..., None]
    colour = mix(colour, (70, 44, 58), 0.40 * step(0.52, 0.75, noise(s * 11, q * 3, 8)) * step(0.95, 0.7, share))
    shimmer = step(0.30, 0.0, np.abs(share - 0.80)) * (0.35 + 0.65 * noise(s * 16, q * 5, 9))
    colour = mix(colour, TEAL * 1.12, (0.55 if male else 0.32) * shimmer)
    colour = mix(colour, (188, 214, 218), 0.60 * specks(s * 3.4 + 0.3 * q, q, 0.085, 0.45, 63, 0.14) * step(0.15, 0.3, share))
    colour = mix(colour, (112, 150, 168), 0.55 * step(0.075, 0.03, q))
    return mix(colour, (236, 244, 246), 0.95 * step(0.028, 0.018, width - q))


def fin_outline(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    shown = q <= HINGE(s)[2] * np.where(s > 0.985, np.sqrt(np.clip((1.002 - s) / 0.017, 0, 1)) * 0.5 + 0.5, 1)
    return shown, q < 0.05


def banner_outline(attrs):
    z, down = attrs[..., 0], attrs[..., 1]
    return down <= BANNER(z)[0], down < 0.03


OUTLINES = {"fin": fin_outline, "banner": banner_outline, "flap": flap_outline}


def paint_funnel(attrs, male):
    z, arc, y = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = belly(arc, y, z, 75)
    return mix(colour, (160, 112, 118), 0.6 * step(-0.78, -0.84, z))


def paint_mouth(attrs, male):
    x, y = attrs[..., 0], attrs[..., 1]
    return ramp(np.hypot(x, y), [0.03, 0.05, 0.075, 0.10, 0.25], [(34, 24, 22), (58, 38, 32), (222, 190, 170), (184, 134, 118), (142, 90, 88)])


def paint_tentacle(attrs, male):
    along, turn = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((226, 208, 196.0)), (*along.shape, 3)), (214, 172, 164), noise(along * 5, turn * 8, 3))
    sucker = np.hypot((along / 0.085) % 1 - 0.5, (turn * 8) % 1 - 0.5)
    club = (along > 2.88) * (along < 3.55)
    colour = mix(colour, (170, 120, 114), 0.35 * club)
    return mix(colour, (250, 242, 230), club * step(0.45, 0.30, sucker))


def paint_rim(attrs, male):
    y, inward = attrs[..., 0], attrs[..., 1]
    return mix(ramp(y, [0.25, 0.5], [(196, 172, 172), (112, 58, 56)]), (56, 30, 38), step(0.1, 0.6, inward))


PAINTERS = {"mantle": paint_mantle, "head": paint_head, "lid": paint_lid, "eye": paint_eye, "fin": paint_fin, "funnel": paint_funnel, "mouth": paint_mouth,
            "tentacle": paint_tentacle, "rim": paint_rim, "banner": paint_banner, "flap": paint_flap, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS}}


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = HOLE
    colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (52, 38, 36), True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(seen(model, male), island, WIDTH, HEIGHT)
        if not mask.any():
            continue
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask], male)
        cut = OUTLINES.get(island)
        part, wide = paintkit.bleed(part, mask, 1 if cut else 2)
        if cut:  # the outline is cut out of the sheet, except at the root
            shown, root = np.zeros_like(mask), np.zeros_like(mask)
            shown[mask], root[mask] = cut(attrs[mask])
            wide = shown | (paintkit.grow(root, 1) & ~mask)
        fresh = (mask & wide) | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model, male):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(PAINTERS):
        mask = paintkit.coverage([face for face in seen(model, male) if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model, male):
    faces = [face for face in seen(model, male) if face.island != "hole"]
    for name in {face.island for face in faces}:
        uvs = np.concatenate([face.uvs for face in faces if face.island == name])
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


SIDES = ((1, "right"), (-1, "left"))
UP = np.array([0.0, 1.0, 0.0])


def move_fins(clip, lift):
    """`lift(phase, s, side)` is how far the fin is raised at the place s of the skirt, 0 in front and 1 behind, in degrees. Each
    piece is also tilted along the hinge, so that its outer edge meets the next one's."""
    for side, word in SIDES:
        for piece in range(4):
            _, hinge, out, length = fin_frame(piece)
            a, b = CUTS[piece], CUTS[piece + 1]
            hinge, out = hinge * (side, 1, 1), out * (side, 1, 1)
            width = HINGE((a + b) / 2)[2]

            def turn(phase, a=a, b=b, hinge=hinge, out=out, width=width, length=length, side=side):
                start, middle, end = (lift(phase, s, side) for s in (a, (a + b) / 2, b))
                tilt = 0.55 * width * (end - start) / length
                return angles(about(np.cross(hinge, UP), tilt) @ about(np.cross(out, UP), middle))
            clip.rotate(f"fin_{word}_{piece + 1}", turn)


def move_arms(clip, pose):
    """`pose(phase, arm, side)` gives how far an arm is spread away from the bundle, raised and turned to its own side, in degrees,
    and the same for its tip."""
    for side, word in SIDES:
        for arm, (outside, _) in ARMS.items():
            middle = np.radians((outside[0][0] + outside[3][0]) / 2)
            away = np.cross((0, 0, -1), (side * np.sin(middle), np.cos(middle), 0))

            def turn(phase, part, arm=arm, side=side, away=away):
                spread, raised, aside = pose(phase, arm, side)[part]
                return angles(about(UP, -side * aside) @ about((1, 0, 0), raised) @ about(away, spread))
            clip.rotate(f"arm_{word}_{arm}", lambda phase, turn=turn: turn(phase, 0))
            clip.rotate(f"arm_{word}_{arm}_tip", lambda phase, turn=turn: turn(phase, 1))


def placed(*way):
    return [SIZE * c for c in way]


def pulse(clip, size):
    """`size(phase)` scales the mantle across; the head hangs on it and is scaled back."""
    clip.track("body", "scale", lambda phase: size(phase))
    clip.track("head", "scale", lambda phase: [1 / v for v in size(phase)])
    for _, word in SIDES:
        clip.hold(f"tentacle_{word}", "scale", (0.3, 0.3, 0.3))  # even with its arms spread they are not seen


def animations():
    sine = animkit.sine
    late = lambda arm, side: 85 * arm + (0 if side == 1 else 130)  # no two arms are in step
    clips = {}

    def common(clip, root=(0, 0, 0)):
        clip.hold("root", "rotation", root)
        for _, word in SIDES:
            clip.hold(f"tentacle_{word}", "rotation", (0, 0, 0))

    idle = animkit.Clip(3.0, 24)
    common(idle)
    pulse(idle, lambda p: (1 + 0.012 * sine(p, 2), 1 + 0.015 * sine(p, 2), 1))
    idle.track("body", "position", lambda p: placed(0, 0.02 + 0.02 * sine(p, 1), 0))
    idle.rotate("body", lambda p: (0.8 * sine(p, 1, 70), 0, 0))
    idle.rotate("head", lambda p: (-0.8 * sine(p, 1, 70), 0, 0))
    idle.rotate("funnel", lambda p: (3 * sine(p, 2, 40), 0, 0))
    move_fins(idle, lambda p, s, side: (7 + 6 * s) * sine(p, 2, 330 * s + 6 * side))
    move_arms(idle, lambda p, arm, side: ((0.8 + 0.8 * sine(p, 1, late(arm, side)), 0, 0), (2 + 4 * sine(p, 1, late(arm, side) + 50), 2 * sine(p, 1, late(arm, side)), 0)))
    clips["idle"] = idle

    swim = animkit.Clip(1.5, 24)
    common(swim)
    pulse(swim, lambda p: (1 + 0.012 * sine(p, 1), 1 + 0.015 * sine(p, 1), 1))
    swim.track("body", "position", lambda p: placed(0, 0.03 + 0.015 * sine(p, 1), 0))
    swim.rotate("body", lambda p: (1.0 * sine(p, 1, 70), 0, 0))
    swim.rotate("head", lambda p: (-0.8 * sine(p, 1, 70), 0, 0))
    swim.rotate("funnel", lambda p: (4 * sine(p, 1, 40), 0, 0))
    move_fins(swim, lambda p, s, side: 2 + (13 + 9 * s) * sine(p, 2, 330 * s))
    move_arms(swim, lambda p, arm, side: ((-0.8, 1.5, 0), (-1 + 1.0 * sine(p, 1, late(arm, side)), 1.5 + 1.5 * sine(p, 1, late(arm, side) + 60), 0)))
    clips["swim"] = swim

    # Striking: the droop of the bundle is taken out, so that the arms point at the prey.
    dart = animkit.Clip(0.6, 12)
    common(dart)
    pulse(dart, lambda p: (0.97 + 0.01 * sine(p, 1), 0.97 + 0.01 * sine(p, 1), 1.01))
    dart.track("body", "position", lambda p: placed(0, 0.03, 0))
    dart.rotate("body", lambda p: (0.5 * sine(p, 1), 0, 0))
    dart.hold("head", "rotation", (0, 0, 0))
    dart.hold("funnel", "rotation", (0, 0, 0))
    move_fins(dart, lambda p, s, side: -52 - 4 * s + 3 * sine(p, 1, 300 * s))
    move_arms(dart, lambda p, arm, side: ((-1.5, 6.5, 0), (-1.5 + 0.5 * sine(p, 1, late(arm, side)), 4, 0)))
    clips["dart"] = dart

    # Fleeing: hind end first. The mantle is pressed together at once and fills more slowly.
    jet = animkit.Clip(1.0, 36)
    common(jet, (0, 180, 0))
    beat = lambda p: np.interp(p * 3 % 1, (0, 0.35, 1), (0, 1, 0))
    squeeze = lambda p: beat(p) ** 2 * (3 - 2 * beat(p))
    pulse(jet, lambda p: (1.0 - 0.06 * squeeze(p), 1.0 - 0.06 * squeeze(p), 1 + 0.015 * squeeze(p)))
    jet.track("body", "position", lambda p: placed(0, 0.03, -0.05 * squeeze(p)))
    jet.hold("body", "rotation", (0, 0, 0))
    jet.hold("head", "rotation", (0, 0, 0))
    jet.rotate("funnel", lambda p: (4 * squeeze(p), 0, 0))
    move_fins(jet, lambda p, s, side: -84 + 14 * s)
    move_arms(jet, lambda p, arm, side: ((-1.0 - 0.8 * squeeze(p), 6, 0), (-1 + 1.6 * sine(p, 3, 60 + 12 * arm), 4 + 1.5 * sine(p, 1, 40 * arm), 0)))
    clips["jet"] = jet

    settled = {1: (3, -3, 3), 2: (2, -1, 7), 3: (1, 1.5, 11), 4: (0, 1.5, 7)}
    drooped = {1: (0, -5, 3), 2: (0, -3, 7), 3: (0, 0.5, 11), 4: (0, 1.5, 9)}

    rest = animkit.Clip(4.0, 24)
    common(rest)
    pulse(rest, lambda p: (1.04 + 0.012 * sine(p, 1), 0.93 + 0.018 * sine(p, 1), 1))
    rest.track("body", "position", lambda p: placed(0, -0.048 + 0.007 * sine(p, 1), 0))
    rest.hold("body", "rotation", (0, 0, 0))
    rest.hold("head", "rotation", (0, 0, 0))
    rest.rotate("funnel", lambda p: (-6 + 2 * sine(p, 1, 40), 0, 0))
    move_fins(rest, lambda p, s, side: -14 + 1 * s + 1.0 * sine(p, 1, 300 * s))
    move_arms(rest, lambda p, arm, side: (settled[arm], np.array(drooped[arm]) + (0, 0, 1.5 * sine(p, 1, late(arm, side)))))
    clips["rest"] = rest

    buried = animkit.Clip(4.0, 48)
    common(buried)
    pulse(buried, lambda p: (1.04 + 0.012 * sine(p, 1), 0.93 + 0.018 * sine(p, 1), 1))
    buried.track("body", "position", lambda p: placed(0, -0.54 + 0.007 * sine(p, 1), 0))
    buried.hold("body", "rotation", (0, 0, 0))
    buried.hold("head", "rotation", (0, 0, 0))
    buried.rotate("funnel", lambda p: (-6 + 2 * sine(p, 1, 40), 0, 0))
    stir = lambda p: np.sin(np.pi * np.clip((p - 0.35) / 0.3, 0, 1)) ** 2  # once in a while they throw sand
    move_fins(buried, lambda p, s, side: -18 + 6 * s + stir(p) * 13 * sine(p, 12, 240 * s))
    move_arms(buried, lambda p, arm, side: ((0, 7, settled[arm][2] * 0.5), (0, 4 + 1.0 * sine(p, 1, late(arm, side)), settled[arm][2] * 0.5)))
    clips["buried"] = buried

    # Played on top of the others while it strikes. The arms open like a flower, the tentacles shoot out between them.
    gape = animkit.Clip(1.0, 4)
    move_arms(gape, lambda p, arm, side: ((25, 5, 0), (6, 0, 0)))
    for side, word in SIDES:
        gape.hold(f"tentacle_{word}", "scale", STRETCH)
        gape.hold(f"tentacle_{word}", "rotation", angles(about(UP, side * -0.9)))
    clips["gape"] = gape

    flop = animkit.Clip(2.4, 24)
    common(flop)
    pulse(flop, lambda p: (1.08 + 0.03 * sine(p, 2), 0.84 + 0.05 * sine(p, 2), 1))
    flop.track("body", "position", lambda p: placed(0, -0.055 + 0.018 * sine(p, 2), 0))
    flop.rotate("body", lambda p: (0, 1.5 * sine(p, 1), 0))
    flop.rotate("head", lambda p: (0, 3 * sine(p, 1, 60), 0))
    flop.rotate("funnel", lambda p: (-8 + 5 * sine(p, 2, 40), 0, 0))
    move_fins(flop, lambda p, s, side: -18 + 6 * s + 3 * sine(p, 1, 200 * s + 40 * side))
    move_arms(flop, lambda p, arm, side: ((settled[arm][0], settled[arm][1], settled[arm][2] * 1.3 + 4 * sine(p, 1, late(arm, side))),
                                         (0, drooped[arm][1] + 3 + 3 * sine(p, 1, late(arm, side)), 12 * sine(p, 1, late(arm, side) + 70))))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    cuttlefish = build()
    print(f"{len(cuttlefish.faces())} faces, {cuttlefish.far_faces()} from afar; the male {len(seen(cuttlefish, True))}, of these {len(faces_of(cuttlefish.male))} his own")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", cuttlefish.json(bounds=(2, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for male, file in ((False, NAME), (True, f"{NAME}_male")):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture if args.layout else paint)(cuttlefish, male))
        check_layout(cuttlefish, male)
