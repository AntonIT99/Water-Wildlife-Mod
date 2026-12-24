"""Great scallop (Pecten maximus): model, texture and animations.

    python tools/species/great_scallop.py            writes the three asset files
    python tools/species/great_scallop.py --layout   writes a texture that shows the layout instead

An adult with a shell 12 cm wide, 16 units to the block, so 1.92 units. It lies on its domed lower valve on the ground,
y = 0, with the hinge behind and the opening edge towards -Z, open by `OPEN` degrees as when it rests.

A place on either valve is told by the angle of the ray from the beak and the share of the way from there to the edge.
Seen from the beak a circle through it has the same length of edge for every degree, so equal angles give equal ribs.
Where the upper valve has a rib the lower one has a furrow, so that the edges fit into each other.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "great_scallop"
WIDTH, HEIGHT = 256, 256
SPAN = 1.92                    # width of the lower valve, the wider one
OPEN = 12.0                    # degrees between the valves at rest

RIBS, PITCH = 15, 7.3          # of the upper valve; degrees from one rib to the next
MARGIN = 60.0                  # where the smooth straight sides lie that run to the ears
SHORTER = 0.93                 # length against width
OVERLAP = 1.025                # of the lower valve over the upper
RELIEF, SCALLOP = 0.030, 0.014  # how far the ribs rise and fall at the edge, and how far they reach out there
RIM = 0.40                     # height of the edge of the lower valve, and so its depth
CREST = 0.29                   # half the width of the back of a rib, as a share of the pitch
SEAT_UPPER, SEAT_LOWER = -0.020, -0.030  # where the mantle sits, below the plane between the closed valves
CIRCLE = SPAN / OVERLAP / (1 + SCALLOP)
HINGE = np.array([0, RIM, 0.89])
MIDDLE = np.array([0, RIM, 0.03])
DOME = ([0, 0.20, 0.52, 0.82, 1.0], [0.18, 0.74, 1.0, 0.76, 0.0])  # depth of the lower valve on its way to the edge
HOLLOW = ([0, 0.30, 1.0], [0.0, -0.016, 0.012])                       # the upper one, all but flat

DENSITY, STRIP_DENSITY, LINING_DENSITY = 60, 50, 40  # texels to the unit
UPPER_AT, LOWER_AT = (60.5, 112.5), (188.5, 124.5)   # where the beaks lie on the texture
LINING_AT = {"upper": (42.5, 192.5), "lower": (124.5, 200.5)}
CURTAIN_AT = {"upper": 202, "lower": 215}
FRINGE_AT = {"upper": 228, "lower": 243}
CURTAIN_ROWS, FRINGE_ROWS = 10, 12

CENTRES = PITCH * (np.arange(RIBS) - RIBS // 2)
FAN = np.linspace(-MARGIN, MARGIN, 11)               # the rays of the parts near the beak, whose ribs are painted


def rays(upper):
    """The rays along which the facets of a valve meet, and the height of the wave there, from -1 to 1."""
    if upper:
        pairs = [(c + side * CREST * PITCH, 1) for c in CENTRES for side in (-1, 1)] + [(c - PITCH / 2, -1) for c in CENTRES] + [(CENTRES[-1] + PITCH / 2, -1)]
    else:
        pairs = [(c, 1) for c in CENTRES] + [(c + (0.5 + side * CREST) * PITCH, -1) for c in CENTRES[:-1] for side in (-1, 1)]
        pairs += [(side * (CENTRES[-1] + (0.5 - CREST) * PITCH), -1) for side in (-1, 1)]
    pairs += [(-MARGIN, 0), (MARGIN, 0)]
    return sorted(pairs)


def plan(angle, t):
    """x and z from the beak."""
    way = t * CIRCLE * np.cos(np.radians(angle))
    return way * np.sin(np.radians(angle)), -SHORTER * way * np.cos(np.radians(angle))


def upper_point(angle, t, wave=0.0):
    """On the closed upper valve."""
    share = step(0.30, 1.0, t) ** 0.8
    x, z = plan(angle, t * (1 + SCALLOP * wave * share))
    return HINGE + (x, np.interp(t, *HOLLOW) * (1 - (angle / MARGIN) ** 2) + RELIEF * wave * share, z)


def lower_point(angle, t, wave=0.0):
    share = step(0.52, 0.95, t) ** 0.7
    x, z = plan(angle, t * OVERLAP * (1 - SCALLOP * wave * share))
    depth = RIM * np.interp(t, *DOME) * max(0.0, 1 - abs(angle / MARGIN) ** 2.8) ** 0.75
    return np.array([x, max(0.0, RIM - depth + RELIEF * wave * share), HINGE[2] + z])


def on_chords(point, angles, t):
    """The point where a ray meets the straight lines between the points of a coarser ring, so that both fit without a gap."""
    corners = [point(a, t) for a in FAN]

    def at(angle):
        i = min(int(np.searchsorted(FAN, angle, side="right")) - 1, len(FAN) - 2)
        a, b = corners[i] - HINGE, corners[i + 1] - HINGE
        dx, dz = plan(angle, 1.0)
        share = (a[2] * dx - a[0] * dz) / ((a[2] - b[2]) * dx - (a[0] - b[0]) * dz)
        return HINGE + a + np.clip(share, 0, 1) * (b - a)
    return [at(a) for a in angles]


def opened(point, degrees=OPEN):
    """Turns a point of the closed upper valve about the hinge."""
    y, z = point[1] - HINGE[1], point[2] - HINGE[2]
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([point[0], HINGE[1] + c * y - s * z, HINGE[2] + s * y + c * z])


# ---------------------------------------------------------------------------------------------
# Texture coordinates. A valve is unrolled round its beak, the lower one by the length of the way over its dome.

DOME_T = np.linspace(0, 1, 101)
DOME_WAY = np.concatenate([[0], np.cumsum(np.hypot(np.diff(DOME_T) * CIRCLE * SHORTER, np.diff(np.interp(DOME_T, *DOME)) * RIM))]) / (CIRCLE * SHORTER)


def valve_uv(angle, t, upper):
    x, z = plan(angle, t if upper else np.interp(t, DOME_T, DOME_WAY) + max(t - 1, 0))
    (u, v) = UPPER_AT if upper else LOWER_AT
    return u + x * DENSITY, v + z * DENSITY


def polar(x, z):
    """Angle and share of the way of a place in the plan."""
    z = -z / SHORTER
    angle = np.degrees(np.arctan2(x, z))
    return angle, np.hypot(x, z) / np.maximum(CIRCLE * np.cos(np.radians(np.minimum(np.abs(angle), 80))), 1e-6)


def add_valve(mesh, upper, far=False):
    island = "upper" if upper else "lower"
    point, outward = (upper_point if upper else lower_point), (0, 1 if upper else -1, 0)
    place = (lambda p: opened(p)) if upper else (lambda p: p)

    def face(corners):
        """Corners are (point, angle, t)."""
        uvs = [valve_uv(a, t, upper) for _, a, t in corners]
        at = UPPER_AT if upper else LOWER_AT
        mesh.add([place(p) for p, _, _ in corners], uvs, outward=outward, island=island, mirrored=far,
                 attrs=[((u - at[0]) / DENSITY, (v - at[1]) / DENSITY) for u, v in uvs])

    def band(first, second):
        for (a, b), (c, d) in zip(zip(first, first[1:]), zip(second, second[1:])):
            face([a, b, d, c])

    beak = (point(0, 0), 0, 0)
    waves = rays(upper)
    angles = [a for a, _ in waves]
    if far:
        coarse = np.linspace(-MARGIN, MARGIN, 9)
        rings = [[(point(a, t, 0.5 if upper else 0.0), a, t) for a in coarse] for t in ((1.0,) if upper else (0.50, 0.82, 1.0))]
        for a, b in zip(rings[0], rings[0][1:]):
            face([beak, a, b])
        for a, b in zip(rings, rings[1:]):
            band(a, b)
    else:
        inner = 0.30 if upper else 0.20
        ring = [(point(a, inner), a, inner) for a in FAN]
        for a, b in zip(ring, ring[1:]):
            face([beak, a, b])
        if not upper:
            band(ring, [(point(a, 0.52), a, 0.52) for a in FAN])
            inner = 0.52
        last = [(p, a, inner) for p, a in zip(on_chords(point, angles, inner), angles)]
        for t in ((1.0,) if upper else (0.82, 1.0)):
            following = [(point(a, t, w), a, t) for a, w in waves]
            band(last, following)
            last = following
    for side in (-1, 1):
        # An ear: along the hinge, and back to the straight side of the shell.
        away = 0.485
        outer = [(side * away, 0.0), (side * (away - 0.035), -0.29)]
        at, sag = (UPPER_AT, 0.0) if upper else (LOWER_AT, -0.012)
        ends = [beak] + [(point(side * MARGIN, t), side * MARGIN, t) for t in (0.20, 0.56)]
        start, near, end = [(p, valve_uv(a, t, upper)) for p, a, t in ends]
        corner, tip = [(HINGE + (x, sag, z), (at[0] + x * DENSITY, at[1] + z * DENSITY)) for x, z in outer]
        for shape in ((start, corner, near), (near, corner, tip, end)):
            mesh.add([place(p) for p, _ in shape], [uv for _, uv in shape], outward=outward, island=island, mirrored=far,
                     attrs=[((u - at[0]) / DENSITY, (v - at[1]) / DENSITY) for _, (u, v) in shape])


# ---------------------------------------------------------------------------------------------
# Mantle

def edge(upper, coarse=False):
    """The line on which mantle and tentacles sit, just inside the edge: (point, how far the valves stand apart there)."""
    point = upper_point if upper else lower_point
    furrows = [CENTRES[0] - PITCH / 2, *(CENTRES + PITCH / 2)] if upper else [CENTRES[0] - PITCH / 2 - 0.5, *(CENTRES[:-1] + PITCH / 2), CENTRES[-1] + PITCH / 2 + 0.5]
    line = [point(-MARGIN, 0.16), point(-MARGIN, 1.0)] + [point(a, 1.0) for a in furrows] + [point(MARGIN, 1.0), point(MARGIN, 0.16)]
    if coarse:
        line = [line[i] for i in (0, 1, 4, 6, 8, 9, 11, 13, 15, 18, 19)]
    inset = 0.955 if upper else 0.925
    result = []
    for p in line:
        q = MIDDLE + inset * (p - MIDDLE)
        height = SEAT_UPPER if upper else SEAT_LOWER
        gap = 2 * (HINGE[2] - q[2]) * np.sin(np.radians(OPEN / 2))
        result.append((np.array([q[0], RIM + height, q[2]]), gap))
    return result


def lengths(line):
    """How far along the line each point lies, from its middle, in texels, for the texture."""
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b[0] - a[0]) for a, b in zip(line, line[1:])])])
    return 128 + (way - way[-1] / 2) * STRIP_DENSITY


def pieces(count):
    """Which stretches of the line belong to the tentacles on the left, in front and on the right."""
    third = (count - 1) * 7 // 19
    return {"left": range(0, third), "front": range(third, count - 1 - third), "right": range(count - 1 - third, count - 1)}


def curtain_rows(upper, coarse=False):
    """Bases and free edges of the curtain."""
    down = -1 if upper else 1
    line = edge(upper, coarse)
    return [p for p, _ in line], [MIDDLE * (1, 0, 1) + (p - MIDDLE) * (0.965, 0, 0.965) + (0, p[1] + down * (0.46 if upper else 0.60) * gap, 0) for p, gap in line]


def fringe_rows(upper, coarse=False):
    """Where the tentacles sit and how far they reach."""
    line = edge(upper, coarse)
    outer = []
    for i, (p, gap) in enumerate(line):
        away = (p - MIDDLE) * (1, 0, 1)
        away /= np.linalg.norm(away)
        reach = 0.02 if i in (0, len(line) - 1) else 0.22
        outer.append(p + reach * away + (0, -min(0.30 * reach, 0.3 * gap) if upper else min(0.50 * reach, 0.5 * gap), 0))
    return [p for p, _ in line], outer


def add_mantle(model, upper):
    name = "upper" if upper else "lower"
    place = (lambda p: opened(p)) if upper else (lambda p: p)
    for far in (False, True):
        fine = lengths(edge(upper))
        line = edge(upper, far)
        along = fine
        if far:  # every coarse point is one of the fine ones
            every = [p for p, _ in edge(upper)]
            along = [fine[min(range(len(every)), key=lambda k: np.linalg.norm(every[k] - p))] for p, _ in line]
        mesh = model.far.setdefault(f"mantle_{name}", Mesh()) if far else model.bone(f"mantle_{name}", f"valve_{name}", HINGE)
        base, free = curtain_rows(upper, far)
        top = CURTAIN_AT[name]
        for i in range(len(base) - 1):
            j = i + 1
            uvs = [(along[i], top + 0.5), (along[j], top + 0.5), (along[j], top + CURTAIN_ROWS - 0.5), (along[i], top + CURTAIN_ROWS - 0.5)]
            mesh.add([place(p) for p in (base[i], base[j], free[j], free[i])], uvs, inside=place(MIDDLE), island=f"curtain_{name}", mirrored=far,
                     attrs=[(u, v - top) for u, v in uvs])
        if upper or not far:
            add_lining(mesh, base, upper, place, far)
        inner, outer = fringe_rows(upper, far)
        top = FRINGE_AT[name]
        for piece, stretch in pieces(len(inner)).items():
            bone = f"tentacles_{name}_{piece}"
            if far:
                mesh = model.far[bone] = Mesh()
            else:
                mesh = model.bone(bone, f"valve_{name}", place(np.mean([inner[i] for i in stretch], axis=0)))
            for i in stretch:
                j = i + 1
                uvs = [(along[i], top + FRINGE_ROWS), (along[j], top + FRINGE_ROWS), (along[j], top), (along[i], top)]
                mesh.add([place(p) for p in (inner[i], inner[j], outer[j], outer[i])], uvs, outward=(0, 1, 0), island=f"fringe_{name}", mirrored=far,
                         attrs=[(u, top + FRINGE_ROWS - v) for u, v in uvs])


def add_lining(mesh, base, upper, place, far):
    """The mantle inside: a shallow fan, round the muscle, from one end of the hinge over the edge to the other."""
    name = "upper" if upper else "lower"
    centre = MIDDLE + (0, -0.075 if upper else -0.13, 0.10)
    at = LINING_AT[name]
    for a, b in zip(base, base[1:] + base[:1]):
        corners = [centre, a, b]
        uvs = [(at[0] + p[0] * LINING_DENSITY, at[1] + (p[2] - HINGE[2]) * LINING_DENSITY) for p in corners]
        mesh.add([place(p) for p in corners], uvs, outward=(0, -1 if upper else 1, 0), island=f"lining_{name}", mirrored=far, attrs=[(p[0], p[2]) for p in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0.25, 0))
    for upper in (False, True):
        name = "valve_upper" if upper else "valve_lower"
        add_valve(model.bone(name, "body", HINGE), upper)
        model.far[name] = Mesh()
        add_valve(model.far[name], upper, far=True)
        add_mantle(model, upper)
    return model


# ---------------------------------------------------------------------------------------------
# Texture

YS, XS = np.mgrid[0:HEIGHT, 0:WIDTH]
GRAIN = cell_random(XS, YS, 5) - 0.5


def wave(q):
    """1 where q is whole, 0 halfway between."""
    return 0.5 + 0.5 * np.cos(2 * np.pi * q)


def shaded(colour, amount):
    return colour * (1 + np.asarray(amount))[..., None]


def paint_upper(attrs):
    """Reddish brown, the furrows darker, with rows of pale marks across the ribs that lie as zigzag bands."""
    angle, t = polar(attrs[..., 0], attrs[..., 1])
    q = angle / PITCH
    rib, crest = np.rint(q), step(0.22, 0.62, wave(q))
    smooth = step(RIBS / 2 - 0.1, RIBS / 2 + 0.2, np.abs(q))   # the sides without ribs
    crest = crest * (1 - smooth) + 0.8 * smooth
    tone = 0.62 * noise(t * 7, 40 + t * 0, 3) + 0.38 * noise(t * 5, angle / 14, 4)  # bands of growth
    back = ramp(tone, [0.15, 0.5, 0.85], [(130, 70, 55), (156, 88, 69), (184, 119, 95)])
    furrow = ramp(tone, [0.15, 0.85], [(92, 52, 44), (116, 70, 58)])
    colour = mix(furrow, back, crest)
    colour = mix(colour, back, 0.6 * step(0.30, 0.10, t))
    zigzag = t * 6.2 + 0.30 * np.abs(((q / 2) % 1) * 2 - 1) + 0.55 * noise(rib * 0.71, 3.3, 8)
    where = np.abs(zigzag % 1 - 0.5)
    pale = step(0.31, 0.40, where) * step(0.30, 0.55, noise(rib * 0.9, np.floor(zigzag + 0.5) * 1.7, 9)) * step(0.24, 0.36, t)
    colour = mix(colour, (234, 200, 174), pale * (0.18 + 0.62 * crest))
    dark = step(0.20, 0.10, where) * step(0.35, 0.6, noise(rib * 1.3, np.floor(zigzag) * 1.9, 10)) * step(0.3, 0.45, t)
    colour = mix(colour, (98, 44, 42), 0.45 * dark)
    colour = mix(colour, (198, 142, 128), 0.65 * step(0.34, 0.10, t))        # the oldest part
    for ring, strength in ((0.47, 0.10), (0.66, 0.13), (0.80, 0.10), (0.91, 0.12)):
        colour = shaded(colour, -strength * step(0.016, 0.004, np.abs(t - ring - 0.006 * np.cos(2 * np.pi * q))))
    colour = mix(colour, (226, 178, 146), 0.55 * step(0.965, 0.99, t))
    return shaded(colour, 0.07 * GRAIN)


def paint_lower(attrs):
    """Cream, the ribs with reddish marks in belts, white at the beak."""
    x, z = attrs[..., 0], attrs[..., 1]
    angle, way = polar(x, z)
    t = np.interp(way, DOME_WAY, DOME_T)
    q = angle / PITCH + 0.5
    rib, crest = np.rint(q), step(0.15, 0.6, wave(q))
    smooth = step(7.0, 7.3, np.abs(angle / PITCH))
    crest = crest * (1 - smooth) + 0.7 * smooth
    colour = mix(np.full((HEIGHT, WIDTH, 3), (236, 188, 164.0)), (255, 228, 202), np.maximum(crest, 0.7 * step(0.30, 0.12, t)))
    colour = mix(colour, (242, 212, 152), 0.35 * noise(t * 6, angle / 20, 12))
    belt = np.maximum(step(0.13, 0.04, np.abs(t - 0.50)) * 0.75, step(0.07, 0.03, np.abs(t - 0.80)) * 0.6)
    patch = belt * (0.35 + 0.65 * noise(rib * 0.8, t * 7, 13))
    colour = mix(colour, (204, 104, 84), patch * (0.45 + 0.30 * crest))
    marks = step(0.60, 0.72, noise(rib * 1.7, t * 13, 14)) * step(0.55, 0.65, t) * crest
    colour = mix(colour, (170, 88, 72), 0.35 * marks)
    for ring in (0.38, 0.62, 0.74, 0.88, 0.95):
        colour = shaded(colour, -0.09 * step(0.016, 0.004, np.abs(t - ring)))
    return shaded(colour, 0.05 * GRAIN)


def paint_ear(attrs, upper):
    """Fine lines from the beak, crossed by lines of growth; a dark seam towards the shell."""
    x, z = np.abs(attrs[..., 0]), -attrs[..., 1]
    fan = np.degrees(np.arctan2(z, x))
    colour = np.full((HEIGHT, WIDTH, 3), (170, 112, 90.0) if upper else (232, 212, 184.0))
    colour = shaded(colour, 0.10 * np.cos(fan * 2 * np.pi / 9) - 0.10 * (np.abs((x * 9) % 1 - 0.5) < 0.16))
    colour = mix(colour, (112, 58, 48) if upper else (190, 150, 128), 0.55 * step(24, 32, fan))
    colour = mix(colour, (222, 176, 150) if upper else (244, 232, 210), 0.6 * step(0.44, 0.47, x))
    return shaded(colour, 0.06 * GRAIN)


def paint_valve(attrs, upper):
    x, z = attrs[..., 0], attrs[..., 1]
    ear = polar(x, z)[0]
    return np.where((np.abs(ear) > MARGIN)[..., None], paint_ear(attrs, upper), paint_upper(attrs) if upper else paint_lower(attrs))


def eyes(u, spacing=6, seed=20):
    """Whether a column of the strips holds an eye. They stand a little unevenly."""
    cell = np.floor(u / spacing)
    return np.floor(u - cell * spacing) == 1 + np.floor(cell_random(cell, 0, seed) * (spacing - 2))


def paint_curtain(attrs, upper):
    """Marbled brown and cream, tan where the tentacles sit, there with the eyes; a paler hem with small warts."""
    u, v = attrs[..., 0], attrs[..., 1]
    seed = 30 if upper else 40
    cloud = 0.65 * noise(u / 5.5, v / 3.5, seed) + 0.35 * noise(u / 2.2, v / 2.0, seed + 1)
    colour = ramp(cloud, [0.25, 0.45, 0.60, 0.78], [(104, 74, 54), (150, 114, 84), (204, 178, 142), (232, 214, 180)])
    colour = mix(colour, (204, 146, 92), 0.75 * step(3.2, 1.6, v))
    colour = mix(colour, (236, 218, 184), 0.8 * step(CURTAIN_ROWS - 2.1, CURTAIN_ROWS - 1.4, v) * (np.floor(u) % 3 > 0))
    row = np.floor(v)
    seen = eyes(u, seed=seed)
    around = eyes(u - 1, seed=seed) | eyes(u + 1, seed=seed)
    colour = mix(colour, (70, 52, 48), 0.55 * (around & (row == 2) | seen & ((row == 1) | (row == 3))))
    colour[seen & (row == 2)] = (92, 176, 232)
    return shaded(colour, 0.05 * GRAIN)


def paint_fringe(attrs, upper):
    """The tentacles cut out: a dense row of short ones, between them longer ones that taper and bend."""
    u, v = attrs[..., 0], attrs[..., 1]
    seed = 60 if upper else 70
    column, row = np.floor(u), np.floor(v)
    alpha = row < 1 + np.floor(4.4 * cell_random(column, 1, seed))
    colour = mix(np.full((HEIGHT, WIDTH, 3), (212, 156, 100.0)), (240, 218, 178), step(0, 4, v))
    colour = shaded(colour, 0.16 * (cell_random(column, 2, seed) - 0.5))
    for k in range(64):
        foot = 3 + 4 * k + np.floor(2.5 * cell_random(k, 3, seed))
        reach = 6 + 6.5 * cell_random(k, 4, seed) ** 1.3
        bend = (cell_random(k, 5, seed) - 0.5) * 5
        middle = foot + 0.5 + bend * (np.minimum(v, reach) / FRINGE_ROWS) ** 1.6
        wide = np.where(v < 0.55 * reach, 1.0, 0.5)
        tentacle = (np.abs(u - middle) <= wide) & (v < reach)
        alpha = alpha | tentacle
        colour = mix(colour, (240, 220, 184), 0.6 * tentacle * step(0, 0.7 * FRINGE_ROWS, v))
        streak = (np.floor(u) == np.floor(middle)) & (v > 1.5) & (v < 0.5 * reach) & (k % 2 == 0)
        colour = mix(colour, (150, 108, 76), 0.45 * streak)
    return colour, alpha


def paint_lining(attrs, upper):
    """What shows between the curtains: the mantle in the shade, the gills round the muscle and before it the roe."""
    x, z = attrs[..., 0], attrs[..., 1] - 0.13
    away, turn = np.hypot(x, z), np.degrees(np.arctan2(x, -z))
    colour = mix(np.full((HEIGHT, WIDTH, 3), (150, 116, 92.0)), (116, 82, 62), step(0.55, 0.80, away))
    gills = step(0.30, 0.34, away) * step(0.60, 0.54, away)
    colour = mix(colour, shaded(np.full((HEIGHT, WIDTH, 3), (186, 124, 90.0)), 0.12 * np.cos(np.radians(turn * 30))), gills)
    if not upper:
        roe = step(0.13, 0.09, np.abs(np.hypot(x + 0.05, z + 0.05) - 0.30)) * step(-120, -100, turn) * step(60, 40, turn)
        colour = mix(colour, ramp(turn, [-40, 10], [(216, 104, 56), (228, 204, 170)]), roe)
    colour = mix(colour, (226, 208, 180), step(0.22, 0.18, away))
    return shaded(colour, 0.06 * GRAIN)


def paint(model):
    faces = model.faces()
    colour, painted, clear = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool), np.zeros((HEIGHT, WIDTH), bool)
    for name, upper in (("upper", True), ("lower", False)):
        painters = {name: lambda a: paint_valve(a, upper),
                    f"curtain_{name}": lambda a: paint_curtain(a, upper), f"lining_{name}": lambda a: paint_lining(a, upper)}
        for island, painter in painters.items():
            mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
            colour[mask] = painter(attrs)[mask]
            painted |= mask
    colour, painted = paintkit.bleed(colour, painted, 1)
    for name, upper in (("upper", True), ("lower", False)):
        mask, attrs = paintkit.bake(faces, f"fringe_{name}", WIDTH, HEIGHT)
        tint, solid = paint_fringe(attrs, upper)
        colour[mask] = tint[mask]
        painted = np.where(mask, solid, painted)
    return colour, painted


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def gape(clip, model, angle, pulled, sway=0.0, cycles=1):
    """Opens the shell to angle(phase) degrees. Curtains and tentacles flatten against their valve as it closes, so that nothing
    comes through the other one, and pulled(phase) from 0 to 1 draws the tentacles in."""
    slope = np.tan(np.radians(OPEN))

    def flat(p, least):
        return least + (1 - least) * min(angle(p) / OPEN, 1)

    def flattened(upper, high, wide=1.0):
        """Scale, tilt in degrees and shift about the hinge. The upper valve is modelled open: what less height does to its
        slope is turned back."""
        tilt = OPEN - np.degrees(np.arctan(high * slope)) if upper else 0.0
        longer = 1 / (np.cos(np.radians(OPEN)) * np.hypot(1, high * slope)) if upper else 1.0
        return np.array([wide, wide * high, wide * longer]), tilt, np.array([0, (1 - high) * (SEAT_UPPER if upper else SEAT_LOWER), 0])

    clip.rotate("valve_upper", lambda p: (OPEN - angle(p), 0, 0))
    for valve in ("upper", "lower"):
        def curtain(p, up=valve == "upper"):
            return flattened(up, flat(p, 0.12) + 0.25 * max(angle(p) / OPEN - 1, 0))

        clip.track(f"mantle_{valve}", "scale", lambda p, c=curtain: c(p)[0])
        clip.track(f"mantle_{valve}", "position", lambda p, c=curtain: c(p)[2])
        if valve == "upper":
            clip.rotate(f"mantle_{valve}", lambda p, c=curtain: (-c(p)[1], 0, 0))
        for i, piece in enumerate(("left", "front", "right")):
            bone = f"tentacles_{valve}_{piece}"
            lag = 70 * i + (0 if valve == "upper" else 130)
            swing = (1, 0.35, 0) if piece == "front" else (0.4, 0.35, 1)

            def fringe(p, up=valve == "upper"):
                return flattened(up, flat(p, 0.08), 1 - 0.13 * pulled(p))

            def shift(p, f=fringe, away=np.subtract(model.bones[bone].pivot, HINGE)):
                """The bone turns about its own middle, but shrinks towards the hinge."""
                scale, tilt, down = f(p)
                c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
                x, y, z = scale * away
                return (np.array([x, c * y - s * z, s * y + c * z]) - away + down) * (-1, 1, 1)  # the file mirrors x

            clip.track(bone, "scale", lambda p, f=fringe: f(p)[0])
            clip.track(bone, "position", shift)
            clip.rotate(bone, lambda p, f=fringe, g=lag, w=swing: (w[0] * sway * sine(p, cycles, g + 60 * w[2]) - f(p)[1], w[1] * sway * sine(p, cycles, g + 90), w[2] * sway * sine(p, cycles, g)))


def clap(phase, shut=0.36):
    """1 open, 0 shut: snaps shut in the first part of a beat and opens again by its spring, more slowly."""
    phase %= 1
    return 0.5 + 0.5 * np.cos(np.pi * phase / shut) if phase < shut else 0.5 - 0.5 * np.cos(np.pi * (phase - shut) / (1 - shut))


def swimming(clip, model, beats, widest, nose, rock):
    """Beats with the nose a little up; every clap pushes the shell up and tips it, and it sinks while it opens."""
    gape(clip, model, lambda p: 1.5 + (widest - 1.5) * clap(p * beats), lambda p: 1 - 0.35 * clap(p * beats))
    clip.rotate("body", lambda p: (-nose + rock * sine(p, beats, 70), 0, 0))
    clip.track("body", "position", lambda p: (0, 0.22 - 0.05 * sine(p, beats, 200), 0))


def animations(model):
    idle = animkit.Clip(8.0, 96)
    dip = lambda p, at, wide: max(0.0, np.cos(np.pi * np.clip((p - at) / wide, -0.5, 0.5))) ** 2
    twitch = lambda p: dip(p, 0.62, 0.13) + 0.35 * dip(p, 0.72, 0.12)
    gape(idle, model, lambda p: OPEN + 0.6 * sine(p, 1) - 7.0 * twitch(p), lambda p: 0.8 * min(twitch(p), 1), sway=5.0, cycles=2)

    swim = animkit.Clip(1.0, 48)
    swimming(swim, model, 2, 22, 11, 5)
    dart = animkit.Clip(0.44, 36)
    swimming(dart, model, 2, 31, 14, 6)

    flop = animkit.Clip(1.6, 64)
    keys = ([0, 0.08, 0.30, 0.62, 0.70, 0.78, 1.0], [8, 0.5, 0.5, 6, 6, 3.5, 8])
    gape(flop, model, lambda p: np.interp(p, *keys), lambda p: 1.0)
    flop.rotate("body", lambda p: (2.5 * dip(p, 0.11, 0.14), 0, 0))
    return {"idle": idle, "swim": swim, "dart": dart, "flop": flop}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    scallop = build()
    print(f"{len(scallop.faces())} faces, {scallop.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", scallop.json(bounds=(0.3, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(scallop))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(scallop) if args.layout else paint(scallop)))
    clash = int((paintkit.coverage(scallop.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
