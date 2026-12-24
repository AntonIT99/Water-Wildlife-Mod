"""Antarctic krill (Euphausia superba): model, texture and animations.

    python tools/species/antarctic_krill.py            writes the three asset files
    python tools/species/antarctic_krill.py --layout   writes a texture that shows the layout instead

A grown one, 5 cm from the front of the eye to the end of the tail fan at real size, 16 units to the block, so 0.8 units.
It never stands: the tips of its swimmerets hang down to y = 0.

All measures below are shares of this length: x to the side, y up, and s from the front of the eye backwards, so that the
feelers lie at s < 0; `place` turns them into units of the model. The animal is nearly as clear as glass, which a texture that
is cut out cannot show: a pale tone, through which the green stomach shows, stands for it.

The six pairs of feeding legs are drawn on one bowed sheet on either side: together they make the basket that a krill
filters the water with, and the texture leaves the gaps between them open.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "antarctic_krill"
WIDTH, HEIGHT = 256, 128
SIZE = 0.8
DENSITY = 200           # texels to the length of the animal
TEXEL = 1 / DENSITY
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.026, 0.213, 0.160, 0.021), (0.078, 0.228, 0.140, 0.037), (0.145, 0.238, 0.126, 0.049), (0.240, 0.239, 0.117, 0.054), (0.335, 0.232, 0.111, 0.051)]
TAIL_1 = [(0.330, 0.227, 0.111, 0.0475), (0.420, 0.231, 0.106, 0.0505), (0.503, 0.230, 0.106, 0.049)]
TAIL_2 = [(0.498, 0.226, 0.110, 0.0460), (0.585, 0.226, 0.109, 0.0455), (0.670, 0.218, 0.114, 0.0400), (0.756, 0.202, 0.121, 0.0320), (0.842, 0.177, 0.131, 0.0190)]
PIVOTS = {"body": (0, 0.170, 0.330), "tail_1": (0, 0.175, 0.335), "tail_2": (0, 0.172, 0.500), "tail_fan": (0, 0.154, 0.836)}
FLANK = 0.170   # the height that lies on a level line of the texture
CORNERS = {"body": (-2, 24), "belly": (-2, 54)}
SEGMENTS = (0.332, 0.418, 0.501, 0.585, 0.670, 0.756, 0.842)     # where the rings of the abdomen begin, and where the last one ends


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.70 * half, top - 0.13 * high, s), (half, top - 0.56 * high, s), (0.80 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = FLANK - points[2, 1] + arc - arc[2]
    return [(CORNERS["body"][0] + s * DENSITY, CORNERS["body"][1] + a * DENSITY) for (_, _, s), a in zip(points, v)], arc / arc[-1]


def add_skin(mesh, stations, far=False):
    rings = [ring(*station) for station in stations]
    for r0, r1 in zip(rings, rings[1:]):
        (uv0, q0), (uv1, q1) = lay(r0), lay(r1)
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[3][1:]), place(0, *r1[3][1:])], axis=0)
        for k, m in ((0, 1), (1, 2), (2, 3)):
            for side in (1, -1):
                mesh.add([place(*p) * (side, 1, 1) for p in (r0[k], r1[k], r1[m], r0[m])], [uv0[k], uv1[k], uv1[m], uv0[m]], inside=middle, island="body",
                         attrs=[(r0[k][2], q0[k]), (r1[k][2], q1[k]), (r1[m][2], q1[m]), (r0[m][2], q0[m])], mirrored=far or side < 0)
        (x0, y0, s0), (x1, y1, s1) = r0[3], r1[3]
        flat = [(x0, s0), (x1, s1), (-x1, s1), (-x0, s0)]
        mesh.add([place(x, y, s) for (x, s), y in zip(flat, (y0, y1, y1, y0))], [(CORNERS["belly"][0] + s * DENSITY, CORNERS["belly"][1] + x * DENSITY) for x, s in flat],
                 inside=middle, island="belly", attrs=flat, mirrored=far)


def add_front(mesh):
    """Closes the head below the stem of the feelers."""
    _, a, b, c = ring(*HEAD[0])
    u, v = CORNERS["belly"][0] + 0.06 * DENSITY, CORNERS["belly"][1]
    mesh.add([place(*p) for p in (a, c, (-c[0], *c[1:]), (-a[0], *a[1:]))], [(u + 8, v + 3), (u, v + 3), (u, v - 3), (u + 8, v - 3)], outward=(0, 0, -1), island="belly", mirrored=True)


def add_collar(mesh, station, pivot, reach, sink):
    """The front of a tail piece, which stays hidden inside the piece before it until the tail is snapped under the body."""
    back = ring(*station)
    front = [(0.90 * x, y - sink, s - reach) for x, y, s in back]
    uv_back = lay(back)[0]
    uv_front = [(u - reach * DENSITY, v) for u, v in uv_back]
    for k in (0, 1):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[k], back[k], back[k + 1], front[k + 1])], [uv_front[k], uv_back[k], uv_back[k + 1], uv_front[k + 1]],
                     inside=place(*pivot), island="body", mirrored=True)


# ---------------------------------------------------------------------------------------------
# The stem in front of the eyes that carries the feelers: two rows of three joints, side by side.

STEM = [(0.050, 0.207, 0.170, 0.025), (-0.030, 0.216, 0.176, 0.021), (-0.095, 0.212, 0.187, 0.015)]
STEM_CORNER = (172, 2)      # top, flank and underside below one another, each with its own rows


def add_stem(mesh, far=False):
    stations = STEM if not far else STEM[::2]
    x, y = STEM_CORNER
    for (s0, t0, b0, h0), (s1, t1, b1, h1) in zip(stations, stations[1:]):
        u0, u1 = x + (s0 + 0.095) * DENSITY, x + (s1 + 0.095) * DENSITY
        middle = place(0, (t0 + b0) / 2, (s0 + s1) / 2)
        for side in (1, -1):
            mesh.add([place(side * h, v, s) for h, v, s in ((0.9 * h0, t0 - 0.006, s0), (0.9 * h1, t1 - 0.005, s1), (h1, b1, s1), (h0, b0, s0))],
                     [(u0, y + 8), (u1, y + 8), (u1, y + 14), (u0, y + 14)], inside=middle, island="stem", attrs=[(s0, 1), (s1, 1), (s1, 2), (s0, 2)], mirrored=far or side < 0)
            mesh.add([place(side * h, v, s) for h, v, s in ((0, t0, s0), (0, t1, s1), (0.9 * h1, t1 - 0.005, s1), (0.9 * h0, t0 - 0.006, s0))],
                     [(u0, y), (u1, y), (u1, y + 5), (u0, y + 5)], outward=(0, 1, 0), island="stem_top", attrs=[(s0, 0), (s1, 0), (s1, 1), (s0, 1)], mirrored=far or side < 0)
        if not far:
            mesh.add([place(h, v, s) for h, v, s in ((h0, b0, s0), (h1, b1, s1), (-h1, b1, s1), (-h0, b0, s0))],
                     [(u0, y + 9), (u1, y + 9), (u1, y + 14), (u0, y + 14)], outward=(0, -1, 0), island="stem", mirrored=True)
    s, t, b, h = STEM[-1]
    mesh.add([place(0.9 * h, t - 0.005, s), place(-0.9 * h, t - 0.005, s), place(-h, b, s), place(h, b, s)], [(x, y + 9), (x + 3, y + 9), (x + 3, y + 13), (x, y + 13)],
             outward=(0, 0, -1), island="stem", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Flat parts, cut out of their sheet by the texture; `SHEETS` says where the picture lies and which values it begins with.

#                corner      first values shown there
SHEETS = {"scale": ((206, 2), (0, 0.015)), "stalk": ((172, 40), (0, 0.018)), "blades": ((184, 40), (0, 0.028)),
          "uropod_0": ((204, 40), (0, 0.016)), "uropod_1": ((204, 50), (0, 0.016)), "telson": ((204, 60), (0, 0.0)),
          "basket": ((2, 72), (-0.100, 0.165)), "gills": ((96, 72), (0.155, 0.135))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across. Returns the middle of its end."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored)
    return foot + length * along


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (172, 18, 2), "antennule_0": (172, 24, 2), "antennule_1": (172, 30, 2)}  # corner, rows


def add_thread(mesh, name, points, widths, lean, mirrored):
    """A strip along points. It stands nearly on edge and leans by some degrees, so that it shows from all sides and still a
    little from above."""
    points = [np.array(p, float) for p in points]
    x, y, rows = THREADS[name]
    at, edges = [0.0], []
    for a, b in zip(points, points[1:]):
        at.append(at[-1] + np.linalg.norm(b - a))
    for i, (p, width) in enumerate(zip(points, widths)):
        along = unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
        across = about(along, lean) @ unit(np.array([0, 1.0, 0]) - along * along[1])
        edges.append((p + 0.5 * width * across, p - 0.5 * width * across))
    for i in range(len(points) - 1):
        flat = [(at[i], 0), (at[i + 1], 0), (at[i + 1], 1), (at[i], 1)]
        mesh.add([place(*p) for p in (edges[i][0], edges[i + 1][0], edges[i + 1][1], edges[i][1])], [(x + a * DENSITY, y + b * rows) for a, b in flat],
                 outward=(0, 1, 0), island=name, attrs=flat, mirrored=mirrored)


ANTENNA = [(0.018, 0.182, -0.045), (0.070, 0.168, -0.150), (0.150, 0.128, -0.235), (0.225, 0.060, -0.270)]
ANTENNULES = [[(0.010, 0.208, -0.088), (0.052, 0.246, -0.220), (0.110, 0.312, -0.355)], [(0.012, 0.198, -0.088), (0.050, 0.202, -0.235), (0.088, 0.186, -0.390)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


# ---------------------------------------------------------------------------------------------
# Eyes: large black balls on short stalks, which stand out from the narrow head on either side.

EYE, EYE_AXIS, EYE_SIZE = np.array([0.043, 0.208, 0.0245]), unit((1.0, 0.16, -0.22)), 0.0255
EYE_CORNER = (236, 2)


def add_eye(mesh, side, far=False):
    a = unit(np.cross(EYE_AXIS, (0, 1, 0)))
    b = np.cross(a, EYE_AXIS)
    turns = np.radians(np.arange(8) * 45 + 22.5 if not far else np.arange(4) * 90 + 45)

    def circle(along, radius):
        return [place(*((EYE + along * EYE_AXIS + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.020, 0.013), circle(0.0, EYE_SIZE), circle(0.019, 0.0145)] if not far else [circle(-0.014, 0.024), circle(0.014, 0.025)]
    x, y = EYE_CORNER
    rows = (0, 5, 9) if not far else (2, 9)
    for (r0, v0), (r1, v1) in zip(zip(rings, rows), zip(rings[1:], rows[1:])):
        for i in range(len(turns)):
            j = (i + 1) % len(turns)
            mesh.add([r0[i], r0[j], r1[j], r1[i]], [(x, y + v0), (x + 6, y + v0), (x + 6, y + v1), (x, y + v1)], inside=middle, island="eye", mirrored=True)
    for low, corners in ((10, (0, 1, 2, 3)), (14, (0, 3, 4, 7)), (10, (4, 5, 6, 7))) if not far else ((14, (0, 1, 2, 3)),):
        mesh.add([rings[-1][k] for k in corners], [(x, y + 9), (x + 6, y + 9), (x + 6, y + low), (x, y + low)], outward=EYE_AXIS * (side, 1, 1), island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# The basket. Rows go from the first leg to the last, columns from the hip over the knee to the tip: x, y, s.

BASKET = np.array([[(0.026, 0.156, 0.082), (0.043, 0.156, 0.010), (0.036, 0.143, -0.060), (0.017, 0.092, -0.082)],
                   [(0.030, 0.140, 0.155), (0.050, 0.127, 0.055), (0.041, 0.112, -0.050), (0.013, 0.052, -0.058)],
                   [(0.033, 0.124, 0.225), (0.050, 0.100, 0.115), (0.040, 0.084, -0.010), (0.012, 0.030, -0.005)],
                   [(0.034, 0.112, 0.300), (0.045, 0.082, 0.185), (0.034, 0.062, 0.060), (0.013, 0.022, 0.065)]])
BASKET_PIVOT = (0.030, 0.140, 0.190)
FEEDING_LEGS = 6


def basket_line(row):
    """The line of joints at a row between or beyond those of the table."""
    k = int(np.clip(np.floor(row), 0, len(BASKET) - 2))
    return BASKET[k] + (row - k) * (BASKET[k + 1] - BASKET[k])


def add_basket(mesh, side, far=False):
    rows, columns = ((-0.12, 1, 2, 3.12), (0, 1, 2, 3)) if not far else ((-0.12, 3.12), (0, 2, 3))
    lines = [basket_line(row) for row in rows]
    for a, b in zip(lines, lines[1:]):
        for j, k in zip(columns, columns[1:]):
            corners = [a[j], a[k], b[k], b[j]]
            if k == 3:      # room below the tips for their hairs
                corners[1], corners[2] = corners[1] + 0.12 * (a[3] - a[2]), corners[2] + 0.12 * (b[3] - b[2])
            mesh.add([place(*p) * (side, 1, 1) for p in corners], [spot("basket", s, y) for _, y, s in corners], outward=(0, 1, 0), island="basket",
                     attrs=[(s, y) for _, y, s in corners], mirrored=far or side < 0)


GILLS = [((0.036, 0.130, 0.170), (0.043, 0.080, 0.180)), ((0.046, 0.128, 0.270), (0.057, 0.058, 0.275)), ((0.042, 0.124, 0.372), (0.046, 0.070, 0.362))]


def add_gills(mesh, side, far=False):
    """The feathery gills at the hips, which no carapace covers in krill."""
    lines = GILLS if not far else GILLS[::2]
    for (a, b), (c, d) in zip(lines, lines[1:]):
        corners = [a, c, d, b]
        mesh.add([place(*p) * (side, 1, 1) for p in corners], [spot("gills", s, y) for _, y, s in corners], outward=(0, 1, 0), island="gills",
                 attrs=[(s, y) for _, y, s in corners], mirrored=far or side < 0)


#            bone      s      y of the hip, x
PLEOPODS = {1: ("tail_1", 0.392, 0.116, 0.030), 2: ("tail_1", 0.476, 0.116, 0.030), 3: ("tail_2", 0.560, 0.118, 0.028), 4: ("tail_2", 0.644, 0.121, 0.025), 5: ("tail_2", 0.728, 0.127, 0.020)}


def add_pleopod(mesh, number, side, far=False):
    """A stout stalk that leans forwards, and two feathery blades. They are oars, so their broad side looks to the front too."""
    _, s, y, x = PLEOPODS[number]
    small = 1.0 if number < 5 else 0.86
    across = (side * 0.55, 0, 1.0)
    if far:
        # one sheet for stalk and blades, with the picture of the blades drawn out over it
        corners = [np.array(p) for p in ((x, y, s - 0.008), (x + 0.020, y - 0.106, s - 0.006))]
        corners = [corners[0] - 0.012 * unit((0.55, 0, 1.0)), corners[0] + 0.012 * unit((0.55, 0, 1.0)), corners[1] + 0.022 * unit((0.55, 0, 1.0)), corners[1] - 0.022 * unit((0.55, 0, 1.0))]
        mesh.add([place(*p) * (side, 1, 1) for p in corners], [spot("blades", p, q) for p, q in ((0.004, -0.006), (0.004, 0.006), (0.070, 0.022), (0.070, -0.022))],
                 outward=(0, 1, 0), island="blades", mirrored=True)
        return
    knee = add_leaf(mesh, "stalk", (side * x, y, s), (side * 0.12, -1.0, -0.42), across, 0.046 * small, -0.0150, 0.0150, side < 0 or number > 1)
    add_leaf(mesh, "blades", knee + (0, 0.003, 0), (side * 0.24, -1.0, 0.20), across, 0.077 * small, -0.024, 0.024, side < 0 or number > 1)


def add_tail_fan(mesh, far=False):
    for side in (1, -1):  # telson: a long, narrow and pointed roof over the blades
        corners = [(0.832, 0.0, 0.1785), (0.990, 0.0, 0.114), (0.990, 0.003, 0.111), (0.832, 0.0145, 0.160)]
        if not far:
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.832, -x * 1.6) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s - 0.832, x) for s, x, _ in corners], mirrored=side < 0)
        for number, (turn, drop) in enumerate(((0.075, 0.0), (0.190, -0.007))):
            add_leaf(mesh, f"uropod_{number}", (side * 0.006, 0.153 + drop, 0.830), (side * turn, -0.30, 1.0), (side * 1.0, -0.62, 0), 0.170 if number else 0.176, -0.015, 0.015, far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", place(*PIVOTS["body"]))
    tail_1 = model.bone("tail_1", "body", place(*PIVOTS["tail_1"]))
    tail_2 = model.bone("tail_2", "tail_1", place(*PIVOTS["tail_2"]))
    fan = model.bone("tail_fan", "tail_2", place(*PIVOTS["tail_fan"]))
    for name in ("body", "tail_1", "tail_2", "tail_fan"):
        model.far[name] = Mesh()
    add_skin(body, HEAD)
    add_front(body)
    add_front(model.far["body"])
    add_skin(tail_1, TAIL_1)
    add_skin(tail_2, TAIL_2)
    add_collar(tail_1, TAIL_1[0], PIVOTS["tail_1"], 0.030, 0.012)
    add_collar(tail_2, TAIL_2[0], PIVOTS["tail_2"], 0.034, 0.014)
    add_tail_fan(fan)
    add_skin(model.far["body"], [HEAD[0], HEAD[2], HEAD[4]], far=True)
    add_skin(model.far["tail_1"], [TAIL_1[0], TAIL_1[2]], far=True)
    add_skin(model.far["tail_2"], [TAIL_2[0], TAIL_2[2], TAIL_2[4]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_stem(mesh, far)
        for _, side in SIDES:
            add_eye(mesh, side, far)
            add_gills(mesh, side, far)
            if not far:
                add_leaf(mesh, "scale", (side * 0.017, 0.180, 0.024), (side * 0.10, -0.05, -1.0), (side * 0.6, -1.0, 0), 0.105, -0.012, 0.013, side < 0)
    for word, side in SIDES:
        lean = side * 20
        path = flipped(ANTENNA, side)
        add_thread(model.bone(f"antenna_{word}", "body", place(*path[0])), "antenna", path, (0.0090, 0.0085, 0.0075, 0.0055), lean, side < 0)
        far = model.far[f"antenna_{word}"] = Mesh()
        add_thread(far, "antenna", [path[0], path[2], path[3]], (0.012, 0.012, 0.010), lean, True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[0], side)[0]))
        far = model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            points = flipped(points, side)
            add_thread(small, f"antennule_{i}", points, (0.0090, 0.0080, 0.0055), lean, side < 0)
            add_thread(far, f"antennule_{i}", [points[0], points[-1]], (0.013, 0.010), lean, True)
        add_basket(model.bone(f"legs_{word}", "body", place(*flipped([BASKET_PIVOT], side)[0])), side)
        model.far[f"legs_{word}"] = Mesh()
        add_basket(model.far[f"legs_{word}"], side, far=True)
    for number, (parent, s, y, _) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        far = model.far[f"pleopods_{number}"] = Mesh()
        for _, side in SIDES:
            add_pleopod(mesh, number, side)
            add_pleopod(far, number, side, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

GLASS, MILK, RED, DEEP = (232, 216, 207), (246, 236, 230), (222, 112, 80), (188, 66, 50)
GIRTH = 0.150       # from the middle of the back to the lower edge, on average


def paint_body(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    cloud, fine = noise(s * 30, q * 6, 3), noise(s * 75, q * 13, 5)
    colour = ramp(q + 0.10 * (cloud - 0.5), [0.0, 0.25, 0.60, 1.0], [(228, 194, 178), (228, 206, 194), GLASS, MILK])
    # the stomach, green from algae, and the brownish digestive gland around it
    axis = np.interp(s, (0.09, 0.17, 0.29), (0.20, 0.24, 0.52))
    away = np.hypot(np.where(s < 0.17, (s - 0.17) / 0.080, (s - 0.17) / 0.125), (q - axis) * GIRTH / 0.044) + 0.25 * (fine - 0.5)
    gut = step(1.25, 0.85, away)
    colour = mix(colour, (190, 180, 122), 0.75 * gut)
    colour = mix(colour, (138, 148, 74), 0.85 * step(0.98, 0.55, away))
    # red at the mouth, and along the hips
    colour = mix(colour, (206, 86, 70), 0.50 * step(0.030, 0.006, np.hypot((s - 0.090) * 0.6, (q - 0.86) * GIRTH + 0.25 * (s - 0.090))))
    colour = mix(colour, (222, 122, 100), 0.55 * step(0.74, 0.95, q + 0.12 * (fine - 0.5)) * (s > 0.08) * (s < 0.335))
    # the abdomen: each ring red on the back, clear at its front edge and dotted down the flank
    for i, (a, b) in enumerate(zip(SEGMENTS, SEGMENTS[1:])):
        within = (s >= a) & (s < b)
        share = (s - a) / (b - a)
        low = np.interp(share, (0, 0.25, 0.8, 1), (0.20, 0.40, 0.50, 0.44)) + (0.10 if i > 3 else 0) - 0.10 * (i == 0)
        back = step(low + 0.16, low - 0.10, q + 0.26 * (fine - 0.5)) * step(0.02, 0.22, share)
        colour = mix(colour, RED, within * 0.70 * back)
        colour = mix(colour, MILK, within * 0.55 * step(0.20, 0.02, share))
        colour = mix(colour, (190, 104, 84), within * 0.55 * step(0.90, 0.97, share + 0.02))     # the shadow under its hind edge
        corner = np.hypot((share - 0.86) * 0.085, (q - 0.93) * GIRTH)
        colour = mix(colour, DEEP, within * 0.50 * step(0.018, 0.006, corner) * (i < 5))
    colour = mix(colour, RED, 0.75 * step(0.815, 0.835, s))
    # over the carapace the red is thinner
    colour = mix(colour, RED, 0.60 * step(0.225, 0.275, s) * (s < 0.335) * (1 - 0.7 * gut) * step(0.52, 0.30, q + 0.5 * (cloud - 0.5)))
    colour = mix(colour, (206, 116, 90), 0.40 * step(0.275, 0.225, s) * (1 - 0.7 * gut) * step(0.16, 0.04, q))
    # hind edge of the carapace, and its groove behind the head
    colour = mix(colour, (184, 110, 92), 0.55 * step(1.3, 0.5, np.abs(s - (0.326 - 0.012 * q)) * DENSITY))
    groove, _ = polyline_distance(s, q * GIRTH, [(a, b * GIRTH) for a, b in ((0.092, 0.05), (0.098, 0.35), (0.090, 0.62))])
    colour = mix(colour, (196, 132, 112), 0.45 * step(1.3, 0.5, groove * DENSITY))
    # the red pigment cells, close together on the back
    dot = cell_random(np.floor(s * DENSITY), np.floor(q * GIRTH * DENSITY), 21) > np.interp(q, (0, 0.5, 1), (0.72, 0.80, 0.90))
    return mix(colour, DEEP, 0.34 * dot)


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), np.array(MILK, float)), GLASS, noise(x * 40, s * 40, 31))
    colour = mix(colour, (222, 130, 108), 0.6 * (s < 0.33) * step(0.008, 0.022, x))
    for at in SEGMENTS[:-1]:
        colour = mix(colour, (204, 146, 126), 0.55 * step(1.3, 0.5, np.abs(s - at) * DENSITY))
    for at in SEGMENTS[:4]:     # its lamps, one below each of the first four rings
        colour = mix(colour, (198, 40, 52), 0.9 * (np.hypot(x, s - at - 0.045) * DENSITY < 1.6))
    return colour


def paint_stem(attrs):
    s, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, (0, 1, 2), [(226, 170, 150), (230, 194, 180), (238, 218, 208)])
    for at in (-0.062, -0.034):
        colour = mix(colour, (190, 96, 78), 0.55 * step(1.2, 0.5, np.abs(s - at) * DENSITY))
    colour = mix(colour, (206, 100, 78), 0.55 * step(-0.080, -0.092, s))
    dot = cell_random(np.floor(s * DENSITY), np.floor(v * 6), 51) > 0.86
    return mix(colour, DEEP, 0.22 * dot)


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 3.2 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_scale(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (230, 200, 188.0)), (218, 160, 142), step(0.050, 0.0, p))
    return mix(colour, (214, 160, 146), 0.5 * step(1.1, 0.4, np.abs(q - 0.002) * DENSITY)), leaf(p, q - 0.001, 0.114, 0.0125, 1.7, 0.6)


def paint_uropod(attrs, outer):
    p, q = attrs[..., 0], attrs[..., 1]
    length = 0.168 if outer else 0.174
    colour = ramp(p + 0.010 * (noise(p * 60, q * 200, 61) - 0.5), (0, 0.030, 0.070, length), [(206, 82, 58), (220, 134, 110), (236, 212, 202), (244, 234, 230)])
    colour = mix(colour, (206, 158, 146), 0.5 * step(1.1, 0.4, np.abs(q) * DENSITY) * (p < 0.15))
    return colour, leaf(p, q, length, 0.0140 if outer else 0.0120, 1.5, 0.5)


def paint_telson(attrs):
    p, x = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.035, 0.075, 0.16), [(210, 84, 58), (218, 122, 96), (234, 200, 188), (244, 234, 230)])
    return mix(colour, (200, 120, 100), 0.35 * step(0.0045, 0.002, x))


def leg_lines():
    return [basket_line(row)[:, [2, 1]] for row in np.linspace(0, 3, FEEDING_LEGS)]


def paint_basket(attrs):
    """Six jointed legs, each with its comb of long hairs, which reaches towards the next leg."""
    s, y = attrs[..., 0], attrs[..., 1]
    near, where, second = np.full(s.shape, np.inf), np.zeros(s.shape), np.full(s.shape, np.inf)
    for line in leg_lines():
        away, at = polyline_distance(s, y, line)
        closer = away < near
        second = np.where(closer, near, np.minimum(second, away))
        near, where = np.where(closer, away, near), np.where(closer, at, where)
    leg = near * DENSITY < np.interp(where, (0, 0.33, 0.67, 1), (1.35, 1.05, 0.90, 0.60))
    # hairs: along the first two joints only a fringe, at the ends of the legs a dense net that is frayed below
    fringe = (np.floor((s + 0.5 * y) * DENSITY) % 4 == 0) & (near * DENSITY < 2.2) & (where > 0.25)
    frayed = np.where(np.floor((s - 0.2 * y) * DENSITY) % 2 == 0, 0.93, 0.995)
    net = (where > 0.60) & (where < frayed) & (second * DENSITY < 7) & (near * DENSITY < 3.2)
    colour = ramp(where, (0, 0.14, 0.40, 0.70, 1), [(204, 74, 62), (222, 128, 108), (234, 184, 168), (226, 160, 142), (238, 206, 196)])
    colour = mix(colour, (242, 224, 216), 0.85 * ((fringe | net) & ~leg))
    colour = mix(colour, (206, 104, 84), 0.6 * leg * step(0.035, 0.015, np.abs(where - 0.667)))     # the knee
    return colour, leg | fringe | net


def paint_gills(attrs):
    s, y = attrs[..., 0], attrs[..., 1]
    low = np.interp(s, (0.160, 0.200, 0.275, 0.340, 0.372), (0.112, 0.086, 0.066, 0.078, 0.104))
    column = np.floor((s + 0.35 * y) * DENSITY)
    shape = y > low + 0.018 * cell_random(column, np.zeros_like(column), 71) * (1 + (column % 2))
    colour = ramp(y, (0.06, 0.09, 0.112, 0.13), [(246, 236, 230), (238, 214, 204), (226, 154, 134), (212, 104, 86)])
    colour = mix(colour, (214, 164, 150), 0.45 * (column % 3 == 0))
    for at in (0.205, 0.262, 0.318):    # the red lamp and pigment at the hips
        colour = mix(colour, (200, 56, 56), 0.75 * step(1.7, 0.7, np.hypot(s - at, y - 0.110) * DENSITY))
    return colour, shape


def paint_stalk(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (236, 210, 198.0)), (216, 128, 104), 0.7 * step(0.014, 0.0, p) + 0.55 * step(0.040, 0.047, p))
    return mix(colour, (208, 140, 122), 0.4 * step(0.004, 0.008, q)), np.abs(q) < np.interp(p, (0, 0.02, 0.046), (0.0150, 0.0140, 0.0100))


def paint_blades(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    outer = np.abs(q - np.interp(p, (0, 0.075), (0.003, 0.0135))) < 0.0095 * np.sqrt(np.clip(1 - ((p - 0.034) / 0.042) ** 2, 0, 1))
    inner = np.abs(q + np.interp(p, (0, 0.075), (0.003, 0.0125))) < 0.0085 * np.sqrt(np.clip(1 - ((p - 0.030) / 0.036) ** 2, 0, 1))
    colour = ramp(p, (0, 0.02, 0.075), [(224, 160, 140), (238, 208, 196), (246, 236, 230)])
    middle = np.minimum(np.abs(q - np.interp(p, (0, 0.075), (0.003, 0.0135))), np.abs(q + np.interp(p, (0, 0.075), (0.003, 0.0125))))
    return mix(colour, (214, 156, 140), 0.55 * step(1.0, 0.4, middle * DENSITY)), outer | inner


def paint_thread(attrs, tip):
    p = attrs[..., 0]
    colour = ramp(p, (0, 0.05, 0.16, tip), [(200, 84, 64), (214, 122, 100), (226, 168, 150), (232, 196, 184)])
    return colour * np.where(np.floor(p * DENSITY / 2) % 2 == 0, 1.04, 0.94)[..., None]


SOLID = {"body": paint_body, "belly": paint_belly, "stem": paint_stem, "stem_top": paint_stem, "telson": paint_telson,
         "antenna": lambda m: paint_thread(m, 0.35), "antennule_0": lambda m: paint_thread(m, 0.31), "antennule_1": lambda m: paint_thread(m, 0.31)}
CUT = {"scale": paint_scale, "uropod_0": lambda m: paint_uropod(m, False), "uropod_1": lambda m: paint_uropod(m, True), "basket": paint_basket,
       "gills": paint_gills, "stalk": paint_stalk, "blades": paint_blades}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 3, 6, 9, 14), [(150, 74, 56), (74, 36, 30), (44, 26, 26), (24, 18, 22), (28, 22, 26)])
    colour[y - 1:y + 15, x - 1:x + 7] = rows[[0, *range(14), 13]][:, None]
    colour[y + 11, x + 1:x + 3] = (112, 94, 94)  # a glint, so that the eye does not look like a hole
    alpha[y - 1:y + 15, x - 1:x + 7] = True
    for island, painter in (SOLID | CUT).items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask])
            fresh = shape
        else:
            part[mask] = painter(attrs[mask])
            part, shape = paintkit.bleed(part, mask, 1 if island in THREADS or island.startswith("stem") else 2)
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, the first at {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def bend(degrees):
    """What lies behind the pivot goes down, what lies before it goes up, and what hangs down swings forwards."""
    return about((1, 0, 0), degrees)


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0)       # how far tail_1, tail_2 and the fan are bent down, in degrees
        self.spread, self.lower = {}, 0     # by side: how far the basket is opened; how far it is lowered from the body
        self.antennae, self.antennules = {}, {}     # by side: matrices
        self.pleopods = [0] * 5     # how far each pair is swung forwards


def rotations(pose):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    for word, side in SIDES:
        result[f"legs_{word}"] = about((0, 0, side), pose.spread.get(side, 0)) @ bend(-pose.lower)
        result[f"antenna_{word}"] = pose.antennae.get(side, np.eye(3))
        result[f"antennules_{word}"] = pose.antennules.get(side, np.eye(3))
    for number, degrees in enumerate(pose.pleopods, 1):
        result[f"pleopods_{number}"] = bend(degrees)
    return result


def make_clip(length, steps, pose_at, root=((0, 0, 0), (0, 0, 0))):
    clip = animkit.Clip(length, steps)
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose)
        return cache[phase]
    clip.hold("root", "rotation", root[0])
    clip.hold("root", "position", [SIZE * v for v in root[1]])
    clip.track("body", "position", lambda phase: SIZE * at(phase)[0].shift * (-1, 1, 1))
    for bone in at(0.0)[1]:
        clip.rotate(bone, lambda phase, bone=bone: angles(at(phase)[1][bone]))
    return clip


def feel(side, back=0.0, lift=0.0):
    """Turns of a feeler: swept back along the flank, and up."""
    return about((0, -side, 0), back) @ bend(lift)


def beat(phase, cycles, reach, forward=0.0):
    """The swimmerets strike one pair after the other, the last one first, so that a wave runs forwards along the belly. A quick
    stroke back and a slower return."""
    swing = []
    for number in range(5):
        at = 2 * np.pi * (cycles * phase + 0.18 * number)
        swing.append(forward - reach * np.sin(at + 0.45 * np.sin(at)))
    return swing


def animations():
    sine = animkit.sine
    clips = {}

    def swimming(beats, reach, forward, tilt, height, tail, spread, lower, sweep, bob):
        """All that krill do is swim; what differs is how hard. `tail` and `sweep` are resting angles of abdomen and feelers."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, height + bob * sine(phase, 1), 0.4 * bob * sine(phase, 1, 90)])
            pose.turn = bend(tilt + 1.2 * sine(phase, 1, 60))
            pose.tail = tail[0] + 1.2 * sine(phase, 1, 90), tail[1] + 1.8 * sine(phase, 1, 125), tail[2] + 2.5 * sine(phase, 1, 160)
            pose.lower = lower + 1.0 * sine(phase, 1, 30)
            for _, side in SIDES:
                pose.spread[side] = spread + 1.5 * sine(phase, 1, 40 * side)
                pose.antennae[side] = feel(side, sweep + 3 * sine(phase, 1, 60 * side), 3 * sine(phase, 1, 90 + 50 * side))
                pose.antennules[side] = feel(side, 0.35 * sweep + 2 * sine(phase, 1, 70 * side), 3 * sine(phase, 1, 40 + 60 * side))
            pose.pleopods = beat(phase, beats, reach, forward)
            return pose
        return pose_at

    clips["idle"] = make_clip(2.5, 75, swimming(5, 20, 4, 17, 0.070, (0, -3, -2), 4, 2, 0, 0.012))
    clips["swim"] = make_clip(1.0, 64, swimming(4, 32, 2, 4, 0.010, (0, -3, -2), -4, -5, 22, 0.005))
    clips["dart"] = make_clip(0.6, 48, swimming(4, 40, -2, 1, 0.0, (0, -3, -3), -7, -8, 44, 0.004))
    clips["crawl"] = make_clip(1.6, 64, swimming(4, 26, 3, 6, 0.045, (0, -3, -2), -1, -2, 12, 0.006))

    def rest(phase):
        """Calm above the ground, the legs spread wide; twice in a while the basket closes to press the water out."""
        pose = swimming(6, 17, 4, 9, 0.065, (0, -3, -2), 0, 0, -4, 0.010)(phase)
        shut = max(bump(phase, 0.20, 0.38), bump(phase, 0.70, 0.88))
        for _, side in SIDES:
            pose.spread[side] = 21 - 22 * shut
        pose.lower = 9 - 9 * shut
        return pose
    clips["rest"] = make_clip(4.0, 96, rest)

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        """Tail first, so the root is turned round, as in the prawn."""
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.05 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 12 * curl)
        pose.tail = -4 + 40 * curl, -8 + 72 * curl, -4 + 44 * late
        pose.lower = -8 - 3 * curl
        for _, side in SIDES:
            pose.spread[side] = -6
            pose.antennae[side] = feel(side, -24 + 4 * late, 8 + 4 * late)
            pose.antennules[side] = feel(side, -8, -6 + 5 * late)
        pose.pleopods = [34 + 8 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    def flop(phase):
        """On its side, the right one below; now and then the tail snaps and throws the animal up a little."""
        pose = Pose()
        curl = max(bump(phase, 0.10, 0.24), bump(phase, 0.24, 0.38), 0.7 * bump(phase, 0.70, 0.84))
        hop = max(bump(phase, 0.12, 0.30), bump(phase, 0.26, 0.44), 0.7 * bump(phase, 0.72, 0.90))
        pose.shift = np.array([-0.045 * hop, 0, 0])
        pose.turn = bend(8 * curl)
        pose.tail = 5 + 28 * curl, 12 + 50 * curl, 5 + 34 * curl
        for _, side in SIDES:
            pose.spread[side] = (3 if side > 0 else -14) + 3 * sine(phase, 3, 60 * side)
            pose.antennae[side] = feel(side, -42 if side > 0 else 4, 5 * sine(phase, 1, 60 * side))
            pose.antennules[side] = feel(side, -20 if side > 0 else 2, 4 * sine(phase, 1, 90 * side))
        pose.pleopods = [6 + 16 * sine(phase, 4, -65 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.170, 0.075, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    krill = build()
    print(f"{len(krill.faces())} faces, {krill.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", krill.json(bounds=(0.2, 0.15, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(krill) if args.layout else paint(krill)))
    check_layout(krill)
