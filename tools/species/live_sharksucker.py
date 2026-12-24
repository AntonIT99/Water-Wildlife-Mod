"""Live sharksucker (Echeneis naucrates): model, texture and animations.

    python tools/species/live_sharksucker.py            writes the three asset files
    python tools/species/live_sharksucker.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the lower jaw to the
tips of the tail. All measures below are per cent of that length: `d` behind the tip of the lower jaw, `v` above the axis,
which runs through the stalk of the tail. They are taken from photographs of living ones: the eye lies at 10.5 %, the gill
cover ends at 20 %, both long fins begin at 50 % and end just before the tail fin at 87 %.

What makes a sharksucker: the first dorsal fin has become an oval disc with some two dozen pairs of slats, which lies on
the flat head from behind the upper lip to above the pectoral fins; the shovel of the lower jaw reaches far out in front of the
upper one; and a black band runs from the jaw through the eye to the tail between two white lines. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "live_sharksucker"
WIDTH, HEIGHT = 512, 256
LENGTH = 9.6
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 58            # texels per unit: a texel is 1.1 mm of fish
EYE_DENSITY = 92
AXIS = 1.10             # height of the axis: the tips of the pelvic fins, the lowest part, end at 0
TEXEL = 1 / (DENSITY * UNIT)    # in per cent of the length


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the widest place,
# which on the head is the line where the jaws meet. The head is level above and rises below, like a wedge.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (0.0, 2.60, 1.50, 1.60, 2.20),
    (2.8, 3.10, 0.35, 3.05, 2.10),
    (4.5, 3.90, -0.35, 3.80, 1.60),
    (7.0, 4.42, -1.20, 4.60, 0.75),
    (10.5, 4.45, -2.20, 5.30, -0.35),
    (13.5, 4.48, -2.95, 5.65, -0.70),
    (17.0, 4.50, -3.70, 5.90, -0.60),
    (20.5, 4.52, -4.35, 6.00, -0.45),
    (27.0, 4.60, -5.20, 5.95, -0.30),
    (34.0, 4.70, -5.60, 5.65, -0.30),
    (41.0, 4.50, -5.50, 5.00, -0.30),
    (49.0, 3.95, -4.85, 4.05, -0.25),
    (57.0, 3.25, -3.95, 3.10, -0.20),
    (64.0, 2.65, -3.15, 2.40, -0.15),
    (72.0, 2.10, -2.40, 1.75, -0.10),
    (80.0, 1.65, -1.80, 1.30, 0.00),
    (87.0, 1.45, -1.50, 0.95, 0.00),
    (92.0, 1.60, -1.60, 0.70, 0.00),
])
UPPER_TIP = 2.8                 # the upper jaw begins behind the tip of the lower one
MOUTH_CORNER = 7.0
JOINTS = (41.0, 64.0, 87.0)     # body | rear | tail | caudal fin
# The points of a half ring from the middle of the back to the widest place: shares of the half width and of the
# height above it. The head is a box with a level roof, the trunk nearly round.
UPPER = Profile(("x1", "x2", "x3", "y1", "y2", "y3"), [
    (0.0, 0.50, 0.84, 0.96, 0.98, 0.84, 0.50),
    (18.0, 0.50, 0.83, 0.96, 0.99, 0.87, 0.54),
    (38.0, 0.39, 0.72, 0.94, 0.945, 0.73, 0.40),
])
LOWER = (90, 66, 43, 21, 0)     # and from there to the middle of the belly, as angles from it
WIDEST = 4
POINTS = 9
STEP = np.array([0, 0, 0, 0.26, 0.44, 0.42, 0.30, 0.10, 0])     # how far the gill cover stands out
GILL = (17.8, 17.9, 18.6, 19.9, 20.4, 20.0, 18.6, 16.6, 15.2)      # its edge, point by point
UPPER_LIP = (4.4, 4.4, 4.5, 4.7, 4.9, 4.9, 4.9, 4.9, 4.9)
CORNER = (6.6, 6.6, 6.8, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0)
CHEEK = (13.6, 13.6, 13.7, 13.8, 13.7, 13.5, 13.0, 12.3, 11.8)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        if i <= WIDEST:
            x = 0 if i == 0 else 1 if i == WIDEST else UPPER(f"x{i}", d)
            rise = 1 if i == 0 else 0 if i == WIDEST else UPPER(f"y{i}", d)
            end = top(d)
        else:
            angle = np.radians(LOWER[i - WIDEST])
            x, rise, end = np.sin(angle)**0.85, np.cos(angle)**0.90, bot(d)
        points.append((w * x, middle + (end - middle) * rise, d))
    return np.array(points)


def rounded(ring):
    """Sweeps the sides of the foremost rings back, so that the jaws are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(ring[:, 2], [0.0, 2.8, 5.5], [1.3, 1.2, 0.0]) * (ring[:, 0] / half_width(ring[:, 2]))**1.8
    return ring


def snout(ds):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(ds)
    d = ring[WIDEST, 2]
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise, d) for share, rise in ((0.75, 0.12), (0.5, 0.20), (0.25, 0.25), (0, 0.25))]
    return rounded(ring)


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] *= 1.15
    fork[:, 2] += (1.2, 1.8, 2.8, 3.8, 4.4, 3.8, 2.8, 1.8, 1.2)
    return [place(ring) for ring in (
        snout(UPPER_TIP), snout(UPPER_LIP), section(CORNER), section(CHEEK), gill, shoulder, section(26.0),
        section(30.5), section(35.5), section(JOINTS[0]), section(49.0), section(57.0), section(JOINTS[1]), section(72.0), section(80.0), section(JOINTS[2]), fork)]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 9, 12, 15
EYE = dict(d=10.7, v=1.00, radius=1.12 * UNIT)
EYE_RIM = 1.12   # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The sucking disc: half its outline (d, half width), front to back, and heights. Its rim is level, as it must be to hold on.
DISC = [(3.9, 1.35), (5.1, 2.60), (8.2, 3.50), (13.0, 4.12), (18.2, 4.30), (23.0, 3.85), (26.6, 2.65), (28.6, 1.05)]
DISC_TOP, DISC_FLOOR, DISC_FOOT = 5.05, 4.80, 3.50
RIM = 0.62              # width of its fleshy margin
SLATS, SLAT_FIRST, SLAT_LAST, SLAT_LEAN = 24, 5.6, 27.2, 0.24

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 112), "anal": (112, 112), "disc": (222, 112), "caudal": (384, 112),
          "pectoral": (2, 182), "pelvic": (96, 182), "jaw": (170, 184), "dorsal_low": (222, 186), "anal_low": (222, 214),
          "eye": (384, 218), "mouth": (420, 218), "gills": (432, 218), "lip": (444, 218)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

LONG_START, LONG_END = 50.0, 85.0
# The rays of the long fins: how far the tip of each lies behind its base and how far beyond the outline. Highest close behind
# their front, then falling in a hollow curve to a low hem.
LONG_RAYS = Profile(("back", "high"), [
    (50.0, 7.6, 4.7), (51.5, 7.2, 5.1), (53.5, 6.1, 4.5), (56.0, 4.9, 3.5), (59.5, 3.8, 2.6), (64.0, 3.0, 2.0), (71.0, 2.5, 1.6), (79.0, 2.2, 1.3), (83.0, 2.0, 1.0), (85.0, 1.8, 0.5)])


def fan(base, tips, columns):
    """A paired fin spread from a narrow root: its rays run from there to the given tips, the leading edge first."""
    roots = np.linspace((-0.8, base), (-0.8, -base), len(tips))
    return Fin([(np.multiply(root, UNIT), np.multiply(tip, UNIT)) for root, tip in zip(roots, tips)], columns, pad=0.03, embed=0.03)


def long_fin(outline, start, end, count, columns, down):
    """A stretch of the dorsal or of the anal fin, by its rays."""
    rays = []
    for d in np.linspace(start, end, count):
        base = np.array([d, outline(d)])
        rays.append((base * UNIT, (base + (LONG_RAYS("back", d), down * LONG_RAYS("high", d))) * UNIT))
    return Fin(rays, columns, pad=0.03, embed=0.09)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # The tail fin of an adult: a triangle whose hind edge is hardly hollow, with pointed corners.
    caudal = []
    for s in np.linspace(1, -1, 15):
        base = (87.4 + 0.8 * (1 - abs(s)), 1.35 * s)
        tip = (98.3 + 1.4 * abs(s)**2.6, 7.7 * np.sign(s) * abs(s)**0.92)
        caudal.append((np.multiply(base, UNIT), np.multiply(tip, UNIT)))
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = fan(1.25, [(14.4, 1.1), (14.3, -0.5), (13.3, -2.2), (11.8, -3.7), (10.0, -4.7), (8.1, -5.1), (6.2, -4.9), (4.5, -4.1), (3.0, -3.0)], [0, 1, 3, 5, 8])
    pelvic = fan(0.95, [(11.4, 0.7), (11.2, -0.6), (10.3, -1.9), (9.0, -3.0), (7.4, -3.7), (5.8, -3.8), (4.2, -3.3), (2.8, -2.4)], [0, 1, 3, 5, 7])
    return {"caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.03, embed=0.02), "pectoral": pectoral, "pelvic": pelvic,
            "dorsal_2": long_fin(top, LONG_START, JOINTS[1], 13, [0, 1, 4, 12], 1),
            "dorsal_low": long_fin(top, JOINTS[1], LONG_END, 19, [0, 9, 18], 1),
            "anal": long_fin(bot, LONG_START, JOINTS[1], 13, [0, 1, 4, 12], -1),
            "anal_low": long_fin(bot, JOINTS[1], LONG_END, 19, [0, 9, 18], -1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(5.35, 1.0, 22.0)
PECTORAL = axes([0.60, 0.42, 0.68], [0.45, 0.40, -0.80])      # held out and up, edge on to the water
PELVIC_ORIGIN = at(1.9, -4.35, 23.2)
PELVIC = axes([0.34, -0.55, 0.76], [0.30, -0.45, -0.85])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 30))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, MOUTH_CORNER + 0.4))
    model.bone("dorsal_fin_2", "rear", at(0, float(top(LONG_START)), LONG_START))
    model.bone("anal_fin", "rear", at(0, float(bot(LONG_START)), LONG_START))
    # the hind parts of both, which swing with the tail; bones of their own let them fold
    model.bone("dorsal_fin_tail", "tail", at(0, float(top(JOINTS[1])), JOINTS[1]))
    model.bone("anal_fin_tail", "tail", at(0, float(bot(JOINTS[1])), JOINTS[1]))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, WIDEST, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, low in ((FIRST_REAR, rear, 0.945, 0.97), (FIRST_TAIL, tail, 0.93, 0.96), (FIRST_CAUDAL, caudal, 0.88, 0.94)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (narrow, low, 1) + centre - (0, 0, 0.03 + 0.42 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    far_jaw = add_jaw(jaw, patch)
    add_disc(body)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin"), ("dorsal_low", "dorsal_fin_tail"), ("anal_low", "anal_fin_tail")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    for name, origin, (along, across), outward in (("pectoral", PECTORAL_ORIGIN, PECTORAL, (0, 1, 0)), ("pelvic", PELVIC_ORIGIN, PELVIC, (1, 0, 0))):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    # From afar the disc is a lid with fewer corners, a step above the head.
    lid = [disc_point(d, x, DISC_TOP) for d, x in (DISC[0], DISC[2], DISC[4], DISC[6], DISC[7])]
    for (p, u, a), (q, v, b) in zip(lid, lid[1:]):
        flip = np.array([-1, 1, 1])
        for side in (1, -1):
            down = np.array([0, (DISC_FOOT - DISC_TOP) * UNIT, 0])
            model.far["body"].add([c * (side, 1, 1) for c in (p, q, q + down, p + down)], [u, v, v + (0, 6), u + (0, 6)], outward=(side, 0, 0), island="disc", mirrored=True)
        model.far["body"].add([p, q, q * flip, p * flip], [u, v, disc_uv(b[0], -b[1]), disc_uv(a[0], -a[1])], outward=(0, 1, 0), island="disc", mirrored=True)
    model.far["jaw"].faces += far_jaw
    return model, parts


FAR_TOLERANCE = 0.0085


def add_jaw(jaw, patch):
    """Lower jaw: a wedge of its own, so that the mouth can open. Its shovel reaches far out in front of the upper jaw."""
    def jaw_ring(d, wide=1.0, tongue=0.5):
        edge, *below = section(d, wide)[WIDEST:]
        return place(rounded([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below]))
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.008, 0.013, 0.016, 0.017], [0, 1, 0])
    hind = jaw_ring(8.4, 0.965) - 0.5 * cover
    hind[1] = hind[1] * (0.94, 1, 1) - (0, 0.5 * UNIT, 0)       # it stays inside the cheek when the mouth opens
    tip, front = jaw_ring(0.0, 0.95, tongue=0.05), jaw_ring(3.0, 0.97, tongue=0.35)
    # In front it closes just inside the upper lip, so that no light shows between the two.
    tip[:2, 1] += 0.10 * UNIT
    front[:2, 1] += 0.30 * UNIT
    chin = Loft([tip, front, jaw_ring(MOUTH_CORNER, 1.035) - cover, hind], DENSITY, anchor=1)
    corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            part = "lip" if i == 0 else "mouth"      # the lip that shows in front of the upper jaw
            jaw.add(points, patch(part), outward=(0, 1, 0), island=part)
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 5, 0) + corner for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # From afar only the shovel counts, which reaches out in front of the head: its two sides, its floor and its lip.
    simple, (a, b) = Mesh(), chin.rings[:2]
    for side in (1, -1):
        for j, m in ((1, 3), (3, 5)):
            simple.add([p * (side, 1, 1) for p in (a[j], b[j], b[m], a[m])], [uv + corner for uv in (chin.flat[0][j], chin.flat[1][j], chin.flat[1][m], chin.flat[0][m])],
                       outward=(side, 0, 0) if j == 1 else (0, -1, 0), island="jaw", mirrored=True)
    simple.add([a[1], b[1], b[1] * (-1, 1, 1), a[1] * (-1, 1, 1)], patch("lip"), outward=(0, 1, 0), island="lip", mirrored=True)
    return simple.faces


def disc_uv(d, x):
    """The disc is painted as it is seen from above, the head to the left."""
    left, upper = LAYOUT["disc"]
    return np.array([left + (d - DISC[0][0] + 1.8) * UNIT * DENSITY, upper + (max(x for _, x in DISC) + 2.4 + x) * UNIT * DENSITY])


def disc_point(d, x, v):
    return at(x, v, d), disc_uv(d, x), (d, x)


def add_disc(body):
    """The sucking disc: a low wall, a fleshy rim and the level field of slats a little below it."""
    outline = np.array(DISC + [(d, -x) for d, x in DISC[::-1]])
    centre = np.array([16.0, 0.0])
    count, half = len(outline), len(DISC)
    normals = []
    for i in range(count):
        way = unit(outline[(i + 1) % count] - outline[i - 1])
        normal = np.array([way[1], -way[0]])
        normals.append(normal if normal @ (outline[i] - centre) > 0 else -normal)
    normals = np.array(normals)

    def ring(offset, v, reach=None):
        """The outline moved outwards; `reach` is how far out it lies on the texture, where the wall is unrolled."""
        shown = outline + (offset if reach is None else reach) * normals
        return [(at(x, v, d), disc_uv(*s), tuple(s)) for (d, x), s in zip(outline + offset * normals, shown)]

    foot, edge, inner = ring(0.55, DISC_FOOT, 1.6), ring(0.0, DISC_TOP), ring(-RIM, DISC_FLOOR)
    for a, b, way in ((foot, edge, None), (edge, inner, (0, 1, 0))):
        for i in range(count):
            j = (i + 1) % count
            corners = [a[i], a[j], b[j], b[i]]
            out = way or (normals[i][1] + normals[j][1], 0.2, normals[i][0] + normals[j][0])
            body.add([c[0] for c in corners], [c[1] for c in corners], outward=out, island="disc", attrs=[c[2] for c in corners])
    for i in range(half - 1):
        corners = [inner[i], inner[i + 1], inner[count - 2 - i], inner[count - 1 - i]]
        body.add([c[0] for c in corners], [c[1] for c in corners], outward=(0, 1, 0), island="disc", attrs=[c[2] for c in corners])


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    rim, dome = circle(EYE_RIM, -0.012), circle(0.72, 0.034)
    faces = [[rim[j], rim[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.06)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is 0.18 of these.

# The bands of the flank by their height along the body: grey back down to `WHITE_TOP`, the upper white line down to
# `BAND_TOP`, the black band down to `BAND_LOW`, the lower white line down to `WHITE_LOW`, then the grey belly.
ALONG = [0, 3, 7, 10.7, 15, 21, 28, 41, 57, 72, 82, 90]
WHITE_TOP = (ALONG, [3.2, 3.6, 3.95, 4.00, 3.95, 3.70, 3.35, 2.95, 2.15, 1.42, 1.18, 1.3])
BAND_TOP = (ALONG, [2.6, 2.6, 2.05, 2.15, 2.25, 2.15, 1.95, 1.70, 1.22, 0.80, 0.62, 0.7])
BAND_LOW = (ALONG, [1.9, 1.7, 0.10, -0.35, -0.85, -1.35, -1.75, -1.95, -1.50, -0.95, -0.62, -0.6])
WHITE_LOW = (ALONG, [1.0, 0.4, -0.7, -1.3, -2.0, -2.6, -3.05, -3.25, -2.45, -1.60, -1.20, -1.3])
WHITE = np.array((255.0, 254.0, 249.0))
BACK = np.array((126.0, 125.0, 121.0))
BLACK = np.array((52.0, 47.0, 48.0))
BELLY = np.array((186.0, 178.0, 168.0))
LINE = (70, 62, 58)


def bands(d, v, wander):
    """Back, white line, black band, white line and belly, one over the other. The seams of the band are crisp but a little
    uneven, those towards back and belly are soft."""
    white_top, band_top, band_low, white_low = (np.interp(d, *line) for line in (WHITE_TOP, BAND_TOP, BAND_LOW, WHITE_LOW))
    soft = np.interp(d, [4, 20, 60, 85], [0.20, 0.42, 0.35, 0.18])
    colour = mix(BELLY, WHITE, step(white_low - soft, white_low + soft, v + 0.7 * wander)[..., None])
    band = mix(BLACK, BLACK * 1.35 + (4, 3, 0), step(band_top, band_low, v)[..., None])     # a little browner and paler below
    colour = mix(colour, band, step(band_low - 0.18, band_low + 0.18, v + wander))
    colour = mix(colour, WHITE, step(band_top - 0.18, band_top + 0.18, v + wander))
    return mix(colour, BACK, step(white_top - 0.8 * soft, white_top + 1.2 * soft, v + 0.7 * wander))


def paint_skin(mask, attrs):
    """Black and white along the flank between a grey back and a brown-grey belly. The white is painted pure and the black not quite
    black, because the game shows about half of it on a flank that faces east or west."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    wander = (0.40 * (noise(d * 0.30, v * 0.5, 21) - 0.5) + 0.22 * (noise(d * 1.0, v * 1.2, 22) - 0.5)) * step(8, 22, d)
    colour = bands(d, v, wander)
    whole = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)
    upper = step(np.interp(d, *WHITE_TOP), np.interp(d, *WHITE_TOP) + 0.6, v)
    lower = step(np.interp(d, *WHITE_LOW), np.interp(d, *WHITE_LOW) - 0.8, v)
    # quiet clouds: brownish and bluish on the back, a warm tinge on the belly
    colour = mix(colour, (112, 104, 94), 0.45 * upper * step(0.45, 0.8, noise(d * 0.20, x / UNIT * 0.35, 25)))
    colour = mix(colour, (140, 146, 150), 0.35 * upper * step(0.5, 0.8, noise(d * 0.28 + 7, x / UNIT * 0.4, 26)))
    colour = mix(colour, (176, 166, 156), 0.45 * lower * step(0.45, 0.8, noise(d * 0.22 + 3, v * 0.35, 27)))
    # tiny scales, bedded in the skin: hardly more than a grain
    grain = paintkit.cell_random((xs + ys // 2) // 2, ys // 2, 23)
    colour *= (1 + 0.05 * (grain - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(whole, [0.0, 0.12, 0.35, 0.85, 1.0], [0.90, 0.97, 1.0, 1.0, 0.95])[..., None]
    # a dark groove along the base of the long fins
    colour *= (1 - 0.20 * step(0.50, 0.12, x / UNIT) * step(48.5, 50.5, d) * step(86, 84, d))[..., None]
    # shadow behind the gill cover, and in the pit of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 7.4))[..., None]
    pit = np.hypot((d - 22.6) / 1.7, (v - 1.0) / 1.2)
    colour = mix(colour, (40, 36, 38), 0.65 * step(1.15, 0.7, pit) * (ring > GILL_RING + 1))
    # the stalk pales towards the root of the tail, and the black of the fin begins in its middle
    root = step(85.0, 88.0, d)
    colour = mix(colour, WHITE * 0.96, 0.75 * root * step(0.35, 0.9, np.abs(v)))
    colour = mix(colour, BLACK, step(88.0, 90.5, d) * step(1.2, 0.7, np.abs(v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, x / UNIT, k, ring, t, grain), colour)


def paint_head(d, v, x, k, ring, t, grain):
    """The band runs through the eye on to the jaw, white above and below it; the throat is pale brown-grey."""
    sides = step(0.95, 0.85, t)     # on the level throat a height says nothing about the place
    wander = 0.40 * (noise(d * 0.7, v * 0.8, 35) - 0.5) * step(4, 9, d)
    head = bands(d, v, wander)
    # beside the disc the back is only a narrow margin, greyer towards the lip
    head = mix(head, (150, 146, 138), 0.55 * step(6.5, 3.5, d) * step(2.4, 3.0, v))
    head = mix(head, (204, 196, 186), 0.40 * step(0.45, 0.8, noise(d * 0.3 + 2, v * 0.35, 34)) * (v < np.interp(d, *BAND_LOW) - 0.5))

    # the seam of the preopercle, and the free edge of the gill cover: a paler rim behind a soft line
    crease, _ = paintkit.polyline_distance(d, v, [(15.4, 2.2), (15.9, 0.4), (15.6, -1.4), (14.2, -2.5)])
    head = mix(head, LINE, 0.18 * sides * step(1.2, 0.4, crease / TEXEL))
    rim = (ring > GILL_RING - 0.10) * (k > 2.75) * (k < 7.5)
    head = mix(head, (186, 178, 168), 0.30 * rim)
    head = mix(head, LINE, 0.42 * (np.abs(ring - GILL_RING + 0.14) < 0.040) * (k > 2.75) * (k < 7.4))
    # the rim of the socket
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (96, 88, 84), 0.55 * step(1.50, 1.20, lid))

    # The upper lip: a greyish roll with a crease above it, and the dark cleft of the mouth below.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    roll = np.interp(d, [2.8, 5.0, 7.4], [0.75, 0.75, 0.45])
    front = step(8.2, 7.4, d)
    head = mix(head, ramp(d, [3.0, 5.2], [(166, 157, 147), (98, 90, 86)]), 0.75 * front * step(roll + 0.15, roll - 0.15, v - cleft))
    head = mix(head, LINE, 0.50 * front * step(1.1, 0.4, np.abs(v - cleft - roll - 0.15) / TEXEL))
    head = mix(head, (62, 48, 46), 0.85 * (d < MOUTH_CORNER + 0.25) * (v < cleft + 0.24) * (v > cleft - 0.6))
    for spot in ((7.4, 2.15), (8.2, 2.35)):    # the paired nostrils before the eye
        head = mix(head, (228, 222, 212), 0.60 * (np.hypot(d - spot[0], v - spot[1]) < 0.36))
        head = mix(head, (52, 46, 45), 0.80 * (np.hypot(d - spot[0], v - spot[1]) < 0.20))
    return head * (1 + 0.03 * (grain - 0.5))[..., None]


def paint_jaw(attrs):
    """The shovel of the lower jaw: a pale lip, black along its side and the pale chin."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    chin = ramp(d, [0, 3, 8], [(144, 136, 128), (176, 168, 158), (188, 180, 170)])
    below = k - np.interp(d, [1, 4, 7, 8.4], [2.15, 2.10, 1.80, 1.50])
    chin = mix(chin, WHITE, 0.9 * step(4.0, 8.0, d) * step(1.5, 0.5, below))      # the lower white line begins here
    band = mix(chin, (74, 66, 64), step(0.4, 2.2, d) * step(0.15, -0.15, below))
    return mix(band, (176, 166, 154), 0.9 * step(1.42, 1.26, k))


def paint_eye(attrs):
    """Black pupil, a fine bright ring, a dark brown iris that sinks into the band, and the edge of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(96, 82, 72), (80, 68, 61), (62, 54, 51)])
    colour = np.where((radius <= 0.70)[..., None], ramp(high, [-0.6, 0.6], [(236, 226, 204), (206, 192, 164)]), colour)
    colour = np.where((radius <= 0.54)[..., None], (9, 10, 14), colour)
    colour = np.where((radius > 0.96)[..., None], (72, 64, 62), colour)
    return np.where((np.maximum(np.abs(a + 0.028), np.abs(b - 0.030)) < 0.014)[..., None], (244, 247, 250), colour)


def paint_disc(attrs):
    """Pale slats in pairs, leaning forward from the ridge in the middle, on dark grey, inside a pale fleshy rim."""
    d, x = attrs[..., 0], attrs[..., 1]
    outline = np.array(DISC + [(a, -b) for a, b in DISC[::-1]] + [DISC[0]])
    near, _ = paintkit.polyline_distance(d, x, outline)
    inside = np.zeros(d.shape, bool)
    for (a, p), (b, q) in zip(outline, outline[1:]):       # is a point inside? count the edges to one side of it
        if p != q:
            cross = ((p > x) != (q > x)) & (d < a + (x - p) / (q - p) * (b - a))
            inside ^= cross
    depth = np.where(inside, near, -near)      # how far inside the outline
    pitch = (SLAT_LAST - SLAT_FIRST) / SLATS
    beat = (d + SLAT_LEAN * np.abs(x) + 0.05 * x * x - SLAT_FIRST) / pitch
    ridge = np.abs(beat - np.round(beat)) * 2       # 0 on a slat, 1 between two
    field = mix((178, 176, 168), (104, 103, 102), step(0.30, 0.75, ridge)[..., None])
    field = mix(field, (152, 150, 143), 0.8 * step(1.6 * TEXEL, 0.6 * TEXEL, np.abs(x)))      # the seam between the pairs
    field = mix(field, (122, 120, 117), step(RIM + 0.75, RIM + 0.35, depth))
    colour = mix(field, (92, 90, 90), step(RIM + 0.36, RIM + 0.10, depth))
    colour = mix(colour, (166, 163, 153), step(RIM + 0.10, RIM - 0.10, depth))
    colour = mix(colour, (186, 182, 168), step(0.26, 0.06, depth))      # the edge that catches the light
    colour = mix(colour, (140, 137, 130), step(-0.05, -0.30, depth))    # the wall, darker towards the head
    return mix(colour, (84, 80, 78), step(-0.45, -0.95, depth))


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def rayed(m, colour, pale, strength):
    return mix(colour, pale, strength * step(0.95, 0.35, m.ray / (TEXEL * UNIT)))


def ragged(m, depth):
    """The edge is cut back between the tips of the rays; the rays themselves are always whole."""
    return m.inside & (m.along <= 1 - depth * np.clip(m.across, 0, 1)) | (m.ray < 0.6 * TEXEL * UNIT)


def paint_long(m, front, below):
    """Dark blue-grey with paler rays; the front corner is white along its edge."""
    along = np.where(m.inside, m.along, 0.6)
    colour = ramp(along, [0.0, 0.5, 1.0], [(108, 104, 104), (96, 97, 104), (70, 69, 74)])
    if below:
        colour = mix(colour, (150, 146, 144), 0.45 * step(0.6, 0.0, along))
    colour = rayed(m, colour, (122, 122, 127), 0.34)
    if front:
        colour = mix(colour, (242, 243, 242), 0.95 * step(0.30, 0.16, m.position + 0.55 * (1 - along)) + 0.75 * step(0.075, 0.03, m.position) * step(0.3, 0.6, along))
        colour = mix(colour, (214, 216, 216), 0.70 * step(0.86, 0.93, along) * step(0.75, 0.35, m.position))
    return colour, ragged(m, 0.03 if front else 0.07)


def paint_caudal(m):
    """Black, with white corners above and below, and pale along the first rays from the root."""
    along, side = np.where(m.inside, m.along, 0.6), np.abs(2 * m.position - 1)
    colour = ramp(along, [0.0, 0.4, 1.0], [(76, 70, 70), (54, 50, 52), (46, 43, 46)])
    colour = rayed(m, colour, (102, 96, 96), 0.50 * step(0.05, 0.25, along))
    edge = 0.80 - 0.30 * step(0.45, 0.95, along) + 0.10 * step(0.35, 0.0, along)
    white = step(edge - 0.04, edge + 0.08, side + 0.06 * (noise(along * 9, m.position * 14, 47) - 0.5))
    middle = step(0.28, 0.42, along) * step(0.72, 0.58, along)      # between root and corner the edge is dusky
    colour = mix(colour, (246, 244, 240), white * (1 - 0.70 * middle))
    return colour, ragged(m, 0.04)


def paint_paired(m, tip):
    """Blackish brown with fine rays, a thin pale leading edge and a paler hem."""
    along = np.where(m.inside, m.along, 0.6)
    colour = ramp(along, [0.0, 0.3, 0.75, 1.0], [(50, 45, 45), (62, 55, 54), (72, 65, 63), (92, 86, 84)])
    colour = rayed(m, colour, (100, 91, 88), 0.55 * step(0.05, 0.3, along))
    colour = mix(colour, (178, 174, 170), tip * step(0.045, 0.02, m.position))
    return colour, ragged(m, 0.0)


FIN_PAINTERS = {"dorsal_2": lambda m: paint_long(m, True, False), "dorsal_low": lambda m: paint_long(m, False, False),
                "anal": lambda m: paint_long(m, True, True), "anal_low": lambda m: paint_long(m, False, True),
                "caudal": paint_caudal, "pectoral": lambda m: paint_paired(m, 0.45), "pelvic": lambda m: paint_paired(m, 0.85)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("disc", paint_disc)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 142, 136)), ("gills", (84, 74, 72)), ("lip", (192, 184, 174))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rays = parts[name].rays
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays)
        # texels just outside the fan belong to the first or to the last ray, whichever is nearer
        first, last = (paintkit.segment_distance(attrs[..., 0], attrs[..., 1], *ray)[0] for ray in (rays[0], rays[-1]))
        m.position = np.where(m.inside, m.position, np.where(first < last, 0.0, 1.0))
        fin_colour, fin_alpha = painter(m)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def turn(rest, target, side):
    """Rotation, in the angles of an animation, that takes a paired fin from its place at rest to another:
    both are pairs of directions, along the fin and across it, for the right side."""
    def basis(pair):
        along, across = pair
        frame = np.stack([along, across, np.cross(along, across)], axis=1)
        return frame if side > 0 else np.diag([-1, 1, 1]) @ frame @ np.diag([1, 1, -1])
    m = basis(target) @ basis(rest).T
    angles = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])
    return np.degrees(angles) * (-1, -1, 1)


def wings(out, rise, twist):
    """A paired fin `out` degrees from the body and `rise` degrees above the level; `twist` raises its leading edge."""
    out, rise = np.radians((out, rise))
    along = np.array([np.sin(out) * np.cos(rise), np.sin(rise), np.cos(out) * np.cos(rise)])
    return axes(along, [np.cos(out), twist, -np.sin(out)])


PRESSED = axes([0.15, -0.04, 1.0], [0.10, 1, 0])            # flat on the flank
PELVIC_PRESSED = axes([0.07, -0.13, 1.0], [1, -0.35, 0])    # flat below the belly


def pair(clip, name, rest, target):
    """Moves both fins of a pair; `target` is a function of phase and side."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"{name}_{side}", lambda phase, s=sign: turn(rest, target(phase, s), s))


def fold(clip, height, tail=None):
    """Lays the long fins down to a share of their height. A slight turn keeps their bases, which slope towards the tail, on the body."""
    for name, outline, sign in (("dorsal", top, -1), ("anal", bot, 1)):
        for bone, share, start, end in ((f"{name}_fin_2" if sign < 0 else "anal_fin", height, LONG_START, JOINTS[1]), (f"{name}_fin_tail", height if tail is None else tail, JOINTS[1], LONG_END)):
            slope = abs(outline(end) - outline(start)) / (end - start)
            clip.hold(bone, "rotation", (sign * np.degrees(np.arctan(slope) - np.arctan(share * slope)), 0, 0)).hold(bone, "scale", (1, share, 1))


def animations():
    clips = {}

    # Without a host it hangs in the water on slow waves of the body, its broad fins held out and feeling.
    idle = animkit.Clip(3.2, 64)
    animkit.yaw_wave(idle, [("body", -0.7, 0), ("rear", 2.2, 45), ("tail", 4.6, 100), ("caudal_fin", 6.0, 155)], cycles=2)
    pair(idle, "pectoral", PECTORAL, lambda phase, s: wings(48 + 7 * animkit.sine(phase, 2, 35 * s), 20 + 8 * animkit.sine(phase, 2, 80 + 35 * s), 0.8))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (3 * animkit.sine(phase, 1, 40 * s), 0, s * 3 * animkit.sine(phase, 1, 90)))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * animkit.sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at a beat and a half a second: the rear two thirds swing, the flat head hardly does.
    swim = animkit.Clip(0.66, 24)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 45), ("tail", 9.5, 100), ("caudal_fin", 11.0, 155)])
    pair(swim, "pectoral", PECTORAL, lambda phase, s: wings(27, 14 + 2 * animkit.sine(phase, 1, 40), 1.4))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", turn(PELVIC, axes([0.20, -0.32, 0.92], [0.55, -0.60, -0.40]), sign))
    fold(swim, 0.88)
    clips["swim"] = swim

    # Fleeing: four beats a second, wider, everything that brakes folded away.
    dart = animkit.Clip(0.25, 12)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 45), ("tail", 14.0, 100), ("caudal_fin", 16.0, 155)])
    pair(dart, "pectoral", PECTORAL, lambda phase, s: PRESSED)
    pair(dart, "pelvic", PELVIC, lambda phase, s: PELVIC_PRESSED)
    fold(dart, 0.42, 0.5)
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 9 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 6.3 * UNIT - AXIS + 0.30 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: turn(PECTORAL, wings(24 + 9 * max(0.0, curl(phase)), 6, 1.4), 1))
    pair(flop, "pelvic", PELVIC, lambda phase, s: PELVIC_PRESSED)
    fold(flop, 0.65)
    clips["flop"] = flop

    # Fastened below the belly of a shark: the head and its disc do not move at all, the body streams behind them. Nothing may
    # reach above the disc, so the dorsal fin lies flat and the pectoral fins stay level.
    hold = animkit.Clip(2.6, 52)
    hold.hold("body", "rotation", (0, 0, 0))
    animkit.yaw_wave(hold, [("tail", 1.8, 60), ("caudal_fin", 2.8, 120)])
    hold.rotate("rear", lambda phase: (-3.2, 0.9 * animkit.sine(phase), 0))      # hardly lower behind, so that the tail fin clears the belly too
    pair(hold, "pectoral", PECTORAL, lambda phase, s: wings(22 + 1.5 * animkit.sine(phase, 1, 30 * s), -5 + 1.5 * animkit.sine(phase, 1, 90), 2.2))
    pair(hold, "pelvic", PELVIC, lambda phase, s: axes([0.16, -0.20 + 0.02 * animkit.sine(phase, 1, 60 * s), 0.96], [0.80, -0.55, -0.20]))
    fold(hold, 0.24, 0.5)
    clips["hold"] = hold
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
