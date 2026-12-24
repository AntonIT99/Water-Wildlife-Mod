"""Tropical two-wing flyingfish (Exocoetus volitans): model, texture and animations.

    python tools/species/tropical_two_wing_flyingfish.py            writes the three asset files
    python tools/species/tropical_two_wing_flyingfish.py --layout   writes a texture that shows the layout instead

A fish of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the tip of the
longer, lower lobe of the tail. Lengths `d` behind the snout and heights `h` above it are given in percent of the
total length. The outline is measured on whole fish photographed from the side: 15.8 % deep with a flat back, eye
at 6.3 % and 5.2 % wide, edge of the gill cover at 18 %, wings from 19 %, pelvic fins at 31 %, dorsal and anal fin
from 56 %, tail stalk at 80 %. Width (13 %), and span and shape of the wings (53 % long, 21 % deep) are measured on
fish photographed from above with their wings spread.

The wings are modelled spread. A real wing is laid back and its rays close like a fan; here the bone turns back about
its root and its chord is scaled down, which does the same to a stiff sheet. Their tips bend up a little: in the air as
they do in life, and laid back this bend follows the flank to the slender tail.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tropical_two_wing_flyingfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
TEXELS = 4.8                # to the percent
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 190
SNOUT = 14.7 * U            # height of the snout: the lower lobe of the tail ends just above 0


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.70, -0.90, 1.35),
    (1.0, 2.75, -1.65, 2.00),
    (3.0, 4.20, -2.70, 3.05),
    (6.0, 5.80, -4.00, 4.30),
    (10.5, 7.45, -5.10, 5.20),
    (18.0, 9.10, -6.00, 6.15),
    (23.0, 9.45, -6.35, 6.40),
    (30.0, 9.45, -6.55, 6.30),
    (40.0, 9.15, -6.60, 5.80),
    (48.0, 8.70, -6.50, 5.15),
    (55.0, 7.90, -6.20, 4.35),
    (64.0, 6.10, -5.10, 3.10),
    (72.0, 4.20, -3.65, 2.05),
    (80.0, 2.55, -2.55, 1.10),
    (84.0, 2.55, -2.55, 0.80),
])
JOINTS = (54.0, 72.0, 80.0)  # body | rear | tail | caudal fin; no fin stands across one
AXIS = 0.0                   # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Almost a box: a broad flat back, steep flanks, a rounded belly.
BODY_SHAPE = [(0.50, 0.012), (0.85, 0.105), (1.00, 0.430), (0.93, 0.730), (0.68, 0.930), (0.32, 0.992)]
TAIL_SHAPE = [(0.50, 0.035), (0.84, 0.170), (1.00, 0.500), (0.90, 0.750), (0.64, 0.910), (0.32, 0.980)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point, where the texture is anchored
LIP = 4         # index of the point that is the edge of the mouth on the snout
STEP = (0.0, 0.0, 0.006, 0.013, 0.015, 0.011, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
UPPER_TIP = 0.45  # the lower jaw is a little longer than the upper one
MOUTH = [(0.0, 0.45), (3.0, -0.85)]  # the line where the jaws meet, from the front down to its corner


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    return np.interp(d, [p[0] for p in MOUTH], [p[1] for p in MOUTH])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def face_ring(points):
    """Half ring of the head, each point given as share of the half width, h and d."""
    return np.array([(x * half_width(d), y(h), z(d)) for x, h, d in points])


def rings():
    gill = section([16.2, 16.4, 17.0, 18.0, 18.2, 17.4, 15.6, 14.0], BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.12
    fork[:, 2] += np.array([1.4, 1.9, 2.5, 2.8, 2.6, 2.1, 1.7, 1.5]) * U
    tip = UPPER_TIP
    return [
        # The blunt snout: its upper half ends a little behind the tip of the lower jaw.
        face_ring([(0, 1.95, tip + 0.3), (0.50, 1.85, tip + 0.3), (0.90, 1.45, tip + 0.2), (1.05, 0.95, tip + 0.1), (1.0, 0.45, 0.0), (0.80, -0.25, 0.1), (0.42, -0.65, 0.3), (0, -0.75, 0.4)]),
        face_ring([(0, 4.20, 3.0), (0.50, 4.05, 3.0), (0.84, 3.30, 3.0), (0.98, 1.20, 3.0), (0.98, -0.85, 3.0), (0.78, -2.10, 3.0), (0.40, -2.68, 2.9), (0, -2.75, 2.8)]),
        # The cheek is flat where the big eye sits.
        face_ring([(0, 7.40, 10.4), (0.50, 7.25, 10.4), (0.86, 5.70, 10.5), (1.00, 1.70, 10.7), (0.98, -1.90, 10.7), (0.74, -4.10, 10.2), (0.35, -4.92, 9.6), (0, -4.90, 9.2)]),
        gill,
        shoulder,
        section([27.0, 27.0, 27.0, 27.0, 27.0, 26.6, 26.0, 25.6], BODY_SHAPE),
        section(40.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(64.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 7, 9, 10
EYE = dict(d=6.35, h=1.45, radius=2.55 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "wing": (2, 120), "caudal": (279, 120), "eye": (430, 2), "mouth": (470, 2), "gills": (470, 12), "crease": (480, 12), "throat": (480, 2),
          "dorsal": (396, 126), "anal": (396, 168), "pelvic": (396, 202)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (56.0, 71.0)
ANAL = (55.5, 70.0)


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# The wing in its own plane, in percent: tips of its rays as (outwards, forwards), the leading ray first.
WING_TIPS = [(52.5, -1.2), (50.9, -3.9), (47.9, -7.0), (45.0, -9.6), (41.2, -12.3), (37.2, -14.8), (33.2, -17.0), (29.2, -18.7), (25.4, -19.7), (21.6, -20.0),
             (18.0, -19.4), (14.6, -17.9), (11.4, -15.6), (8.6, -12.9), (6.2, -10.0), (4.3, -7.2)]
WING_BASE = (2.1, -2.5)     # its first and last ray, forwards of the root
WING_SWEEP = 7.0            # degrees: modelled swept back, so that the wing laid back slopes down along the flank
WING_BEND = 4.4             # percent the tip is bent up
WING_ROWS = (0.0, 0.36, 0.70, 1.0)


def bend(p):
    """Height of the wing above its plane at a distance from its root."""
    return WING_BEND * U * np.clip(p / (52.5 * U), 0, 1.1) ** 1.8


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # Short and low, highest in front, the rays leaning back.
    bases = np.linspace(*DORSAL, 13)
    d = np.linspace(60.4, 74.6, 13)
    rise = np.interp(d, [60.4, 61.8, 64.5, 70.0, 74.6], [4.0, 3.9, 2.9, 1.7, 1.2])
    dorsal = between(bases, [(a, float(top(a)) + b) for a, b in zip(d, rise)])
    bases = np.linspace(*ANAL, 13)
    d = np.linspace(59.2, 73.4, 13)
    drop = np.interp(d, [59.2, 60.6, 63.5, 69.0, 73.4], [3.1, 3.1, 2.4, 1.5, 1.1])
    anal = between(bases, [(a, float(bot(a)) - b) for a, b in zip(d, drop)], down=True)

    # Tail fin: deeply forked, the lower lobe clearly the longer one; it beats the water while the fish takes off.
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    upper = np.interp(spread, share, [86.0, 86.9, 89.2, 91.7, 94.0, 95.2, 95.6]), np.interp(spread, share, [0.0, 1.0, 2.6, 4.8, 7.4, 9.3, 10.5])
    lower = np.interp(-spread, share, [86.0, 87.3, 90.5, 94.2, 97.5, 99.3, 100.0]), np.interp(-spread, share, [0.0, 1.3, 3.6, 6.5, 10.0, 12.8, 14.5])
    caudal = [((80.6 * U, float(y(AXIS + 2.35 * t))), (float(np.where(t > 0, upper[0][i], lower[0][i])) * U, float(y(AXIS + (upper[1][i] if t > 0 else -lower[1][i]))))) for i, t in enumerate(spread)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    a = np.radians(-WING_SWEEP)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    wing = [((0.0, q * U), tuple(turn @ tip * U)) for q, tip in zip(np.linspace(*WING_BASE, len(WING_TIPS)), WING_TIPS)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.8, -0.8, 6), [(8.6, 1.2), (9.0, 0.3), (8.4, -0.8), (7.2, -1.7), (5.6, -2.2), (4.0, -2.2)])]
    more = dict(pad=0.018, embed=0.045)
    return {
        "dorsal": Fin(dorsal, [0, 3, 12], **more),
        "anal": Fin(anal, [0, 3, 12], **more),
        "caudal": Fin(caudal, [0, 3, 8, 10, 12, 17, 20], pad=0.018, embed=0.05),
        "wing": Fin(wing, [0, 5, 8, 10, 13, 15], pad=0.018, embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The root of the right wing, high on the flank just behind the gill cover, and the plane of the right pelvic fin.
WING_ORIGIN = np.array([6.55 * U, y(3.2), z(21.6)])
PELVIC_ORIGIN = np.array([2.6 * U, y(-6.15), z(31.0)])
PELVIC_ALONG = unit([0.16, -0.13, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.85, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away
UNSEEN = []                                 # set by build(): skin that only the version seen from afar shows


def add_wing(mesh, fin, side, rows=WING_ROWS, columns=None):
    """The wing, spread and level: p runs outwards, q forwards, in rows that follow its bend."""
    columns = fin.columns if columns is None else columns
    for a, b in zip(columns, columns[1:]):
        for s, t in zip(rows, rows[1:]):
            corners = [fin.inner[i] + (fin.outer[i] - fin.inner[i]) * share for i, share in ((a, s), (b, s), (b, t), (a, t))]
            points = [(WING_ORIGIN + (p, bend(p), -q)) * (side, 1, 1) for p, q in corners]
            mesh.add(points, [fin.pixel(pq, DENSITY, LAYOUT["wing"]) for pq in corners], outward=(0, 1, 0), island="wing",
                     attrs=[tuple(pq) for pq in corners], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(MOUTH[-1][1])), float(z(MOUTH[-1][0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL[0]))) - 0.03, float(z(DORSAL[0]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.03, float(z(ANAL[0]))))
    for name, origin in (("pectoral", WING_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])
    # The edge of the upper jaw ends where the rest of that jaw does; the loft follows the lower one.
    upper_lip = np.array([half_width(UPPER_TIP) * 0.95, y(0.02), z(UPPER_TIP)])

    def patch(name, count=4):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    UNSEEN.clear()
    for i, k, side, points, flat, attrs in loft.quads():
        uvs = [uv + corner for uv in flat]
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:
            mesh = jaw
        if i < CORNER_RING and k == LIP - 1:
            UNSEEN.append(Face(points, uvs, island="skin", attrs=attrs, mirrored=side < 0))
            points[3] = upper_lip * (side, 1, 1)
            uvs[3] = uvs[3] + (UPPER_TIP * TEXELS, 0)
            attrs[3] = (*upper_lip, *attrs[3][3:])
        if i == GILL_RING:                      # the step behind the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 4 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, uvs, inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # The blunt ends of both jaws.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    high, low = np.array(tip), np.array(tip)
    high[LIP] = upper_lip
    for mesh, ring, ends, last in ((body, high, (0, 1, 2, LIP), LIP), (jaw, low, (LIP, 5, 6, 7), 7)):
        first = ends[0]
        for side in (1, -1):
            mesh.add([ring[j] * (side, 1, 1) for j in ends], [loft.flat[0][j] + corner + (UPPER_TIP * TEXELS * (mesh is body) + 0.6, 0) for j in ends], outward=(0, 0, -1), island="skin", mirrored=True)
        a, b = (LIP, first) if mesh is body else (first, last)
        mesh.add([ring[a], ring[a] * flip, ring[b]], [loft.flat[0][j] + corner + (UPPER_TIP * TEXELS * (mesh is body) + 0.6, 0) for j in (a, a, b)], outward=(0, 0, -1), island="skin", mirrored=True)

    # Palate, back of the mouth and floor of the lower jaw, a hair inside the lips.
    a, b = upper_lip * (0.94, 1, 1) + (0, 0.003, 0), hinge[LIP] * (0.94, 1, 1) + (0, 0.004, 0)
    body.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, -1, 0), island="mouth")
    c = hinge[LIP + 2] + (0, 0.006, 0)
    body.add([b, b * flip, c * flip, c], patch("mouth"), outward=(0, 0, -1), island="mouth")
    a, b = tip[LIP] - (0, 0.002, 0), hinge[LIP] * (0.97, 1, 1) - (0, 0.007, 0)
    jaw.add([a, a * flip, b * flip, b], [loft.flat[i][LIP] + corner + (0.6, 0.5) for i in (0, 0, 1, 1)], outward=(0, 1, 0), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.085, [0, 2, 3, 4, 5, 7]), (FIRST_TAIL, tail, 0.055, [0, 2, 3, 5, 7]), (FIRST_CAUDAL, caudal, 0.030, [0, 2, 3, 5, 7])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 7)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side, sign in (("right", 1), ("left", -1)):
        # both are lit from their upper side: hanging down as they do, the other one would always be dark
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.2, 1, 0),
                               mirror=sign < 0, mirrored=sign < 0)
        add_wing(model.mesh(f"pectoral_{side}"), parts["wing"], sign)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    for side, sign in (("right", 1), ("left", -1)):
        far = model.far[f"pectoral_{side}"] = Mesh()
        add_wing(far, parts["wing"], sign, rows=(0.0, 0.55, 1.0), columns=[0, 5, 10, 15])
    # Plain sleeves in the joints that bend most: without them one would see through the fish there.
    for index, name, depth in ((FIRST_REAR, "rear", 0.06), (FIRST_TAIL, "tail", 0.04)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        middle = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        # well inside, because the coarse skin around it cuts the corners
        ring, inner = ((ring - middle) * (share, share, 1) + middle - (0, 0, back) for share, back in ((0.97, 0), (0.86, depth)))
        for a, b in ((0, 2), (2, WIDEST), (WIDEST, LIP), (LIP, POINTS - 1)):
            for side in (1, -1):
                model.far[name].add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [flat[k] for k in (a, a, b, b)], inside=middle, island="skin", mirrored=True)
    return model, parts


FAR_TOLERANCE = 0.0110


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, LIP), (1, LIP))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(y(EYE["h"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(share, angle, height):
        a, b = EYE["radius"] * share * np.cos(angle), EYE["radius"] * share * np.sin(angle)
        return spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RIM, a, 0.000) for a in angles]
    inner = [eye_point(0.70, a, 0.026) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(EYE_RIM, a, 0.026)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the silver is painted much lighter and
# colder than it is to appear.

# The edge between the blue back and the silver flank: share of the depth below the back.
EDGE = ([0, 3, 6, 10, 18, 30, 55, 72, 80], [0.40, 0.36, 0.30, 0.30, 0.33, 0.39, 0.42, 0.44, 0.48])
# Colours of the back from its edge upwards, by distance in percent of the length, and of the flank by the share of the way
# from that edge down to the belly.
BACK = ([0.0, 0.8, 2.2, 4.0, 7.0], [(48, 122, 190), (36, 84, 156), (28, 58, 118), (27, 50, 100), (30, 48, 88)])
FLANK = ([0.0, 0.06, 0.16, 0.34, 0.55, 0.75, 1.0],
         [(150, 206, 242), (206, 234, 253), (238, 250, 255), (226, 242, 255), (236, 248, 255), (246, 253, 255), (252, 255, 255)])
SCALE = (10.0, 8.0)  # texels: about forty in a row from the gill cover to the tail
SILVER = (0.865, 0.950, 1.0)
CAUDAL_BASE = (110, 132, 164)


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Large thin scales in rows along the fish, each with nearly one tone and a rounded rear edge.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2) + 0.38 * (2 * (rows - row) - 1) ** 2
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, row, 5)
    # the border is sharp, only a little uneven by the scales
    above = h - edge(d) + 0.40 * (chance - 0.5)
    dark = above > 0
    down = -above / np.maximum(edge(d) - bot(d), 0.5)
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(down, *FLANK))
    # the back shimmers from violet blue to sea blue, in long soft patches
    sea = step(0.42, 0.78, noise(d * 0.10, t * 6, 9))
    colour = np.where(dark[..., None], mix(colour, colour * (0.78, 1.24, 1.08) + (0, 6, 4), 0.7 * sea), colour)

    scaled = step(0.97, 0.88, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = cx > 1 - 1.2 / SCALE[0]
    colour *= (1 + scaled * np.where(dark, 0.05 - 0.20 * rim + 0.18 * (chance - 0.5) + 0.10 * (cx - 0.5), 0.01 - 0.065 * rim + 0.05 * (chance - 0.5)))[..., None]
    # along the edge of the back single scales flash bright blue
    colour = mix(colour, (62, 156, 220), 0.34 * scaled * ~rim * dark * (chance > 0.55) * step(2.2, 1.0, above))
    # faint sheens on the silver: rose above, green blue below
    for seed, sheen, low, high in ((13, (240, 228, 250), 0.10, 0.40), (14, (200, 236, 246), 0.30, 0.65)):
        colour = mix(colour, sheen, 0.34 * ~dark * step(0.45, 0.80, noise(d * 0.12, t * 4, seed)) * (down > low) * (down < high))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.14 * (t < 0.03) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.10 * (t > 0.975) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = (h * 1.1) % 1 < 0.45
    colour = mix(colour, CAUDAL_BASE, into * (0.50 + 0.40 * streak))
    SKIN_CUT[:] = (into > 0.45 + 0.48 * paintkit.cell_random(np.floor(h * 1.1), 0, 24)) & mask

    # shadow under the edge of the gill cover, and the dark skin at the root of the wing
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.20 * behind * (k > 1.2) * (k < 5.8))[..., None]
    root = np.hypot((d - 21.6) / 2.7, (h - 3.2) / 1.2)
    colour = mix(colour, (30, 46, 84), 0.75 * step(1.0, 0.72, root) * (ring > GILL_RING))

    head = paint_head(h, d, k, ring, t)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # in the half light of the flanks a neutral white looks like lead, a cold one like silver
    keep = (above > 0) | (d < 1.2)
    return np.where(keep[..., None], colour, np.clip(colour, 0, 255) * SILVER)


PREOPERCLE = [(10.6, 3.2), (11.4, 1.2), (11.9, -0.9), (11.5, -2.8), (9.8, -4.0)]  # its edge


def paint_head(h, d, k, ring, t):
    """Dark blue crown down to the upper edge of the eye, silver plates, a dusky blunt snout."""
    fleck = noise(d * 0.6, h * 0.6, 2)
    above = h - edge(d) + 0.5 * (fleck - 0.5)
    silver = above < 0
    crown = ramp(above, [0.0, 0.7, 2.0, 5.0], [(50, 110, 172), (36, 76, 138), (30, 54, 104), (32, 48, 84)])
    plate = ramp(-above, [0.0, 1.0, 3.0, 5.5, 8.0], [(184, 214, 240), (232, 245, 255), (242, 250, 255), (234, 246, 255), (248, 253, 255)])
    head = np.where(silver[..., None], plate, crown)
    head *= (1 + np.where(silver, 0.04, 0.16) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = silver & (d > edge_d) & (h > -4.2)
    head = mix(head, (240, 236, 253), 0.45 * behind * step(-1.0, 2.0, h))
    head = mix(head, (204, 230, 252), 0.55 * behind * step(0.0, -3.0, h) * step(0.30, 0.65, noise(d * 0.35, h * 0.35, 4)))
    crease = silver & (h < 3.2)
    head = mix(head, (134, 160, 194), 0.46 * (line < 0.17) * crease)
    head = mix(head, (255, 255, 255), 0.65 * (line > 0.17) * (line < 0.50) * behind)
    # rays of the gill membrane under the throat
    head *= (1 - 0.06 * (t > 0.84) * (t < 0.98) * (d > 7) * ((t * 24) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (255, 255, 255), 0.55 * step(GILL_RING - 0.15, GILL_RING - 0.10, ring) * (k > 2.4) * (k < 6.0) * silver)
    head = mix(head, (66, 92, 132), 0.66 * (ring > GILL_RING - 0.045) * (k > 1.4) * step(6.2, 5.4, k))
    # nostril: a wide pit in front of the eye
    head = mix(head, (14, 22, 46), 0.70 * (np.hypot((d - 2.75) / 1.2, h - 2.75) < 0.36))

    # The snout: dusky above, the short steep line of the mouth, the pale lower jaw with a dusky edge.
    over = h - mouth(d)
    lower = (d < 3.0) & (k > LIP)
    head = mix(head, (54, 72, 108), 0.80 * step(3.4, 1.6, d) * ~lower)
    head = mix(head, (228, 236, 248), 0.75 * lower)
    head = mix(head, (92, 108, 140), 0.60 * lower * step(1.0, 0.4, d))
    head = mix(head, (28, 40, 66), 0.85 * (d < 2.5) * (np.abs(over + 0.02) < 0.20))
    # the eye sits in a shallow dusky ring
    head = mix(head, (62, 86, 124), 0.50 * (socket < 1.05))
    head *= (1 - 0.08 * (socket >= 1.05) * step(1.3, 1.05, socket) * silver)[..., None]
    return head


def paint_eye(attrs):
    """Bright silver iris, blue and dusky above, a large round pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(206, 226, 244), (232, 243, 253), (184, 208, 234), (66, 100, 150)])
    colour = mix(colour, (250, 246, 232), 0.5 * (radius < 0.62))
    colour = np.where((radius < 0.53)[..., None], (7, 11, 22), colour)
    colour = np.where((radius > 0.91)[..., None], (40, 60, 94), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.10)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.02


RAY = 0.0040  # half the width of a painted ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=2.0, notch=0.0):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray. The membrane draws back
    between the tips of the rays by the share `notch` of their length."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.65 * (m.position < 0.08))
    limit = 1 - notch * (1 - (2 * m.across - 1) ** 2)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(108, 134, 170), (152, 176, 202), (142, 166, 194)]), (94, 118, 150), 0.45, leading=(70, 94, 130), notch=0.05)


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(212, 230, 248), (198, 216, 236), (184, 204, 226)]), (152, 176, 204), 0.45, seed=8, notch=0.05)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(176, 192, 210), (158, 176, 196), (142, 162, 186)]), (120, 142, 170), 0.45, seed=9, notch=0.08)


def paint_wing(m):
    """Pale grey-blue membrane between a fan of dark rays; the leading rays, close together, are nearly black."""
    front = m.position * (m.count - 1)  # counted in rays
    colour = ramp(m.along, [0.0, 0.10, 0.35, 0.75, 1.0], [(38, 54, 92), (64, 84, 118), (108, 129, 156), (124, 145, 170), (104, 125, 152)])
    colour *= (1 + 0.08 * (noise(m.position * 22, m.along * 6, 10) - 0.5))[..., None]
    colour = mix(colour, (92, 114, 146), 0.45 * step(4.0, 0.5, front))
    # between two rays the membrane is clearest in the middle
    colour *= (1 + 0.07 * (1 - 2 * np.abs(m.across - 0.5) - 0.5) * step(0.2, 0.5, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY * 0.8) & (m.along > 0.62) & (front > 1)
    colour = mix(colour, (70, 90, 124), 0.42 * twig)
    colour = mix(colour, (48, 66, 102), 0.80 * (m.ray < RAY * 1.25))
    colour = mix(colour, (26, 40, 76), 0.85 * (front < 0.42))
    limit = 1 - 0.05 * (1 - (2 * m.across - 1) ** 2)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m):
    """Dusky grey-blue, darker towards the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [CAUDAL_BASE, (152, 172, 198), (146, 166, 192), (116, 138, 168)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 112, 144), 0.24)
    colour = mix(colour, (52, 72, 108), 0.65 * step(0.88, 0.94, outer))
    limit = 1 - 0.03 * (1 - (2 * m.across - 1) ** 2)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "wing": paint_wing}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces + UNSEEN, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (96, 92, 104)), ("gills", (104, 130, 164)), ("crease", (26, 46, 92)), ("throat", (186, 208, 230))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT & (painted | ~paintkit.grow(SKIN_CUT, 3))  # nor may the ragged end keep a seam
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    def wing(clip, side, back, turn, fan, raised=0.0):
        """Holds a wing still: laid back by `back` degrees, turned on edge by `turn`, its chord closed to the share `fan`."""
        sign = dict(sides)[side]
        clip.hold(f"pectoral_{side}", "rotation", (-turn, sign * back, sign * raised))
        clip.hold(f"pectoral_{side}", "scale", (1, 1, fan))

    def folded(clip):
        for side, _ in sides:
            wing(clip, side, FOLD, 90, 0.20)

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering below the surface with small beats of the tail; the wings stay laid back.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 2.0, 55), ("tail", 4.4, 105), ("caudal_fin", 6.5, 160)], cycles=3)
    folded(idle)
    for side, sign in sides:
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=0 if sign > 0 else 180: (0, 0, s * (-3 + 5 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.9 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: two and a half beats a second, the front half nearly stiff.
    swim = animkit.Clip(0.4, 16)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 60), ("tail", 8.0, 115), ("caudal_fin", 11.5, 170)])
    folded(swim)
    for side, sign in sides:
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 3, 0))
    fold(swim, 0.012, 0.0)
    clips["swim"] = swim

    # Fleeing and gliding: the wings spread stiffly, a little raised and with their leading edge up, while the tail
    # beats eight times a second, as its lower lobe does in the water during the take-off.
    dart = animkit.Clip(0.125, 8)
    animkit.yaw_wave(dart, [("body", -2.2, 0), ("rear", 7.0, 60), ("tail", 13.0, 115), ("caudal_fin", 18.0, 170)])
    for side, sign in sides:
        wing(dart, side, -WING_SWEEP, 5, 1.0, raised=9.0)
        dart.hold(f"pelvic_{side}", "rotation", (-2, sign * -6, 0))
    fold(dart, 0.05, 0.035)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(26.0) - y(AXIS)) + 0.03
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.19 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # The upper wing stands half open and trembles; the lower one lies fanned out flat under the fish.
    flop.rotate("pectoral_right", lambda phase: (-55 - 6 * curl(phase), 50 - 12 * curl(phase), 0))
    flop.hold("pectoral_right", "scale", (1, 1, 0.62))
    wing(flop, "left", FOLD - 1, 88, 0.62)
    fold(flop, 0.03, 0.015)
    clips["flop"] = flop
    return clips


FOLD = 88.2  # degrees a wing turns back until it lies along the flank


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
