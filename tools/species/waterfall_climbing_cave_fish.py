"""Waterfall climbing cave fish (Cryptotora thamicola), the blind hillstream loach that walks up waterfalls in the caves
of Mae Hong Son in Thailand: model, texture and animations.

    python tools/species/waterfall_climbing_cave_fish.py            writes the three asset files
    python tools/species/waterfall_climbing_cave_fish.py --layout   writes a texture that shows the layout instead

An adult of 3.5 cm total length at real size: 16 units to the block, so 0.56 units from the snout to the tip of the
tail. Everything below is in hundredths of that length: `d` behind the snout, `x` to the side and `y` above the rock it
stands on; `at` turns them into units. The outline from above, the place and size of the paired fins and the colours
are measured on two photographs of a living fish on its rock; the height of the body is that of published side views.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "waterfall_climbing_cave_fish"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.56
U = LENGTH / 100
DENSITY = 2.25 / U      # texels per unit: 2.25 to a hundredth of the length, 0.16 mm each


def at(d, x, y):
    return np.array([x * U, y * U, (d - 50) * U])


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. As wide as high, drawn in behind the
# shoulders and widest again at the hips, where the ribs carry the pelvic girdle; then an even taper to a tail that is
# flattened from the sides.
OUTLINE = Profile(("top", "bot", "w"), [
    (18.0, 9.5, 0.0, 6.5),
    (27.0, 10.3, 0.0, 6.1),
    (36.0, 10.9, 0.0, 7.1),
    (48.0, 10.6, 0.3, 6.2),
    (64.0, 9.5, 1.3, 4.7),
    (84.5, 7.9, 3.0, 1.8),
])
JOINTS = (27.0, 48.0, 64.0, 84.5)   # body | mid | rear | tail | caudal fin
AXIS = 5.45                         # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. It is widest low down and flat below, like a loaf on a table.
BODY_SHAPE = [(0.43, 0.045), (0.77, 0.260), (1.00, 0.740), (0.80, 0.985)]
TAIL_SHAPE = [(0.46, 0.070), (0.86, 0.290), (1.00, 0.640), (0.58, 0.940)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the point where the texture is anchored
LIP = 3         # index of the lip on the ring of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. A broad, flat wedge with a round snout, and
# nothing where the eyes were.
HEAD = [
    [(1.5, 0.0, 4.7), (1.5, 1.9, 4.4), (1.5, 3.4, 3.4), (1.7, 3.9, 1.9), (1.9, 2.0, 1.8), (1.9, 0.0, 1.8)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(4.8, 0.0, 6.5), (4.8, 2.5, 6.1), (4.8, 4.5, 4.5), (4.8, 5.5, 1.9), (5.0, 4.3, 0.5), (5.0, 0.0, 0.4)],
    [(10.5, 0.0, 8.5), (10.5, 2.9, 8.0), (10.4, 5.1, 6.1), (10.2, 6.4, 2.6), (10.0, 5.0, 0.1), (10.0, 0.0, 0.0)],
    # rear edge of the gill cover, swept forward to the throat
    [(18.5, 0.0, 9.6), (18.4, 3.0, 9.1), (17.8, 5.2, 7.0), (16.6, 6.9, 2.9), (15.0, 5.3, 0.1), (14.4, 0.0, 0.0)],
]
STEP = (0.0, 0.0, 0.40, 0.45, 0.15, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d, shape):
    """Half ring of the trunk."""
    return np.array([at(d, fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def rings():
    head = [np.array([at(*point) for point in ring]) for ring in HEAD]
    shoulder = head[-1] - U * np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.08, 0)], axis=1)
    between = (np.array(BODY_SHAPE) + np.array(TAIL_SHAPE)) / 2
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += np.array([1.2, 2.2, 3.2, 3.2, 2.2, 1.2]) * U
    return [*head, shoulder, section(JOINTS[0], BODY_SHAPE), section(36.0, BODY_SHAPE), section(JOINTS[1], BODY_SHAPE),
            section(JOINTS[2], between), section(JOINTS[3], TAIL_SHAPE), end]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 5, 7, 8, 9

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 56), "dorsal": (56, 56), "anal": (56, 88), "pectoral": (100, 56), "pelvic": (158, 56),
          "barbel": (204, 56), "jaw": (204, 74), "arm": (2, 92), "leg": (28, 92), "mouth": (240, 56), "gills": (240, 66)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    where = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(where, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 37.0, 66.5


def fins():
    """The fins in their own planes, in hundredths. For the fins on the midline that plane is (d, y)."""
    # Dorsal: short, over the pelvic fins.
    dorsal = [((b, float(top(b)) - 0.1), tuple(t)) for b, t in zip(np.linspace(DORSAL_START, 46.0, 9), along_contour(
        [(42.6, 17.6), (44.6, 18.7), (47.0, 18.0), (49.4, 15.6), (51.0, 13.2), (51.6, 11.6)], 9))]
    # Anal: small and laid back, as it is nearly on the rock.
    anal = [((b, float(bot(b)) + 0.1), tuple(t)) for b, t in zip(np.linspace(ANAL_START, 71.5, 6), along_contour(
        [(70.4, 0.05), (73.4, 0.0), (76.0, 0.5), (77.6, 1.5), (77.8, 2.3)], 6))]
    # Tail fin: clearly forked, the lower lobe a little longer, the lobes narrowly rounded.
    contour = [(94.4, 11.0), (97.4, 11.6), (99.0, 11.0), (98.2, 9.0), (95.4, 7.0), (93.2, AXIS), (95.4, 3.9), (98.6, 2.0), (100.0, 0.4), (98.4, 0.0), (95.0, 0.4)]
    caudal = [((84.7 + 1.4 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 15), np.linspace(7.8, 3.1, 15), along_contour(contour, 15))]

    # Paired fins: p runs out from the body, q across, forward at +q. Round wings; the first rays are stout and short.
    pectoral = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(4.2, -4.3, 15), along_contour(
        [(5.4, 8.2), (9.4, 9.8), (13.6, 9.2), (17.0, 6.0), (18.3, 1.6), (17.4, -3.2), (14.2, -7.0), (9.4, -8.3), (5.2, -7.2)], 15))]
    pelvic = [((0.0, q), tuple(t)) for q, t in zip(np.linspace(3.8, -4.0, 10), along_contour(
        [(5.0, 5.6), (8.8, 5.8), (11.9, 3.9), (13.3, 0.6), (12.7, -3.0), (9.9, -5.5), (6.6, -6.0), (3.8, -5.6)], 10))]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=1.6, pad=0.45),
        "anal": Fin(anal, [0, 2, 5], embed=1.2, pad=0.40),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], embed=2.6, pad=0.45),
        "pectoral": Fin(pectoral, [0, 3, 7, 11, 14], embed=2.4, pad=0.45),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], embed=2.4, pad=0.45),
    }


# The paired fins are its legs. Each is an arched sheet: it leaves the body at the height `root`, the stout front rays
# come down on the rock and the middle stays off it. `edge` is the height of the outer end of each column.
LIMBS = {
    "pectoral": dict(bone="body", d=15.8, x=5.9, root=2.5, edge=(0.25, 0.1, 1.5, 1.1, 0.4), arm=((4.6, 9.4, 7.8), 2.6, -1.4)),
    "pelvic": dict(bone="mid", d=35.6, x=6.3, root=2.1, edge=(0.2, 0.1, 1.1, 0.4), arm=((4.1, 7.0, 4.6), 2.3, -1.0)),
}


def limb_point(limb, p, q, y):
    return at(limb["d"] - q, limb["x"] + p, y)


def add_limb(mesh, fin, limb, name, side):
    """The sheet of a paired fin, and on it the flesh at the root of the front rays, a wedge that runs out along them."""
    flip = np.array([side, 1, 1])
    corner = LAYOUT[name]
    for i, (a, b) in enumerate(zip(fin.columns, fin.columns[1:])):
        quad = [fin.inner[a], fin.inner[b], fin.outer[b], fin.outer[a]]
        heights = [limb["root"], limb["root"], limb["edge"][i + 1], limb["edge"][i]]
        mesh.add([limb_point(limb, *pq, y) * flip for pq, y in zip(quad, heights)], [fin.pixel(pq, 2.25, corner) for pq in quad],
                 outward=(0, 1, 0), island=name, attrs=[tuple(pq) for pq in quad], mirrored=side < 0)
    (front, reach, tip), height, back = limb["arm"]
    x, y = LAYOUT["arm" if name == "pectoral" else "leg"]
    foot = limb["root"] - 0.25
    toe = limb_point(limb, reach, tip, limb["root"] * 0.45 + 0.35)
    ridge = limb_point(limb, -1.5, (front + back) / 2 + 0.6, foot + height), limb_point(limb, reach * 0.5, (front + tip) / 2 - 1.2, foot + 0.45 * height)
    low = {1: (limb_point(limb, -1.5, front + 0.3, foot - 0.4), limb_point(limb, reach * 0.5, (front + tip) / 2 + 0.7, foot - 0.7)),
           -1: (limb_point(limb, -1.5, back - 1.2, foot), limb_point(limb, reach * 0.5, back + 1.2, foot - 0.6))}
    texel = lambda s, v: (x + 1 + s * 2.25 * reach, y + 1 + 9 * v)
    for way, (root, mid) in low.items():
        v = 0.0 if way > 0 else 2.0
        for points, places in (([root, mid, ridge[1], ridge[0]], [(0, v), (0.55, v), (0.55, 1), (0, 1)]), ([mid, toe, ridge[1]], [(0.55, v), (1, 1), (0.55, 1)])):
            mesh.add([point * flip for point in points], [texel(*place) for place in places], outward=(0, 1, -0.4 * way), island=f"{name}_arm",
                     attrs=places, mirrored=side < 0)


# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. The mouth is small and below.
JAW = [(1.9, 3.5, 1.85, 1.1), (5.3, 5.35, 1.85, 0.45)]
JAW_PIVOT = at(5.2, 0, 1.6)

# The six short barbels, those of the right side as points (d, x, y) from root to tip, and their width there: two under
# the snout, one at the corner of the mouth. Wider than the real ones, or they would vanish.
BARBELS = {
    "inner": ([(1.8, 1.1, 2.0), (-0.1, 1.7, 1.0)], (0.85, 0.5)),
    "outer": ([(1.9, 2.8, 2.1), (0.9, 4.5, 0.9)], (0.85, 0.5)),
    "corner": ([(4.4, 4.9, 2.0), (5.4, 6.8, 0.9)], (0.85, 0.5)),
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def add_barbel(mesh, name, side):
    """A strip that lies aslant, so that it shows from the side, from above and from the front."""
    points, widths = BARBELS[name]
    points = np.array([at(*point) for point in points])
    ahead = unit(points[1] - points[0])
    level = unit(np.cross(ahead, (0, 1, 0)))
    across = unit(level + np.cross(level, ahead)) * U
    x, y = LAYOUT["barbel"][0] + 1, LAYOUT["barbel"][1] + 1 + 4 * list(BARBELS).index(name)
    quad = [points[0] - across * widths[0] / 2, points[1] - across * widths[1] / 2, points[1] + across * widths[1] / 2, points[0] + across * widths[0] / 2]
    mesh.add([p * (side, 1, 1) for p in quad], [(x, y), (x + 6, y), (x + 6, y + 2), (x, y + 2)], outward=(0.3 * side, 1, -0.2), island="barbel",
             attrs=[(0,), (1,), (1,), (0,)], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: at(d, 0, float(top(d) + bot(d)) / 2)
    model.bone("root", None, at(50, 0, 7.2))
    body = model.bone("body", "root", at(SHOULDER, 0, 4.5))
    mid = model.bone("mid", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "mid", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # Each fin hangs on the part of the body it stands on, or it would come off when the body bends.
    model.bone("dorsal_fin_1", "mid", at(DORSAL_START, 0, float(top(DORSAL_START))))
    model.bone("anal_fin", "tail", at(ANAL_START, 0, float(bot(ANAL_START))))
    for name, limb in LIMBS.items():
        for side, sign in (("left", -1), ("right", 1)):
            model.bone(f"{name}_{side}", limb["bone"], at(limb["d"], sign * (limb["x"] - 0.6), limb["root"]))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"barbel_{side}", "body", at(2.6, sign * 2.6, 2.1))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MID else mid if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # the palate, down to the throat
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:             # the edge of the gill cover
            if 1 <= k <= 3:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]
    tip = {j: (ring[j], flat[j], j, girth[j]) for j in range(LIP + 1)}
    tip["n"] = at(0, 0, 3.0), (flat[0] + flat[LIP]) / 2, 1.8, (girth[0] + girth[LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, 2, "n"), (2, 3, "n")):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)
    body.add([ring[LIP], ring[LIP] * (-1, 1, 1), tip["n"][0]], [flat[LIP] + corner + (dx, dy) for dx, dy in ((1.5, -0.5), (3, -0.5), (2, -2.5))],
             outward=(0, -0.3, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_MID, mid), (FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.5 * U + 0.42 * wide
        sleeve = Loft([(ring - centre) * (1 - 0.25 * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a small shallow trough of its own, so that the mouth can open.
    def jaw_ring(d, w, lip, chin):
        return [at(d, 0, lip), at(d + 0.2, w, lip), at(d + 0.1, 0.84 * w, chin + 0.12 * (lip - chin)), at(d, 0, chin)]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + (4, 2) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 1.4 * U, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[1], front[2], front[2] * (-1, 1, 1), front[1] * (-1, 1, 1)], [chin.flat[0][j] + chin_corner + (dx, 0) for j, dx in ((1, 1), (2, 1), (2, 3), (1, 3))],
            outward=(0, 0, -1), island="jaw", mirrored=True)

    for name, side in (("right", 1), ("left", -1)):
        for barbel in BARBELS:
            add_barbel(model.mesh(f"barbel_{name}"), barbel, side)

    # Fins.
    parts = fins()
    midline = dict(origin=at(0, 0, 0), p_axis=(0, 0, U), q_axis=(0, U, 0), density=2.25, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, limb in LIMBS.items():
        for side, sign in (("right", 1), ("left", -1)):
            add_limb(model.mesh(f"{name}_{side}"), parts[name], limb, name, sign)

    model.add_far(loft, corner, {"body": (0, FIRST_MID), "mid": (FIRST_MID, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=(), keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    # From afar the broad head would end square: it keeps a round snout of four faces.
    for side in (1, -1):
        for corners in ((0, 2, "n"), (2, 3, "n")):
            model.far["body"].add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)
    # From afar the flesh on the paired fins and the barbels, which are thinner than a pixel, are left out.
    for name in LIMBS:
        for side in ("left", "right"):
            model.far[f"{name}_{side}"] = far = Mesh()
            far.faces = [face for face in model.mesh(f"{name}_{side}").faces if face.island == name]
    for side in ("left", "right"):
        model.far[f"barbel_{side}"] = Mesh()
    return model, parts


FAR_TOLERANCE = 0.0125

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# No pigment at all: thick, slightly clouded skin over pale muscle, mauve and rosy where the blood is behind it.
BACK_TO_BELLY = ([0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.82, 1.00],
                 [(243, 226, 236), (240, 217, 228), (236, 208, 219), (240, 208, 217), (243, 210, 217), (247, 216, 220), (250, 226, 225), (251, 232, 229)])
BLOOD = (206, 92, 98)
ROSE = (232, 158, 166)
WHITE = (250, 238, 242)
GLASS = (222, 204, 220)
FIN = [(248, 216, 221), (249, 224, 228), (247, 228, 230), (244, 230, 231)]
RAY = (252, 243, 241)


def tail_root(d, y):
    """Colour of the skin where it runs out over the tail fin. The painters of both use it, so no edge shows."""
    share = np.clip((y - bot(84.5)) / (top(84.5) - bot(84.5)), 0, 1)
    colour = ramp(share, [0.0, 0.3, 0.55, 0.8, 1.0], [(247, 219, 221), (240, 205, 212), (236, 198, 208), (239, 210, 221), (242, 222, 230)])
    arc = 86.4 + 1.5 * (1 - ((y - AXIS) / 2.6) ** 2)
    return mix(colour, (222, 148, 154), 0.42 * step(1.3, 0.3, np.abs(d - arc)) * step(2.5, 1.6, np.abs(y - AXIS)))


def paint_skin(attrs):
    x, y, z, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, y / U, z / U + 50
    wave = 0.05 * (noise(d * 0.20, t * 4, 1) - 0.5) + 0.03 * (noise(d * 0.6, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.05, 0.3, t), 0, 1), *BACK_TO_BELLY)
    colour *= (1 + 0.035 * (noise(d * 0.3, t * 5, 3) - 0.5) + 0.02 * (noise(d * 1.2, t * 26, 4) - 0.5))[..., None]
    # Along the ridge of the back the muscle stands white, with a vessel on either side of it.
    colour = mix(colour, WHITE, 0.62 * step(0.10, 0.03, t) * step(18, 26, d) * step(80, 60, d))
    colour = mix(colour, (228, 172, 184), 0.40 * step(0.05, 0.01, np.abs(t - 0.145)) * step(24, 32, d) * step(82, 60, d) * (0.5 + 0.8 * noise(d * 0.16, 1, 6)))
    # Lateral line: blood in uneven stretches, and the muscle segments faintly on either side of it.
    line = np.interp(d, [18, 48, 84], [0.44, 0.45, 0.50])
    colour = mix(colour, ROSE, 0.36 * step(0.10, 0.0, np.abs(t - line)) * (0.4 + 0.9 * noise(d * 0.17, 2, 7)) * step(19, 25, d))
    chevron = np.abs(((d + 5.5 * np.abs(t - line)) / 2.7) % 1 - 0.5)
    colour = mix(colour, (222, 172, 186), 0.24 * step(0.32, 0.48, chevron) * step(34, 46, d) * step(0.36, 0.16, np.abs(t - line)))
    # The entrails are a bluish shadow high in the flank between shoulder and hip, rosy below.
    gut = np.hypot((d - 26.5) / 8.0, (t - 0.27) / 0.15) + 0.35 * (noise(d * 0.35, t * 12, 8) - 0.5)
    colour = mix(colour, (164, 150, 178), 0.52 * step(1.05, 0.45, gut))
    colour = mix(colour, (236, 172, 176), 0.38 * step(1.0, 0.4, np.hypot((d - 32) / 12, (t - 0.72) / 0.16)))
    # Hip: the flesh over the pelvic girdle, rosy round the root of the fin.
    colour = mix(colour, (236, 160, 166), 0.42 * step(1.0, 0.3, np.hypot((d - 35.6) / 5.5, (y - 2.6) / 2.2)))
    # flushed at the foot of the dorsal fin, and a rosy edge along the belly of the tail
    colour = mix(colour, (236, 176, 184), 0.42 * step(0.09, 0.0, t) * step(36, 38, d) * step(47.5, 45.5, d))
    colour = mix(colour, (238, 174, 178), 0.30 * step(0.10, 0.0, np.abs(t - 0.86)) * step(50, 60, d) * step(84, 76, d))
    colour = mix(colour, tail_root(d, y), step(76, 84, d))
    # behind the gill cover: its shadow, a warm one, over the gills that lie there
    behind = ring - (GILL_RING + 1)
    side = step(1.0, 1.8, k) * step(4.6, 3.8, k)
    colour = mix(colour, (222, 122, 128), 0.60 * step(0.50, 0.05, behind) * side)
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """Glassy on the snout, with the brain and the white ear stones shining through behind it, and blood-red gills."""
    colour = ramp(t, [0.0, 0.25, 0.42, 0.60, 0.80, 1.0], [(238, 218, 230), (238, 212, 223), (241, 208, 217), (246, 210, 216), (250, 218, 220), (251, 230, 228)])
    colour = mix(colour, GLASS, 0.62 * step(11, 4, d) * step(0.55, 0.25, t))
    colour *= (1 + 0.035 * (noise(d * 0.45, y * 0.5, 21) - 0.5) + 0.02 * (noise(d * 1.4, y * 1.4, 22) - 0.5))[..., None]
    # Gills: a deep core with a soft rim that reaches up to the side of the crown and down to the throat.
    ragged = 0.30 * (noise(d * 0.55, y * 0.7, 23) - 0.5)
    far = np.hypot((d - 14.6) / np.where(d < 14.6, 5.0, 4.4), (y - 4.4) / 3.9) + ragged
    colour = mix(colour, (232, 146, 150), 0.72 * step(1.10, 0.45, far) * (k > 0.9))
    colour = mix(colour, BLOOD, 0.62 * step(0.75, 0.10, far) * (k > 0.9))
    arch = np.abs(((d + 0.10 * (y - 4) ** 2) / 1.6) % 1 - 0.5)
    colour = mix(colour, (184, 70, 80), 0.24 * step(0.28, 0.46, arch) * step(0.75, 0.40, far) * (k > 1))
    # a rosy band of blood across the skull, then the white patch of the ears over the shoulders
    colour = mix(colour, (232, 156, 166), 0.58 * step(1.7, 0.5, np.abs(d - 12.4 + 0.12 * x * x)) * step(0.50, 0.30, t))
    colour = mix(colour, (253, 243, 246), 0.88 * step(1.05, 0.65, np.hypot((d - 16.4) / 3.0, x / 3.1)) * (k < 1.6))
    # the brain, bluish under the thin bone
    colour = mix(colour, (190, 172, 200), 0.50 * step(1.0, 0.3, np.hypot((d - 7.6) / 2.6, x / 2.2)) * (k < 1.4))
    # rear membrane of the gill cover: paler, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.2, 1.9, k) * step(4.4, 3.8, k)
    colour = mix(colour, (248, 212, 218), 0.66 * side * step(0.16, 0.05, rim))
    colour = mix(colour, (190, 88, 98), 0.36 * side * step(0.10, 0.03, np.abs(rim - 0.25)))
    # cheek muscle, with a soft groove behind it
    groove, _ = paintkit.polyline_distance(d, y, [(8.8, 6.0), (9.4, 4.4), (8.8, 2.6), (7.6, 1.2)])
    colour = mix(colour, (226, 160, 168), 0.34 * step(0.95, 0.2, groove) * (k > 1.5))
    # fleshy lip above the mouth line
    on_lip = (d < 4.8) & (k > 2.3) & (k < 3.3)
    colour = mix(colour, (244, 196, 200), 0.60 * step(2.40, 2.75, k) * on_lip)
    colour = mix(colour, (208, 128, 134), 0.55 * step(2.80, 2.96, k) * on_lip)
    # Nostrils, only a rosy breath near the tip of the snout: anything darker would look like an eye.
    return mix(colour, (222, 172, 190), 0.55 * step(0.8, 0.3, np.hypot(d - 2.6, x - 1.9)) * (k < 1.8))


def paint_jaw(attrs):
    d, k = attrs[..., 2] / U + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.3, 2.0, 3.0], [(230, 168, 172), (244, 204, 208), (249, 220, 220), (251, 228, 226)])
    return colour * (1 + 0.03 * (noise(d, k * 3, 6) - 0.5))[..., None]


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.5, 1.0], [(244, 200, 206), (247, 214, 218), (246, 224, 226)])


def paint_arm(attrs):
    """Flesh at the root of the front rays, full of blood near the body."""
    s, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.0, 0.25, 0.6, 1.0], [(238, 166, 171), (240, 182, 186), (247, 214, 215), RAY])
    colour = mix(colour, WHITE, 0.35 * step(0.35, 0.0, np.abs(v - 1)))
    return mix(colour, (222, 150, 156), 0.22 * step(0.5, 0.0, np.minimum(v, 2 - v)) * step(0.7, 0.3, s))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def membrane(m, seed, strength=0.75, colours=FIN, width=0.62):
    """Clear, whitish skin; the rays stand whiter in it."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], colours)
    colour = mix(colour, (232, 204, 210), 0.40 * step(0.15, 0.5, m.along))
    colour *= (1 + 0.03 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    return mix(colour, RAY, strength * step(width, 0.10, m.ray))


def paint_dorsal(m, p, q, fin):
    return mix(membrane(m, 41), (240, 190, 196), 0.55 * step(0.25, 0.0, m.along)), m.inside


def paint_anal(m, p, q, fin):
    return membrane(m, 51), m.inside


def paint_caudal(m, p, q, fin):
    return mix(membrane(m, 71), tail_root(p, q), step(91.0, 87.6, p)), m.inside


def paint_limb(m, p, q, fin):
    """The front rays are thick and stand side by side, the others are fine; blood runs into the root."""
    colour = membrane(m, 81)
    colour = mix(colour, (252, 240, 238), 0.85 * step(0.30, 0.22, m.position))
    seam = step(0.22, 0.05, np.abs(m.across - 0.5))
    colour = mix(colour, (234, 198, 202), 0.45 * seam * step(0.30, 0.22, m.position) * step(0.05, 0.2, m.along))
    colour = mix(colour, (238, 172, 177), 0.75 * step(0.34, 0.02, m.along))
    return colour, m.inside


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_limb, "pelvic": paint_limb}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel), ("pectoral_arm", paint_arm), ("pelvic_arm", paint_arm)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (222, 152, 156)), ("gills", (204, 104, 110))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

SHOULDER = 16.0     # the body turns about the shoulders, which stay over the hands
HIP = 35.6


def walking(clip, shoulder, tail, tail_lag, stride, lift, sweep=0.0, stance=0.6):
    """The gait of a salamander. A standing wave: shoulders and hips turn against each other about points that stay on the
    line of travel, so that the trunk bends towards the side where hand and foot are close together; the tail follows, a
    little later the further back. A hand and the opposite foot step together: raised, they swing forward; then they stay
    on the rock while the body moves over them, for `stance` of the time. Angles in degrees.

    `sweep` lays the fins back, for swimming."""
    turn = 2 * np.pi
    # Course of each bone against the line of travel. At phase 0 the right hand comes down in front, and so the right
    # shoulder is ahead. The hips lie on the line if they turn back as much as the front has carried their joint aside.
    lead = np.exp(1j * turn * 0.03)
    course = {"body": -shoulder * lead}
    course["mid"] = -course["body"] * (JOINTS[0] - SHOULDER) / (HIP - JOINTS[0])
    course["rear"] = course["mid"] * 0.25 * np.exp(-1j * np.radians(tail_lag * 0.5))
    course["tail"] = -tail * np.exp(-1j * np.radians(tail_lag))
    course["caudal_fin"] = -1.5 * tail * np.exp(-1j * np.radians(tail_lag * 1.7))

    def heading(bone, phase):
        return float(np.real(course[bone] * np.exp(1j * turn * phase)))
    before = None
    for bone in course:
        clip.rotate(bone, lambda phase, b=bone, a=before: (0, heading(b, phase) - (heading(a, phase) if a else 0), 0))
        before = bone

    def step_of(phase):
        """How far back a limb is, -1 to 1, and how far it is raised, 0 to 1."""
        phase = phase % 1
        if phase < stance:
            return 2 * phase / stance - 1, 0.0
        s = (phase - stance) / (1 - stance)
        return np.cos(np.pi * s), np.sin(np.pi * s)
    for name, bone, middle in (("pectoral", "body", -7), ("pelvic", "mid", 5)):
        for side, sign in (("right", 1), ("left", -1)):
            offset = 0.0 if (name == "pectoral") == (side == "right") else 0.5

            def limb(phase, b=bone, s=sign, o=offset, m=middle):
                back, raised = step_of(phase + o)
                # The fin keeps its place on the rock whatever its girdle does.
                return 0, s * (sweep + m + stride * back) - heading(b, phase), s * lift * raised
            clip.rotate(f"{name}_{side}", limb)



def animations():
    clips = {}
    sine = animkit.sine

    # Standing on its fins: it breathes, the barbels feel the rock, now and then one hand shifts its grip.
    idle = animkit.Clip(3.0, 60)
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 4)) ** 1.5, 0, 0))
    idle.rotate("barbel_right", lambda phase: (0, 6 * sine(phase, 1) + 3 * sine(phase, 2, 70), 0))
    idle.rotate("barbel_left", lambda phase: (0, 6 * sine(phase, 1, 130) + 3 * sine(phase, 3, 310), 0))
    idle.rotate("pectoral_right", lambda phase: (0, 4 * sine(phase, 1, 60), 5 * max(0.0, sine(phase, 1, 60)) ** 2))
    idle.rotate("pectoral_left", lambda phase: (0, -4 * sine(phase, 1, 220), -5 * max(0.0, sine(phase, 1, 220)) ** 2))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 4 * sine(phase, 1, 90)))
    animkit.yaw_wave(idle, [("rear", 0.8, 0), ("tail", 1.6, 40), ("caudal_fin", 3.0, 90)])
    clips["idle"] = idle

    # Walking up the rock. In the game the whole fish is turned nose up, with its belly to the wall. The fins stand still
    # on it at 0.36 lengths per second, the pace of its Climb.
    climb = animkit.Clip(0.4, 16)
    walking(climb, shoulder=9.0, tail=10.5, tail_lag=50, stride=24.0, lift=17.0)
    climb.rotate("dorsal_fin_1", lambda phase: (0, 0, 4 * sine(phase, 1, 120)))
    climb.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    clips["climb"] = climb

    # Cruising just above the ground: the same steps, weaker and quicker, the fins a little laid back, the tail helping more.
    swim = animkit.Clip(0.7, 28)
    walking(swim, shoulder=6.0, tail=15.0, tail_lag=80, stride=13.0, lift=9.0, sweep=16.0)
    swim.hold("root", "position", (0, 2.4 * U, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"barbel_{side}", "rotation", (0, sign * 12, 0))
    clips["swim"] = swim

    # Fleeing: now a wave does run down the body, wide and fast, and all fins lie against it.
    dart = animkit.Clip(0.1667, 12)
    animkit.yaw_wave(dart, [("body", 5.0, 180), ("mid", 9.0, 20), ("rear", 13.0, 80), ("tail", 17.0, 140), ("caudal_fin", 18.0, 200)])
    dart.hold("root", "position", (0, 2.4 * U, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 66, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 1, 0.70))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 60, 0))
        dart.hold(f"pelvic_{side}", "scale", (0.80, 1, 0.70))
        dart.hold(f"barbel_{side}", "rotation", (0, sign * 34, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.5, 1))
    dart.hold("anal_fin", "scale", (1, 0.6, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it writhes in bursts, then lies still but for a twitch, gasping.
    flop = animkit.Clip(1.2, 36)

    def curl(phase, lag=0.0):
        beat = np.sin(2 * np.pi * 3 * phase - np.radians(lag)) * np.sin(np.pi * min(1.0, phase * 1.5)) ** 0.5
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.4 + 13 * max(0.0, -curl(phase, 38))) * U, 0))
    for bone, degrees, lag in (("body", 9, 0), ("mid", -14, 0), ("rear", -17, 20), ("tail", -19, 40), ("caudal_fin", -14, 60)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * curl(phase, l), 0))
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for name in LIMBS:   # those underneath are pressed flat
        flop.hold(f"{name}_left", "scale", (0.15, 1, 1))
        flop.rotate(f"{name}_right", lambda phase, a=30 if name == "pectoral" else 22: (0, a - 14 * max(0.0, curl(phase)), -12 + 16 * max(0.0, curl(phase, 40))))
    flop.hold("barbel_left", "scale", (0.45, 1, 1))
    clips["flop"] = flop
    return clips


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
            print(part, fin.size(2.25))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
