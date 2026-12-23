"""Pacific sardine (Sardinops sagax): model, texture and animations.

    python tools/species/pacific_sardine.py            writes the three asset files
    python tools/species/pacific_sardine.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the tip of the lower
jaw to the tips of the tail. Lengths `d` behind the tip of the lower jaw and heights `h` above it are given
in percent of the total length; the belly is at y = 0.2. Outline and fins are the mean of two photographs
of fresh fish and a scientific plate, all exactly from the side: the body is 18 % deep, but rounder than a
herring's, almost two thirds as wide as deep. The head takes up a fifth, the only dorsal fin begins at 40 %,
well before the middle, the pelvic fins sit below it, and the low anal fin lies far back. There is no
lateral line; a row of dark spots marks the edge of the blue-green back.

It swims in enormous shoals, so it is built from few faces: scales, spots, the striae of the gill cover and
the bone of the upper jaw are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pacific_sardine"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
TEXELS = 4.5                # to the percent, so a texel is less than half a millimetre of fish
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 210
SNOUT = 0.48                # height of the tip of the lower jaw


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.50, -0.65, 0.80),
    (0.6, 1.95, -1.20, 1.25),
    (2.6, 3.50, -2.75, 2.35),
    (5.2, 4.75, -4.05, 3.20),
    (8.3, 5.75, -5.20, 3.95),
    (12.0, 6.65, -6.30, 4.60),
    (16.0, 7.40, -7.15, 5.10),
    (20.0, 8.05, -7.80, 5.45),
    (27.0, 8.90, -8.50, 5.80),
    (35.0, 9.45, -8.75, 5.90),
    (40.0, 9.50, -8.60, 5.75),
    (46.0, 9.25, -8.15, 5.40),
    (51.5, 8.75, -7.45, 4.90),
    (56.0, 8.15, -6.75, 4.40),
    (62.0, 7.25, -5.60, 3.70),
    (68.0, 6.30, -4.35, 2.95),
    (74.0, 5.40, -3.15, 2.15),
    (79.0, 4.75, -2.35, 1.50),
    (84.5, 4.45, -2.05, 0.95),
    (88.0, 4.60, -2.20, 0.60),
])
MOUTH_CORNER = 5.2
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (51.5, 74.0, 84.5)
AXIS = 1.2                  # height of the middle of the tail stalk
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Rounder than a herring, and without its sharp keel.
BODY_SHAPE = [(0.50, 0.050), (0.87, 0.215), (1.00, 0.550), (0.86, 0.800), (0.47, 0.955)]
TAIL_SHAPE = [(0.54, 0.070), (0.92, 0.260), (1.00, 0.500), (0.88, 0.750), (0.50, 0.935)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.011, 0.017, 0.015, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it opens at the tip and falls steeply towards the eye."""
    return 0.45 - d * 2.80 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.84 * w, y(b + 0.40 * (m - b)), z(d)), (0.44 * w, y(b + 0.08 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.030, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.48, 0.022), (0.84, 0.115), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)

    def snout(d, sides):
        """The upper jaw ends at the mouth; behind that all points meet in the palate."""
        w, m, t = half_width(d), mouth(d), top(d)
        middle = (0, y(m) + 0.002, z(d))
        return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)
    gill = section([17.2, 17.4, 19.0, 20.6, 20.2, 17.6, 14.0], [(0.49, 0.045), (0.87, 0.205), (1.0, 0.545), (0.89, 0.790), (0.51, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.10
    fork[:, 2] += np.array([1.8, 2.6, 3.4, 3.8, 3.4, 2.6, 1.8]) * U
    return [
        snout(0.6, [(0.52, 0.10), (0.88, 0.42)]),
        snout(2.6, [(0.50, 0.07), (0.86, 0.27)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([12.0, 12.0, 12.2, 12.4, 12.0, 10.8, 9.4], [(0.48, 0.032), (0.86, 0.150), (1.0, 0.640), (0.84, 0.820), (0.46, 0.955)]),
        gill,
        shoulder,
        section([27.5, 27.5, 27.5, 27.5, 27.5, 26.8, 26.0], BODY_SHAPE),
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 8, 10, 11
EYE = dict(d=8.4, h=2.35, radius=2.15 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (408, 112), "mouth": (446, 112), "gills": (456, 112), "crease": (466, 112), "throat": (476, 112), "jaw": (446, 124),
          "dorsal": (2, 142), "anal": (74, 142), "pectoral": (172, 142), "pelvic": (250, 142)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (40.0, 50.6)
ANAL = (66.5, 79.0)


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the jaw, y), in units."""
    # One short triangular dorsal fin with a hollow rear edge.
    bases = np.linspace(*DORSAL, 13)
    front = [(42.4, 12.1), (44.6, 15.3), (46.6, 18.2)]
    behind = [(47.7, 17.6), (48.4, 15.8), (49.0, 14.2), (49.7, 13.0), (50.4, 12.1), (51.1, 11.4), (51.8, 10.8), (52.5, 10.35), (53.2, 10.0), (54.0, 9.75)]
    dorsal = between(bases, front + behind)
    # Low and far back; its last two rays are longer than those before them and make a small lappet.
    bases = np.linspace(*ANAL, 15)
    d = np.linspace(68.9, 80.3, 13)
    drop = np.interp(d, [68.9, 70.0, 71.5, 75.0, 80.3], [1.5, 2.3, 2.2, 1.6, 1.35])
    anal = between(bases, [*((a, float(bot(a)) - b) for a, b in zip(d, drop)), (82.6, float(bot(82.6)) - 1.55), (83.6, float(bot(83.6)) - 1.25)], down=True)

    # Tail fin: deeply forked, with pointed lobes, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [90.4, 91.0, 92.8, 95.0, 97.5, 99.4, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 1.0, 2.7, 4.8, 7.2, 9.0, 9.9])
    caudal = [((85.1 * U, float(y(AXIS + 3.35 * t))), ((d - 0.5 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w * (1.05 if t < 0 else 1.0))))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [4.4, 6.4, 8.8, 11.2, 12.2, 11.8]) * U
        a = np.radians(-6 + 9 * t)
        base = np.array([0.4 * t, 1.15 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.8, -0.8, 5), [(6.0, 1.3), (6.1, 0.5), (5.4, -0.4), (4.3, -1.1), (3.1, -1.5)])]
    more = dict(pad=0.018, embed=0.045)
    return {
        "dorsal": Fin(dorsal, [0, 3, 12], **more),
        "anal": Fin(anal, [0, 2, 14], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.018, embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.75 * U, y(-5.45), z(21.0)])
PECTORAL_ALONG = unit([0.26, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * U, y(-7.75), z(45.0)])
PELVIC_ALONG = unit([0.20, -0.28, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "body", (0, float(y(top(DORSAL[1]))) - 0.02, float(z(DORSAL[1]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.02, float(z(ANAL[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])

    def patch(name, count=4):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                            # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                      # the step behind the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 4 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # Palate and back of the mouth, a hair inside the lips.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    lip, back = tip[WIDEST] * (0.94, 1, 1) + (0, 0.003, 0), hinge[WIDEST] * (0.94, 1, 1) + (0, 0.003, 0)
    low = hinge[WIDEST + 1] * (0.90, 1, 1)
    body.add([lip, lip * flip, back * flip, back], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([back, back * flip, low * flip, low], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # Front of the snout: the upper lip.
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.075, range(POINTS)), (FIRST_TAIL, tail, 0.050, [0, 2, 3, 4, 6]), (FIRST_CAUDAL, caudal, 0.030, [0, 2, 3, 4, 6])):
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
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 6)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own whose tip stands out in front of the upper jaw.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.0015, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(2.6, 1.012), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(-1.6)), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    fore, _, aft = chin.rings
    for side in (1, -1):
        jaw.add([fore[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="jaw", mirrored=True)
    floor = [p - (0, 0.006, 0) for p in (fore[0], fore[0] * flip, aft[0] * flip, aft[0])]
    jaw.add(floor, patch("mouth"), outward=(0, 1, 0), island="mouth")

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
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
    outer = [eye_point(EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(0.68, a, 0.011) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(EYE_RIM, a, 0.017)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter, a little warm: under that light a neutral grey looks like lead.

# The edge between the blue-green back and the silver flank: share of the depth below the back.
EDGE = ([0, 5, 12, 16, 22, 45, 65, 84], [0.17, 0.155, 0.185, 0.21, 0.31, 0.325, 0.36, 0.42])
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in percent of the length.
BACK = ([0.0, 0.9, 2.0, 3.4, 6.0], [(74, 186, 170), (44, 146, 146), (26, 98, 110), (20, 68, 84), (18, 56, 70)])
FLANK = ([0.0, 0.7, 1.8, 3.2, 5.0, 8.0, 11.0, 14.0],
         [(204, 230, 200), (236, 240, 198), (242, 244, 218), (238, 247, 242), (228, 242, 250), (232, 244, 254), (242, 249, 255), (253, 254, 255)])
SCALE = (6.0, 5.0)  # texels
# The spots: length, radius along the fish and across it. The first row is uneven, as on every fish.
SPOTS = [(23.4, 0.85, 0.70), (27.4, 1.15, 0.85), (31.0, 1.40, 1.00), (36.0, 0.85, 0.85), (39.2, 1.10, 0.95), (42.4, 0.80, 0.85),
         (47.6, 1.25, 0.90), (52.4, 0.90, 0.85), (55.4, 0.65, 0.70), (60.4, 0.85, 0.70), (65.0, 0.55, 0.55)]
FAINT = [(25.4, 0.60, 0.55), (29.8, 0.75, 0.60), (34.2, 0.60, 0.55), (38.4, 0.55, 0.50), (45.4, 0.55, 0.50)]


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Large thin scales in rows along the fish. Each has nearly one tone, which it takes from its middle, so
    # the edge of the back follows the scales.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    column += (np.abs(rows - row - 0.5) > 0.35) * (along % 1 > 1 - 1.01 / SCALE[0])  # the rear end of a scale is round
    cx, cy = along - column, rows - row
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = h - edge(d)
    above = 0.5 * above + 0.5 * np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above, *FLANK))
    # the back shimmers between blue and green, in large soft patches
    colour = np.where(dark[..., None], mix(colour, colour * (0.84, 0.90, 1.18), 0.70 * step(0.35, 0.75, noise(d * 0.13, t * 7, 9))), colour)

    scaled = step(0.97, 0.86, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.01 / SCALE[0] - (np.abs(cy - 0.5) > 0.35) / SCALE[0]).astype(float)
    shine = (cx > 0.30) * (cx < 0.75) * (np.abs(cy - 0.5) < 0.35)
    colour *= (1 + scaled * np.where(dark, 0.04 - 0.22 * rim + 0.12 * (chance - 0.5), 0.01 - 0.07 * rim + 0.05 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 255), scaled * shine * np.where(dark, 0.04 * chance, 0.30 * chance))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.28, 0.50, 0.72, 0.86, 1.0], [0.92, 1.0, 1.02, 1.02, 0.99, 0.98, 1.0])[..., None]
    # faint sheens on the silver: violet and blue
    for seed, sheen in ((12, (236, 228, 255)), (13, (196, 226, 255))):
        colour = np.where(dark[..., None], colour, mix(colour, sheen, 0.45 * step(0.45, 0.80, noise(d * 0.10, t * 5, seed)) * step(-2.2, -3.6, above) * step(0.88, 0.70, t)))
    # The stalk is duskier, as its scales are small and the back reaches further down.
    colour *= (1 - 0.10 * step(74, 84, d) * ~dark)[..., None]

    # The spots lie just below the edge of the back, the second row a good deal lower and much fainter.
    for spots, below, strength in ((SPOTS, 0.75, 0.90), (FAINT, 3.9, 0.36)):
        for index, (at, a, b) in enumerate(spots):
            level = float(edge(at)) - below + 0.30 * (index * 2 % 5 / 2 - 1)
            reach = np.hypot((d - at) / a, (h - level) / b) + 0.35 * (noise(d * 1.6, h * 1.6, 31) - 0.5)
            colour = mix(colour, (24, 44, 54), strength * step(1.12, 0.86, reach) * (ring > GILL_RING))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.10 * (t > 0.980) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((h * 0.9) % 1 < 0.42) | (noise(h * 1.09, d * 0.22, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(h * 0.9), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.28 * behind * (k > 1.2) * (k < 5.2))[..., None]

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (134, 140, 104)
PREOPERCLE = [(13.4, 4.7), (13.9, 2.4), (13.9, -0.4), (13.2, -2.6), (11.6, -4.1), (9.2, -4.7)]  # its edge, from the temple down and forward
MAXILLA = [(1.4, 0.65), (3.4, -0.35), (5.4, -1.05), (7.1, -1.70), (7.9, -2.50), (7.7, -3.35), (6.7, -3.60), (5.4, -2.95)]  # outline of the bone of the upper jaw, paddle-shaped


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dark crown with a breath of yellow on the snout, bright plates below. Mottling comes in clusters of 2 x 2
    texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    fleck = noise(bd * 0.45, bh * 0.45, 2)
    above = h - edge(d) + 0.6 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.8, 2.4], [(76, 128, 116), (44, 88, 88), (26, 62, 70)])
    plate = ramp(-above, [0.0, 1.5, 5.0, 9.0, 12.0], [(214, 226, 204), (226, 236, 224), (228, 240, 246), (240, 247, 250), (250, 252, 252)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.22, 0.08) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 6.5) & (h > -4.8)
    # the gold that living sardines carry on snout, cheek and temple
    gold = np.round(step(0.30, 0.80, noise(bd * 0.24, bh * 0.24, 4)) * 3) / 3
    head = mix(head, (250, 230, 150), (0.42 * behind * step(-1.0, 3.5, h) + 0.36 * cheek) * gold)
    head = mix(head, (150, 142, 66), 0.55 * step(7.0, 3.0, d) * step(-0.8, 0.6, above))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.10 * cheek * step(1.6, 0.3, line) - 0.06 * behind * step(1.4, 0.3, line))[..., None]
    crease = (h < 4.2) & silver
    head = mix(head, (112, 130, 136), 0.66 * (line < 0.24) * crease)
    head = mix(head, (255, 254, 244), 0.60 * (line > 0.24) * (line < 0.55) * behind * crease)
    # The mark of a sardine: bony striae that fan out down and back over the gill cover.
    fan = np.degrees(np.arctan2(d - 13.2, 5.6 - h))
    away = np.hypot(d - 13.2, 5.6 - h)
    plate_only = behind & (away > 2.6) & (h > -4.2) & (ring < GILL_RING - 0.13) & (line > 0.5)
    phase = (fan / 9.5) % 1
    head = mix(head, (128, 146, 150), 0.52 * plate_only * (np.abs(phase - 0.5) < np.clip(1.15 / np.maximum(away, 1), 0.10, 0.24)))
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 9.5) * ((t * 26) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 252, 246), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.09, ring) * (k > 1.8) * (k < 5.2) * silver)
    head = mix(head, (54, 74, 84), 0.72 * (ring > GILL_RING - 0.045) * (k > 1.4) * step(5.4, 4.6, k))

    # The snout is dusky to its tip; below it the paddle-shaped bone of the upper jaw reaches under the eye.
    head = mix(head, (70, 84, 66), 0.75 * step(4.6, 2.4, d) * step(-2.0, -1.0, above + step(2.6, 1.0, d)))
    jaw_line, _ = paintkit.polyline_distance(d, h, MAXILLA)
    head = mix(head, (112, 124, 118), 0.46 * (jaw_line < 0.16) * (d > 2.0))
    head = mix(head, (62, 66, 58), 0.75 * (d < MOUTH_CORNER) * (h < mouth(d) + 0.30) * (k < WIDEST + 0.1))
    head = mix(head, (18, 34, 38), 0.80 * (np.hypot((d - 3.4) / 1.3, h - 3.35) < 0.30))  # nostril
    # the eye sits in a shallow dusky ring
    head = mix(head, (74, 92, 96), 0.60 * (socket < 1.06))
    head *= (1 - 0.13 * (socket >= 1.06) * step(1.40, 1.06, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: dusky yellow at its tip and along the lip, silver below."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [0.0, 0.6, 1.2, 2.0, 3.0], [(190, 192, 158), (222, 226, 206), (232, 240, 240), (242, 248, 250), (250, 252, 252)])
    colour = mix(colour, (148, 136, 68), 0.80 * step(3.2, 0.9, d + 0.5 * k))
    colour *= (1 + 0.05 * (noise(d * 0.75, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (96, 104, 88), 0.55 * (k < 0.18) * (d > 1.2))


def paint_eye(attrs):
    """A large eye: silver iris with a breath of gold, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(240, 244, 240), (238, 240, 226), (230, 222, 176), (142, 148, 124)])
    colour = mix(colour, (255, 232, 160), 0.8 * (radius < 0.66))
    colour = np.where((radius < 0.52)[..., None], (8, 12, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (84, 100, 104), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.22)) < 0.115)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


RAY = 0.0042  # half the width of a painted ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=0.6):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.70 * (m.position < 0.07))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(130, 152, 134), (172, 184, 156), (150, 164, 142)]), (96, 116, 104), 0.60, leading=(78, 100, 92))


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(234, 242, 242), (222, 232, 230), (212, 222, 218)]), (168, 182, 182), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(172, 184, 186), (164, 177, 178), (155, 168, 168)]), (134, 148, 150), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(182, 194, 188), (174, 187, 180), (158, 172, 164)]), (138, 153, 146), 0.5, leading=(104, 122, 116), seed=10, branch=2)


def paint_caudal(m):
    """Olive yellow at the base, dusky along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [CAUDAL_BASE, (172, 174, 122), (152, 158, 116), (104, 116, 96)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (104, 112, 86), 0.5, branch=0.45)
    colour = mix(colour, (88, 100, 86), 0.65 * step(0.88, 0.94, outer))
    # two long pale scales lie on the base of the fin, one on each lobe
    colour = mix(colour, (222, 230, 214), 0.60 * (np.abs(outer - 0.42) < 0.11 - 0.14 * m.along) * (m.along < 0.62))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (66, 74, 80)), ("gills", (84, 100, 106)), ("crease", (24, 62, 72)), ("throat", (172, 196, 206))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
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

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a sardine never quite stops, so a light beat keeps running through the tail while the
    # pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.8, 105), ("caudal_fin", 5.8, 160)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three small quick beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.33, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.8, 60), ("tail", 7.8, 115), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.02, 0.0)
    clips["swim"] = swim

    # Fleeing: eight beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.125, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.13, 0.03)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(35.0) - y(AXIS))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.04, 0.01)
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
