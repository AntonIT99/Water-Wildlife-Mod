"""Lake Tanganyika sardine or kapenta (Limnothrissa miodon): model, texture and animations.

    python tools/species/lake_tanganyika_sardine.py            writes the three asset files
    python tools/species/lake_tanganyika_sardine.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the tip of the lower
jaw to the tips of the tail. Lengths `d` behind the tip of the lower jaw and heights `h` above it are given
in percent of the total length; the belly is at y = 0.2. Outline and fins were measured on three photographs of fresh
fish from the side. It comes in very large shoals, so it is built from few faces.

A slender herring of fresh water: the body is little more than a sixth of the length deep and half as wide, its back and
belly curve alike, and the head is pointed. The belly is rounded, with a low row of scutes. A bright band of silver runs
from the gill cover to the tail right below the dark back. The pelvic fins sit a little in front of the dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lake_tanganyika_sardine"
WIDTH, HEIGHT = 384, 140
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
TEXELS = 3.5                # to the percent, so a texel is a third of a millimetre of fish
DENSITY = TEXELS / U        # texels per unit
SNOUT = 0.2 + 10.2 * U      # height of the tip of the lower jaw


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.70, -0.70, 0.70),
    (0.8, 1.30, -1.25, 1.05),
    (3.0, 2.45, -2.45, 1.75),
    (6.4, 3.85, -3.85, 2.55),
    (10.5, 5.10, -5.25, 3.15),
    (15.0, 5.95, -6.55, 3.75),
    (22.0, 6.75, -8.10, 4.30),
    (30.0, 7.20, -9.40, 4.40),
    (37.5, 7.30, -10.10, 4.35),
    (44.0, 7.15, -10.20, 4.20),
    (51.0, 6.75, -9.90, 3.90),
    (60.0, 5.70, -8.80, 3.25),
    (68.0, 4.30, -7.40, 2.45),
    (75.0, 3.10, -6.00, 1.75),
    (84.0, 2.20, -4.90, 0.95),
    (88.0, 2.30, -5.00, 0.60),
])
MOUTH_CORNER = 6.4
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (60.0, 75.0, 84.0)
AXIS = -1.35                # height of the middle of the tail stalk
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Round back and belly, moderately flat sides.
BODY_SHAPE = [(0.58, 0.050), (0.91, 0.190), (1.00, 0.440), (0.88, 0.720), (0.52, 0.930)]
TAIL_SHAPE = [(0.58, 0.060), (0.91, 0.220), (1.00, 0.480), (0.86, 0.740), (0.46, 0.930)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.005, 0.007, 0.007, 0.004, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it opens at the tip, slightly turned up, and falls towards the eye."""
    return 0.20 - d * 2.35 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.80 * w, y(b + 0.42 * (m - b)), z(d)), (0.36 * w, y(b + 0.09 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.016, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.60, 0.030), (0.92, 0.130), (1.0, 0.0), (0.8, 0.0), (0.4, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)

    def snout(d, sides):
        """The upper jaw ends at the mouth; behind that all points meet in the palate."""
        w, m, t = half_width(d), mouth(d), top(d)
        middle = (0, y(m) + 0.0012, z(d))
        return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)
    gill = section([17.6, 17.9, 19.2, 22.0, 22.3, 18.6, 14.6], [(0.56, 0.045), (0.90, 0.170), (1.0, 0.440), (0.86, 0.715), (0.44, 0.920)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.10
    fork[:, 2] += np.array([1.4, 2.0, 2.8, 3.2, 2.9, 2.1, 1.4]) * U
    return [
        snout(0.8, [(0.56, 0.10), (0.92, 0.45)]),
        snout(3.0, [(0.58, 0.07), (0.92, 0.30)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([14.6, 14.6, 14.8, 15.0, 14.6, 12.6, 10.6], [(0.58, 0.040), (0.92, 0.120), (1.0, 0.600), (0.82, 0.800), (0.42, 0.940)]),
        gill,
        shoulder,
        section([32.0, 32.0, 32.0, 32.5, 32.5, 31.5, 31.0], BODY_SHAPE),
        section(46.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(68.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 8, 10, 11
EYE = dict(d=10.3, h=1.20, radius=3.05 * U)
EYE_RIM = 1.17  # the six-sided dome reaches this far beyond the eye itself, so that the round eye fits into it
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (311, 2), "eye": (312, 78), "mouth": (342, 78), "gills": (350, 78), "crease": (358, 78), "throat": (366, 78), "jaw": (342, 88),
          "keel": (70, 122), "dorsal": (2, 82), "anal": (70, 82), "pectoral": (153, 82), "pelvic": (217, 82)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (45.5, 56.5)
ANAL = (62.0, 78.5)
KEEL = (24.0, 62.0)
TOOTH = 5 / TEXELS          # length of a scute
KEEL_IN, KEEL_OUT = 0.6, 0.60


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the jaw, y), in units."""
    # One short triangular dorsal fin with a slightly hollow rear edge.
    bases = np.linspace(*DORSAL, 11)
    front = [(47.4, 9.4), (49.5, 11.8), (51.7, 14.3)]
    behind = [(52.6, 13.2), (53.4, 12.0), (54.2, 11.0), (55.1, 10.0), (56.0, 9.2), (57.0, 8.5), (57.9, 7.8), (58.8, 7.2)]
    dorsal = between(bases, front + behind)
    # Long and low.
    bases = np.linspace(*ANAL, 13)
    d = np.linspace(64.2, 81.0, 13)
    drop = np.interp(d, [64.2, 65.6, 67.2, 72.0, 81.0], [2.0, 3.7, 3.6, 2.4, 1.5])
    anal = between(bases, [(a, float(bot(a)) - b) for a, b in zip(d, drop)], down=True)

    # Tail fin: deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 17)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [90.0, 91.0, 93.6, 96.4, 98.7, 99.7, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 0.9, 2.5, 4.2, 6.0, 7.5, 8.7])
    caudal = [((84.6 * U, float(y(AXIS + 3.1 * t))), ((d - 0.6 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [4.4, 6.4, 8.8, 11.2, 12.4, 12.2]) * U
        a = np.radians(-6 + 9 * t)
        base = np.array([0.4 * t, 1.2 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.8, -0.8, 5), [(6.4, 1.3), (6.4, 0.5), (5.5, -0.4), (4.3, -1.1), (3.1, -1.5)])]
    more = dict(pad=0.012, embed=0.028)
    return {
        "dorsal": Fin(dorsal, [0, 3, 10], **more),
        "anal": Fin(anal, [0, 2, 12], **more),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.012, embed=0.045),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([2.95 * U, y(-6.15), z(21.8)])
PECTORAL_ALONG = unit([0.24, -0.12, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.60 * U, y(-9.35), z(43.8)])
PELVIC_ALONG = unit([0.20, -0.14, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(-1.4)), 0))
    body = model.bone("body", "root", (0, float(y(-1.4)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "body", (0, float(y(top(DORSAL[1]))) - 0.012, float(z(DORSAL[1]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.012, float(z(ANAL[0]))))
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
    lip, back = tip[WIDEST] * (0.94, 1, 1) + (0, 0.002, 0), hinge[WIDEST] * (0.94, 1, 1) + (0, 0.002, 0)
    low = hinge[WIDEST + 1] * (0.90, 1, 1)
    body.add([lip, lip * flip, back * flip, back], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([back, back * flip, low * flip, low], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # Front of the snout: the upper lip.
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (1, -0.6 * (j == WIDEST)) for j in (0, 1, 2, 3)], outward=(0, 0, -1),
                 island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=True)
    body.add([tip[0], tip[WIDEST], tip[WIDEST] * flip], [loft.flat[0][0] + corner + (1, 1), loft.flat[0][WIDEST] + corner + (1, -0.6), loft.flat[0][WIDEST] + corner + (2, -0.6)],
             outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.040, [0, 1, 2, 3, 4, 6]), (FIRST_TAIL, tail, 0.026, [0, 2, 3, 4, 6]), (FIRST_CAUDAL, caudal, 0.016, [0, 2, 4, 6])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.0025), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 2), (2, 4), (4, 6)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own whose tip stands out in front of the upper jaw.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.0010, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(-1.6)), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    fore, aft = chin.rings
    for side in (1, -1):
        jaw.add([fore[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="jaw", mirrored=True)
    jaw.add([fore[0], fore[0] * flip, fore[3]], [chin.flat[0][0] + chin_corner + (1, 1), chin.flat[0][0] + chin_corner + (2, 1), chin.flat[0][3] + chin_corner + (1, 0)],
            outward=(0, 0, -1), island="jaw", mirrored=True)
    floor = [p - (0, 0.004, 0) for p in (fore[0], fore[0] * flip, aft[0] * flip, aft[0])]
    jaw.add(floor, patch("mouth"), outward=(0, 1, 0), island="mouth")

    far_eye = add_eyes(body, loft)

    # The keel: an upright strip along the middle of the belly, from which the texture cuts the teeth.
    belly = np.array([ring[-1] for ring in loft.rings[GILL_RING + 1:FIRST_TAIL + 1]])
    at = (belly[:, 2] + LENGTH / 2) / U
    stops = [KEEL[0], *(d for d in at if KEEL[0] < d < KEEL[1]), KEEL[1]]
    u, v = LAYOUT["keel"]
    for a, b in zip(stops, stops[1:]):
        corners = [(a, KEEL_IN), (b, KEEL_IN), (b, -KEEL_OUT), (a, -KEEL_OUT)]
        (body if b <= JOINTS[0] else rear).add([(0, np.interp(d, at, belly[:, 1]) + h * U, float(z(d))) for d, h in corners],
                                               [(u + (d - KEEL[0]) * TEXELS, v + (KEEL_IN - h) * TEXELS) for d, h in corners], outward=(-1, 0, 0), island="keel", attrs=corners)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0115)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low six-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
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
        return spot + a * back + b * up + height * normal, eye_corner + DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(6) * 60 + 30)
    outer = [eye_point(EYE_RIM, a, -0.002) for a in angles]
    inner = [eye_point(0.72, a, 0.009) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(1.25, a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver almost white, with a breath of blue: neutral grey would look like a dead fish.

# The edge between the dark back and the silver band: share of the depth below the back.
EDGE = ([0, 5, 12, 18, 24, 45, 65, 84], [0.26, 0.22, 0.17, 0.21, 0.27, 0.29, 0.31, 0.36])
# Colours of the back from its edge upwards, by distance in percent of the length: olive grey, with a blue-green shimmer at the edge.
BACK = ([0.0, 0.7, 1.7, 3.0, 5.0], [(146, 168, 158), (98, 124, 118), (72, 92, 86), (56, 72, 66), (46, 58, 54)])
# Colours of the flank by share of the way from that edge (0) to the belly (1): the bright band, a dusky blue seam under it, the pale belly.
FLANK = ([0.0, 0.05, 0.12, 0.30, 0.37, 0.43, 0.56, 0.78, 1.0],
         [(206, 224, 222), (244, 250, 250), (255, 255, 255), (250, 253, 255), (224, 238, 250), (200, 222, 242), (228, 242, 253), (242, 251, 255), (248, 253, 255)])
SCALE = (5.0, 5.0)  # texels: over forty scales along the body


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Small scales in rows along the fish. They only hint at themselves: each has a tone of its own and a slightly darker rear edge.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2) + 0.30 * (2 * (rows - row) - 1) ** 2
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, row, 5)
    above = h - edge(d) + 0.5 * (chance - 0.5) * (ring > GILL_RING)

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above / np.maximum(edge(d) - bot(d), 0.1), *FLANK))
    # the back shimmers from olive into blue, in large soft patches
    colour = np.where(dark[..., None], mix(colour, colour * (0.84, 0.98, 1.24), 0.8 * step(0.40, 0.75, noise(d * 0.12, t * 6, 9))), colour)

    scaled = step(0.95, 0.88, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.02 / SCALE[0]).astype(float)
    colour *= (1 + scaled * np.where(dark, 0.03 - 0.24 * rim + 0.14 * (chance - 0.5), 0.01 - 0.060 * rim + 0.05 * (chance - 0.5)))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.28, 0.50, 0.72, 0.88, 1.0], [0.92, 1.0, 1.02, 1.02, 1.0, 0.98, 1.0])[..., None]
    # faint sheens on the silver: rose and blue
    for seed, sheen in ((12, (232, 222, 250)), (13, (186, 222, 255))):
        colour = np.where(dark[..., None], colour, mix(colour, sheen, 0.28 * step(0.45, 0.80, noise(d * 0.10, t * 5, seed)) * step(-2.0, -3.6, above) * step(0.90, 0.72, t)))

    # a dusky line where each fin stands on the body, and along the root of the keel
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.08 * (t > 0.970) * (d > KEEL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((h * 0.9) % 1 < 0.42) | (noise(h * 1.09, d * 0.22, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(h * 0.9), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.20 * behind * (k > 1.6) * (k < 5.0))[..., None]

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (206, 214, 212)
PREOPERCLE = [(15.6, 2.8), (16.1, 0.4), (16.2, -2.4), (15.2, -4.6), (13.6, -5.2)]  # its edge, from the temple down and forward
MAXILLA = [(6.6, -1.75), (7.6, -2.1), (8.2, -2.9), (7.9, -3.8)]  # rear outline of the bone of the upper jaw; it ends below the front of the eye


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dark crown and dusky snout, bright plates below. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    fleck = noise(bd * 0.45, bh * 0.45, 2)
    above = h - edge(d) + 0.6 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.7, 2.0], [(128, 148, 138), (72, 94, 88), (46, 62, 60)])
    plate = ramp(-above, [0.0, 1.2, 4.0, 8.0, 12.0], [(196, 206, 196), (228, 238, 240), (220, 238, 252), (228, 243, 255), (246, 251, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.18, 0.08) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[3::-1]], [p[0] for p in PREOPERCLE[3::-1]])
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 7.5) & (h > -5.2)
    # a golden sheen on the gill cover and the cheek, and the gills showing through darkly
    head = mix(head, (255, 241, 194), 0.55 * silver * (d > 7.5) * step(4.6, 0.8, np.hypot((d - 18.0) / 1.2, h - 1.2)))
    head = mix(head, (150, 178, 198), 0.26 * behind * step(1.0, 0.45, np.hypot((d - 18.6) / 2.0, (h + 1.8) / 2.0)))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.09 * cheek * step(1.6, 0.3, line) - 0.05 * behind * step(1.4, 0.3, line))[..., None]
    crease = (h < 3.0) & silver
    head = mix(head, (118, 138, 152), 0.60 * (line < 0.28) * crease)
    head = mix(head, (255, 255, 250), 0.60 * (line > 0.28) * (line < 0.62) * behind * crease)
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 9.5) * ((t * 22) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 253, 250), 0.55 * step(GILL_RING - 0.15, GILL_RING - 0.10, ring) * (k > 2.0) * (k < 5.0) * silver)
    head = mix(head, (74, 96, 112), 0.65 * (ring > GILL_RING - 0.050) * (k > 1.7) * step(5.2, 4.6, k))

    # The snout is dusky to its tip; below it the bone of the upper jaw reaches under the eye.
    head = mix(head, (112, 112, 80), 0.75 * step(5.4, 2.6, d) * step(-2.2, -0.9, above + step(2.8, 1.0, d)))
    head = mix(head, (92, 94, 70), 0.75 * step(2.2, 1.2, d))
    jaw_line, _ = paintkit.polyline_distance(d, h, MAXILLA)
    head = mix(head, (118, 130, 136), 0.30 * (jaw_line < 0.17))
    head = mix(head, (56, 64, 66), 0.55 * (d < MOUTH_CORNER) * (h < mouth(d) + 0.28) * (k < WIDEST + 0.1))
    head = mix(head, (16, 32, 40), 0.70 * (np.hypot((d - 4.0) / 1.3, h - 1.95) < 0.28))  # nostril
    # the eye sits in a shallow dusky ring
    head = mix(head, (84, 104, 112), 0.60 * (socket < 1.10) * (k > 1.7))
    head *= (1 - 0.12 * (socket >= 1.10) * step(1.35, 1.10, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: dark at its tip, silver below."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [0.0, 0.6, 1.2, 2.0, 3.0], [(196, 206, 204), (224, 234, 236), (232, 243, 252), (240, 248, 254), (250, 253, 255)])
    colour = mix(colour, (104, 104, 78), 0.80 * step(3.2, 1.1, d + 0.15 * k))
    colour *= (1 + 0.05 * (noise(d * 0.75, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (120, 132, 138), 0.45 * (k < 0.14) * (d > 1.2))


def paint_eye(attrs):
    """The very large eye: silver iris with a golden ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(248, 252, 255), (244, 249, 250), (232, 236, 228), (150, 166, 164)])
    colour = mix(colour, (246, 222, 160), 0.75 * (radius < 0.64))
    colour = np.where((radius < 0.47)[..., None], (8, 12, 18), colour)
    colour = mix(colour, (120, 138, 146), 0.8 * (radius > 0.92))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.10)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def paint_keel(attrs):
    """The low scutes: each a tooth that points backwards."""
    d, h = attrs[..., 0], attrs[..., 1]
    phase = ((d - KEEL[0]) / TOOTH) % 1
    ends = np.interp(d, [KEEL[0], KEEL[0] + 4, KEEL[1] - 4, KEEL[1]], [0.4, 1, 1, 0.4])
    colour = ramp(phase, [0.0, 0.5, 1.0], [(170, 190, 204), (222, 234, 243), (246, 251, 255)])
    return colour, h > -(0.12 + (KEEL_OUT - 0.12) * phase * ends)


RAY = 0.0030  # half the width of a painted ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=2.0):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.70 * (m.position < 0.07))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(158, 172, 170), (200, 210, 206), (172, 184, 182)]), (102, 118, 120), 0.60, leading=(80, 98, 102))


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(232, 242, 250), (222, 233, 241), (208, 221, 230)]), (170, 186, 197), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(158, 171, 180), (152, 165, 174), (140, 153, 162)]), (120, 135, 146), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(152, 166, 176), (146, 160, 170), (130, 145, 156)]), (112, 128, 140), 0.5, leading=(92, 109, 122), seed=10)


def paint_caudal(m):
    """Dusky, darker along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (192, 204, 206), (166, 180, 184), (108, 122, 128)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (116, 129, 128), 0.38, branch=0.6)
    colour = mix(colour, (104, 119, 122), 0.60 * step(0.87, 0.94, outer))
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
    for name, plain in (("mouth", (66, 74, 80)), ("gills", (112, 130, 140)), ("crease", (28, 62, 78)), ("throat", (172, 192, 206))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    for name, painter in (("eye", paint_eye), ("keel", paint_keel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, shown = painter(attrs)
        colour[mask], alpha[mask] = part[mask], shown[mask]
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
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 55), ("tail", 4.2, 105), ("caudal_fin", 6.2, 160)], cycles=5)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 4, l)), s * 7 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.018 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.6 body lengths a second: three quick beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.0, 60), ("tail", 8.0, 115), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 7, 0))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 4, 0))
    fold(swim, 0.012, 0.0)
    clips["swim"] = swim

    # Fleeing: more than six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.15, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 12, 0))
        dart.hold(f"pelvic_{side}", "rotation", (5, sign * 9, 0))
    fold(dart, 0.080, 0.018)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(0.9, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(35.0) - y(-1.4))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.13 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.024, 0.006)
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
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
