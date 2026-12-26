"""Freshwater sardinella or tawilis (Sardinella tawilis): model, texture and animations.

    python tools/species/freshwater_sardinella.py            writes the three asset files
    python tools/species/freshwater_sardinella.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the tip of the lower
jaw to the tips of the tail. Lengths `d` behind the tip of the lower jaw and heights `h` above it are given
in percent of the total length; the belly is at y = 0.2. The outline was measured on a photograph from the side
beside a ruler and checked against heaps of fresh fish. Fins lie folded on all photographs: their places follow the
build of the genus.

What tells it from the sardines of the sea: a deep body, 22 % of the length and over a quarter of it without the tail, yet
less than half as wide, with back and belly curved alike; a sharp keel of scutes along the belly; a pointed head that rises
in a straight line to the back; a very large eye; a gilded snout and a golden mark at the upper corner of the gill opening;
and no dark spots.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "freshwater_sardinella"
WIDTH, HEIGHT = 448, 176
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
TEXELS = 4.0                # to the percent, so a texel is less than a third of a millimetre of fish
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 208
SNOUT = 0.2 + 11.2 * U      # height of the tip of the lower jaw


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.85, -0.35, 0.65),
    (0.7, 1.60, -1.15, 1.15),
    (2.8, 3.00, -2.65, 2.00),
    (6.0, 4.65, -4.55, 2.90),
    (10.0, 6.30, -6.45, 3.65),
    (15.0, 7.95, -8.15, 4.30),
    (20.5, 9.35, -9.40, 4.80),
    (27.0, 10.60, -10.35, 5.10),
    (34.0, 11.30, -10.85, 5.20),
    (41.0, 11.35, -10.75, 5.05),
    (47.0, 10.90, -10.20, 4.75),
    (52.0, 10.25, -9.40, 4.40),
    (58.0, 9.20, -8.15, 3.85),
    (64.0, 7.85, -6.65, 3.15),
    (70.0, 6.40, -5.05, 2.45),
    (76.0, 5.00, -3.60, 1.70),
    (80.0, 4.25, -3.05, 1.25),
    (83.5, 3.90, -2.90, 0.92),
    (88.0, 4.05, -3.10, 0.55),
])
MOUTH_CORNER = 6.0
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (52.0, 73.5, 83.5)
AXIS = 0.50                 # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Flat sides, a rounded back, and a belly that runs out in an edge.
BODY_SHAPE = [(0.37, 0.022), (0.72, 0.105), (0.94, 0.270), (1.00, 0.510), (0.80, 0.770), (0.34, 0.945)]
TAIL_SHAPE = [(0.42, 0.040), (0.78, 0.150), (0.96, 0.320), (1.00, 0.510), (0.84, 0.760), (0.42, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.004, 0.0085, 0.0105, 0.0085, 0.0045, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it opens at the tip and falls steeply towards the eye."""
    return 0.25 - d * 2.45 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.014, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.76, 0.070), (0.95, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)

    def snout(d, sides):
        """The upper jaw ends at the mouth; behind that all points meet in the palate."""
        w, m, t = half_width(d), mouth(d), top(d)
        middle = (0, y(m) + 0.0013, z(d))
        return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)
    gill = section([17.0, 17.2, 18.4, 20.9, 22.0, 21.3, 18.2, 14.6], [(0.38, 0.026), (0.73, 0.110), (0.95, 0.275), (1.0, 0.520), (0.84, 0.770), (0.42, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0033, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.10
    fork[:, 2] += np.array([1.4, 2.0, 2.7, 3.3, 3.5, 3.1, 2.2, 1.4]) * U
    return [
        snout(0.4, [(0.44, 0.06), (0.76, 0.24), (0.95, 0.56)]),
        snout(2.8, [(0.43, 0.045), (0.76, 0.16), (0.95, 0.42)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([13.0, 13.0, 13.1, 13.3, 13.3, 12.8, 11.4, 9.6], [(0.40, 0.024), (0.74, 0.085), (0.95, 0.190), (1.0, 0.580), (0.82, 0.790), (0.42, 0.948)]),
        section([15.2, 15.2, 15.6, 16.8, 17.2, 16.6, 14.6, 12.0], [(0.39, 0.025), (0.74, 0.098), (0.95, 0.235), (1.0, 0.550), (0.83, 0.780), (0.42, 0.946)]),
        gill,
        shoulder,
        section(31.0, BODY_SHAPE),
        section(41.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 9, 11, 12
EYE = dict(d=9.5, h=1.55, radius=3.00 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (362, 2), "eye": (362, 96), "mouth": (394, 96), "gills": (402, 96), "crease": (410, 96), "throat": (418, 96), "jaw": (394, 106),
          "keel": (78, 150), "dorsal": (2, 110), "anal": (78, 110), "pectoral": (172, 110), "pelvic": (247, 110)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (37.5, 49.0)
ANAL = (62.5, 76.5)
KEEL = (23.0, 63.0)
TOOTH = 7 / TEXELS          # length of a scute: about thirty from the throat to the anal fin, as counted on the species
KEEL_IN, KEEL_OUT = 0.9, 0.65


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the jaw, y), in units."""
    # One short triangular dorsal fin with a hollow rear edge.
    bases = np.linspace(*DORSAL, 13)
    front = [(39.9, 15.0), (42.2, 18.2), (44.5, 20.7)]
    behind = [(45.4, 19.7), (46.0, 18.2), (46.6, 16.8), (47.3, 15.6), (48.1, 14.6), (49.0, 13.8), (49.9, 13.1), (50.8, 12.5), (51.7, 12.0), (52.5, 11.6)]
    dorsal = between(bases, front + behind)
    # Low and far back; its last two rays are longer than those before them and make a small lappet.
    bases = np.linspace(*ANAL, 15)
    d = np.linspace(64.6, 77.6, 13)
    drop = np.interp(d, [64.6, 65.8, 67.2, 72.0, 77.6], [1.7, 2.9, 2.8, 1.9, 1.5])
    anal = between(bases, [*((a, float(bot(a)) - b) for a, b in zip(d, drop)), (79.7, float(bot(79.7)) - 1.90), (81.2, float(bot(81.2)) - 1.45)], down=True)

    # Tail fin: deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [89.6, 90.3, 92.3, 94.9, 97.5, 99.4, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 1.0, 2.7, 4.8, 7.1, 8.8, 9.7])
    caudal = [((84.2 * U, float(y(AXIS + 3.35 * t))), ((d - 0.7 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w * (1.04 if t < 0 else 1.0))))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [4.4, 6.6, 9.2, 11.8, 13.2, 13.0]) * U
        a = np.radians(-6 + 9 * t)
        base = np.array([0.4 * t, 1.15 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.8, -0.8, 5), [(6.8, 1.4), (6.8, 0.5), (5.9, -0.4), (4.6, -1.2), (3.3, -1.6)])]
    more = dict(pad=0.012, embed=0.030)
    return {
        "dorsal": Fin(dorsal, [0, 3, 12], **more),
        "anal": Fin(anal, [0, 2, 14], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.012, embed=0.047),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([2.95 * U, y(-7.60), z(21.6)])
PECTORAL_ALONG = unit([0.26, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.35 * U, y(-10.00), z(43.0)])
PELVIC_ALONG = unit([0.20, -0.12, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0.2)), 0))
    body = model.bone("body", "root", (0, float(y(0.2)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "body", (0, float(y(top(DORSAL[1]))) - 0.013, float(z(DORSAL[1]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.013, float(z(ANAL[0]))))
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
            name = "crease" if k < 2 else "gills" if k < 5 else "throat"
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.050, range(POINTS)), (FIRST_TAIL, tail, 0.033, [0, 2, 4, 5, 7]), (FIRST_CAUDAL, caudal, 0.020, [0, 2, 4, 5, 7])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.0027), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 6), (6, 7)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own whose tip stands out in front of the upper jaw.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.0010, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(2.8, 1.012), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(-1.4)), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    fore, _, aft = chin.rings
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0105)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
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
    outer = [eye_point(EYE_RIM, a, -0.0015) for a in angles]
    inner = [eye_point(0.68, a, 0.0095) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver almost white, tinted blue as on a living fish: neutral grey would look like a dead one.

# The edge between the blue-green back and the silver flank: share of the depth below the back.
EDGE = ([0, 5, 10, 14, 20, 45, 65, 84], [0.22, 0.16, 0.155, 0.195, 0.245, 0.255, 0.29, 0.36])
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in percent of the length.
BACK = ([0.0, 0.8, 1.8, 3.2, 5.2], [(158, 184, 192), (100, 134, 150), (62, 94, 112), (40, 64, 80), (30, 46, 58)])
FLANK = ([0.0, 0.8, 2.0, 3.6, 5.6, 8.0, 11.0, 15.0],
         [(196, 210, 210), (232, 232, 214), (252, 246, 226), (244, 248, 246), (220, 236, 249), (216, 235, 252), (232, 244, 254), (246, 251, 255)])
SCALE = (7.4, 7.0)  # texels: some forty scales along the body
GOLD_SPOT = (22.2, 3.7)       # at the upper corner of the gill opening


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Scales in rows along the fish, each with a round rear end. A scale has nearly one tone, which it takes
    # from its middle, so the edge of the back follows the scales.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    cy = rows - row
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2) + 0.36 * (2 * cy - 1) ** 2
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.4 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = h - edge(d)
    above = 0.55 * above + 0.45 * np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above, *FLANK))
    # the back shimmers between green and blue, in large soft patches
    patch = 0.35 + (noise(d * 0.11, t * 5, 9) - 0.35) * step(20, 32, d)  # not yet on the nape, which goes over into the crown
    colour = np.where(dark[..., None], mix(colour, colour * (0.94, 1.06, 0.88), 0.7 * step(0.50, 0.80, patch)), colour)
    colour = np.where(dark[..., None], mix(colour, colour * (0.88, 0.90, 1.10), 0.7 * step(0.48, 0.20, patch)), colour)

    scaled = step(0.98, 0.90, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.02 / SCALE[0]).astype(float)
    shine = (cx > 0.35) * (cx < 0.80) * (np.abs(cy - 0.45) < 0.30)
    colour *= (1 + scaled * np.where(dark, 0.04 - 0.24 * rim + 0.16 * (chance - 0.5), 0.01 - 0.075 * rim + 0.05 * (chance - 0.5)))[..., None]
    # single scales glint where the back turns into the flank
    glint = 0.42 * (chance > 0.62) * step(2.6, 1.0, above) * step(80, 60, d)
    colour = mix(colour, (222, 246, 250), scaled * shine * np.where(dark, np.maximum(0.08 * chance, glint), 0.40 * chance))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.28, 0.50, 0.72, 0.86, 1.0], [0.92, 1.0, 1.02, 1.02, 1.0, 0.99, 1.0])[..., None]
    # faint sheens on the silver: rose and blue
    for seed, sheen in ((12, (226, 220, 250)), (13, (178, 220, 250))):
        colour = np.where(dark[..., None], colour, mix(colour, sheen, 0.40 * step(0.45, 0.80, noise(d * 0.10, t * 5, seed)) * step(-3.4, -5.0, above) * step(0.88, 0.70, t)))

    # the golden mark behind the upper corner of the gill opening
    spot = np.hypot((d - GOLD_SPOT[0]) / 1.9, (h - GOLD_SPOT[1]) / 1.5)
    colour = mix(colour, (232, 200, 112), 0.55 * step(1.25, 0.55, spot) * (ring > GILL_RING))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.08 * (t > 0.975) * (d > KEEL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((h * 0.9) % 1 < 0.42) | (noise(h * 1.09, d * 0.22, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(h * 0.9), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.26 * behind * (k > 1.8) * (k < 6.2))[..., None]

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (202, 210, 194)
PREOPERCLE = [(14.6, 4.0), (15.3, 1.6), (15.5, -1.8), (14.8, -4.4), (12.8, -6.0), (10.2, -6.0)]  # its edge, from the temple down and forward
SUBOPERCLE = [(15.8, -5.4), (17.8, -5.0), (19.8, -5.4), (21.4, -6.2)]  # the seam between the large plate of the gill cover and the one below
MAXILLA = [(5.2, -1.10), (6.8, -1.65), (7.8, -2.45), (7.9, -3.30), (7.2, -3.85)]  # rear outline of the bone of the upper jaw; it ends below the front half of the eye


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dark gilded crown, bright smooth plates below, gold on the cheek and the upper gill cover. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    fleck = noise(bd * 0.45, bh * 0.45, 2)
    above = h - edge(d) + 0.6 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.8, 2.4], [(150, 160, 136), (84, 98, 90), (44, 58, 62)])
    crown = mix(crown, ramp(above, *BACK), step(9.0, 16.5, bd + 3 * (fleck - 0.5)))  # the nape already has the colour of the back
    plate = ramp(-above, [0.0, 1.5, 5.0, 9.0, 13.0], [(178, 200, 188), (220, 234, 228), (220, 236, 246), (228, 242, 253), (246, 251, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.20, 0.06) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 7.5) & (h > -5.8)
    # gold: a broad patch on the upper half of the gill cover, a breath on the cheek behind the eye
    gold = np.round(step(0.15, 0.70, noise(bd * 0.26, bh * 0.26, 4)) * 3) / 3
    where = 0.55 * behind * step(1.0, 0.45, np.hypot((d - 18.4) / 4.0, (h - 1.6) / 3.4)) + 0.30 * cheek * step(-4.5, -1.5, h) * step(11.5, 13.0, d)
    head = mix(head, (255, 222, 116), where * (0.35 + 0.65 * gold))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.10 * cheek * step(1.8, 0.3, line) - 0.06 * behind * step(1.6, 0.3, line))[..., None]
    crease = (h < 4.0) & silver
    head = mix(head, (112, 130, 138), 0.60 * (line < 0.24) * crease)
    head = mix(head, (255, 254, 244), 0.60 * (line > 0.24) * (line < 0.55) * behind * crease)
    # The gill cover is smooth: only the seam above its lower plate shows.
    seam, _ = paintkit.polyline_distance(d, h, SUBOPERCLE)
    head = mix(head, (146, 164, 172), 0.50 * (seam < 0.14) * behind * (ring < GILL_RING - 0.10))
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 11) * ((t * 26) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 252, 246), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.09, ring) * (k > 2.8) * (k < 6.2) * silver)
    head = mix(head, (70, 88, 100), 0.62 * (ring > GILL_RING - 0.045) * (k > 2.2) * step(6.4, 5.6, k))

    # The snout is gilded and dusky to its tip; below it the bone of the upper jaw reaches under the eye.
    head = mix(head, (134, 124, 82), 0.65 * step(6.4, 3.4, d) * step(-2.0, -0.9, above + step(2.8, 1.0, d)))
    head = mix(head, (78, 80, 62), 0.60 * step(2.0, 0.9, d))
    jaw_line, _ = paintkit.polyline_distance(d, h, MAXILLA)
    head = mix(head, (132, 142, 142), 0.45 * (jaw_line < 0.16))
    head = mix(head, (58, 66, 70), 0.75 * (d < MOUTH_CORNER) * (h < mouth(d) + 0.30) * (k < WIDEST + 0.1))
    head = mix(head, (26, 36, 42), 0.70 * (np.abs(d - 4.0) < 0.30) * (np.abs(h - 2.45) < 0.17))  # nostril
    # the eye sits in a shallow dusky ring
    head = mix(head, (84, 96, 96), 0.60 * (socket < 1.06))
    head *= (1 - 0.13 * (socket >= 1.06) * step(1.40, 1.06, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: golden at its tip, silver below."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [0.0, 0.6, 1.2, 2.0, 3.0], [(186, 196, 190), (220, 230, 230), (230, 241, 250), (240, 248, 254), (250, 253, 255)])
    colour = mix(colour, (172, 156, 98), 0.75 * step(4.2, 0.8, d + 0.5 * k))
    colour = mix(colour, (92, 88, 64), 0.90 * step(1.1, 0.5, d))  # its tip faces upwards, into the light
    colour *= (1 + 0.05 * (noise(d * 0.75, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (92, 104, 110), 0.55 * (k < 0.18) * (d > 1.2))


def paint_eye(attrs):
    """A large eye: pale golden iris, dusky above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(246, 248, 236), (244, 240, 212), (232, 222, 178), (138, 142, 128)])
    colour = mix(colour, (255, 222, 140), 0.7 * (radius < 0.64))
    colour = np.where((radius < 0.50)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (84, 100, 112), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.22)) < 0.115)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def paint_keel(attrs):
    """The scutes: each a tooth that points backwards."""
    d, h = attrs[..., 0], attrs[..., 1]
    phase = ((d - KEEL[0]) / TOOTH) % 1
    ends = np.interp(d, [KEEL[0], KEEL[0] + 3, KEEL[1] - 4, KEEL[1]], [0.4, 1, 1, 0.4])
    colour = ramp(phase, [0.0, 0.5, 1.0], [(164, 184, 198), (220, 232, 242), (246, 251, 255)])
    return colour, h > -(0.24 + (KEEL_OUT - 0.24) * phase * ends)


RAY = 0.0028  # half the width of a painted ray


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
    """Clear with a breath of yellow; the front edge is dusky."""
    colour, shown = sheet(m, ([0.0, 0.5, 1.0], [(164, 172, 162), (206, 212, 194), (188, 195, 182)]), (132, 142, 136), 0.42, leading=(70, 84, 88))
    return mix(colour, (96, 108, 108), 0.45 * step(0.30, 0.08, m.position)), shown


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(232, 241, 244), (224, 232, 228), (214, 222, 218)]), (176, 188, 190), 0.5, seed=8, branch=2)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(136, 146, 150), (132, 141, 143), (122, 132, 135)]), (106, 118, 124), 0.5, seed=9, branch=2)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(168, 180, 184), (162, 173, 174), (148, 160, 162)]), (126, 141, 148), 0.5, leading=(98, 113, 122), seed=10, branch=2)


def paint_caudal(m):
    """Yellowish grey, dusky along the outer rays and the rear edge, darkest at the tips of the lobes."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (194, 202, 182), (156, 166, 158), (84, 94, 96)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = mix(colour, (48, 58, 66), 0.70 * step(0.62, 0.92, m.along) * step(0.45, 0.75, outer))
    colour = rays_of(m, colour, (108, 116, 108), 0.40, branch=0.5)
    colour = mix(colour, (80, 92, 98), 0.60 * step(0.87, 0.94, outer))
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
    for name, plain in (("mouth", (66, 74, 80)), ("gills", (84, 100, 106)), ("crease", (26, 60, 92)), ("throat", (140, 164, 184))):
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
        # the anal fin from behind, so that its lappet is not taken for what lies beyond the shorter rays before it
        rays = parts[name].rays[::-1] if name == "anal" else parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & rooted(fin_alpha & mask, parts[name], name))[mask]
    return colour, alpha


def rooted(shown, fin, name):
    """What of a fin hangs together: the hollow rear edges leave single texels beyond the tips of the rays."""
    if name == "anal":
        shown = shown & (sum(np.roll(shown, by, axis).astype(int) for by, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1))) > 1)
    width, height = fin.size(DENSITY)
    u, v = LAYOUT[name]
    kept = np.zeros_like(shown)
    kept[v + int(height) // 2, u:u + int(width)] = True
    kept &= shown
    while True:
        wider = paintkit.grow(kept, 1) & shown
        if (wider == kept).all():
            return kept
        kept = wider


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a tawilis never quite stops, so a light beat keeps running through the tail while the pectoral
    # fins scull in turn.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.8, 105), ("caudal_fin", 5.8, 160)], cycles=5)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 4, l)), s * 7 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.017 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.8 body lengths a second: three beats a second. The deep front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 3.8, 60), ("tail", 7.8, 115), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.012, 0.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.085, 0.020)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(0.9, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(34.0) - y(0.2))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.13 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.026, 0.006)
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
