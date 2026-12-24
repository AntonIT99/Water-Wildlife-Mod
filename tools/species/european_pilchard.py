"""European pilchard, the sardine (Sardina pilchardus): model, texture and animations.

    python tools/species/european_pilchard.py            writes the three asset files
    python tools/species/european_pilchard.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the tip of the lower
jaw to the tips of the tail. Lengths `d` behind the tip of the lower jaw and heights `h` above it are given
in percent of the total length; the belly is at y = 0.2. Outline and fins are the mean of four photographs
from the side: the body is 18 % deep and two thirds as wide, nearly round, with a flat back and a fuller
belly. The head takes up a fifth, the short dorsal fin begins at 40 %, the pelvic fins sit below its hind
part, and the low anal fin lies far back.

What tells it from a herring: the round body, large scales, only thirty in a row along the flank, the ridges that
fan down over the gill cover, its golden lower part, and a row of soft dark spots below the blue back.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_pilchard"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
TEXELS = 4.5                # to the percent, so a texel is less than half a millimetre of fish
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 210
SNOUT = 0.5264              # height of the tip of the lower jaw


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.95, -0.60, 0.80),
    (0.6, 1.45, -1.10, 1.25),
    (2.6, 2.75, -2.55, 2.40),
    (5.2, 4.00, -4.15, 3.35),
    (8.5, 5.10, -5.75, 4.15),
    (12.0, 5.95, -7.10, 4.80),
    (16.0, 6.75, -8.35, 5.35),
    (20.0, 7.35, -9.25, 5.75),
    (27.0, 8.00, -10.10, 6.10),
    (34.0, 8.30, -10.20, 6.15),
    (40.0, 8.20, -9.90, 6.00),
    (46.0, 7.90, -9.30, 5.65),
    (51.5, 7.45, -8.55, 5.20),
    (57.0, 6.85, -7.65, 4.60),
    (63.0, 6.15, -6.55, 3.85),
    (69.0, 5.35, -5.40, 3.05),
    (75.0, 4.60, -4.25, 2.25),
    (80.0, 4.00, -3.40, 1.60),
    (85.5, 3.60, -2.90, 1.00),
    (89.5, 3.75, -3.05, 0.60),
])
MOUTH_CORNER = 5.4
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (51.5, 74.0, 85.5)
AXIS = 0.35                 # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Nearly round; the belly narrows to a weak, blunt keel.
BODY_SHAPE = [(0.38, 0.030), (0.74, 0.135), (0.945, 0.320), (1.00, 0.570), (0.86, 0.800), (0.46, 0.955)]
TAIL_SHAPE = [(0.42, 0.045), (0.78, 0.165), (0.96, 0.330), (1.00, 0.520), (0.87, 0.760), (0.49, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.006, 0.014, 0.018, 0.015, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it opens at the tip and falls steeply towards the eye."""
    return 0.30 - d * 2.90 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.75, 0.080), (0.95, 0.225), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)

    def snout(d, sides):
        """The upper jaw ends at the mouth; behind that all points meet in the palate."""
        w, m, t = half_width(d), mouth(d), top(d)
        middle = (0, y(m) + 0.002, z(d))
        return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)
    gill = section([16.6, 16.8, 17.5, 19.3, 20.7, 20.2, 17.4, 13.8], [(0.38, 0.030), (0.74, 0.130), (0.95, 0.310), (1.0, 0.565), (0.88, 0.795), (0.49, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.10
    fork[:, 2] += np.array([1.6, 2.2, 2.9, 3.4, 3.6, 3.2, 2.4, 1.6]) * U
    return [
        snout(0.6, [(0.44, 0.06), (0.76, 0.24), (0.95, 0.56)]),
        snout(2.6, [(0.43, 0.045), (0.76, 0.18), (0.95, 0.46)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([12.0, 12.0, 12.1, 12.3, 12.4, 12.0, 10.6, 9.2], [(0.40, 0.025), (0.74, 0.100), (0.95, 0.235), (1.0, 0.620), (0.85, 0.815), (0.47, 0.955)]),
        gill,
        shoulder,
        section([27.5, 27.5, 27.5, 27.5, 27.5, 27.5, 26.8, 26.0], BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(44.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 9, 11, 12
EYE = dict(d=8.2, h=1.40, radius=2.20 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (408, 112), "mouth": (446, 112), "gills": (456, 112), "crease": (466, 112), "throat": (476, 112), "jaw": (446, 124),
          "dorsal": (2, 142), "anal": (74, 142), "pectoral": (172, 142), "pelvic": (250, 142)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (39.5, 50.3)
ANAL = (69.5, 82.0)


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the jaw, y), in units."""
    # One short triangular dorsal fin with a hollow rear edge.
    bases = np.linspace(*DORSAL, 13)
    front = [(42.2, 10.6), (44.8, 13.4), (47.3, 16.0)]
    behind = [(48.1, 15.5), (48.6, 14.1), (49.1, 12.8), (49.7, 11.8), (50.3, 11.0), (50.9, 10.4), (51.6, 9.85), (52.3, 9.4), (53.1, 9.05), (53.9, 8.8)]
    dorsal = between(bases, front + behind)
    # Low and far back; its last two rays are longer than those before them and make a small lappet.
    bases = np.linspace(*ANAL, 15)
    d = np.linspace(71.6, 83.0, 13)
    drop = np.interp(d, [71.6, 72.7, 74.0, 78.0, 83.0], [1.4, 2.2, 2.1, 1.6, 1.35])
    anal = between(bases, [*((a, float(bot(a)) - b) for a, b in zip(d, drop)), (84.7, float(bot(84.7)) - 2.05), (85.7, float(bot(85.7)) - 1.80)], down=True)

    # Tail fin: deeply forked, with narrow pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [90.8, 91.3, 92.9, 95.1, 97.6, 99.4, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 0.9, 2.6, 4.7, 7.0, 8.8, 9.7])
    caudal = [((86.1 * U, float(y(AXIS + 3.1 * t))), ((d - 0.5 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w * (1.04 if t < 0 else 1.0))))) for t, d, w in zip(spread, far, wide)]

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
PECTORAL_ORIGIN = np.array([4.10 * U, y(-7.10), z(20.8)])
PECTORAL_ALONG = unit([0.26, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * U, y(-8.75), z(47.0)])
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
            name = "crease" if k < 2 else "gills" if k < 5 else "throat"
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
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.075, range(POINTS)), (FIRST_TAIL, tail, 0.050, [0, 2, 4, 5, 7]), (FIRST_CAUDAL, caudal, 0.030, [0, 2, 4, 5, 7])):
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
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 6), (6, 7)):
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.008)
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
# appear and the silver almost white, tinted blue as on a living fish: neutral grey would look like a dead one.

# The edge between the blue back and the silver flank: share of the depth below the back.
EDGE = ([0, 5, 12, 16, 22, 45, 65, 85], [0.20, 0.17, 0.18, 0.21, 0.30, 0.31, 0.35, 0.42])
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in percent of the length.
BACK = ([0.0, 1.0, 2.2, 3.6, 6.5], [(104, 196, 236), (62, 150, 208), (34, 100, 156), (22, 70, 112), (17, 52, 80)])
FLANK = ([0.0, 0.7, 1.8, 3.4, 6.0, 9.0, 12.0, 15.0],
         [(190, 226, 240), (244, 247, 220), (226, 243, 246), (204, 234, 255), (180, 219, 255), (186, 223, 255), (210, 235, 255), (240, 249, 255)])
SCALE = (10.0, 9.0)  # texels: thirty scales along the body, half as many as on a herring
# The spots: length, radius along the fish and across it. Soft and round, smaller towards the tail.
SPOTS = [(22.7, 1.15, 1.05), (27.6, 0.85, 0.80), (31.2, 1.10, 0.95), (36.6, 0.95, 0.80), (40.0, 0.75, 0.75), (45.4, 1.00, 0.85),
         (50.8, 0.75, 0.70), (54.6, 0.80, 0.70), (60.8, 0.60, 0.55)]


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Large loose scales in rows along the fish, each with a round rear end. A scale has nearly one tone, which
    # it takes from its middle, so the edge of the back follows the scales.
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
    # the back shimmers from blue into green, in large soft patches
    colour = np.where(dark[..., None], mix(colour, colour * (0.80, 1.10, 0.86), 0.75 * step(0.42, 0.78, noise(d * 0.12, t * 6, 9))), colour)

    scaled = step(0.98, 0.90, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.02 / SCALE[0]).astype(float)
    shine = (cx > 0.45) * (cx < 0.80) * (np.abs(cy - 0.45) < 0.28)
    colour *= (1 + scaled * np.where(dark, 0.04 - 0.30 * rim + 0.16 * (chance - 0.5), 0.01 - 0.085 * rim + 0.05 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 255), scaled * shine * np.where(dark, 0.10 * chance, 0.45 * chance))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.28, 0.50, 0.72, 0.86, 1.0], [0.92, 1.0, 1.02, 1.02, 1.0, 0.99, 1.0])[..., None]
    # faint sheens on the silver: rose and blue
    for seed, sheen in ((12, (212, 218, 255)), (13, (166, 214, 255))):
        colour = np.where(dark[..., None], colour, mix(colour, sheen, 0.45 * step(0.45, 0.80, noise(d * 0.10, t * 5, seed)) * step(-2.4, -4.0, above) * step(0.88, 0.70, t)))

    # One row of spots, just below the edge of the back.
    for index, (at, a, b) in enumerate(SPOTS):
        level = float(edge(at)) - 0.55 + 0.25 * (index * 2 % 5 / 2 - 1)
        reach = np.hypot((d - at) / a, (h - level) / b)
        colour = mix(colour, (38, 66, 98), (0.70 - 0.035 * index) * step(1.35, 0.60, reach) * (ring > GILL_RING))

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
    colour *= (1 - 0.28 * behind * (k > 1.8) * (k < 6.2))[..., None]

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (172, 178, 158)
PREOPERCLE = [(12.9, 3.6), (13.4, 1.4), (13.5, -1.4), (12.9, -3.8), (11.4, -5.3), (9.0, -5.6)]  # its edge, from the temple down and forward
MAXILLA = [(3.0, -0.75), (5.0, -1.55), (6.6, -2.10), (7.5, -2.95), (7.2, -3.90), (6.2, -4.05), (5.2, -3.25)]  # rear outline of the bone of the upper jaw; it ends below the front half of the eye


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dark blue crown, bright plates below, gold on the cheek and the lower gill cover. Mottling comes in
    clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    fleck = noise(bd * 0.45, bh * 0.45, 2)
    above = h - edge(d) + 0.6 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.8, 2.4], [(82, 134, 150), (46, 92, 118), (28, 62, 88)])
    plate = ramp(-above, [0.0, 1.5, 5.0, 9.0, 13.0], [(158, 190, 206), (208, 230, 242), (208, 233, 255), (220, 240, 255), (244, 251, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.20, 0.07) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 6.5) & (h > -5.4)
    # gold: on the lower half of the gill cover, on the cheek below the eye and a glint on the temple
    gold = np.round(step(0.20, 0.75, noise(bd * 0.26, bh * 0.26, 4)) * 3) / 3
    where = 0.52 * behind * step(1.0, -4.0, h) * step(0.93, 0.78, t) + 0.40 * cheek * step(0.5, -1.5, h) + 0.55 * behind * step(1.4, 0.4, np.abs(h - 3.2)) * step(16.5, 15.0, d)
    head = mix(head, (255, 230, 142), where * (0.35 + 0.65 * gold))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.10 * cheek * step(1.6, 0.3, line) - 0.06 * behind * step(1.4, 0.3, line))[..., None]
    crease = (h < 3.2) & silver
    head = mix(head, (112, 132, 148), 0.62 * (line < 0.24) * crease)
    head = mix(head, (255, 254, 244), 0.60 * (line > 0.24) * (line < 0.55) * behind * crease)
    # The mark of a sardine: fine bony ridges that fan down over the lower gill cover.
    fan = np.degrees(np.arctan2(d - 14.0, 3.4 - h))
    away = np.hypot(d - 14.0, 3.4 - h)
    ridged = behind & (away > 3.4) & (h > -6.6) & (fan < 50) & (ring < GILL_RING - 0.12) & (line > 0.5)
    phase = (fan / 9.0) % 1
    head = mix(head, (126, 134, 134), 0.40 * ridged * (np.abs(phase - 0.5) < np.clip(1.15 / np.maximum(away, 1), 0.10, 0.22)))
    # rays of the gill membrane under the throat
    head *= (1 - 0.08 * (t > 0.86) * (t < 0.98) * (d > 9.5) * ((t * 26) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (252, 252, 246), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.09, ring) * (k > 2.8) * (k < 6.2) * silver)
    head = mix(head, (58, 78, 98), 0.70 * (ring > GILL_RING - 0.045) * (k > 2.2) * step(6.4, 5.6, k))

    # The snout is dusky to its tip; below it the bone of the upper jaw reaches under the eye.
    head = mix(head, (54, 82, 100), 0.80 * step(5.0, 2.8, d) * step(-1.8, -0.9, above + step(2.6, 1.0, d)))
    jaw_line, _ = paintkit.polyline_distance(d, h, MAXILLA)
    head = mix(head, (112, 126, 136), 0.46 * (jaw_line < 0.16))
    head = mix(head, (58, 68, 78), 0.75 * (d < MOUTH_CORNER) * (h < mouth(d) + 0.30) * (k < WIDEST + 0.1))
    head = mix(head, (16, 32, 46), 0.70 * (np.hypot((d - 3.9) / 1.3, h - 2.35) < 0.24))  # nostril
    # the eye sits in a shallow dusky ring
    head = mix(head, (74, 92, 104), 0.60 * (socket < 1.06))
    head *= (1 - 0.13 * (socket >= 1.06) * step(1.40, 1.06, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: dusky with a breath of yellow at its tip, silver below."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [0.0, 0.6, 1.2, 2.0, 3.0], [(186, 196, 190), (220, 230, 230), (230, 241, 250), (240, 248, 254), (250, 253, 255)])
    colour = mix(colour, (138, 134, 96), 0.80 * step(2.8, 0.8, d + 0.5 * k))
    colour *= (1 + 0.05 * (noise(d * 0.75, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (92, 104, 110), 0.55 * (k < 0.18) * (d > 1.2))


def paint_eye(attrs):
    """A large eye: silver iris with a breath of gold, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(244, 250, 255), (240, 246, 248), (228, 232, 222), (138, 152, 158)])
    colour = mix(colour, (255, 236, 184), 0.7 * (radius < 0.64))
    colour = np.where((radius < 0.50)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.92)[..., None], (84, 100, 112), colour)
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
    return sheet(m, ([0.0, 0.5, 1.0], [(140, 160, 170), (184, 200, 204), (160, 178, 186)]), (104, 124, 138), 0.60, leading=(84, 104, 118))


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(230, 241, 250), (218, 231, 241), (206, 220, 230)]), (164, 181, 194), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(170, 186, 198), (162, 178, 190), (152, 168, 181)]), (130, 147, 160), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(168, 186, 200), (160, 178, 192), (144, 162, 178)]), (122, 141, 157), 0.5, leading=(92, 112, 130), seed=10, branch=2)


def paint_caudal(m):
    """Dusky grey, darker along the rear edge and on the outer rays, with a breath of yellow at the base."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (186, 196, 188), (164, 178, 180), (104, 122, 132)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (108, 126, 134), 0.5, branch=0.45)
    colour = mix(colour, (94, 112, 124), 0.65 * step(0.88, 0.94, outer))
    # two long pale scales lie on the base of the fin, one on each lobe
    colour = mix(colour, (214, 230, 238), 0.60 * (np.abs(outer - 0.42) < 0.11 - 0.14 * m.along) * (m.along < 0.62))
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
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        # the anal fin from behind, so that its lappet is not taken for what lies beyond the shorter rays before it
        rays = parts[name].rays[::-1] if name == "anal" else parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays))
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
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.8, 105), ("caudal_fin", 5.8, 160)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two body lengths a second: two and a half small beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.4, 14)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 3.8, 60), ("tail", 7.8, 115), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.02, 0.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 10)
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
    rest = float(half_width(34.0) - y(AXIS))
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
