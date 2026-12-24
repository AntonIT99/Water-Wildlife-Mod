"""Sucker head (Garra gotyla): model, texture and animations.

    python tools/species/sucker_head.py            writes the three asset files
    python tools/species/sucker_head.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in
percent of the total length, measured from Francis Day's plate of the species and from photographs of
living fish from the side and from above; the belly is at y = 0.2. The body is 17 % deep and 15.5 % wide,
nearly a cylinder with a level underside, and stays deep to the tail: the stalk still has 10 %. The scales
end at 81.5 %, the dorsal fin begins at 35.5 %, well before the pelvic fins at 44 %.

What makes the genus is the head: a blunt snout whose fleshy cap is set off by a groove across it,
behind the groove a low knob, tubercles on both, and the mouth wholly on the underside with the round
sucking disc of the lower lip behind it. Groove and knob are part of the skin, the disc is a pad of its own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "sucker_head"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.24
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent, so a texel is a third of a millimetre of fish
EYE_DENSITY = 5.6 / U
SNOUT = 0.2 + 5.6 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.20, -1.25, 2.90),
    (1.1, 2.75, -1.90, 4.10),
    (2.7, 3.15, -2.20, 5.00),     # the groove across the snout
    (3.9, 5.75, -2.30, 5.45),     # the knob behind it
    (5.0, 6.35, -2.35, 5.75),
    (11.0, 8.50, -2.85, 6.55),
    (16.0, 9.45, -3.30, 7.05),
    (21.0, 10.30, -3.95, 7.45),
    (29.0, 11.40, -5.10, 7.75),
    (36.0, 11.80, -5.60, 7.60),
    (41.0, 11.55, -5.60, 7.15),
    (50.0, 10.35, -5.05, 5.70),
    (57.0, 9.15, -4.30, 4.50),
    (64.0, 8.10, -3.55, 3.60),
    (70.0, 7.45, -3.10, 3.00),
    (81.0, 6.90, -2.85, 2.05),
    (85.0, 7.10, -3.05, 1.60),
])
JOINTS = (57.0, 70.0, 81.0)       # body | rear | tail | caudal fin; the dorsal fin ends well before the first
AXIS = 2.0                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Round above, level below, for the fish
# clings to stones with that side.
HEAD_SHAPE = [(0.42, 0.030), (0.76, 0.110), (0.95, 0.240), (1.00, 0.64), (0.92, 0.88), (0.62, 0.990)]
BODY_SHAPE = [(0.38, 0.035), (0.71, 0.135), (0.93, 0.300), (1.00, 0.55), (0.91, 0.80), (0.60, 0.972)]
REAR_SHAPE = [(0.40, 0.040), (0.72, 0.145), (0.93, 0.310), (1.00, 0.53), (0.90, 0.76), (0.57, 0.945)]
TAIL_SHAPE = [(0.64, 0.085), (0.64, 0.085), (0.98, 0.310), (1.00, 0.53), (0.70, 0.90), (0.70, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.006, 0.013, 0.014, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rounded(ring, sweep):
    """Sweeps the sides of a ring back by up to `sweep` percent: the snout is round seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += sweep * U * (ring[:, 0] / ring[:, 0].max()) ** 2
    return ring


def rings():
    front = section(5.0, [(0.42, 0.020), (0.74, 0.060), (0.94, 0.130), (1.00, 0.64), (0.92, 0.88), (0.62, 0.990)])
    # Only the middle of the ring is the knob: it reaches forward over the groove, which fades out at the sides.
    front[0], front[1] = (0, y(5.75), z(3.75)), (2.35 * U, y(5.45), z(3.95))
    front[2, 2] = z(4.8)
    cheek = section([16.0, 16.0, 16.0, 16.0, 16.0, 15.6, 14.4, 13.4], [(0.40, 0.025), (0.74, 0.075), (0.94, 0.140), (1.0, 0.66), (0.92, 0.87), (0.62, 0.985)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 10.6
    eye = section([at, at, at, at, at, 10.4, 9.8, 9.2], [(0.41, 0.025), (0.75, 0.070), (0.95, 0.14), (1.0, 0.65), (0.92, 0.87), (0.62, 0.99)])
    for k in (3, 4):
        eye[k] = front[k] + (cheek[k] - front[k]) * (at - 5.0) / 11.0
    gill = section([20.6, 20.6, 20.8, 21.7, 22.7, 21.9, 19.6, 17.0], [(0.38, 0.032), (0.72, 0.120), (0.93, 0.260), (1.0, 0.56), (0.93, 0.81), (0.62, 0.975)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.4, 2.8, 2.8, 3.4, 3.4, 2.8, 2.8, 2.4]) * U
    return [
        rounded(section(0.0, [(0.45, 0.08), (0.80, 0.25), (0.98, 0.42), (1.00, 0.62), (0.88, 0.85), (0.55, 0.98)]), 1.0),
        rounded(section(1.1, [(0.44, 0.05), (0.78, 0.18), (0.97, 0.38), (1.00, 0.64), (0.92, 0.87), (0.60, 0.985)]), 1.4),
        rounded(section(2.7, [(0.44, 0.02), (0.78, 0.08), (0.96, 0.28), (1.00, 0.64), (0.92, 0.88), (0.62, 0.990)]), 1.3),
        front,
        eye,
        cheek,
        gill,
        shoulder,
        section([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 29.0, 27.5], BODY_SHAPE),
        section(41.0, BODY_SHAPE),
        section(50.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


FRONT_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 11, 12, 13
EYE = dict(d=11.0, h=4.45, radius=1.95 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.24    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (466, 2), "disc": (466, 36), "gills": (496, 36), "barbel": (466, 78),
          "dorsal": (2, 156), "anal": (100, 156), "pectoral": (176, 156), "pelvic": (262, 156)}
PATCH = 6  # side of the plain patch for the gill slit

DORSAL_START, DORSAL_END = 35.5, 49.5
ANAL_START, ANAL_END = 62.4, 69.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # High and pointed, with a hollow rear edge: two short rays lean on the longest.
    bases = np.concatenate([[DORSAL_START, 36.4], np.linspace(37.4, DORSAL_END, 8)])
    dorsal = between(bases, [(40.8, 16.4), (45.2, 21.0), (48.8, 24.4), (50.2, 22.4), (51.2, 20.2), (52.1, 18.3), (53.1, 16.7), (54.2, 15.4), (55.4, 14.3), (56.6, 13.3)])
    bases = np.concatenate([[ANAL_START, 63.0], np.linspace(63.7, ANAL_END, 7)])
    anal = between(bases, [(65.6, -8.6), (69.0, -12.2), (71.6, -14.3), (72.8, -13.6), (73.5, -12.2), (74.0, -10.6), (74.4, -9.1), (74.8, -7.7), (75.3, -6.4)], down=True)

    # Tail fin: clearly forked, the lobes broad and pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [91.8, 92.7, 95.0, 97.3, 98.8, 99.7, 99.9, 98.9])
    wide = np.interp(np.abs(spread), share, [0, 1.6, 4.0, 6.5, 8.6, 10.3, 11.3, 11.7])
    caudal = [(((81.6 + 0.8 * (1 - abs(t))) * U, y(AXIS + 4.1 * t)), ((d + 0.23 * (t < 0)) * U, y(AXIS + np.sign(t) * w * (1.04 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):  # a broad fan with a bluntly pointed upper corner
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.6, 10.2, 12.8, 14.6, 15.6, 15.4, 13.8]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -10, 8]))
        base = np.array([0.4 * t, 1.7 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.8, 3.6), (12.4, 3.4), (13.2, 1.8), (13.0, 0.0), (11.8, -1.9), (9.9, -3.3), (7.4, -3.9)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.4, -1.4, 7), pelvic_tips)]
    more = dict(pad=0.013, embed=0.032)
    return {
        "dorsal": Fin(dorsal, [0, 2, 9], **more),
        "anal": Fin(anal, [0, 2, 8], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.013, embed=0.055),
        "pectoral": Fin(pectoral, [0, 5, 11], pad=0.013, embed=0.055),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. They are spread level
# to the sides, close over the bottom: with them the fish presses itself onto a stone in the current.
PECTORAL_ORIGIN = np.array([6.35 * U, y(-1.9), z(21.6)])
PECTORAL_ALONG = unit([0.76, -0.15, 0.62])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 0.50, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.9 * U, y(-4.5), z(44.2)])
PELVIC_ALONG = unit([0.56, -0.12, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.45, -0.42]), PELVIC_ALONG))

# The two short barbels of the right side, root and tip: before the mouth and at its corner. Length, distance from the middle, height.
BARBELS = [((3.5, 4.5, -1.2), (4.7, 5.3, -3.8)), ((7.3, 5.3, -1.9), (8.3, 5.7, -3.9))]
DISC = dict(d=10.7, long=4.5, wide=4.6)      # the sucking disc: its middle and its half axes


def add_barbels(mesh):
    for side in (1, -1):
        for number, ends in enumerate(BARBELS):      # all four show the same texels
            root, tip = (np.array([x * U, y(h), z(d)]) for d, x, h in ends)
            across = np.array([0.15, 0.1, 1.0]) * U
            x, v = np.array(LAYOUT["barbel"]) + 2
            corners = [(root - 0.50 * across, 0, -1), (tip - 0.22 * across, 1, -1), (tip + 0.22 * across, 1, 1), (root + 0.50 * across, 0, 1)]
            mesh.add([p * (side, 1, 1) for p, _, _ in corners], [(x + 12 * a, v + 2 + 2 * s) for _, a, s in corners], outward=(side, 0.4, 0),
                     island="barbel", attrs=[(a, s) for _, a, s in corners], mirrored=side < 0 or number > 0)


def underside(x, d):
    """Height of the skin below the head at a distance `x` from the middle, both in percent."""
    w, high, low = half_width(d) / U, top(d), bot(d)
    shares, depths = [0, 0.62, 0.92, 1.0], [1.0, 0.988, 0.875, 0.65]
    return high - (high - low) * np.interp(x / w, shares, depths)


def add_disc(jaw):
    """The sucking disc: a low oval pad, its slope the fringed lip and its level middle the callous cushion."""
    left, up = np.array(LAYOUT["disc"]) + 2
    angles = np.radians([0, 45, 90, 135, 180])       # from the front round the right side to the rear

    def oval(share, proud):
        points = []
        for angle in angles:
            x, d = max(0.0, DISC["wide"] * share * np.sin(angle)), DISC["d"] - DISC["long"] * share * np.cos(angle)
            h = min(underside(x, d), underside(0, d) + 0.6) - proud
            points.append((np.array([x * U, y(h), z(d)]), (left + x * 4, up + (d - DISC["d"] + DISC["long"]) * 4), (x / DISC["wide"], (d - DISC["d"]) / DISC["long"])))
        return points

    foot, pad = oval(1.0, -0.12), oval(0.76, 0.62)
    faces = [([foot[i], foot[i + 1], pad[i + 1], pad[i]], True) for i in range(4)] + [([pad[0], pad[1], pad[3], pad[4]], False), ([pad[1], pad[2], pad[3]], False)]
    for side in (1, -1):
        for corners, slope in faces:
            more = dict(inside=(0, y(-1.0), z(DISC["d"]))) if slope else dict(outward=(0, -1, 0))
            jaw.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], island="disc", attrs=[a for _, _, a in corners], mirrored=side < 0, **more)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(2.5)), 0))
    body = model.bone("body", "root", (0, float(y(2.5)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-2.8)), float(z(DISC["d"] + DISC["long"]))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The snout falls steeply, so its rings get room on the texture by their distance along the profile, not along the fish.
    ahead = 0.0
    for i in range(FRONT_RING, 0, -1):
        near, far = loft.rings[i], loft.rings[i - 1]
        ahead += max(0.0, np.hypot(near[0, 1] - far[0, 1], near[0, 2] - far[0, 2]) - (near[0, 2] - far[0, 2])) * DENSITY
        loft.flat[i - 1][:, 0] -= ahead
    corner = np.array(LAYOUT["skin"]) + (4, 0) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d + 1.5 * (d < 5)))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout, in upright strips: it bends back to the sides, not upwards.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 6, 7], [1, 2, 5, 6], [2, 3, 4, 5]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner - (0 if 1 < j < 6 else 1.5, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.026 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 3, 4, 5, 7]     # all corners of the flank, or a dark slit opens there
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    add_disc(jaw)
    far_eye = add_eyes(body, loft)
    add_barbels(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # The mouth is on the level underside, so there is no lower jaw to replace: ring 0 stands for it.
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0135)
    for side in (1, -1):    # the blunt front of the snout, which is left open otherwise
        model.far["body"].add([tip[j] * (side, 1, 1) for j in (0, WIDEST, POINTS - 1)], [loft.flat[0][j] + corner for j in (0, WIDEST, POINTS - 1)],
                              outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((FRONT_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (FRONT_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.004), circle(0.80, 0.015)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.010)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth: the scales themselves, and the net of their edges.
PLATE = ([0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.54, 0.64, 0.76, 1.00],
         [(92, 88, 46), (104, 98, 50), (120, 112, 58), (152, 142, 76), (208, 196, 112), (236, 226, 144), (240, 230, 166), (244, 234, 186), (248, 238, 206), (250, 242, 220)])
NET = ([0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.54, 0.64, 0.76, 1.00],
       [(46, 43, 24), (50, 47, 26), (58, 54, 30), (74, 69, 38), (106, 98, 56), (130, 120, 74), (156, 144, 96), (182, 168, 122), (222, 208, 170), (242, 230, 204)])
LATERAL_LINE = ([20.0, 26.0, 34.0, 44.0, 55.0, 64.0, 72.0, 86.0],
                [4.9, 4.0, 3.3, 2.9, 2.6, 2.4, 2.2, 2.0])
FIRST_SCALE = 20.5                              # where the columns of scales are counted from
COLUMNS = ((20, 8), (14, 6))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([20, 40, 57, 70, 81], [2.35, 2.55, 2.0, 1.65, 1.5])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(d, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = np.floor((d - FIRST_SCALE) * U * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(d, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    above = -row * np.interp(d, *ROW)           # height over the lateral line, measured round the body

    plate, net = ramp(t, *PLATE), ramp(t, *NET)
    plate *= (1 + 0.14 * (chance - 0.5) * step(1.0, 0.7, t))[..., None]
    # Each scale has a yellower field before its rear edge.
    glint = step(0.15, 0.45, u) * step(0.50, 0.24, v) * step(0.66, 0.50, t)
    plate = mix(plate, mix(plate, (240, 222, 116), 0.50), 0.50 * glint)
    # Dusky clouds take whole scales, thickest on back and upper flank, and fade out below.
    clouds = step(0.46, 0.66, 0.68 * noise(i * 0.42, j * 0.62, 21) + 0.32 * chance)
    plate = mix(plate, (66, 62, 36), 0.56 * clouds * np.interp(t, [0.0, 0.30, 0.50, 0.66], [0.80, 0.85, 0.60, 0.0]))

    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.60 * step(0.30, 0.05, u))
    strength = np.interp(t, [0.0, 0.40, 0.55, 0.72, 0.85], [0.80, 0.78, 0.64, 0.42, 0.18])
    colour = mix(plate, net, strength * edge)

    # A dark band gathers along the middle of the flank and grows stronger towards the tail. There it is made
    # of lines between the rows of scales, and ends in a black blotch before the tail fin.
    ragged = noise(d * 0.45, above * 0.8, 17) - 0.5
    band = step(3.6, 1.2, np.abs(above + 0.3) + 1.8 * ragged) * step(22, 30, d)
    lines = step(0.20, 0.42, v)
    colour = mix(colour, (60, 59, 50), band * np.interp(d, [24, 36, 56, 72], [0.18, 0.42, 0.46, 0.44]))
    colour = mix(colour, (44, 42, 32), band * lines * np.interp(d, [44, 58, 70], [0.0, 0.42, 0.56]))
    away = (np.abs((d - 77.0) / 3.6) ** 4 + np.abs((above + 0.2) / 2.8) ** 4) ** 0.25 + 0.34 * (noise(d * 0.8, above * 0.9, 27) - 0.5)
    colour = mix(colour, (40, 38, 32), 0.84 * step(1.08, 0.86, away))
    # Single scales of the upper flank glow orange.
    spark = (paintkit.cell_random(i, j, 23) > 0.84) & (u > 0.40) & (rim > 1.0) & (v < 0.10 + 0.16 * chance) & (d > 24) & (d < 72) & (above > -2.8) & (above < 6.2)
    colour = mix(colour, (232, 140, 58), (0.40 + 0.35 * chance) * spark)
    # lateral line: a pale pore on each of its scales
    pore = (j == 0) & (rim > 1.4) & (rim < 3.4) & (d > 23) & (d < 80)
    colour = mix(colour, (226, 218, 168), 0.36 * pore * (v <= 0.16) * (d < 72))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.98, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.08 * (t > 0.980) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, the black mark at its upper corner, and the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (36, 36, 34), 0.82 * step(1.15, 0.75, np.hypot((d - 23.6) / 1.15, (h - 5.7) / 1.25)))
    colour = mix(colour, (222, 194, 116), 0.60 * step(1.1, 0.75, np.hypot((d - 22.6) / 1.5, (h + 1.9) / 1.8)))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL - 0.10 + 0.32 * paintkit.cell_random(j, 7, 19)
    root = ramp(t, [0.0, 0.25, 0.45, 0.60, 1.0], [(124, 118, 58), (196, 184, 88), (200, 184, 92), (212, 196, 106), (216, 202, 130)])
    colour = mix(colour, root, 0.90 * step(ends, ends + 0.22, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x / U, h, d, k, ring, t), colour)


# Where the tubercles sit, as (ring, point): on the fleshy cap before the groove, on the brow of the knob, and in a row to the nostril.
TUBERCLES = [(0.55, 0.7), (0.60, 1.9), (0.55, 3.1), (1.10, 0.35), (1.15, 1.4), (1.20, 2.35), (1.10, 3.2), (1.62, 1.0), (1.62, 2.7), (1.70, 3.5),
             (2.72, 0.45), (2.82, 1.15), (3.02, 0.75), (3.04, 1.65), (3.16, 2.25)]


def paint_head(x, h, d, k, ring, t):
    """Smooth and without scales: an olive crown, a yellowish green cheek, a pale underside, and the bluish cap of the snout."""
    head = ramp(k + 0.30 * (noise(d * 0.6, t * 13, 2) - 0.5), [0.0, 1.0, 2.0, 2.7, 3.2, 3.7, 4.0, 5.0, 6.0, 7.0],
                [(98, 94, 52), (104, 99, 54), (122, 114, 62), (150, 140, 74), (186, 176, 98), (206, 196, 118), (214, 204, 134), (232, 220, 172), (244, 230, 204), (246, 232, 208)])
    mottle = step(0.52, 0.68, noise(d * 0.50 + 5, t * 14, 3))
    head = mix(head, (64, 62, 36), 0.50 * mottle * step(3.7, 2.6, k))
    freckle = step(0.64, 0.74, noise(d * 1.3 + 9, t * 36, 33))
    head = mix(head, (92, 88, 50), 0.36 * freckle * (1 - mottle) * step(4.9, 3.6, k))

    sides = step(5.9, 5.0, k)       # on the level underside a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [-3.0, -2.2, -0.6, 1.6, 4.0, 6.4]
    lengths = [12.6, 14.6, 16.2, 17.0, 17.1, 16.6]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 7.2)
    head *= (1 - ~behind * (d > 9) * sides * 0.16 * step(1.1, 0.1, crease))[..., None]
    head = mix(head, (240, 228, 130), 0.55 * step(7.4, 5.0, h) * behind * sides * step(0.15, 0.5, crease) * step(2.6, 1.0, crease))
    head = mix(head, (98, 90, 48), 0.55 * sides * (crease < 0.17) * step(6.6, 5.4, h))
    # a dusky patch below the eye, running towards the mouth, and a pale one behind the eye
    dusk = step(1.10, 0.62, np.hypot((d - 9.2) / 3.9, (h - 1.0 + 0.12 * (d - 9.2)) / 1.0) + 0.55 * (noise(d * 0.9, h * 0.9, 27) - 0.5))
    head = mix(head, (112, 108, 78), 0.44 * dusk * sides)
    head = mix(head, (236, 224, 118), 0.50 * step(1.15, 0.6, np.hypot((d - 15.4) / 1.7, (h - 5.6) / 1.1)))
    head = mix(head, (92, 86, 48), 0.55 * (np.abs(ring - GILL_RING + 0.17) < 0.028) * (k > 2.8) * (k < 5.4))
    head = mix(head, (238, 224, 136), 0.55 * (ring > GILL_RING - 0.13) * (k > 2.8) * (k < 5.4))

    # The cap of the snout is bluish grey, and so is the brow of the knob; between them lies the groove.
    cap = step(2.25, 1.75, ring) * step(6.4, 5.2, k)
    flesh = ramp(k, [0.0, 2.0, 3.2, 4.2, 5.6], [(112, 118, 116), (124, 130, 128), (158, 162, 156), (186, 186, 174), (214, 206, 188)])
    flesh = mix(flesh, (122, 128, 126), step(1.0, 0.3, ring))       # its front looks into the light
    head = mix(head, flesh, 0.88 * np.maximum(cap, step(1.3, 0.7, ring)))
    head = mix(head, (118, 122, 112), 0.62 * step(2.45, 2.7, ring) * step(3.30, 3.05, ring) * step(2.7, 1.9, k))
    groove = np.exp(-((ring - 2.12) / 0.17) ** 2) * step(3.9, 3.0, k)
    head = mix(head, (46, 46, 38), 0.80 * groove)

    # The nostril before the eye, with its pale flap.
    head = mix(head, (216, 210, 170), 0.62 * (np.hypot((d - 7.35) / 0.75, (h - 5.05) / 0.80) < 1))
    head = mix(head, (44, 42, 34), 0.84 * (np.hypot((d - 6.60) / 0.55, (h - 4.75) / 0.60) < 1))

    # Underneath: the fringed edge of the cap, the dark crescent of the mouth, and the pale skin around the disc.
    below = step(4.80, 5.10, k)
    bow = d - 0.085 * x ** 2        # the mouth is an arch, its corners further back
    head = mix(head, (222, 196, 172), 0.60 * below * (bow > 3.3) * (bow < 4.5))
    head = mix(head, (188, 156, 134), 0.50 * below * (bow > 3.6) * (bow < 4.5) * (np.floor(x * 4) % 2 == 0))
    head = mix(head, (96, 58, 52), 0.82 * below * (bow >= 4.5) * (bow < 5.6))
    # From afar, without the pad, the disc is only a shade of its own.
    oval = np.hypot((d - DISC["d"]) / DISC["long"], x / DISC["wide"])
    head = mix(head, (206, 172, 152), 0.65 * (k > 4.8) * step(1.08, 0.94, oval) * (bow >= 5.6))
    head = mix(head, (170, 136, 112), 0.45 * (k > 4.8) * (np.abs(oval - 1.08) < 0.07) * (d > DISC["d"] - 2))

    # Tubercles: pale horny points in dark rings.
    every = rings()
    for r, at in TUBERCLES:
        low, near = every[int(r)], every[min(int(r) + 1, GILL_RING)]
        spot = [np.interp(at, np.arange(POINTS), low[:, c]) * (1 - r % 1) + np.interp(at, np.arange(POINTS), near[:, c]) * (r % 1) for c in range(3)]
        away = np.sqrt((x - spot[0] / U) ** 2 + (h - (spot[1] - SNOUT) / U) ** 2 + (d - (spot[2] + LENGTH / 2) / U) ** 2)
        head = mix(head, (70, 74, 70), 0.45 * (away < 0.62))
        head = mix(head, (210, 214, 202), 0.78 * (away < 0.36))
    return head


def paint_disc(attrs):
    """The lip around the sucking disc is fringed with papillae, a furrow sets off the smooth cushion."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.degrees(np.arctan2(a, -b))
    colour = ramp(radius, [0.0, 0.45, 0.68, 0.78, 1.0], [(228, 200, 180), (218, 188, 166), (196, 164, 142), (226, 204, 176), (246, 230, 202)])
    colour = mix(colour, (188, 150, 128), 0.60 * (radius > 0.80) * (np.floor(angle / 11) % 2 == 0))
    return mix(colour, (142, 104, 90), 0.62 * step(0.09, 0.02, np.abs(radius - 0.72)))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(146, 146, 122), (166, 163, 138), (196, 190, 164)])


def paint_eye(attrs):
    """A large black pupil in a thin golden ring, a dark iris around it with a paler outer edge, and one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.3, 0.95], [(128, 106, 58), (88, 72, 42), (56, 48, 34), (74, 66, 42)])
    colour = np.where((radius < 0.66)[..., None], (250, 196, 104), colour)
    colour = np.where((radius < 0.51)[..., None], (12, 12, 16), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(224, 214, 136), (206, 196, 118), (172, 162, 92), (122, 115, 64), (104, 99, 54)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (196, 176, 96), 0.55 * (radius > 0.88) * (radius <= 1.0))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (246, 248, 240), colour)


THIN = 0.0030   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def between_rays(m):
    """1 in the middle of the membrane between two rays, 0 on a ray."""
    return 1 - 2 * np.abs(m.across - 0.5)


# Rays yellow, membranes olive with dusky streaks: so the fins of a living fish look against the light.
RAY = (236, 220, 116)


def paint_dorsal(m):
    """A dusky streak along each membrane, densest behind the front edge and before the margin; the margin itself is pale."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(168, 156, 80), (178, 166, 88), (166, 154, 88), (184, 170, 112)])
    colour = mix(colour, (72, 68, 44), 0.70 * step(0.15, 0.6, between_rays(m)) * np.interp(m.along, [0.12, 0.4, 0.85, 0.97], [0.15, 0.75, 1.0, 0.2]) * np.interp(m.position, [0.1, 0.4, 1.0], [1.0, 0.85, 0.55]))
    colour = rays_of(m, colour, RAY, 0.55, branch=0.70, first=2)
    return mix(colour, (128, 116, 62), 0.65 * ((m.ray < 0.0062) & (m.cell + m.across < 2.4))), cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(222, 208, 128), (212, 196, 106), (202, 186, 104), (216, 178, 120)])
    colour = mix(colour, (112, 104, 62), 0.42 * step(0.2, 0.7, between_rays(m)) * step(0.2, 0.5, m.along) * step(1.0, 0.85, m.along))
    colour = rays_of(m, colour, (238, 222, 128), 0.50, branch=0.65, first=2)
    return mix(colour, (164, 148, 82), 0.45 * ((m.ray < 0.0062) & (m.cell + m.across < 2.4))), cut(m)


def paint_pectoral(m):
    """It faces upwards and gets more light than the flank, so it is painted darker."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(132, 122, 66), (128, 119, 68), (118, 109, 66), (136, 118, 78)])
    colour = mix(colour, (88, 82, 48), 0.42 * step(0.2, 0.7, between_rays(m)) * step(0.10, 0.45, m.along) * step(1.0, 0.86, m.along))
    colour = rays_of(m, colour, (154, 143, 82), 0.50, branch=0.60, first=1)
    return mix(colour, (164, 148, 98), 0.55 * ((m.ray < 0.0062) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(144, 133, 78), (136, 127, 74), (126, 116, 70), (142, 122, 84)])
    colour = mix(colour, (98, 91, 54), 0.38 * step(0.2, 0.7, between_rays(m)) * step(0.15, 0.5, m.along) * step(1.0, 0.86, m.along))
    colour = rays_of(m, colour, (160, 149, 88), 0.45, branch=0.60, first=1)
    return mix(colour, (168, 152, 104), 0.50 * ((m.ray < 0.0062) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_caudal(m):
    """Yellow rays over dusky membranes; the hind margin of the lobes is darker, with a reddish tinge."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.2, 0.75, 1.0], [(222, 204, 100), (218, 202, 102), (196, 180, 98), (184, 152, 104)])
    colour = mix(colour, (84, 80, 50), 0.58 * step(0.15, 0.65, between_rays(m)) * np.interp(m.along, [0.1, 0.45, 0.9, 1.0], [0.0, 0.8, 1.0, 0.5]))
    colour = rays_of(m, colour, RAY, 0.55, branch=0.62)
    colour = mix(colour, (176, 162, 92), 0.50 * step(0.90, 0.98, outer))
    return mix(colour, (66, 62, 44), 0.55 * step(0.24, 0.10, m.along) * step(0.36, 0.16, outer)), cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("disc", paint_disc), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, v = LAYOUT["gills"]
    colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = (74, 60, 38), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.50 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Clinging to the bottom: the body lies still on the spread fins, the disc works slowly, the tail gives way to the current.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("rear", 0.9, 0), ("tail", 1.8, 50), ("caudal_fin", 3.2, 100)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 40)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 1.5 * animkit.sine(phase, 1, l), s * (1.5 + 2.5 * animkit.sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 1.5 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 3 * animkit.sine(phase, 1, 60), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second, two beats: head and trunk stay stiff, the deep tail stalk swings.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (3, sign * 10, 0))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 15.5, 105), ("caudal_fin", 18.5, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (5, sign * 52, sign * 24))
        dart.hold(f"pelvic_{side}", "rotation", (5, sign * 34, sign * 14))
    fold_dorsal(dart, 26, 0.012)
    dart.hold("anal_fin", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, float(-y(2.5) + half_width(29)) + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 4 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (5, s * (44 - 5 * max(0.0, curl(phase))), s * 24))
        flop.hold(f"pelvic_{side}", "rotation", (5, sign * 28, sign * 14))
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
