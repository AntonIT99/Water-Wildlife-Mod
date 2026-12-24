"""Common barbel (Barbus barbus): model, texture and animations.

    python tools/species/common_barbel.py            writes the three asset files
    python tools/species/common_barbel.py --layout   writes a texture that shows the layout instead

A river fish of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to
the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the tip of the snout, `x` to the right. Only `finish` turns that into units. Proportions are measured from
photographs of living fish from the side: the gill cover ends at 22.5 %, the eye is small and high at 12 %,
the body is 19 % deep and 13 % wide, the dorsal fin begins at 44 %, just before the pelvic fins, and
the scales end at 85 %. The belly is a flat line, for the fish rests on it; the back is a low arch.

The head makes the barbel: a long wedge whose snout hangs over a low mouth with thick lips, with a short
pair of barbels at the tip of the snout and a longer pair at the corners of the mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_barbel"
WIDTH, HEIGHT = 512, 256
UNIT = 8.0 / 100    # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is about a millimetre of fish
EYE_DENSITY = 10.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.8, -1.9, 1.7),
    (1.6, 2.0, -2.8, 2.6),
    (4.0, 3.3, -3.9, 3.4),
    (6.2, 4.4, -4.8, 3.9),
    (11.0, 6.4, -5.5, 4.8),
    (16.0, 8.0, -6.2, 5.6),
    (20.0, 8.9, -7.0, 6.0),
    (26.0, 9.9, -7.9, 6.4),
    (33.0, 10.5, -8.2, 6.5),
    (42.0, 10.7, -8.2, 6.3),
    (49.0, 9.9, -8.1, 5.8),
    (56.5, 8.6, -7.4, 5.0),
    (63.0, 7.3, -6.0, 4.1),
    (70.0, 6.0, -4.5, 3.2),
    (75.5, 5.2, -3.8, 2.5),
    (82.0, 4.7, -3.6, 1.9),
    (86.0, 4.9, -3.9, 1.5),
])
LOWEST = -8.2                     # the belly
FLOAT = 0.27                      # its height in units, which leaves room for the fins below it
MIDDLE = 1.0                      # height about which the whole fish turns
MOUTH_CORNER = 6.2
JOINTS = (56.5, 75.5, 82.0)       # body | rear | tail | caudal fin; dorsal and anal fin each stand on one part
AXIS = 0.6                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side keep the trunk almost
# a cylinder under the game's one normal per face; the last one is nearly level, for the fish rests on it.
BODY_SHAPE = [(0.38, 0.032), (0.70, 0.130), (0.870, 0.280), (1.00, 0.57), (0.945, 0.775), (0.64, 0.950)]
REAR_SHAPE = [(0.38, 0.036), (0.69, 0.135), (0.860, 0.285), (1.00, 0.55), (0.93, 0.745), (0.60, 0.930)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.20, 0.38, 0.40, 0.28, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -1.25 - d * 2.45 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.90 * w, b + 0.42 * (m - b), d), (0.56 * w, b + 0.10 * (m - b), d), (0, b, d)]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.98, m, d),
                     (0.6 * w, m - 0.06, d), (0.3 * w, m - 0.09, d), (0, m - 0.09, d)])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.4], [1.0, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.025), (0.78, 0.095), (0.96, 0.230), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([16.4, 16.4, 16.4, 16.4, 16.0, 15.4, 13.6, 12.0], [(0.42, 0.026), (0.76, 0.090), (0.95, 0.195), (1.0, 0.62), (0.90, 0.82), (0.56, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([10.6, 10.6, 10.6, 10.6, 10.6, 10.2, 9.2, 8.4], [(0.44, 0.026), (0.78, 0.092), (0.96, 0.21), (1.0, 0.65), (0.90, 0.82), (0.56, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (10.6 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([19.0, 19.2, 20.0, 21.4, 22.6, 22.0, 18.8, 15.6], [(0.39, 0.030), (0.72, 0.115), (0.91, 0.255), (1.0, 0.54), (0.94, 0.75), (0.62, 0.940)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (1.6, 2.4, 3.2, 3.8, 3.8, 3.3, 2.4, 1.6)
    # The tip of the snout stands out over the mouth: its lower edge lies further back.
    tip = snout(0.0, [(0.48, 0.07), (0.84, 0.28), (1.00, 0.62)])
    tip[:, 2] += (0.40, 0.20, 0.0, 0.0, 0.55, 0.8, 0.9, 0.9)
    return [
        tip,
        snout(1.6, [(0.46, 0.05), (0.81, 0.20), (0.98, 0.50)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.2, 28.6, 28.4, 27.0, 25.6], BODY_SHAPE),
        section(35.0, BODY_SHAPE),
        section(42.5, BODY_SHAPE),
        section(49.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(63.0, REAR_SHAPE),
        section(70.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 14, 15
EYE = dict(d=12.0, y=2.75, radius=1.25)
EYE_RIM = 1.08   # the eye itself ends here
SOCKET = 1.30    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (410, 2), "eye": (416, 130), "jaw": (456, 114), "mouth": (490, 130), "gills": (498, 130),
          "barbel_snout": (456, 158), "barbel_mouth": (456, 166),
          "dorsal": (2, 172), "anal": (92, 172), "pectoral": (170, 172), "pelvic": (256, 172)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 44.0, 55.6
ANAL_START, ANAL_END = 69.8, 75.2
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)

# The right barbels from root to tip: distance from the middle, height, place along the length, width there.
BARBELS = {"barbel_snout": [(1.9, -1.1, 1.3, 1.00), (2.8, -3.0, 1.0, 0.80), (3.4, -4.8, 2.1, 0.50)],
           "barbel_mouth": [(3.7, -3.6, 6.0, 1.15), (4.8, -5.4, 7.0, 0.95), (5.4, -7.4, 9.4, 0.55)]}


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Four unbranched rays lean on each other in front, the last of them strong and the longest; eight
    # branched ones follow, and quickly get shorter, so that the edge is hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.6, DORSAL_START + 1.2, DORSAL_START + 1.9], np.linspace(DORSAL_START + 2.9, DORSAL_END, 8)])
    dorsal = lean(bases, [4.2, 8.6, 12.6, 14.8, 13.4, 11.6, 10.1, 8.9, 7.9, 7.1, 6.5, 6.1], np.interp(np.arange(12), [0, 3, 11], [30, 33, 52]))
    # Narrow and long: laid back it almost reaches the tail fin.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.0], np.linspace(ANAL_START + 1.7, ANAL_END, 5)])
    anal = lean(bases, [4.2, 8.0, 10.6, 11.4, 11.2, 10.1, 8.3, 6.2], np.interp(np.arange(8), [0, 2, 7], [54, 56, 69]), down=True)

    # Tail fin: deeply forked, the upper lobe pointed, the lower one shorter and rounder.
    spread = np.linspace(-1, 1, 21)
    caudal = []
    for t in spread:
        s, share = abs(t), [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0]
        far = np.interp(s, share, [91.2, 91.6, 93.3, 95.7, 98.0, 99.5, 100.0, 99.0] if t > 0 else [91.2, 91.6, 93.2, 95.4, 97.4, 98.5, 98.4, 96.8])
        wide = np.interp(s, share, [0, 1.0, 2.9, 5.4, 7.9, 9.8, 10.9, 11.3] if t > 0 else [0, 1.1, 3.2, 5.8, 8.4, 10.2, 11.1, 11.3])
        caudal.append(((82.6 + 1.6 * (1 - s), AXIS + 3.8 * t), (far, AXIS + np.sign(t) * wide)))

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [6.8, 9.2, 11.4, 13.0, 13.9, 14.0, 13.3, 11.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-56, -18, 6]))
        base = np.array([0.3 * t, 1.35 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.0, 8.2, 10.0, 10.9, 10.7, 9.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -8, 13]))
        base = np.array([0.0, 1.15 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 11], pad=0.35, embed=1.4),
        "anal": Fin(anal, [0, 2, 5, 7], pad=0.35, embed=1.2),
        "caudal": Fin(caudal, [0, 2, 6, 14, 18, 20], pad=0.25, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.35, embed=1.3),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.35, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish lies on
# the bottom between them, so they are held low, far out to the sides and nearly level.
PECTORAL_ORIGIN = np.array([4.9, -5.2, 23.0])
PECTORAL_ALONG = unit([0.70, -0.17, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.74, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, -7.3, 45.8])
PELVIC_ALONG = unit([0.52, -0.20, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 0.74, -0.30]), PELVIC_ALONG))


def add_barbel(mesh, name, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as from above and in front."""
    points = np.array([station[:3] for station in BARBELS[name]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.55, 0.35, 0.76])
    left, middle, rows = LAYOUT[name][0] + 2, LAYOUT[name][1] + 3, []
    for i in stations:
        half = BARBELS[name][i][3] / 2 * wide
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 2 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island=name, attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, MIDDLE, 50))
    body = model.bone("body", "root", (0, MIDDLE, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), 6.6))
    # The dorsal fin stands wholly on the stiff front part, before the first joint, and has to stay with it.
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL_START)), DORSAL_START))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), ANAL_START))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.9 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a low wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(1.3, 0.84, tongue=0.06), jaw_ring(3.4, 0.98), jaw_ring(6.6, 1.03) - (0, 0.10, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(np.mean([p[2] for p in points]))), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    for name in BARBELS:
        for side in (1, -1):
            add_barbel(body, name, side, mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
    close_far_snout(model, loft, corner)
    for name in BARBELS:    # from afar one face is enough for a barbel, a little wider
        for side in (1, -1):
            add_barbel(model.far["body"], name, side, mirrored=True, stations=(0, 2), wide=1.4)
    finish(model)
    return model, parts


def close_far_snout(model, loft, corner):
    """From afar the lips have no front, and the swept lower one would leave the snout a beak: this brings
    the middle of the chin forward and closes the front with two faces."""
    tip, mesh = loft.rings[0], model.far["body"]
    recessed = lambda p: abs(p[0]) < 1e-6 and p[1] < tip[WIDEST, 1] and abs(p[2] - tip[WIDEST, 2]) < 1e-6
    chin = None
    for face in mesh.faces:
        for i, point in enumerate(face.points):
            if recessed(point):
                chin = face.points[i] = (0.0, point[1], 0.3)
    for side in (1, -1):
        mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[0], tip[3], tip[WIDEST], chin)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, WIDEST, WIDEST)],
                 outward=(0, 0, -1), island="skin", mirrored=True)


def in_game(point):
    x, y, d = point
    return x * UNIT, FLOAT + (y - LOWEST) * UNIT, (d - 50) * UNIT


def finish(model):
    """Turns percent of the length into units of the game, the middle of the fish at z = 0."""
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    # the simple skin shares some faces with the full one
    for face in {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}.values():
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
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

    foot, dome = circle(SOCKET, -0.22), circle(0.78, 0.42)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.4)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Olive brown above, brassy gold on the flanks, creamy white below, painted bright: a flank that faces east
# or west shows little more than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.54, 0.66, 0.80, 1.00]
BACK_TO_BELLY = (GIRTH, [(82, 74, 42), (89, 80, 45), (110, 97, 53), (146, 126, 66), (206, 175, 92), (244, 210, 118), (252, 226, 142), (255, 236, 166), (255, 243, 200), (254, 246, 224)])
# The dark base of the scales, the net.
NET = (GIRTH, [(40, 36, 21), (43, 38, 22), (50, 44, 25), (62, 53, 29), (88, 74, 38), (124, 105, 56), (168, 143, 84), (214, 190, 128), (242, 226, 180), (250, 241, 216)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.15, 3.50, 3.85, 4.2, 5.2, 7.0],
                  [(80, 71, 41), (84, 74, 42), (96, 84, 46), (128, 110, 56), (184, 156, 78), (228, 194, 104), (250, 224, 138), (255, 236, 172), (255, 243, 204), (253, 247, 231)])
LATERAL_LINE = ([22.5, 26.0, 31.0, 38.0, 46.0, 56.0, 66.0, 76.0, 86.0], [2.9, 2.0, 1.3, 0.95, 0.85, 0.8, 0.75, 0.65, 0.6])
FIRST_SCALE = 22.8                              # where the lateral line starts
COLUMNS = ((42, 5), (20, 4))                    # scales along it and their length in texels: 62, shorter towards the tail
ROW = ([22.0, 44.0, 60.0, 72.0, 82.0], [1.30, 1.36, 1.20, 1.02, 0.92])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2], *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.80 * np.abs(v / 0.8) ** 1.35
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i, size


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i, size = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    _, _, _, other_j, other_i, _ = scales(xs - 1, row)
    base = (other_j != j) | (other_i != i)     # the first texel of a scale behind the edge of the one before

    colour = ramp(t, *BACK_TO_BELLY)
    # deeper brass and a paler, silvery gold in large soft patches
    colour = mix(colour, (240, 192, 84), 0.34 * step(0.16, 0.28, t) * step(0.60, 0.42, t) * (0.3 + 0.7 * noise(d / 10 + 3, t * 5, 9)))
    colour = mix(colour, (236, 230, 196), 0.30 * step(0.34, 0.46, t) * step(0.74, 0.58, t) * (0.2 + 0.8 * noise(d / 9, t * 4, 8)))
    colour *= (1 + 0.10 * (chance - 0.5) * step(0.85, 0.6, t))[..., None]
    # Each scale comes out dark from under the others and has a golden glint before its edge.
    colour = mix(colour, (255, 234, 158), 0.40 * step(0.45, 0.70, u) * step(0.50, 0.25, v) * step(0.06, 0.24, t) * step(0.80, 0.60, t))
    colour = mix(colour, ramp(t, *NET), 0.66 * base + 0.22 * ~base * step(0.45, 0.25, u))
    # lateral line: one dark dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 84)
    colour = mix(colour, (104, 86, 44), 0.42 * on_line * (rim > 0.9) * (rim < 3.2))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.02, 1.01, 0.99, 0.95, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # The last scales take on the colour of the tail fin, more so below.
    root = ramp(t, [0.0, 0.3, 0.6, 1.0], [(110, 88, 46), (184, 138, 68), (196, 142, 74), (210, 152, 84)])
    colour = mix(colour, root, 0.55 * step(FIRST_CAUDAL - 0.6, FIRST_CAUDAL + 0.6, ring))
    # the flesh narrows there and would catch more light than the flank before it
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.1, ring) * step(0.15, 0.3, t))[..., None]
    # the shadow of the gill cover
    colour *= (1 - 0.42 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.4))[..., None]
    # warm skin at the root of the pectoral fin
    colour = mix(colour, (240, 178, 108), 0.60 * step(1.2, 0.7, np.hypot((d - 23.8) / 1.5, (y + 5.0) / 1.7)) * (k > 3))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark olive crown and snout, a golden cheek and brassy gill cover, a cream
    throat. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.4, -4.4, -2.2, 1.0, 4.0, 6.4], [11.4, 14.0, 15.8, 16.4, 16.1, 15.2]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 7.2)
    cheek = ~behind & (d > 7) & (y < 3.5)
    head *= (1 + cheek * sides * (0.07 * step(3.4, 1.0, np.hypot(d - 12.0, (y + 1.6) * 1.1)) - 0.17 * step(1.1, 0.2, crease)))[..., None]
    fade = step(6.2, 4.6, y)
    head = mix(head, (255, 238, 172), 0.45 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    glow = step(4.6, 1.0, np.hypot(d - 19.4, (y - 0.8) * 0.75))
    head = mix(head, (236, 184, 76), 0.55 * glow * behind * sides)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (250, 232, 164), 0.24 * fade * behind * sheen * sides)
    head = mix(head, (98, 80, 42), 0.58 * sides * (crease < 0.18) * step(6.0, 5.0, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(15.6, -3.4), (18.4, -4.6), (21.0, -4.6)])
    head = mix(head, (158, 130, 80), 0.45 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (228, 204, 140), 0.55 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.7))
    head = mix(head, (110, 90, 48), 0.50 * (np.abs(ring - GILL_RING + 0.13) < 0.024) * (k > 2.6) * (k < 6.4))

    # A thick, fleshy upper lip under the overhanging snout, a fold above it, the nostril before the eye.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.6, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.0, 2.0, 5.0, 6.8], [0.70, 1.10, 1.25, 0.5])
    front = (y > cleft - 0.4) & (d < 6.8)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.32)
    head = mix(head, (240, 186, 146), 0.88 * lip)
    head = mix(head, (92, 70, 42), 0.55 * fold)
    head = mix(head, (206, 172, 108), 0.75 * step(1.0, 0.1, ring) * ~lip * (k < 4))     # the steep front of the snout gets the least light of all
    head = mix(head, (126, 74, 58), 0.80 * (d < 6.2) * (y > cleft - 0.7) * (y < cleft + 0.24))
    nostril = np.hypot((d - 8.0) / 0.62, (y - 3.05) / 0.52)
    head = mix(head, (198, 168, 92), 0.70 * (np.hypot((d - 8.5) / 1.0, (y - 3.05) / 0.90) < 1))
    return mix(head, (40, 34, 22), 0.85 * (nostril < 1))


def paint_jaw(attrs):
    """The lower lip is thick too, and pinkish like the upper one."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.8, 2.2, 3.0, 4.0], [(246, 194, 156), (240, 184, 146), (246, 218, 186), (252, 240, 216), (253, 247, 231)])
    colour = mix(colour, (170, 118, 86), 0.50 * (np.abs(k - 2.1) < 0.12) * step(2.0, 3.0, d))      # fold under the lower lip
    colour = mix(colour, (242, 190, 152), 0.85 * step(3.4, 2.2, d))    # the lip goes round the tip of the jaw
    return mix(colour, (134, 80, 62), 0.50 * (k < 1.10))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(224, 170, 112), (246, 208, 146), (255, 236, 200)])


def paint_eye(attrs):
    """A golden iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.9], [(250, 224, 134), (232, 192, 92), (180, 144, 68), (110, 90, 46)])
    colour = np.where((radius < 0.66)[..., None], (255, 228, 136), colour)
    colour = np.where((radius < 0.53)[..., None], (12, 12, 16), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(238, 210, 132), (204, 172, 92), (136, 116, 60), (92, 80, 44)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    colour = mix(colour, (52, 44, 26), 0.85 * (radius > 0.92) * (radius <= 1.08))
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.24)) < 0.13)[..., None], (250, 250, 242), colour)


THIN = 0.12   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_dorsal(m):
    """Greyish brown, dusky towards the edge, with a strong dark front ray."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(172, 146, 84), (160, 136, 86), (136, 116, 80), (106, 90, 66)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (70, 58, 38), 0.58, branch=0.62, first=4)
    colour = np.where(((m.ray < 0.22) & (m.cell + m.across < 3.4))[..., None], (92, 76, 46), colour)
    return colour, cut(m)


def paint_anal(m):
    """Orange, strongest towards the tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(244, 196, 128), (246, 160, 86), (246, 118, 52), (240, 92, 40)])
    colour *= (1 + 0.07 * (noise(m.position * 18, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (186, 84, 36), 0.46, branch=0.6, first=3)
    return np.where(((m.ray < 0.18) & (m.cell + m.across < 2.4))[..., None], (250, 170, 100), colour), cut(m)


def paint_pectoral(m):
    """Dusky yellow at the root and orange beyond. It faces upwards and gets full light, unlike the flank beside it."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(168, 136, 78), (178, 134, 76), (190, 122, 66), (192, 104, 54)])
    colour *= (1 + 0.07 * (noise(m.position * 26, m.along * 5, 14) - 0.5) - 0.10 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (132, 78, 38), 0.48, branch=2, first=1)
    return np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (150, 104, 54), colour), cut(m, 0.02)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(206, 168, 112), (204, 142, 82), (206, 112, 58), (202, 92, 46)])
    colour *= (1 + 0.07 * (noise(m.position * 22, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 80, 40), 0.46, branch=0.6, first=1)
    return np.where(((m.ray < 0.22) & (m.cell == 0) & (m.across < 0.5))[..., None], (222, 166, 108), colour), cut(m, 0.02)


def paint_caudal(m):
    """Brownish olive in the upper lobe, orange-red in the lower one and along the rear edge."""
    low = step(0.62, 0.30, m.position)      # the first ray is the lowest
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(188, 152, 82), (194, 142, 78), (206, 126, 68), (204, 104, 58)])
    red = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(232, 172, 92), (250, 150, 74), (255, 122, 58), (246, 98, 48)])
    colour = mix(colour, red, low)
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.24 * (m.ray < THIN) * step(0.10, 0.35, m.along))[..., None]
    colour *= (1 - 0.18 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel_snout", paint_barbel), ("barbel_mouth", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (226, 176, 146)), ("gills", (96, 78, 46))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, height):
    """Lowers the dorsal fin to a share of its height. The slope of its base flattens with it, so the fin is
    turned back by the difference and its base stays on the back."""
    turn = np.degrees(DORSAL_SLOPE - np.arctan(height * np.tan(DORSAL_SLOPE)))
    clip.hold("dorsal_fin_2", "scale", (1, height, 1)).hold("dorsal_fin_2", "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 11 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.82)
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, one length per second at two tail beats: the stiff, thick trunk drives a strong tail.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 10.0, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (18 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, sign * 10, 0))
    fold_dorsal(swim, 0.70)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 40, sign * 14))
        dart.hold(f"pelvic_{side}", "rotation", (6, sign * 26, sign * 14))
    fold_dorsal(dart, 0.30)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)
    ground = (OUTLINE.columns["w"].max() - (MIDDLE - LOWEST)) * UNIT - FLOAT

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.38 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (10, s * (45 - 5 * max(0.0, curl(phase))), s * 40))
        flop.hold(f"pelvic_{side}", "rotation", (10, sign * 30, sign * 30))
    fold_dorsal(flop, 0.55)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
