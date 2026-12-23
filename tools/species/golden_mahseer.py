"""Golden or Himalayan mahseer (Tor putitora): model, texture and animations.

    python tools/species/golden_mahseer.py            writes the three asset files
    python tools/species/golden_mahseer.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish and of
one held flat to the camera: head 21 % of the total length and a little longer than the body is deep
(18 %), dorsal fin from 40 %, right above the pelvic fins, anal fin from 65 %, scales to 85 %, tail forked
to 89 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_mahseer"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit: a texel is about 1.6 mm of fish, one scale about 14 x 15 texels
EYE_DENSITY = 64
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 1.410, 1.060, 0.190),
    (0.12, 1.580, 0.960, 0.285),
    (0.30, 1.720, 0.860, 0.365),
    (0.56, 1.835, 0.760, 0.440),
    (0.97, 1.990, 0.645, 0.525),
    (1.65, 2.185, 0.480, 0.630),
    (2.40, 2.350, 0.350, 0.710),
    (2.75, 2.415, 0.310, 0.735),
    (3.60, 2.490, 0.232, 0.785),
    (4.60, 2.525, 0.200, 0.800),
    (5.60, 2.480, 0.206, 0.770),
    (6.50, 2.355, 0.262, 0.705),
    (7.40, 2.200, 0.375, 0.610),
    (8.40, 2.020, 0.540, 0.475),
    (9.25, 1.890, 0.700, 0.350),
    (10.00, 1.825, 0.795, 0.245),
    (10.35, 1.820, 0.800, 0.200),
    (11.00, 1.820, 0.800, 0.120),
])
MOUTH_CORNER = 0.56
JOINTS = (7.40, 9.25, 10.35)      # body | rear | tail | caudal fin
AXIS = 1.31                       # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Nearly an ellipse with a broad back: this is a massive
# fish, and eight facets a side that look clearly different ways show it.
BODY_SHAPE = [(0.39, 0.030), (0.72, 0.125), (0.915, 0.275), (1.00, 0.50), (0.93, 0.695), (0.72, 0.875), (0.40, 0.970)]
REAR_SHAPE = [(0.40, 0.036), (0.73, 0.135), (0.93, 0.290), (1.00, 0.50), (0.92, 0.695), (0.71, 0.870), (0.40, 0.965)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.95, 0.67), (0.78, 0.83), (0.46, 0.95)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.024, 0.060, 0.080, 0.066, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a large mouth at the lower end of the snout, sloping down backwards."""
    return 1.235 - d * (1.235 - 1.035) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(1.03 * w, m, z(d)), (0.95 * w, b + 0.47 * (m - b), z(d)), (0.74 * w, b + 0.17 * (m - b), z(d)), (0.40 * w, b + 0.035 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last five points are the palate. The
    fleshy lip swells out below a fold. `sides` gives three points as shares of the half width and of
    the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 1.05, m, z(d)),
                     (0.75 * w, m - 0.006, z(d)), (0.5 * w, m - 0.008, z(d)), (0.25 * w, m - 0.010, z(d)), (0, m - 0.010, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.32], [0.13, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.018), (0.80, 0.075), (0.97, 0.200), (1.0, 0.0), (0.8, 0.0), (0.6, 0.0), (0.4, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([1.70, 1.70, 1.70, 1.68, 1.64, 1.60, 1.48, 1.34, 1.26], [(0.42, 0.022), (0.77, 0.085), (0.96, 0.200), (1.0, 0.62), (0.92, 0.79), (0.70, 0.915), (0.38, 0.980)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.97, 0.97, 0.97, 0.97, 0.97, 0.95, 0.90, 0.84, 0.80], [(0.43, 0.018), (0.79, 0.075), (0.97, 0.195), (1.0, 0.62), (0.93, 0.79), (0.71, 0.915), (0.38, 0.980)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.97 - MOUTH_CORNER) / (1.66 - MOUTH_CORNER)
    gill = section([2.36, 2.36, 2.38, 2.52, 2.71, 2.71, 2.54, 2.24, 2.02], [(0.40, 0.026), (0.74, 0.110), (0.945, 0.255), (1.02, 0.490), (0.95, 0.700), (0.73, 0.880), (0.40, 0.972)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.016, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.95
    fork[:, 2] += (0.10, 0.24, 0.42, 0.53, 0.55, 0.50, 0.38, 0.22, 0.10)
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.34), (0.94, 0.62)]),
        snout(0.12, [(0.47, 0.06), (0.82, 0.24), (0.95, 0.58)]),
        snout(0.30, [(0.45, 0.04), (0.80, 0.17), (0.96, 0.45)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([3.60, 3.60, 3.60, 3.64, 3.68, 3.68, 3.60, 3.46, 3.36], BODY_SHAPE),
        section(4.60, BODY_SHAPE),
        section(5.60, BODY_SHAPE),
        section(6.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(8.40, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(9.85, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 12, 14, 16
EYE = dict(d=0.980, y=1.560, radius=0.150)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.30    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The tail fin lies on its side.
LAYOUT = {"skin": (2, 2), "caudal": (2, 138), "dorsal": (130, 138), "anal": (238, 138), "pectoral": (322, 138), "pelvic": (408, 138),
          "jaw": (322, 206), "eye": (358, 206), "mouth": (392, 206), "gills": (402, 206), "barbel": (412, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 5.12, 6.52
ANAL_START, ANAL_END = 8.30, 9.08

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: one in front, at the
# edge of the snout, and a longer one at the corner of the mouth that reaches below the eye.
BARBELS = {
    "rostral": ([(0.21, 0.330, 1.300), (0.35, 0.440, 1.090), (0.56, 0.480, 0.830)], (0.048, 0.042, 0.026)),
    "maxillary": ([(0.54, 0.445, 1.070), (0.78, 0.560, 0.780), (1.16, 0.600, 0.530)], (0.056, 0.048, 0.028)),
}


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


class Turned(Fin):
    """A fin that lies on its side on the texture, where it would be too high upright."""

    def pixel(self, pq, density, corner):
        pq = np.asarray(pq, float)
        return np.stack([corner[0] + (self.high[1] - pq[..., 1]) * density, corner[1] + (pq[..., 0] - self.low[0]) * density], axis=-1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three short rays lean on the strong smooth spine, eight branched ones follow; the edge is concave.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.09], np.linspace(DORSAL_START + 0.20, DORSAL_END, 9)])
    dorsal = lean(bases, [0.42, 0.98, 1.92, 1.80, 1.53, 1.28, 1.08, 0.93, 0.82, 0.74, 0.68],
                  np.interp(np.arange(11), [0, 2, 10], [38, 40, 62]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.07], np.linspace(ANAL_START + 0.15, ANAL_END, 6)])
    anal = lean(bases, [0.46, 1.00, 1.70, 1.54, 1.16, 0.88, 0.68, 0.54],
                np.interp(np.arange(8), [0, 2, 7], [44, 48, 60]), down=True)

    # Tail fin: large and deeply forked, both lobes pointed.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [11.34, 11.45, 11.73, 12.06, 12.36, 12.62, LENGTH + 0.02, 12.66])
    wide = np.interp(share, [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0], [0, 0.10, 0.31, 0.61, 0.90, 1.16, 1.38, 1.46]) * np.where(spread < 0, 1.04, 1.0)
    caudal = [((10.40 + 0.12 * (1 - s), AXIS + 0.50 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # Broad triangles with a bent leading edge and a hollow rear one.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.56, 0.74, 0.98, 1.28, 1.62, 1.84, 1.80])
        angle = np.radians(np.interp(t, [-1, -0.4, 0.4, 1], [-40, -19, 0, 7]))
        base = np.array([0.04 * t, 0.19 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.56, 0.80, 1.10, 1.38, 1.50, 1.42])
        angle = np.radians(np.interp(t, [-1, -0.4, 0.4, 1], [-36, -17, 0, 6]))
        base = np.array([0.02 * t, 0.16 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.06, embed=0.18),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.06, embed=0.18),
        "caudal": Turned(caudal, [0, 3, 6, 12, 15, 18], pad=0.06, embed=0.30),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.05, embed=0.16),
        "pelvic": Fin(pelvic, [0, 3, 8], pad=0.05, embed=0.16),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
# The pectorals are spread like wings that hang: seen broad both from the side and from above.
PECTORAL_ORIGIN = np.array([0.565, 0.660, z(2.96)])
PECTORAL_ALONG = unit([0.48, -0.52, 0.71])
PECTORAL_ACROSS = unit(np.cross([0.80, 0.60, 0.10], PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.380, 0.345, z(5.36)])
PELVIC_ALONG = unit([0.44, -0.46, 0.77])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.35, 0))
    body = model.bone("body", "root", (0, 1.35, z(4.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 1.00, z(0.64)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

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
        for corners in ([0, 1, 2, 3], [0, 3, 4, POINTS - 1]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.12 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open, with the thick lower lip at its edge.
    def jaw_ring(d, scale=1.0, tongue=0.06):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.008, z(d)), *below], d)
    # a hair wider than the head at its end: covers the back of the mouth
    chin = Loft([jaw_ring(0.03, 0.96, tongue=0.01), jaw_ring(0.14), jaw_ring(0.32), jaw_ring(0.64, 1.03) - (0, 0.014, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring[1:]])) + 0.03, np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((side, quad) for side in (1, -1) for quad in ([0, 1, 2, 3], [0, 3, 4, 5])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 2, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_barbels(body)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0078)
    return model, parts


def add_barbels(mesh):
    """Each barbel is one thin strip, broad side outwards, so that it shows from the side as well as from below."""
    for row, (points, widths) in enumerate(BARBELS.values()):
        points = np.array([(x, y, z(d)) for d, x, y in points])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 3 + 7 * row
        for side in (1, -1):
            for i in range(len(points) - 1):
                quad = []
                for j, sign in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1)):
                    way = points[min(j + 1, len(points) - 1)] - points[max(j - 1, 0)]
                    across = unit(np.cross(way, [1, 0.25, 0]))
                    quad.append(((points[j] + sign * widths[j] / 2 * across) * (side, 1, 1), (x + 1 + arc[j] * DENSITY, y + 1.6 * sign), (arc[j] / arc[-1], sign)))
                mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, 0), island="barbel", attrs=[a for _, _, a in quad], mirrored=side < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    foot, rim, dome = circle(SOCKET, -0.016), circle(EYE_RIM, 0.022), circle(0.66, 0.050)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.05)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# A scale from back to belly, in three tones: the plate itself, its dark base, its bright free edge. A flank that
# faces east or west shows only half of what is painted, the back all of it, so the flank is painted much brighter.
GIRTH = [0.00, 0.10, 0.20, 0.32, 0.46, 0.58, 0.70, 0.84, 1.00]
PLATE = [(100, 89, 57), (120, 105, 65), (160, 136, 84), (212, 178, 110), (238, 204, 128), (244, 218, 156), (251, 238, 202), (253, 245, 222), (254, 248, 230)]
BASE = [(66, 60, 42), (74, 66, 45), (94, 82, 56), (126, 109, 72), (146, 128, 90), (188, 170, 128), (240, 224, 186), (246, 234, 206), (250, 242, 220)]
EDGE = [(138, 118, 70), (166, 140, 80), (212, 177, 102), (252, 218, 134), (255, 234, 156), (255, 236, 172), (255, 245, 214), (255, 249, 230), (255, 251, 236)]
BAND = (100, 114, 134)
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.75, 3.15, 3.55, 4.0, 5.2, 8.0],
                  [(80, 78, 60), (86, 83, 63), (104, 99, 73), (134, 126, 90), (194, 178, 124), (230, 212, 150), (244, 229, 178), (249, 239, 208), (250, 243, 222)])
LATERAL_LINE = ([2.60, 3.40, 4.60, 6.00, 7.40, 8.80, 10.0, 10.9],
                [1.360, 1.240, 1.130, 1.100, 1.140, 1.220, 1.285, 1.310])
FIRST_SCALE = 2.60                              # where the lateral line starts
COLUMNS = ((10, 14), (9, 13), (8, 11))          # scales along it and their length in texels: 27, shorter towards the tail
ROW = ([2.7, 4.6, 7.0, 9.0, 10.5], [0.355, 0.385, 0.345, 0.285, 0.255])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `size`, its length in texels, `v` its
    distance from the middle of the row, and the numbers of row and column. Scales are rounded behind and each
    covers the one after it. Their columns are whole texels long, which keeps the net regular."""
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
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.9
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, size, v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, size, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    # The colours follow the lateral line rather than the girth, because that is where the gold ends.
    shade = np.interp(row, [-4.8, -3.6, -2.4, -1.0, 0.0, 0.8, 1.6, 2.6, 4.0], GIRTH)
    plate, base, edge = (ramp(shade, GIRTH, tones) for tones in (PLATE, BASE, EDGE))
    # Dark where the scale comes out from under the one before it, bronze in the middle with a rosy grey sheen, and a
    # broad bright edge behind. That edge meets the dark base of the next one: together they are the bold net.
    from_base = size - rim
    colour = mix(plate, (206, 186, 168), 0.15 * step(0.34, 0.12, np.abs(rim / size - 0.55)) * step(0.45, 0.15, v) * step(1.4, 0.4, row))
    colour *= (1 + 0.12 * (chance - 0.5) * step(2.0, 0.5, row))[..., None]
    colour = mix(colour, base, 0.58 * step(6.5, 1.0, from_base + 2.2 * v))
    colour = mix(colour, edge, 0.90 * step(4.6, 2.4, rim))
    # the shadow of the free edge on the scale behind it: a thin line that draws the whole net
    behind = (np.roll(j, 1, axis=1) != j) | (np.roll(i, 1, axis=1) != i)
    colour = mix(colour, base, 0.70 * (behind & np.roll(mask, 1, axis=1)))
    # A bluish-grey band along the lateral line: the scales of that row are dark, but for their edges. It fades in front.
    band = step(0.95, 0.45, np.abs(row - 0.05)) * np.interp(d, [2.7, 4.2, 5.6, 9.0, 10.4, 10.9], [0.10, 0.36, 0.72, 0.78, 0.50, 0.12])
    colour = mix(colour, BAND, band * (1 - 0.48 * step(3.8, 2.0, rim)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.0, 1.03, 1.02, 1.0, 0.96, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 1.3, t * 7, 1) - 0.5))[..., None]
    # the stalk of the tail takes on the yellow of the fin
    colour = mix(colour, colour * (1.05, 0.98, 0.78), step(9.4, 10.8, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the yellowish skin at the root of the pectoral fin
    colour *= (1 - 0.36 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 7.4))[..., None]
    root = np.hypot((d - 3.00) / 0.27, (y - 0.690) / 0.20)
    colour = mix(colour, (228, 198, 128), 0.60 * step(1.05, 0.8, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive-grey crown, a golden cheek and gill cover.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 4.6, block(t) * 13, 2)
    head = ramp(k + 0.35 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (112, 106, 78), 0.60 * step(0.85, 0.15, d) * (y > mouth(d) - 0.04))     # the darker snout
    head *= (1 + 0.09 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line = [(1.78, 1.98), (1.86, 1.62), (1.84, 1.24), (1.74, 0.96), (1.52, 0.76), (1.20, 0.66)]
    crease, _ = paintkit.polyline_distance(d, y, line)
    behind = (d > np.interp(y, [p[1] for p in line[::-1]], [p[0] for p in line[::-1]])) & (y < 2.02)
    cheek = ~behind & (d > 0.66) & (y < 1.62)
    head *= (1 + cheek * sides * (0.07 * step(0.42, 0.08, np.hypot(d - 1.34, (y - 1.12) * 1.1)) - 0.16 * step(0.14, 0.02, crease)))[..., None]
    fade = step(2.02, 1.72, y)
    gold = np.round(step(0.30, 0.72, noise(block(d) * 2.9, block(y) * 2.9, 4)) * 3) / 3
    head = mix(head, (240, 200, 116), 0.40 * fade * behind * gold * sides)
    head = mix(head, (238, 204, 128), 0.22 * cheek * gold * sides)
    head = mix(head, (255, 246, 210), 0.50 * fade * behind * sides * step(0.025, 0.065, crease) * step(0.23, 0.10, crease))
    head = mix(head, (112, 98, 66), 0.62 * sides * (crease < 0.021) * step(1.99, 1.80, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(1.66, 0.84), (2.05, 0.70), (2.52, 0.72)])
    head = mix(head, (168, 146, 98), 0.45 * (seam < 0.018) * sides)
    # pale skin along the free edge of the gill cover, folds of the throat
    head = mix(head, (244, 226, 172), 0.60 * (ring > GILL_RING - 0.13) * (k > 2.6) * (k < 7.5))
    head = mix(head, (134, 114, 74), 0.50 * (np.abs(ring - GILL_RING + 0.17) < 0.035) * (k > 2.6) * (k < 7.2))

    # Thick fleshy lips around a large mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.0, 0.10, 0.45, 0.62, 0.72], [0.125, 0.135, 0.115, 0.075, 0.03])
    front = (y > cleft - 0.05) & (d < 0.70)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (d > 0.07) & (y < cleft + height + 0.034)
    head = mix(head, (240, 212, 160), 0.88 * lip)
    head = mix(head, (254, 236, 196), 0.55 * lip * (y > cleft + 0.055) * (y < cleft + height - 0.02))
    head = mix(head, (84, 72, 50), 0.60 * fold)
    head = mix(head, (92, 58, 48), 0.85 * (d < 0.60) * (y > cleft - 0.05) * (y < cleft + 0.030))
    nostril = (np.abs(d - 0.60) < 0.050) & (np.abs(y - 1.655) < 0.026)
    head = mix(head, (36, 34, 28), 0.80 * nostril)
    return mix(head, (160, 148, 108), 0.30 * (np.abs(d - 0.60) < 0.050) * (np.abs(y - 1.708) < 0.027))   # the flap of skin over it


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.5, 5.0], [(236, 204, 152), (244, 220, 172), (232, 212, 164), (240, 226, 188), (246, 236, 208)])
    colour = mix(colour, (128, 104, 70), 0.55 * (np.abs(k - 1.86) < 0.16) * step(0.02, 0.12, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 5, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (112, 74, 58), 0.45 * (k < 1.12))


def paint_barbel(attrs):
    """Pale flesh, a little darker towards the root."""
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(204, 176, 126), (234, 208, 158), (246, 228, 186)])


def paint_eye(attrs):
    """Small and calm: a silvery golden iris, dusky above, around a round pupil with one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.2, 0.55, 0.9], [(244, 222, 158), (250, 230, 168), (232, 200, 126), (160, 134, 82), (104, 90, 60)])
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (255, 238, 178), colour)
    colour = np.where((radius <= 0.50)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (104, 92, 64), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(226, 208, 156), (196, 178, 126), (136, 126, 90), (94, 90, 66)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.039), np.abs(b - 0.039)) < 0.017)[..., None], (250, 250, 244), colour)


THIN = 0.0135   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def cut(m, dip=0.04):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal(m):
    """Dusky olive with a little gold at the base; the strong smooth spine is darker."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(196, 172, 108), (184, 162, 104), (156, 138, 94), (118, 106, 78)])
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, 7) - 0.5) - 0.18 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (104, 92, 62), 0.52, branch=0.62, first=2)
    colour = np.where(((m.ray < 0.036) & (m.cell + m.across < 2.5) & (m.cell + m.across > 1.4))[..., None], (92, 82, 58), colour)
    return colour, cut(m)


def fin_gold(m, first, last, seed):
    """The common look of the lower fins: yellow gold with darker rays and a pale leading ray."""
    colour = mix(ramp(m.along, [0.0, 0.3, 1.0], [(214, 194, 130), first, last]), (238, 214, 132), 0.45 * step(0.45, 1.0, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, np.array(last) * 0.72, 0.42, first=1)
    return np.where(((m.ray < 0.032) & (m.cell + m.across < 0.5))[..., None], (250, 224, 146), colour)


def paint_anal(m):
    """Yellow, reddish gold at the tip."""
    return fin_gold(m, (242, 200, 88), (242, 154, 72), 11), cut(m, 0.02)


def paint_pelvic(m):
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.80 * fin_gold(m, (236, 200, 96), (238, 182, 78), 12), cut(m, 0.02)


def paint_pectoral(m):
    return 0.80 * fin_gold(m, (228, 200, 112), (232, 192, 88), 14), cut(m, 0.02)


def paint_caudal(m):
    """Yellow at the base, reddish gold towards the tips, with a dusky rear edge and dusky outer rays."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 0.86, 1.0], [(214, 184, 104), (240, 200, 90), (244, 194, 80), (224, 160, 76), (136, 104, 66)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (244, 156, 74), 0.45 * step(0.45, 0.95, outer) * step(0.35, 0.8, m.along))
    colour = mix(colour, (150, 122, 70), 0.45 * step(0.88, 0.99, outer))
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.24 * (m.ray < THIN) * step(0.10, 0.30, m.along))[..., None]
    return colour, cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 98, 88)), ("gills", (62, 50, 40))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 1, int(np.nonzero(skin)[1].max()) - 6:] = True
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

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    sine, clips = animkit.sine, {}

    # Holding its place: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 12 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.07 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising against the current: 1.4 powerful tail beats a second. The massive front stays almost
    # still, the wave takes in the rear half.
    swim = animkit.Clip(0.72, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 6.0, 50), ("tail", 10.5, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (9, s * (9 + 4 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 8, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, four beats a second and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.25, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (22, sign * 22, 0))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 14, sign * 10))
    fold_dorsal(dart, 34, 0.10)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.55 + 0.70 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
