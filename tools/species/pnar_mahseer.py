"""Pnar mahseer (Neolissochilus pnar), the largest cave fish of the world: model, texture and animations.

    python tools/species/pnar_mahseer.py            writes the three asset files
    python tools/species/pnar_mahseer.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
tips of the tail and 4.5 without the tail fin. Lengths below are `d`, units behind the tip of the snout;
heights are `y` above the entity's origin, with the belly at 0.2. Outline and fins are measured from photographs
of the type specimens, brought to the published proportions: in shares of the length without the tail fin
the body is 24.5 % deep and 14 % wide, the pelvic fins stand at 48.5 % and the tail stalk is 16 % long. The
opercles stand out a little further than the body. Adults have no eye, only a slight hollow in its place.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "pnar_mahseer"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: one scale is about 8 x 10 texels
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.690, 0.520, 0.145),
    (0.07, 0.755, 0.490, 0.202),
    (0.18, 0.815, 0.460, 0.234),
    (0.36, 0.893, 0.412, 0.256),
    (0.64, 1.000, 0.345, 0.280),
    (0.94, 1.128, 0.285, 0.312),
    (1.24, 1.224, 0.240, 0.342),
    (1.42, 1.254, 0.222, 0.338),
    (1.75, 1.286, 0.202, 0.320),
    (2.20, 1.300, 0.200, 0.315),
    (2.60, 1.278, 0.222, 0.300),
    (3.00, 1.208, 0.268, 0.268),
    (3.42, 1.100, 0.350, 0.218),
    (3.82, 1.000, 0.445, 0.165),
    (4.15, 0.945, 0.500, 0.125),
    (4.42, 0.932, 0.508, 0.098),
    (4.70, 0.932, 0.508, 0.060),
])
MOUTH_CORNER = 0.36
JOINTS = (3.00, 3.82, 4.42)      # body | rear | tail | caudal fin
AXIS = 0.72                      # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. A little deeper than an ellipse at the shoulders: the
# eight facets of a side look clearly different ways, which a fish without a pattern needs most.
BODY_SHAPE = [(0.38, 0.030), (0.71, 0.125), (0.92, 0.280), (1.00, 0.50), (0.93, 0.700), (0.72, 0.880), (0.40, 0.972)]
REAR_SHAPE = [(0.40, 0.036), (0.73, 0.135), (0.93, 0.290), (1.00, 0.50), (0.92, 0.695), (0.71, 0.870), (0.40, 0.965)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.95, 0.67), (0.78, 0.83), (0.46, 0.95)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.006, 0.020, 0.036, 0.042, 0.034, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the lower edge of the blunt snout, sloping down backwards."""
    return 0.585 - d * (0.585 - 0.480) / MOUTH_CORNER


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
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.30], [0.100, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.020), (0.80, 0.085), (0.96, 0.270), (1.0, 0.0), (0.8, 0.0), (0.6, 0.0), (0.4, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Broad forehead, flat cheeks that lean outwards down to the edge of the jaw.
    cheek = section([0.66, 0.66, 0.66, 0.66, 0.66, 0.65, 0.62, 0.58, 0.55], [(0.43, 0.020), (0.79, 0.085), (0.95, 0.250), (1.0, 0.62), (0.93, 0.80), (0.71, 0.920), (0.38, 0.982)])
    bone = section([0.96, 0.96, 0.96, 0.97, 0.98, 0.96, 0.90, 0.83, 0.78], [(0.41, 0.022), (0.76, 0.092), (0.95, 0.235), (1.01, 0.56), (0.94, 0.76), (0.72, 0.900), (0.38, 0.978)])
    gill = section([1.20, 1.20, 1.22, 1.30, 1.38, 1.38, 1.29, 1.14, 1.03], [(0.39, 0.026), (0.73, 0.110), (0.95, 0.260), (1.03, 0.500), (0.96, 0.710), (0.74, 0.885), (0.40, 0.974)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.008, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.95
    fork[:, 2] += (0.05, 0.11, 0.18, 0.22, 0.23, 0.21, 0.16, 0.10, 0.05)
    return [
        snout(0.00, [(0.50, 0.08), (0.86, 0.30), (0.98, 0.62)]),
        snout(0.07, [(0.47, 0.06), (0.83, 0.23), (0.98, 0.58)]),
        snout(0.18, [(0.45, 0.04), (0.81, 0.17), (0.97, 0.48)]),
        corner,
        cheek,
        bone,
        gill,
        shoulder,
        section([1.75, 1.75, 1.75, 1.76, 1.78, 1.78, 1.75, 1.70, 1.66], BODY_SHAPE),
        section(2.20, BODY_SHAPE),
        section(2.60, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.42, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 14

# Where each part lies on the texture: its top left corner. The tail fin lies on its side.
LAYOUT = {"skin": (2, 2), "caudal": (2, 134), "dorsal": (122, 134), "anal": (214, 134), "pectoral": (302, 134), "pelvic": (408, 134),
          "jaw": (302, 206), "mouth": (350, 206), "gills": (362, 206), "barbel": (374, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.22, 2.96
ANAL_START, ANAL_END = 3.46, 3.77

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: one at the edge of
# the snout, and a longer one at the corner of the mouth that reaches the front edge of the gill cover.
BARBELS = {
    "rostral": ([(0.17, 0.190, 0.615), (0.10, 0.290, 0.470), (0.20, 0.345, 0.230)], (0.036, 0.032, 0.020)),
    "maxillary": ([(0.35, 0.235, 0.500), (0.52, 0.320, 0.330), (0.88, 0.355, 0.170)], (0.040, 0.034, 0.020)),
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


def paired(count, half_base, angles, lengths):
    """A paired fin in a plane of its own: p runs along the fin, q across it, the leading edge at +q."""
    rays = []
    for t in np.linspace(1, -1, count):
        length, angle = np.interp(t, *lengths), np.radians(np.interp(t, *angles))
        base = np.array([0.1 * half_base * t, half_base * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three simple rays, then nine branched ones: a high triangle with a concave edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.05, DORSAL_START + 0.10], np.linspace(DORSAL_START + 0.17, DORSAL_END, 9)])
    dorsal = lean(bases, [0.34, 0.72, 1.06, 1.00, 0.86, 0.73, 0.63, 0.55, 0.49, 0.45, 0.42, 0.40], np.interp(np.arange(12), [0, 2, 11], [30, 33, 56]))
    # Three simple rays and five branched ones: pointed.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.035, ANAL_START + 0.07], np.linspace(ANAL_START + 0.12, ANAL_END, 5)])
    anal = lean(bases, [0.26, 0.54, 0.80, 0.77, 0.64, 0.51, 0.41, 0.34], np.interp(np.arange(8), [0, 2, 7], [47, 52, 64]), down=True)

    # Tail fin: large and deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    stations = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.95, 1.0]
    far = np.interp(share, stations, [4.98, 5.02, 5.13, 5.27, 5.40, 5.51, LENGTH, 5.56]) - np.where(spread > 0, 0.03 * share, 0)
    wide = np.interp(share, stations, [0, 0.045, 0.14, 0.27, 0.40, 0.515, 0.61, 0.645]) * np.where(spread < 0, 1.04, 1.0)
    caudal = [((4.44 + 0.05 * (1 - s), AXIS + 0.205 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    pectoral = paired(16, 0.085, ([-1, -0.4, 0.4, 1], [-38, -18, 0, 7]), ([-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.30, 0.42, 0.58, 0.76, 0.94, 1.05, 1.02]))
    pelvic = paired(10, 0.075, ([-1, -0.4, 0.4, 1], [-36, -17, 0, 6]), ([-1, -0.5, 0, 0.5, 0.8, 1], [0.30, 0.42, 0.56, 0.70, 0.77, 0.73]))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 11], pad=0.03, embed=0.09),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.03, embed=0.09),
        "caudal": Turned(caudal, [0, 3, 6, 12, 15, 18], pad=0.03, embed=0.14),
        "pectoral": Fin(pectoral, [0, 4, 9, 15], pad=0.025, embed=0.08),
        "pelvic": Fin(pelvic, [0, 4, 9], pad=0.025, embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
# The pectorals are spread like wings that hang: seen broad both from the side and from above.
PECTORAL_ORIGIN = np.array([0.268, 0.415, z(1.46)])
PECTORAL_ALONG = unit([0.50, -0.34, 0.80])
PECTORAL_ACROSS = unit(np.cross([0.80, 0.60, 0.10], PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.165, 0.250, z(2.20)])
PELVIC_ALONG = unit([0.44, -0.30, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.75, 0))
    body = model.bone("body", "root", (0, 0.75, z(1.9)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.47, z(0.40)))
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
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.05 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The skin of the tail ends in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open, with the thick lower lip at its edge.
    def jaw_ring(d, scale=1.0, tongue=0.025):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below], d)
    # a hair wider than the head at its end: covers the back of the mouth
    chin = Loft([jaw_ring(0.015, 0.94, tongue=0.005), jaw_ring(0.16), jaw_ring(0.40, 1.03) - (0, 0.006, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring[1:]])) + 0.012, np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((side, quad) for side in (1, -1) for quad in ([0, 1, 2, 3], [0, 3, 4, 5])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][1][0] + 2, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_barbels(body)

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

    # From afar the snout is cut off straight, or its round front would turn into a beak.
    blunt = Loft([ring * (1, 1, 0) + (0, 0, z(0.03 + 0.92 * d)) for ring, d in zip(loft.rings, (0.00, 0.07, 0.18))] + loft.rings[CORNER_RING:], DENSITY, anchor=WIDEST)
    blunt.flat = loft.flat
    model.add_far(blunt, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=(), keep=("caudal",), without=("jaw",), tolerance=0.0081)
    front = sorted({point for face in model.far["body"].faces for point in face.points if point[2] < z(0.031) and point[0] >= 0 and face.island == "skin"}, key=lambda point: point[1])
    lip = loft.flat[0][WIDEST] + corner - (0, 2)
    for low, high in zip(front, front[1:]):
        corners = [low, high, (-high[0], *high[1:]), (-low[0], *low[1:])]
        model.far["body"].add(corners, [lip, lip + (0, -2), lip + (2, -2), lip + (2, 0)], outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_barbels(mesh):
    """Each barbel is one thin strip, broad side outwards, so that it shows from the side as well as from below."""
    for row, (points, widths) in enumerate(BARBELS.values()):
        points = np.array([(x, y, z(d)) for d, x, y in points])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 3 + 8 * row
        for side in (1, -1):
            for i in range(len(points) - 1):
                quad = []
                for j, sign in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1)):
                    way = points[min(j + 1, len(points) - 1)] - points[max(j - 1, 0)]
                    across = unit(np.cross(way, [1, 0.25, 0]))
                    quad.append(((points[j] + sign * widths[j] / 2 * across) * (side, 1, 1), (x + 1 + arc[j] * DENSITY, y + 1.7 * sign), (arc[j] / arc[-1], sign)))
                mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, 0), island="barbel", attrs=[a for _, _, a in quad], mirrored=side < 0)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# Without pigment the fish has the colour of what lies under its skin: blood where it is thin, white where fat
# and scales are thick. The back faces the light, so it is painted darker than the flank to look alike.

ROWS = [-4.6, -3.2, -2.0, -0.9, 0.0, 0.9, 2.0, 3.2, 4.6]    # rows of scales, 0 on the lateral line
PLATE = [(226, 208, 224), (232, 212, 228), (242, 218, 234), (250, 216, 232), (252, 210, 227), (255, 222, 237), (255, 229, 241), (254, 235, 245), (251, 239, 247)]
EDGE = [(206, 178, 200), (210, 178, 200), (218, 178, 201), (230, 182, 203), (231, 176, 199), (235, 188, 209), (240, 205, 220), (243, 218, 228), (244, 228, 233)]
SHEEN = [(238, 226, 240), (243, 229, 241), (251, 235, 246), (255, 234, 245), (255, 230, 241), (255, 236, 247), (255, 243, 250), (255, 246, 253), (254, 248, 253)]
BLOOD = (196, 84, 112)
LATERAL_LINE = ([1.30, 1.75, 2.20, 2.80, 3.40, 4.00, 4.42, 4.70],
                [0.810, 0.755, 0.720, 0.700, 0.705, 0.715, 0.720, 0.720])
FIRST_SCALE = 1.43                              # where the lateral line starts
COLUMNS = ((14, 9), (9, 8), (7, 6))             # scales along it and their length in texels: 30, shorter towards the tail
ROW = ([1.4, 2.2, 3.0, 3.8, 4.5], [0.128, 0.134, 0.118, 0.088, 0.076])   # distance of the rows of scales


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

    plate, edge, sheen = (ramp(row, ROWS, tones) for tones in (PLATE, EDGE, SHEEN))
    # A soft, regular net: a line of rosier skin where a scale begins, beside the pearly free edge of the one before.
    colour = plate * (1 + 0.035 * (chance - 0.5))[..., None]
    colour = mix(colour, sheen, 0.60 * step(4.6, 1.6, rim))
    behind = (np.roll(j, 1, axis=1) != j) | (np.roll(i, 1, axis=1) != i)
    net = np.interp(d, [1.40, 1.70, 3.9, 4.55], [0.35, 0.80, 0.80, 0.25]) * np.interp(row, [-4.5, -3, 2, 4.5], [0.55, 0.85, 0.85, 0.35])
    colour = mix(colour, edge, net * (behind & np.roll(mask, 1, axis=1)))
    colour = mix(colour, edge, 0.38 * net * step(3.2, 1.0, size - rim) * ~behind)
    # Blood shows along the lateral line, more towards the tail, and in clouds elsewhere.
    line = step(1.15, 0.1, np.abs(row + 0.1)) * np.interp(d, [1.4, 1.9, 3.2, 4.1, 4.5], [0.03, 0.09, 0.15, 0.19, 0.12])
    cloud = step(0.52, 0.85, noise(d * 2.6 + 3, row * 0.55, 8)) * step(3.0, 1.0, np.abs(row))
    colour = mix(colour, (232, 128, 164), line + 0.09 * cloud)
    # Cool, bluish places where the flesh is translucent: high on the shoulder and low on the belly.
    cool = step(0.55, 0.9, noise(d * 1.7 + 9, row * 0.45, 12))
    colour = mix(colour, (222, 222, 248), 0.22 * cool)
    # the end of the tail stalk, where the vessels of the fin gather
    colour = mix(colour, (222, 116, 150), 0.30 * step(0.17, 0.03, np.abs(d - 4.47)))
    # Rosy skin at the roots of the fins.
    for near, far, on in ((DORSAL_START, DORSAL_END, t < 0.10), (ANAL_START, ANAL_END, t > 0.90)):
        colour = mix(colour, (226, 144, 168), 0.22 * on * step(near - 0.06, near + 0.08, d) * step(far + 0.10, far - 0.08, d) * step(0.10, 0.0, np.minimum(t, 1 - t)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.96, 0.98, 1.0, 1.0, 1.0, 1.0, 0.97, 0.96, 0.98])[..., None]
    # shadow behind the gill cover, and the thin skin at the root of the pectoral fin
    colour = mix(colour, (176, 104, 130), 0.55 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 7.4))
    root = np.hypot((d - 1.49) / 0.13, (y - 0.42) / 0.10)
    colour = mix(colour, (236, 156, 176), 0.40 * step(1.1, 0.5, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t), colour)


def paint_head(y, d, k, ring, t):
    """Smooth and without scales, warmer than the body; the gills shine purplish red through the gill cover."""
    head = ramp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 8.0],
                [(230, 208, 216), (234, 211, 219), (244, 218, 225), (255, 219, 230), (255, 221, 232), (255, 228, 238), (252, 236, 243)])
    head = mix(head, (255, 232, 229), 0.45 * step(0.75, 0.25, d) * (k > 1.5))          # the pale, creamy snout
    head = mix(head, (229, 210, 225), 0.85 * step(0.70, 1.22, d) * step(3.2, 1.6, k))    # the scaled nape begins without a break
    head *= (1 + 0.035 * (noise(d * 9, t * 14, 2) - 0.5))[..., None]
    sides = step(0.94, 0.84, t) * step(0.10, 0.22, t)

    # The cheek ends at the ridge of the preopercle; the gill cover lies behind it.
    line = [(0.90, 1.02), (0.915, 0.86), (0.895, 0.66), (0.83, 0.49), (0.70, 0.40), (0.54, 0.37)]
    crease, _ = paintkit.polyline_distance(d, y, line)
    behind = (d > np.interp(y, [p[1] for p in line[::-1]], [p[0] for p in line[::-1]])) & (y < 1.08)
    cheek = ~behind & (d > 0.38)
    head = mix(head, (226, 150, 182), 0.34 * cheek * sides * step(0.21, 0.02, np.hypot((d - 0.73) * 0.9, y - 0.68)))
    # Gills: a dark red crescent under the rear of the cover, open towards the front, in a wide purplish glow.
    away = np.hypot((d - 1.09) / 0.27, (y - 0.79) / 0.31)
    head = mix(head, (222, 126, 158), 0.62 * behind * sides * step(1.05, 0.45, away))
    crescent = np.hypot((d - 1.125) / 0.135, (y - 0.81 + 0.25 * (d - 1.12)) / 0.215)
    hollow = np.hypot((d - 1.005) / 0.125, (y - 0.80) / 0.185)
    head = mix(head, BLOOD, 0.66 * behind * step(1.10, 0.35, crescent) * step(0.75, 1.25, hollow))
    head = mix(head, (232, 158, 180), 0.22 * sides * step(0.10, 0.0, np.abs(y - 1.0)) * step(0.62, 0.95, d) * step(1.30, 1.10, d))
    # ridge, its light side and the crease behind it
    head = mix(head, (255, 246, 248), 0.50 * sides * (crease < 0.034) * ~behind * step(1.03, 0.92, y))
    head = mix(head, (212, 142, 170), 0.55 * sides * (crease < 0.017) * behind * step(1.03, 0.92, y))
    seam, _ = paintkit.polyline_distance(d, y, [(0.86, 0.46), (1.04, 0.41), (1.27, 0.47)])
    head = mix(head, (214, 156, 178), 0.45 * (seam < 0.010) * sides * behind)
    # the thin white border of the gill cover, folds of the throat
    border = (k > 2.0) & (k < 7.4)
    head = mix(head, (255, 244, 247), 0.78 * (ring > GILL_RING - 0.17) * border)
    head = mix(head, (212, 142, 168), 0.45 * (np.abs(ring - GILL_RING + 0.21) < 0.045) * border)
    head = mix(head, (232, 192, 204), 0.45 * (np.abs(ring - GILL_RING + 0.75) < 0.05) * (k > 6.6))

    # Skin over the empty orbit: a slight hollow, darker above and lighter on its lower edge.
    orbit = np.hypot(d - 0.565, (y - 0.795) * 1.15)
    head = mix(head, (212, 172, 190), 0.42 * step(0.085, 0.03, orbit) * (k > 1.2))
    head = mix(head, (255, 248, 248), 0.45 * step(0.024, 0.008, np.abs(orbit - 0.092)) * (y < 0.79) * (k > 1.2))

    # Fleshy lips, the groove above them, a nostril with its flap of skin.
    cleft = mouth(d)
    height = np.interp(d, [0.0, 0.06, 0.26, 0.38, 0.44], [0.052, 0.062, 0.056, 0.034, 0.012])
    front = (y > cleft - 0.03) & (d < 0.42)
    lip = front & (y < cleft + height)
    groove = front & ~lip & (d > 0.03) & (y < cleft + height + 0.014)
    head = mix(head, (255, 226, 222), 0.80 * lip)
    head = mix(head, (206, 154, 166), 0.55 * groove)
    head = mix(head, (178, 104, 118), 0.75 * (d < 0.375) * (y > cleft - 0.03) * (y < cleft + 0.013))
    nostril = (np.abs(d - 0.275) < 0.020) & (np.abs(y - 0.772) < 0.013)
    head = mix(head, (166, 108, 126), 0.70 * nostril)
    return mix(head, (255, 246, 246), 0.60 * (np.abs(d - 0.302) < 0.0085) * (np.abs(y - 0.780) < 0.026))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.0, 3.5, 5.0], [(250, 212, 217), (255, 227, 230), (251, 222, 229), (252, 230, 238), (252, 235, 242)])
    colour = mix(colour, (214, 164, 176), 0.50 * (np.abs(k - 1.90) < 0.17) * step(0.02, 0.07, d))      # fold under the lower lip
    colour *= (1 + 0.03 * (noise(d * 10, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (190, 120, 132), 0.45 * (k < 1.14))


def paint_barbel(attrs):
    """White, rosy at the root."""
    return ramp(attrs[..., 0], [0.0, 0.22, 1.0], [(248, 214, 218), (255, 243, 243), (250, 247, 250)])


THIN = 0.0070   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1)


def paint_fin(m, seed, bright=1.0, branch=0.5, blood=0.55):
    """A clear membrane, blue-grey like the water behind it, with dense white rays that split in two; rosy at the base."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(242, 214, 228), (230, 218, 236), (217, 219, 239), (208, 214, 235)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, seed) - 0.5))[..., None]
    ray = ramp(m.along, [0.0, 0.35, 1.0], [(248, 222, 230), (252, 241, 248), (244, 245, 253)])
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.gap > 0.055)
    colour = mix(colour, ray, 0.85 * ((m.ray < THIN) | twig))
    colour = mix(colour, (228, 136, 164), blood * step(0.34, 0.0, m.along))
    leading = (m.ray < 0.016) & (m.cell + m.across < 0.4)
    colour = np.where(leading[..., None], (250, 232, 239), colour)
    return bright * colour, cut(m)


def paint_dorsal(m):
    colour, alpha = paint_fin(m, 7, blood=0.40)
    strong = (m.ray < 0.013) & (m.cell + m.across < 2.4) & (m.cell + m.across > 1.6)
    return np.where(strong[..., None], (252, 236, 243), colour), alpha


def paint_caudal(m):
    colour, alpha = paint_fin(m, 13, branch=0.42, blood=0.50)
    outer = np.abs(m.position * 2 - 1)
    return mix(colour, (250, 234, 242), 0.60 * step(0.90, 0.97, outer)), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 112, 122)), ("gills", (188, 92, 116))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The flesh of the tail ends in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 1, int(np.nonzero(skin)[1].max()) - 6:] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    # The paired fins face upwards and get full light, unlike the flank beside them.
    painters = {"dorsal": paint_dorsal, "caudal": paint_caudal, "anal": lambda m: paint_fin(m, 11),
                "pectoral": lambda m: paint_fin(m, 14, 0.80), "pelvic": lambda m: paint_fin(m, 12, 0.80)}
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

    # Holding its place: the long pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-5 + 11 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-2 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Feeling its way through still water: one calm beat a second, the pectorals spread and steering.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.0, 50), ("tail", 8.5, 105), ("caudal_fin", 11.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (4, s * (4 + 4 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 3))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, six beats a second and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 14.0, 105), ("caudal_fin", 17.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (12, sign * 24, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 16, sign * 6))
    fold_dorsal(dart, 34, 0.05)
    dart.hold("anal_fin", "position", (0, 0.04, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.40 + 0.30 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
