"""Queen angelfish (Holacanthus ciliaris), adult and young: model, textures and animations.

    python tools/species/queen_angelfish.py            writes the asset files, with a second texture for the young
    python tools/species/queen_angelfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
end of the tail; the threads of the dorsal and anal fin trail a little further. Lengths below are `d`, units
behind the tip of the snout; heights in the tables are `h` above the long axis of the fish, which lies
`AXIS_Y` above the entity's origin. Proportions are measured from photographs of living fish exactly from
the side: 50 % of the total length deep with the fins, 45 % without, and 16 % wide.
"""
import argparse
from types import SimpleNamespace

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "queen_angelfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a scale of the flank is 6 texels long and 10 high
EYE_DENSITY = 120
LENGTH = 4.8
AXIS_Y = 1.27


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. Behind the shoulder it takes in the
# thick, scaled lower parts of the dorsal and anal fin; their long blades stand on it as sheets.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.020, -0.140, 0.078),
    (0.05, 0.085, -0.195, 0.116),
    (0.10, 0.112, -0.240, 0.146),
    (0.17, 0.140, -0.300, 0.184),
    (0.26, 0.240, -0.410, 0.224),
    (0.36, 0.345, -0.535, 0.258),
    (0.56, 0.565, -0.705, 0.303),
    (0.78, 0.790, -0.860, 0.340),
    (1.00, 0.920, -0.970, 0.366),
    (1.25, 0.992, -1.035, 0.383),
    (1.50, 1.055, -1.062, 0.389),
    (1.80, 1.110, -1.068, 0.383),
    (2.10, 1.130, -1.050, 0.366),
    (2.50, 1.095, -1.010, 0.325),
    (2.90, 0.960, -0.890, 0.262),
    (3.20, 0.760, -0.690, 0.206),
    (3.45, 0.520, -0.430, 0.161),
    (3.62, 0.392, -0.275, 0.134),
    (3.80, 0.345, -0.224, 0.104),
    (3.98, 0.360, -0.240, 0.068),
])
MOUTH_CORNER = 0.17
JOINTS = (2.90, 3.62, 3.98)       # body | rear | tail | caudal fin
AXIS = AXIS_Y + 0.060             # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.27, 0.045), (0.62, 0.145), (0.89, 0.280), (1.00, 0.46), (0.88, 0.70), (0.52, 0.925)]
REAR_SHAPE = [(0.21, 0.105), (0.54, 0.220), (0.86, 0.345), (1.00, 0.50), (0.80, 0.70), (0.28, 0.890)]
TAIL_SHAPE = [(0.42, 0.060), (0.78, 0.180), (0.97, 0.340), (1.00, 0.50), (0.94, 0.67), (0.58, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.032, 0.040, 0.026, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS_Y + OUTLINE("top", d)


def bot(d):
    return AXIS_Y + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very front, sloping down a little."""
    return AXIS_Y - 0.062 - d * 0.034 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def between(a, b, share):
    return [tuple((1 - share) * np.array(p) + share * np.array(q)) for p, q in zip(a, b)]


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.94 * w, b + 0.40 * (m - b), z(d)), (0.58 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.10], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.78, 0.085), (0.97, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between these two rings the forehead rises in one steep line, and the eye sits on their flat upper side.
    muzzle = section([0.36, 0.36, 0.36, 0.36, 0.37, 0.37, 0.35, 0.33], [(0.38, 0.032), (0.75, 0.095), (0.95, 0.170), (1.0, 0.55), (0.88, 0.80), (0.50, 0.95)])
    cheek = section([0.78, 0.78, 0.78, 0.78, 0.80, 0.76, 0.64, 0.52], [(0.31, 0.036), (0.67, 0.108), (0.93, 0.205), (1.0, 0.55), (0.89, 0.78), (0.52, 0.95)])
    # The edge of the gill cover bulges back at the height of the mouth and runs forward to the throat.
    gill = section([1.08, 1.08, 1.08, 1.10, 1.15, 1.02, 0.80, 0.60], [(0.29, 0.040), (0.64, 0.125), (0.92, 0.250), (1.0, 0.50), (0.90, 0.73), (0.53, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (0.08, 0.12, 0.16, 0.18, 0.18, 0.16, 0.12, 0.08)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.50, 0.05), (0.84, 0.22), (0.99, 0.55)])
    lip[:4] = [(0, AXIS_Y + 0.100, z(0.034)), (0.064, AXIS_Y + 0.091, z(0.038)), (0.104, AXIS_Y + 0.060, z(0.048)), (0.122, mouth(0.05) + 0.062, z(0.064))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.10, [(0.44, 0.03), (0.78, 0.13), (0.94, 0.36)]),
        corner,
        muzzle,
        cheek,
        gill,
        shoulder,
        section([1.46, 1.46, 1.46, 1.46, 1.48, 1.44, 1.38, 1.30], BODY_SHAPE),
        section(1.85, BODY_SHAPE),
        section(2.40, between(BODY_SHAPE, REAR_SHAPE, 0.45)),
        section(JOINTS[0], REAR_SHAPE),
        section(3.28, REAR_SHAPE),
        section(JOINTS[1], between(REAR_SHAPE, TAIL_SHAPE, 0.6)),
        section(3.80, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.575, y=AXIS_Y + 0.195, radius=0.100)
SOCKET = 1.24    # the raised rim of the socket reaches this far beyond the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The great fins lie round the tail stalk almost
# as on the fish, only pulled apart a little.
LAYOUT = {"skin": (2, 2), "dorsal_2": (296, 2), "anal": (202, 134), "caudal": (353, 60), "dorsal_1": (2, 212), "eye": (478, 2),
          "pectoral": (431, 46), "pelvic": (412, 174), "jaw": (480, 200), "spine": (180, 226), "mouth": (212, 226), "gills": (221, 226), "throat": (230, 226)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# Outer edges of the two great fins, as (d, h): along the back into the long thread, and down the hollow hind edge.
CREST = [(0.92, 0.880), (1.00, 0.955), (1.20, 1.035), (1.50, 1.120), (1.80, 1.185), (2.10, 1.225), (2.50, 1.252), (2.90, 1.250),
         (3.30, 1.230), (3.70, 1.196), (4.00, 1.152), (4.30, 1.090), (4.60, 1.015), (4.80, 0.955), (4.95, 0.900)]
DORSAL_HIND = [(4.95, 0.900), (4.78, 0.918), (4.50, 0.948), (4.25, 0.955), (4.05, 0.935), (3.88, 0.880), (3.76, 0.795), (3.69, 0.700),
               (3.665, 0.600), (3.685, 0.500), (3.715, 0.410), (3.700, 0.345)]
KEEL = [(2.02, -1.060), (2.30, -1.112), (2.60, -1.150), (3.00, -1.175), (3.40, -1.172), (3.80, -1.163), (4.20, -1.170), (4.55, -1.192), (4.90, -1.225)]
ANAL_HIND = [(4.90, -1.225), (4.60, -1.118), (4.30, -1.035), (4.08, -0.940), (3.92, -0.815), (3.83, -0.670), (3.785, -0.520), (3.790, -0.390), (3.765, -0.280), (3.68, -0.215)]


class Sheet(Fin):
    """A fin whose few faces are given outright, in the plane (d, h) of the fish. They reach a little beyond the
    outline, which the alpha of the texture cuts out. Its rays only serve the painter."""

    def __init__(self, patches, rays):
        self.patches = [[(d, AXIS_Y + h) for d, h in patch] for patch in patches]
        self.rays = np.asarray(rays, float)
        every = np.concatenate(self.patches)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def quads(self):
        yield from self.patches


def along_line(points, share):
    """Points at the given shares of the length of a line."""
    points = np.asarray(points, float)
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    return np.stack([np.interp(np.asarray(share) * way[-1], way, points[:, i]) for i in range(2)], axis=1)


def sweep(base, edges):
    """Rays from a line of bases to an edge given in stretches of (points, number of rays)."""
    tips = np.concatenate([along_line(points, np.linspace(0, 1, count + 1))[:count] for points, count in edges] + [[edges[-1][0][-1]]])
    bases = along_line(base, np.linspace(0, 1, len(tips)))
    return [((b[0], AXIS_Y + b[1]), (t[0], AXIS_Y + t[1])) for b, t in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    front = [[(0.89, 0.780), (1.20, 0.900), (1.20, 1.062), (0.89, 0.930)], [(1.20, 0.900), (1.80, 1.030), (1.80, 1.212), (1.20, 1.062)],
             [(1.80, 1.030), (2.40, 1.020), (2.40, 1.272), (1.80, 1.212)], [(2.40, 1.020), (3.02, 0.780), (3.02, 1.272), (2.40, 1.272)]]
    back = [[(2.90, 0.840), (3.20, 0.640), (3.40, 1.250), (2.90, 1.272)], [(3.20, 0.640), (3.80, 0.775), (3.96, 1.185), (3.40, 1.250)],
            [(3.80, 0.775), (4.16, 0.920), (4.45, 1.075), (3.96, 1.185)], [(4.16, 0.920), (4.975, 0.872), (4.975, 0.912), (4.45, 1.075)],
            [(3.20, 0.640), (3.42, 0.310), (3.75, 0.310), (3.80, 0.775)]]
    below = [[(1.98, -0.970), (2.60, -0.880), (2.60, -1.176), (1.98, -1.078)], [(2.60, -0.880), (3.20, -0.560), (3.30, -1.200), (2.60, -1.176)],
             [(3.20, -0.560), (3.90, -0.690), (4.10, -1.190), (3.30, -1.200)], [(3.90, -0.690), (4.36, -1.010), (4.930, -1.215), (4.10, -1.190)],
             [(4.10, -1.190), (4.930, -1.215), (4.925, -1.250)], [(3.20, -0.560), (3.45, -0.190), (3.82, -0.190), (3.90, -0.690)]]
    spread = np.linspace(-1, 1, 17)     # cut almost straight, the corners drawn out a little
    far = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.88, 1.0], [LENGTH, LENGTH - 0.012, LENGTH - 0.050, LENGTH - 0.105, LENGTH - 0.110])
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.35, 0.65, 0.88, 1.0], [0, 0.215, 0.405, 0.555, 0.640])
    caudal = [((3.95 + 0.03 * (1 - abs(t)), AXIS + 0.262 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a broad fan, longest near its upper edge
        length = np.interp(t, [-1, -0.6, 0, 0.5, 0.85, 1], [0.46, 0.62, 0.780, 0.845, 0.820, 0.72])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -6, 25]))
        base = np.array([0.015 * t, 0.115 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.02, 0.030), (0.93, -0.015), (0.74, -0.060), (0.56, -0.100), (0.40, -0.125), (0.27, -0.125)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 6), pelvic_tips)]
    return {
        "dorsal_1": Sheet(front, sweep([(0.90, 0.80), (1.50, 1.00), (2.10, 1.08), (2.90, 0.93)], [(CREST[:8], 13)])),
        "dorsal_2": Sheet(back, sweep([(2.60, 1.00), (2.90, 0.92), (3.20, 0.72), (3.45, 0.48), (3.60, 0.33)], [(CREST[6:], 16), (DORSAL_HIND, 9)])),
        "anal": Sheet(below, sweep([(1.95, -0.95), (2.50, -0.96), (2.90, -0.84), (3.20, -0.64), (3.45, -0.38), (3.60, -0.21)], [(KEEL, 16), (ANAL_HIND, 9)])),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.352, AXIS_Y - 0.375, z(1.15)])
PECTORAL_ALONG = unit([0.40, 0.17, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.14, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.125, AXIS_Y - 0.915, z(1.20)])
PELVIC_ALONG = unit([0.11, -0.19, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.89, 0]), PELVIC_ALONG))
# The spine at the corner of the cheek: upper and lower end of its foot, and its tip, as (d, h).
SPINE = ((0.67, -0.445), (0.65, -0.555), (1.000, -0.565))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def flank(loft, d, y):
    """How far the skin of the right side lies from the middle at a place of the side view."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(CORNER_RING, len(loft.rings) - 1), sides=(1,)):
        p = np.asarray(points)
        for tri in ((0, 1, 2), (0, 2, 3)):
            a, b, c = p[list(tri)]
            m = np.array([[a[2], b[2], c[2]], [a[1], b[1], c[1]], [1, 1, 1]])
            if abs(np.linalg.det(m)) > 1e-9:
                w = np.linalg.solve(m, [z(d), y, 1])
                if w.min() > -1e-6:
                    best = max(best, float(w @ [a[0], b[0], c[0]]))
    return best


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS_Y, 0))
    body = model.bone("body", "root", (0, AXIS_Y, z(1.7)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(0.19) - 0.03, z(0.19)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.95)), z(0.95)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(JOINTS[0])), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == CORNER_RING - 1 and k >= 4:  # back of the mouth; its rim shows behind the chin when the jaw drops
            x, y = LAYOUT["throat"]
            uv = [(x + 1.5 + 3 * (a[3] - k), y + 1 + (PATCH - 2) * (a[4] - i) * (a[3] > WIDEST)) for a in attrs]
            mesh.add(points, uv, inside=(0, AXIS_Y + 0.3, z(0.1)), island="mouth")
        elif i < CORNER_RING and k >= 4:    # palate
            mesh.add(points, patch("mouth", 4), inside=(0, AXIS_Y + 0.3, z(0.1)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.92, 1) + centre - (0, 0, 0.11), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # the narrow back and belly do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # A wall across the stalk behind the last scales: they end in tongues, between which one would see through the fish.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for k in range(1, POINTS - 2):
        caudal.add([ring[k], ring[k + 1], ring[k + 1] * (-1, 1, 1), ring[k] * (-1, 1, 1)], [flat[j] + corner - (back, 0) for j, back in ((k, 1), (k + 1, 1), (k + 1, 3), (k, 3))],
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.024):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.018, 0.96, tongue=0.002), jaw_ring(0.060), jaw_ring(0.120, 1.03) - (0, 0.005, 0), jaw_ring(0.195, 1.04) - (0, 0.013, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS_Y - 0.10, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)
    add_spines(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.016)
    # The lower jaw keeps its blue: from afar it shows a plain spot of the chin, not the yellow behind the mouth.
    x, y = np.array(LAYOUT["jaw"]) + (chin.flat[1][3] - chin.bounds()[0])
    for face in model.far["body"].faces:
        points = np.array(face.points)
        if face.island == "skin" and points[:, 2].max() < z(MOUTH_CORNER) + 0.01 and points[:, 1].mean() < mouth(0.08) - 0.015:
            face.uvs = [(x + a, y + b) for a, b in ((0, -1), (2, -1), (2, 1), (0, 1))][:len(face.uvs)]
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a
    flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING + 1, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING + 1, 4))]
    centre, normal, _, _ = frame_of(cheek)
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

    foot, dome = circle(SOCKET, -0.012), circle(0.74, 0.040)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.024)[::2]]


def add_spines(body, loft):
    """The long spine at the lower corner of each cheek: a ridge of two faces that stands off the gill cover."""
    (ud, uh), (ld, lh), (td, th) = SPINE
    at = lambda d, h, off: np.array([flank(loft, d, AXIS_Y + h) + off, AXIS_Y + h, z(d)])
    upper, lower, tip = at(ud, uh, 0.0), at(ld, lh, 0.0), at(td, th, 0.050)
    ridge = at((ud + ld) / 2 + 0.05, (uh + lh) / 2 - 0.01, 0.062)
    x, y = LAYOUT["spine"]
    place = {0: (x + 1, y + 1), 1: (x + 1, y + 8), 2: (x + 27, y + 4.5), 3: (x + 4, y + 4.5)}
    corners = [upper, lower, tip, ridge]
    for side in (1, -1):
        for face in ((0, 3, 2), (1, 3, 2)):
            body.add([corners[j] * (side, 1, 1) for j in face], [place[j] for j in face], outward=(side, 0, 0), island="spine", mirrored=side < 0)


# ---------------------------------------------------------------------------------------------
# Texture. The coat is a function of the place on the side view, (d, h). Trunk and scaled fins all ask
# it, so scales and colours run from one into the other wherever the mesh or its bones end.

ELECTRIC, ELECTRIC_SOFT, NAVY = (70, 164, 255), (36, 108, 236), (22, 40, 128)
GOLD, ORANGE = (246, 212, 62), (250, 140, 40)
YELLOW = (255, 206, 24)


def scales(d, h):
    """The scales of the flank: how far in from its free, rounded hind edge a place lies on its scale, how far from the
    middle of its height (0..1), and a number for each scale. As on the fish each lies over the one behind it."""
    pitch, height = 0.075, 0.125
    # the columns bow like the edge of the gill cover, the rows draw together towards the tail
    # and neither is quite regular, or a fish far away would show the stripes of a moire
    d, h = d + 0.11 * (h + 0.05) ** 2 + 0.12 * (noise(d * 2.6, h * 2.6, 51) - 0.5), (h - 0.06 + 0.09 * (noise(d * 2.2, h * 2.2, 52) - 0.5)) * np.interp(d, [2.4, 3.2, 3.8], [1.0, 1.15, 1.45])
    column = np.floor(d / pitch).astype(int)
    depth, number = np.full(np.shape(d), 0.10), np.zeros(np.shape(d))
    side = np.zeros(np.shape(d))
    for back in (0, 1, 2, 3):        # the scales further in front are drawn last, on top
        i = column + 1 - back
        shift = 0.5 * (i % 2)
        row = np.round(h / height - shift)
        off = (h / height - shift - row) / 0.5      # -1..1 over the height of the scale
        edge = (i + 0.95) * pitch + 0.080 * (np.sqrt(np.maximum(1 - (off * 0.96) ** 2, 0)) - 1)
        on = d <= edge
        depth = np.where(on, edge - d, depth)
        side = np.where(on, np.abs(off), side)
        number = np.where(on, paintkit.cell_random(i, row, 7), number)
    return depth, side, number


def coat(d, h):
    """Colour of the trunk and the scaled fins at a place of the side view: blue to blue-green, each scale edged gold."""
    crest, keel = np.interp(d, *np.array(CREST).T), np.interp(d, *np.array(KEEL).T, left=-1.2)
    soft = noise(d * 2.4, h * 2.4, 11) - 0.5
    ground = ramp(h + 0.12 * soft, [-1.15, -0.80, -0.45, 0.0, 0.50, 0.95, 1.2],
                  [(26, 64, 186), (28, 84, 208), (34, 112, 214), (42, 140, 204), (46, 148, 192), (58, 146, 178), (72, 136, 170)])
    ground = mix(ground, (40, 120, 226), 0.75 * step(1.75, 1.0, d + 0.25 * soft))
    # the hind parts of both fins grow dark, the stalk of the tail olive brown
    stalk = step(3.25, 3.65, d) * step(0.52, 0.38, h) * step(-0.38, -0.24, h)
    ground = mix(ground, (30, 50, 142), 0.85 * step(3.05, 3.60, d) * step(0.95, 0.60, h) * (1 - stalk))
    ground = mix(ground, (34, 44, 138), 0.65 * step(-0.55, -0.95, h) * step(2.3, 3.1, d))
    ground = mix(ground, (104, 88, 52), 0.85 * stalk)

    glow = step(1.2, 1.9, d) * step(-0.75, -0.25, h) * step(0.15, 0.45, crest - h) * (1 - stalk) * step(3.6, 3.1, d)
    ground = mix(ground, (116, 168, 124), 0.26 * glow)       # what the eye makes of the gold between the pixels

    # Scales. Bare blue remains on nape, breast and belly, where the scales are small and unmarked.
    depth, side, number = scales(d, h)
    width = 0.031 * np.sqrt(np.maximum(1 - (side / 0.86) ** 2, 0)) + 0.002        # the gold of each is a crescent of its own
    clear = step(1.02, 1.55, d + 0.12 * h + 0.2 * soft) * step(-0.92, -0.52, h + 0.10 * soft + 0.05 * (d - 2.4)) * step(0.10, 0.36, crest - h) * step(0.12, 0.45, h - keel)
    clear = clear * np.maximum(step(3.75, 3.25, d), stalk)
    tone = mix(np.broadcast_to(np.array(GOLD, float), (*np.shape(d), 3)), (255, 190, 48), step(2.9, 3.7, d))
    tone = tone * (0.93 + 0.12 * number)[..., None]
    colour = mix(ground, ground * 0.86, step(0.055, 0.085, depth) * (0.35 + 0.65 * clear))       # the shaded root of each scale
    colour = mix(colour, tone, (0.56 + 0.26 * number) * (depth < width) * clear)
    colour = mix(colour, tone, 0.32 * ((depth >= width) & (depth < width + 0.012)) * clear)
    colour = mix(colour, (118, 196, 214), 0.16 * (depth < 0.026) * (1 - clear) * step(0.9, 1.2, d))

    # Orange: bright on the nape behind the crown, then a band under the crest that runs out into the thread.
    under = crest - h
    band = step(np.interp(d, [0.88, 1.10, 1.50, 2.10, 3.0, 4.0], [0.10, 0.26, 0.21, 0.18, 0.24, 0.30]), 0.03, under + 0.05 * soft)
    amount = np.interp(d, [0.86, 0.94, 1.45, 1.75, 2.3, 3.2, 3.9, 4.4], [0, 1.0, 0.95, 0.66, 0.62, 0.72, 0.85, 1.0])
    hue = ramp(d, [0.9, 1.4, 1.9, 2.6, 3.4, 4.2, 4.6, 4.95], [(255, 176, 30), (252, 150, 40), (226, 136, 92), (214, 126, 100), (226, 122, 84), (242, 132, 52), (250, 156, 40), (255, 200, 48)])
    colour = mix(colour, hue, amount * band * (h > 0))
    # the anal fin the same below, darker and only behind
    band = step(0.30, 0.04, h - keel + 0.06 * soft)
    amount = np.interp(d, [2.5, 3.3, 3.9, 4.4], [0, 0.42, 0.75, 1.0])
    hue = ramp(d, [2.6, 3.4, 4.1, 4.6, 4.9], [(120, 74, 120), (168, 86, 92), (222, 108, 56), (250, 138, 36), (255, 196, 48)])
    colour = mix(colour, hue, amount * band * (h < 0))

    # the stalk passes into the yellow of the fin
    colour = mix(colour, YELLOW, step(3.72, 4.02, d) * step(0.44, 0.37, h) * step(-0.32, -0.25, h) * np.where(depth < 0.030, 1.0, 0.80))
    return colour


# Blue marks and borders of the head, by height: hind border of the face, i.e. the edge of the cheek, and the blue plate on the gill cover.
CHEEK = ([-0.56, -0.48, -0.38, -0.20, 0.00, 0.16, 0.28], [0.62, 0.74, 0.800, 0.835, 0.850, 0.850, 0.830])
PLATE = ([-0.42, -0.34, -0.20, -0.10, 0.00, 0.10, 0.18, 0.26], [0.925, 0.975, 1.045, 1.075, 1.050, 1.020, 1.005, 1.000])
PLATE_WIDTH = ([-0.42, -0.34, -0.20, -0.10, 0.00, 0.10, 0.18, 0.26], [0.000, 0.018, 0.026, 0.044, 0.050, 0.046, 0.030, 0.000])
CROWN = dict(d=0.745, spot=0.142, ring=0.225)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = coat(d, h)
    head = paint_head(d, h, x, colour, t, ring)
    colour = np.where((d < 1.35)[..., None], head, colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.06, 0.18, 0.34, 0.52, 0.70, 0.86, 1.0], [0.97, 0.98, 1.02, 1.05, 1.03, 0.97, 0.92, 0.93])
    colour = colour * form[..., None]
    # shadow behind the gill cover and at the root of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.25, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(3.0, 3.8, k))[..., None]
    return paint_mouth(colour, y, d, ring)


def paint_head(d, h, x, colour, t, ring):
    """A yellow-green face in a blue head: cheek edged with small blue teeth, blue plate on the gill cover, and the crown."""
    grain = noise(d * 16, h * 16, 44) - 0.5
    cheek = d - np.interp(h, *CHEEK)
    # face and gill cover
    face = ramp(h, [-0.58, -0.35, -0.05, 0.25, 0.42], [(96, 164, 112), (164, 184, 60), (214, 200, 34), (204, 196, 40), (140, 182, 92)])
    face = face * (1 + 0.06 * grain)[..., None]
    brow = np.interp(d, [0.10, 0.30, 0.55, 0.85, 1.05, 1.15], [0.10, 0.26, 0.40, 0.30, 0.27, 0.22])        # where the green ends above
    throat = np.interp(d, [0.12, 0.25, 0.40, 0.62, 0.80, 0.95, 1.15], [-0.26, -0.36, -0.50, -0.52, -0.50, -0.43, -0.30])
    cover = (ring < GILL_RING + 0.5)
    on = step(0.045, -0.045, h - brow) * step(-0.012, 0.012, h - throat) * cover
    lid = mix(face, (190, 158, 44), 0.55 * step(0.02, 0.12, cheek))         # the gill cover behind the cheek is duller
    head = mix(colour, lid, on)
    # chin and breast a clear blue
    head = mix(head, (58, 142, 236), 0.55 * step(0.04, -0.06, h - throat) * step(0.75, 0.35, d) * (h < 0))

    def mark(where, core=None, tone=ELECTRIC, rim=ELECTRIC_SOFT):
        nonlocal head
        head = np.where(where[..., None], rim, head)
        if core is not None:
            head = np.where((where & core)[..., None], tone, head)
    # the edge of the cheek: a crease with a row of short blue teeth
    head = mix(head, (92, 104, 44), 0.60 * ((np.abs(cheek) < 0.0075) & (h > -0.50) & (h < 0.24)))
    teeth = (h > -0.44) & (h < 0.17) & (np.mod(h * DENSITY, 6) < 2.6) & (cheek > -0.012) & (cheek < 0.034)
    mark(teeth, cheek < 0.034)
    # the plate on the gill cover, with an orange seam behind it
    plate, half = d - np.interp(h, *PLATE), np.interp(h, *PLATE_WIDTH)
    seam = (plate > 0) & (plate < half + 0.040) & (h < 0.10) & (h > -0.46) & cover
    head = np.where(seam[..., None], (206, 120, 34), head)
    mark((np.abs(plate) < half) & cover, np.abs(plate) < half - 0.012)
    # above the eye, a bright brow
    ring_eye = np.hypot(d - EYE["d"], y_of(h) - EYE["y"]) / EYE["radius"]
    head = np.where(((ring_eye < 1.42) & (h > 0.215))[..., None], ELECTRIC, head)
    # nostrils
    for at in ((0.375, 0.215), (0.430, 0.228)):
        head = np.where((np.hypot(d - at[0], h - at[1]) < 0.0115)[..., None], (84, 88, 34), head)
    # the crown: a dark spot across the forehead, speckled and ringed with brilliant blue
    slope = d - CROWN["d"] - 1.8 * x * x + 1.0 * (h < 0)       # square to the forehead, whose sides fall away
    reach = np.hypot(slope * 1.18, x) + 0.010 * grain
    near = step(CROWN["ring"] + 0.06, CROWN["ring"] - 0.02, reach)
    head = mix(head, ELECTRIC, 0.95 * near)
    row = np.floor(slope * DENSITY / 3)
    dots = (np.mod(np.floor(slope * DENSITY), 3) == 1) & (np.mod(np.floor(x * DENSITY * 1.1) + 2 * np.mod(row, 2), 4) < 1)
    head = np.where((reach < CROWN["spot"])[..., None], (14, 24, 74), head)
    head = np.where(((reach < CROWN["spot"] - 0.012) & dots)[..., None], (84, 168, 255), head)
    return head


def y_of(h):
    return h + AXIS_Y


def paint_mouth(colour, y, d, ring):
    """Thick, bright blue lips around a small mouth, and a yellow fold behind them."""
    cleft = mouth(d)
    front = (y > cleft - 0.014) & (d < MOUTH_CORNER + 0.02)
    height = np.interp(d, [0.06, 0.12, 0.19], [0.200, 0.130, 0.030])
    lip = front & ((ring < 1.6) | (y < cleft + height))
    fold = front & ~lip
    colour = mix(colour, (66, 150, 246), 0.95 * lip)
    colour = mix(colour, (232, 206, 40), 0.55 * fold)
    return mix(colour, (52, 40, 66), 0.88 * (d < MOUTH_CORNER + 0.02) * (y > cleft - 0.024) * (y < cleft + 0.009))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(74, 158, 250), (66, 150, 246), (58, 142, 236), (48, 124, 226), (42, 108, 220)])
    d = d + LENGTH / 2      # behind the lip the yellow of the cheek begins
    colour = mix(colour, (222, 204, 34), step(0.115, 0.140, d) * step(2.25, 1.95, k))
    return mix(colour, (52, 40, 66), 0.65 * (k < 1.10))


def paint_eye(attrs):
    """An orange iris round a black pupil, under a lid of brilliant blue."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.45, 0.62, 0.86], [(255, 196, 40), (250, 168, 30), (226, 116, 22)])
    colour = np.where((radius > 0.84)[..., None], np.where((b > -0.10)[..., None], ELECTRIC, (92, 160, 214)), colour)
    colour = np.where(((radius > 0.60) & (b > 0.30))[..., None], (52, 122, 244), colour)       # the lid
    colour = np.where((radius <= 0.47)[..., None], (8, 8, 16), colour)
    colour = np.where(((radius > 0.47) & (radius < 0.56))[..., None], (150, 84, 20), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.20)) < 0.115)[..., None], (232, 240, 255), colour)


def within(p, h, corners):
    """Which points lie inside a polygon."""
    inside = np.zeros(np.shape(p), bool)
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        if ay != by:
            inside ^= ((ay > h) != (by > h)) & (p < ax + (h - ay) * (bx - ax) / (by - ay))
    return inside


def scalloped(m, depth):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def blade(p, h, m, crest, hind, root):
    """What both great fins share: the coat runs on over them, crossed by the rays; bright blue edges, the hind one
    broad where it meets the stalk."""
    colour = coat(p, h)
    away = step(0.10, 0.45, m.along) * step(2.7, 3.3, p)
    streak = np.abs(np.mod(m.position * (m.count - 1) * 1.0, 1.0) - 0.5) < 0.16
    colour = mix(colour, colour * 0.80, 0.75 * away * (streak & (m.cell >= 0)))
    outer = paintkit.polyline_distance(p, h, crest)[0]
    inner, share = paintkit.polyline_distance(p, h, hind)
    # the hind edge: navy, then a brilliant seam that thins out towards the thread
    broad = np.interp(share, [0.0, 0.25, 0.45, 0.65, 1.0], [0.0, 0.026, 0.040, 0.070, 0.100])
    colour = mix(colour, NAVY, 0.80 * step(broad + 0.09, broad + 0.01, inner) * step(0.25, 0.5, share))
    colour = np.where((inner < broad)[..., None], ELECTRIC_SOFT, colour)
    colour = np.where((inner < broad * 0.62)[..., None], ELECTRIC, colour)
    rim = step(4.80, 4.55, p)
    colour = mix(colour, ELECTRIC_SOFT, 0.95 * (outer < 0.037) * rim)
    colour = mix(colour, ELECTRIC, 1.0 * (outer < 0.024) * rim)
    return colour, within(p, h, [*crest, *hind[1:], *root])


def paint_dorsal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = blade(p, h, m, CREST, DORSAL_HIND, [(3.40, 0.28), (3.00, 0.60), (2.30, 0.90), (1.70, 0.95), (0.80, 0.70)])
    # the tips of the front spines stand out of the membrane a little
    notch = 0.020 * np.mod((p - 0.92) / 0.125, 1.0) * step(2.7, 2.2, p)
    line = np.interp(p, *np.array(CREST).T) - notch
    colour = np.where(((h > line - 0.036) & (p < 2.7))[..., None], ELECTRIC_SOFT, colour)
    colour = np.where(((h > line - 0.023) & (p < 2.7))[..., None], ELECTRIC, colour)
    return colour, alpha & (h < line)


def paint_anal(p, q, m):
    return blade(p, q - AXIS_Y, m, KEEL, ANAL_HIND, [(3.40, -0.15), (3.00, -0.45), (2.40, -0.85), (1.95, -0.95)])


def paint_caudal(p, q, m):
    """Plain yellow, deeper towards the root, with faint rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(255, 194, 26), (255, 206, 22), (255, 214, 24), (236, 214, 40)])
    colour = colour * (1 + 0.04 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0066) | ((np.abs(m.across - 0.5) * m.gap < 0.0066) & (m.along > 0.5))
    colour = np.where(lines[..., None], mix(colour, (222, 146, 8), 0.42 * step(0.05, 0.4, m.along)), colour)
    return colour, scalloped(m, 0.02)


def paint_pectoral(p, q, m):
    """Yellow, with a dark blotch in a ring of bright blue at the root."""
    colour = ramp(m.along, [0.0, 0.40, 0.75, 1.0], [(214, 186, 30), (240, 206, 28), (250, 214, 34), (232, 212, 62)])
    ray = m.ray < 0.0090
    colour = np.where(ray[..., None], mix(colour, (150, 128, 30), 0.46), colour)
    spot = np.hypot((p - 0.200) / 0.165, (q + 0.010) / 0.150) + 0.05 * (noise(p * 40, q * 40, 5) - 0.5)
    lower = (p < 0.16) | (q < -0.02) & (p < 0.27)
    colour = np.where(((spot < 1.62) & lower)[..., None], ELECTRIC_SOFT, colour)
    colour = np.where(((spot < 1.50) & lower)[..., None], ELECTRIC, colour)
    colour = np.where((spot < 1.0)[..., None], (24, 20, 56), colour)
    colour = np.where((spot < 0.76)[..., None], (66, 72, 150), colour)
    colour = np.where(((spot < 0.68) & (np.mod(np.floor(p * DENSITY) + np.floor(q * DENSITY), 3) == 0))[..., None], (82, 90, 176), colour)
    return colour, scalloped(m, 0.035) | (ray & m.inside & (m.along <= 1.0))


def paint_pelvic(p, q, m):
    """Yellow; the first soft ray is drawn out."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(226, 190, 34), (252, 214, 28), (255, 224, 60)])
    colour = np.where((m.ray < 0.0085)[..., None], mix(colour, (190, 144, 22), 0.55), colour)
    return colour, scalloped(m, 0.05)


# ---------------------------------------------------------------------------------------------
# The young: blue-black with bowed bars of light blue, a yellow face and breast, on the same model. The bars are lines on
# the side view, (d, h) with their half width, measured from photographs of young fish from the side and moved to the
# landmarks of this body, so they too run on over joints and fins. Their bow tells them from the young blue angelfish,
# whose bars are straight.

BAR, BAR_CORE = (52, 156, 255), (126, 206, 255)
DEEP_BLUE, BRIGHT_BLUE = (26, 62, 226), (62, 136, 255)
AMBER, FACE = (255, 160, 22), (255, 190, 30)
FACE_BAR = [(0.585, 0.640), (0.500, 0.480), (0.425, 0.300), (0.392, 0.100), (0.400, -0.100), (0.440, -0.300), (0.510, -0.500), (0.620, -0.800)]
CHEEK_BAR = [(1.000, 1.100), (0.940, 0.850), (0.870, 0.600), (0.820, 0.300), (0.800, 0.050), (0.810, -0.200), (0.850, -0.450), (0.930, -0.720), (1.080, -1.100)]
TRUNK_BARS = [
    ([(2.12, 1.180), (1.93, 0.930), (1.76, 0.600), (1.66, 0.250), (1.64, -0.050), (1.70, -0.380), (1.85, -0.700), (2.08, -0.940), (2.36, -1.090)], 0.056),
    ([(3.06, 1.120), (2.84, 0.880), (2.66, 0.560), (2.56, 0.220), (2.54, -0.060), (2.60, -0.380), (2.75, -0.680), (2.95, -0.900), (3.20, -1.030)], 0.052),
    ([(3.72, 0.930), (3.52, 0.700), (3.38, 0.420), (3.32, 0.150), (3.32, -0.120), (3.38, -0.400), (3.52, -0.660), (3.74, -0.860)], 0.043),
]
# Between them two thin lines of deep blue, which come and go.
FAINT_BARS = [[(2.36, 0.800), (2.20, 0.480), (2.12, 0.150), (2.11, -0.120), (2.17, -0.420), (2.30, -0.680)], [(3.12, 0.640), (3.00, 0.340), (2.95, 0.080), (2.96, -0.160), (3.03, -0.420)]]
BREAST = ([0.70, 0.95, 1.12, 1.30, 1.50, 1.75, 2.10], [0.20, 0.17, 0.08, -0.13, -0.33, -0.56, -0.85])       # how far up the yellow behind the gill cover reaches
# The threads of the great fins grow later: on the young both end in a rounded corner above and below the root of the tail fin.
YOUNG_CREST = [*CREST[:9], (3.62, 1.200), (3.84, 1.150), (4.00, 1.075), (4.09, 0.990), (4.10, 0.925)]
YOUNG_KEEL = [*KEEL[:5], (3.70, -1.160), (3.92, -1.125), (4.08, -1.060), (4.15, -0.985), (4.13, -0.930)]


def young_coat(d, h, stalk=False):
    """Colour of the trunk and the scaled fins of a young one at a place of the side view, on the skin with the yellow end of the `stalk`."""
    crest, keel = np.interp(d, *np.array(YOUNG_CREST).T), np.interp(d, *np.array(KEEL).T, left=-1.2)
    soft = noise(d * 2.4, h * 2.4, 11) - 0.5
    depth, side, number = scales(d, h)
    colour = ramp(h + 0.12 * soft, [-1.1, -0.5, 0.1, 0.7, 1.1], [(20, 24, 66), (23, 26, 68), (30, 33, 82), (32, 38, 98), (30, 42, 118)])
    # the shoulder between the second and third bar shimmers blue
    colour = mix(colour, (38, 62, 176), 0.55 * step(-0.05, 0.45, h) * step(1.80, 1.45, d))
    # both great fins are a deep, glowing blue, which behind takes in their whole blades
    reach = np.interp(d, [0.9, 1.6, 2.4, 3.2, 3.7, 4.1], [0.12, 0.20, 0.30, 0.50, 0.68, 0.70])
    fin = np.maximum(step(reach + 0.09, reach - 0.09, crest - h + 0.12 * soft), step(1.9, 2.4, d) * step(reach + 0.05, reach - 0.13, h - keel + 0.12 * soft))
    colour = mix(colour, DEEP_BLUE, 0.92 * fin)
    colour = colour * (0.90 + 0.20 * step(0.090, 0.025, depth) * (0.5 + number))[..., None]      # the scales only just show
    for line in FAINT_BARS:
        near, share = paintkit.polyline_distance(d, h, line)
        colour = mix(colour, (44, 84, 240), 0.85 * (near < 0.017 + 0.010 * number) * step(0.0, 0.2, share) * step(1.0, 0.8, share))
    # breast and belly orange-yellow as far as the first bar of the trunk, scale by scale at the upper edge
    bar = np.interp(-h, [-y for _, y in TRUNK_BARS[0][0]], [x for x, _ in TRUNK_BARS[0][0]])
    breast = (h + 0.05 * (number - 0.5) < np.interp(d, *BREAST)) & (d < bar)
    warm = ramp(h + 0.10 * soft, [-1.05, -0.55, 0.15], [(255, 196, 34), (255, 178, 26), AMBER])
    warm = warm * (0.94 + 0.08 * step(0.090, 0.025, depth))[..., None]
    colour = np.where(breast[..., None], warm, colour)
    for line, half in TRUNK_BARS:
        colour = draw_bar(colour, d, h, line, half, 0.55 * fin)
    return np.where((stalk & (d > 3.86 + 0.25 * (h - 0.06) ** 2))[..., None], (255, 196, 24), colour)


def draw_bar(colour, d, h, line, half, sunk=0.0):
    """A light-blue bar with a paler middle. Where it is `sunk`, in the blue of the fins, it glows less."""
    near, _ = paintkit.polyline_distance(d, h, line)
    tone = np.where((near < half * 0.62)[..., None], BAR_CORE, BAR).astype(float)
    tone = mix(tone, BRIGHT_BLUE, np.broadcast_to(sunk, np.shape(d)))
    return np.where((near < half)[..., None], tone, colour)


def paint_young_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = young_coat(d, h, stalk=True)
    # the dark band through the eye between two bars, and the plain yellow face before it
    ahead = d - np.interp(-h, [-y for _, y in CHEEK_BAR], [x for x, _ in CHEEK_BAR])
    front = d - np.interp(-h, [-y for _, y in FACE_BAR], [x for x, _ in FACE_BAR])
    band = ramp(h, [-0.75, -0.35, 0.2, 0.9], [(28, 48, 150), (26, 32, 88), (28, 28, 70), (26, 30, 84)])
    colour = np.where(((ahead < 0) & (d < 1.10))[..., None], band, colour)
    face = ramp(h, [-0.45, -0.10, 0.20, 0.45], [(255, 200, 44), (255, 196, 34), FACE, (255, 164, 24)])
    colour = np.where(((front < 0) & (d < 0.70))[..., None], face, colour)
    head = d < 1.25
    # on the forehead, which slopes away, the side view would draw the bar out too wide
    colour = np.where(head[..., None], draw_bar(colour, d, h, FACE_BAR, 0.042 * np.interp(t, [0.08, 0.30], [0.62, 1.0])), colour)
    colour = np.where(head[..., None], draw_bar(colour, d, h, CHEEK_BAR, 0.058), colour)
    for at in ((0.300, 0.150), (0.335, 0.175)):       # nostrils
        colour = np.where((np.hypot(d - at[0], h - at[1]) < 0.0115)[..., None], (176, 104, 14), colour)
    form = np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.0], [0.97, 1.00, 1.04, 1.06, 1.03, 0.97, 0.91, 0.92])
    colour = colour * form[..., None]
    colour *= (1 - 0.20 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(3.0, 3.8, k))[..., None]
    return mix(colour, (112, 58, 22), 0.80 * (d < MOUTH_CORNER + 0.02) * (y > mouth(d) - 0.020) * (y < mouth(d) + 0.008))


def paint_young_jaw(attrs):
    k = attrs[..., 3]
    return mix(ramp(k, [1.0, 2.0, 4.0], [(255, 200, 44), (252, 192, 38), (236, 170, 30)]), (112, 58, 22), 0.55 * (k < 1.10))


def paint_young_eye(attrs):
    """A dark eye, which the band swallows, with a thin orange ring round the pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.60, 0.85, 1.05, 1.22], [(84, 48, 30), (54, 38, 44), (36, 34, 66), (28, 29, 72)])
    colour = np.where(((radius > 0.50) & (radius < 0.66))[..., None], (246, 142, 40), colour)
    colour = np.where((radius <= 0.50)[..., None], (8, 8, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.20)) < 0.115)[..., None], (232, 240, 255), colour)


def young_blade(p, h, m, outline, hind):
    """What both great fins of the young share: the coat runs on over them in fine rays, up to a bright blue margin."""
    colour = young_coat(p, h) * (1.10, 1.05, 1.10)      # upright sheets get less light than the back they stand on
    streak = (np.abs(np.mod(m.position * (m.count - 1), 1.0) - 0.5) < 0.16) & (m.cell >= 0)
    colour = mix(colour, colour * 0.78, 0.7 * step(0.10, 0.45, m.along) * step(2.7, 3.3, p) * streak)
    near = np.minimum(paintkit.polyline_distance(p, h, outline)[0], paintkit.polyline_distance(p, h, hind)[0])
    colour = np.where((near < 0.044)[..., None], BRIGHT_BLUE, colour)
    return np.where((near < 0.024)[..., None], (96, 184, 255), colour)


def paint_young_dorsal(p, q, m):
    h = q - AXIS_Y
    shown = paint_dorsal(p, q, m)[1] & within(p, h, [*YOUNG_CREST, (4.05, 0.80), (3.70, 0.10), (0.80, 0.10)])
    return young_blade(p, h, m, YOUNG_CREST, DORSAL_HIND[4:]), shown


def paint_young_anal(p, q, m):
    h = q - AXIS_Y
    shown = paint_anal(p, q, m)[1] & within(p, h, [*YOUNG_KEEL, (4.05, -0.75), (3.80, 0.0), (1.90, 0.0)])
    return young_blade(p, h, m, YOUNG_KEEL, ANAL_HIND[3:]), shown


def paint_young_pectoral(p, q, m):
    """Yellow, and held shorter: the clear outer membrane is left out, or it would cut the first bar of the trunk in two."""
    colour = ramp(m.along, [0.0, 0.30, 0.70], [AMBER, (255, 184, 30), (255, 214, 60)])
    colour = np.where((m.ray < 0.0090)[..., None], mix(colour, (214, 122, 14), 0.45), colour)
    return colour, m.inside & (m.along <= 0.59 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_young_spine():
    """The spine crosses the hind end of the dark band, the bar on the cheek and the yellow behind it."""
    d = np.linspace(SPINE[0][0], SPINE[2][0], 28)
    edge = np.interp(0.50, [-y for _, y in CHEEK_BAR], [x for x, _ in CHEEK_BAR])
    return np.where((d < edge - 0.058)[:, None], (27, 38, 112), np.where((d < edge + 0.058)[:, None], BAR_CORE, (255, 176, 40)))


ADULT = SimpleNamespace(skin=paint_skin, jaw=paint_jaw, eye=paint_eye, spine=(ELECTRIC, ELECTRIC_SOFT), gills=(26, 44, 96), chin=(52, 130, 230),
                        dorsal=paint_dorsal, anal=paint_anal, caudal=paint_caudal, pectoral=paint_pectoral, pelvic=paint_pelvic)
YOUNG = SimpleNamespace(skin=paint_young_skin, jaw=paint_young_jaw, eye=paint_young_eye, spine=(paint_young_spine(), paint_young_spine() * 0.86), gills=(62, 38, 50), chin=(246, 184, 36),
                        dorsal=paint_young_dorsal, anal=paint_young_anal, caudal=paint_caudal, pectoral=paint_young_pectoral, pelvic=paint_pelvic)


def paint(model, parts, look=ADULT):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ring = attrs[..., 4]
    colour[skin] = look.skin(attrs[skin][:, None])[:, 0]        # only the texels in use
    alpha |= skin
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = look.jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 96, 92)), ("gills", look.gills)):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["throat"]     # from the lining of the mouth to the skin under the chin
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = look.chin, True
    colour[y:y + PATCH // 2, x:x + PATCH] = (150, 96, 92)
    x, y = LAYOUT["spine"]
    colour[y:y + 9, x:x + 28], alpha[y:y + 9, x:x + 28] = look.spine[0], True
    colour[y + 5:y + 9, x:x + 28] = look.spine[1]
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = look.eye(attrs)[mask], True
    # The coarse faces seen from afar reach past the outline of the head: bleed wider there, and only
    # there, or the colour would run into the fins next to it.
    wide_colour, wide_alpha = paintkit.bleed(colour, alpha, 7)
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    head = np.s_[:LAYOUT["dorsal_1"][1] - 3, :LAYOUT["skin"][0] + int(1.3 * DENSITY)]
    colour[head], alpha[head] = wide_colour[head], wide_alpha[head]
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    alpha &= ~(ring > FIRST_CAUDAL + 0.35 + 0.55 * tongues)
    x, y = LAYOUT["skin"]
    end = np.s_[y + int(0.8 * DENSITY):y + int(1.7 * DENSITY), x + int((JOINTS[2] + 0.02) * DENSITY):x + int((JOINTS[2] + 0.24) * DENSITY)]
    alpha[end] &= skin[end]
    painters = {"dorsal_1": look.dorsal, "dorsal_2": look.dorsal, "anal": look.anal, "pelvic": look.pelvic, "caudal": look.caudal, "pectoral": look.pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[mask][:, None, 0], attrs[mask][:, None, 1]
        fin_colour, fin_alpha = painter(p, q, paintkit.FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[:, 0], fin_alpha[:, 0]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn without a pause, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 3.2, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-15 + 22 * animkit.sine(phase, 4, l)), s * 11 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * (-4 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 130), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 140), 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Gliding through the reef: the trunk hardly moves, the tail beats gently, and the pectoral fins do much of the work.
    swim = animkit.Clip(0.60, 16)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.0, 50), ("tail", 7.0, 105), ("caudal_fin", 12.0, 160), ("dorsal_fin_2", 1.6, 120), ("anal_fin", 1.6, 130)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 30)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 27 * animkit.sine(phase, 1, l)), s * 13 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 3))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, paired fins pressed on. The scaled dorsal fin cannot fold away; it only settles.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -2.6, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165), ("dorsal_fin_2", 2.0, 130), ("anal_fin", 2.0, 130)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (6, sign * 3, sign * 3))
    dart.hold("dorsal_fin_1", "position", (0, -0.03, 0)).hold("dorsal_fin_2", "position", (0, -0.03, 0)).hold("anal_fin", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.40 - AXIS_Y + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -18), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 6 * max(0.0, curl(phase))), 0))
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
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, YOUNG))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
