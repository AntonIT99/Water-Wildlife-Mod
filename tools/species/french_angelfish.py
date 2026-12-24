"""French angelfish (Pomacanthus paru), adult and young: model, textures and animations.

    python tools/species/french_angelfish.py            writes the asset files, with a second texture for the young
    python tools/species/french_angelfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
end of the tail; the thread of the dorsal fin trails a little further. Lengths below are `d`, units
behind the tip of the snout; heights in the tables are `h` above the long axis of the fish, which lies
`AXIS_Y` above the entity's origin. Proportions are measured from photographs exactly from the side: a
disc 65 % of the total length deep with the fins, 56 % with only their thick scaled bases, 16 % wide.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "french_angelfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 68        # texels per unit: a scale of the flank is 7 texels long and 8 high
EYE_DENSITY = 100
LENGTH = 4.8
AXIS_Y = 1.44


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. Behind the shoulder it takes in the
# thick, scaled lower parts of the dorsal and anal fin; their long blades stand on it as sheets.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.045, -0.100, 0.085),
    (0.05, 0.110, -0.155, 0.122),
    (0.10, 0.165, -0.195, 0.152),
    (0.16, 0.205, -0.245, 0.182),
    (0.24, 0.250, -0.320, 0.206),
    (0.36, 0.400, -0.430, 0.238),
    (0.50, 0.600, -0.580, 0.270),
    (0.70, 0.855, -0.785, 0.310),
    (0.85, 1.000, -0.900, 0.333),
    (1.00, 1.120, -0.995, 0.352),
    (1.20, 1.245, -1.080, 0.368),
    (1.50, 1.380, -1.160, 0.378),
    (1.80, 1.465, -1.190, 0.375),
    (2.10, 1.500, -1.180, 0.358),
    (2.45, 1.475, -1.130, 0.324),
    (2.85, 1.330, -0.995, 0.262),
    (3.10, 1.150, -0.840, 0.216),
    (3.30, 0.955, -0.670, 0.180),
    (3.50, 0.720, -0.450, 0.147),
    (3.65, 0.520, -0.290, 0.126),
    (3.82, 0.390, -0.230, 0.098),
    (3.98, 0.400, -0.245, 0.066),
])
MOUTH_CORNER = 0.16
JOINTS = (2.85, 3.65, 3.98)       # body | rear | tail | caudal fin
AXIS = AXIS_Y + 0.078             # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.26, 0.050), (0.60, 0.160), (0.88, 0.310), (1.00, 0.50), (0.87, 0.74), (0.50, 0.930)]
REAR_SHAPE = [(0.20, 0.110), (0.52, 0.235), (0.85, 0.360), (1.00, 0.52), (0.78, 0.72), (0.27, 0.895)]
TAIL_SHAPE = [(0.42, 0.060), (0.78, 0.180), (0.97, 0.340), (1.00, 0.50), (0.94, 0.67), (0.58, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.034, 0.042, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS_Y + OUTLINE("top", d)


def bot(d):
    return AXIS_Y + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very front, sloping down a little."""
    return AXIS_Y - 0.020 - d * 0.036 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.78, 0.085), (0.97, 0.22), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between these two rings the forehead rises in one steep line, and the eye sits on their flat upper side.
    muzzle = section([0.35, 0.35, 0.35, 0.36, 0.37, 0.36, 0.34, 0.32], [(0.36, 0.022), (0.72, 0.070), (0.95, 0.135), (1.0, 0.56), (0.88, 0.80), (0.50, 0.95)])
    cheek = section([0.78, 0.78, 0.78, 0.78, 0.76, 0.56, 0.48, 0.44], [(0.30, 0.030), (0.66, 0.095), (0.92, 0.190), (1.0, 0.55), (0.90, 0.80), (0.52, 0.95)])
    # The edge of the gill cover bulges back at the height of the mouth and runs far forward to the throat.
    gill = section([1.08, 1.08, 1.08, 1.10, 1.12, 0.72, 0.70, 0.84], [(0.28, 0.040), (0.62, 0.135), (0.90, 0.270), (1.0, 0.50), (0.91, 0.79), (0.53, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (0.08, 0.12, 0.16, 0.18, 0.18, 0.16, 0.12, 0.08)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.50, 0.05), (0.84, 0.22), (0.99, 0.55)])
    lip[:4] = [(0, AXIS_Y + 0.138, z(0.030)), (0.066, AXIS_Y + 0.127, z(0.034)), (0.108, AXIS_Y + 0.094, z(0.046)), (0.127, mouth(0.05) + 0.062, z(0.062))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.10, [(0.44, 0.03), (0.78, 0.13), (0.94, 0.36)]),
        corner,
        muzzle,
        cheek,
        gill,
        shoulder,
        section([1.48, 1.48, 1.48, 1.48, 1.50, 1.44, 1.38, 1.34], BODY_SHAPE),
        section(1.90, BODY_SHAPE),
        section(2.40, between(BODY_SHAPE, REAR_SHAPE, 0.45)),
        section(JOINTS[0], REAR_SHAPE),
        section(3.27, REAR_SHAPE),
        section(JOINTS[1], between(REAR_SHAPE, TAIL_SHAPE, 0.6)),
        section(3.82, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.585, y=AXIS_Y + 0.335, radius=0.116)
SOCKET = 1.22    # the raised rim of the socket reaches this far beyond the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (287, 2), "caudal": (441, 2), "anal": (287, 105), "dorsal_1": (287, 194), "pectoral": (440, 190),
          "skin_far": (2, 201), "eye": (80, 220), "jaw": (118, 214), "pelvic": (150, 222), "spine": (150, 242), "mouth": (240, 222), "gills": (248, 222), "throat": (256, 222)}
PATCH = 6      # side of the plain patches for the inside of the mouth and the gill slit
FAR_SHARE = 4  # the skin seen from afar has its own small picture, in which this many texels are blended into one

# Outer edges of the two great fins, as (d, h): along the back into the long thread, and down the rounded hind edge.
CREST = [(0.92, 1.055), (1.20, 1.335), (1.50, 1.500), (1.80, 1.620), (2.10, 1.700), (2.50, 1.750), (2.80, 1.758), (3.20, 1.728),
         (3.60, 1.645), (3.90, 1.565), (4.20, 1.500), (4.50, 1.440), (4.75, 1.388), (4.95, 1.338)]
DORSAL_HIND = [(4.95, 1.322), (4.75, 1.345), (4.50, 1.385), (4.20, 1.428), (4.02, 1.440), (3.94, 1.415), (4.02, 1.330), (4.09, 1.190), (4.125, 1.00),
               (4.095, 0.790), (4.010, 0.590), (3.930, 0.450), (3.850, 0.385), (3.76, 0.375)]
KEEL = [(1.95, -1.160), (2.20, -1.240), (2.50, -1.320), (2.80, -1.365), (3.10, -1.385), (3.40, -1.370), (3.70, -1.315), (4.00, -1.258), (4.25, -1.228), (4.50, -1.222)]
ANAL_HIND = [(4.50, -1.212), (4.25, -1.165), (4.09, -1.115), (4.10, -1.030), (4.165, -0.920), (4.175, -0.780), (4.115, -0.600), (4.015, -0.420), (3.910, -0.290), (3.80, -0.225)]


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
    front = [[(0.89, 0.930), (1.25, 1.120), (1.25, 1.420), (0.89, 1.080)], [(1.25, 1.120), (1.80, 1.320), (1.80, 1.660), (1.25, 1.420)],
             [(1.80, 1.320), (2.35, 1.330), (2.35, 1.778), (1.80, 1.660)], [(2.35, 1.330), (2.97, 1.090), (2.97, 1.785), (2.35, 1.778)]]
    back = [[(2.80, 1.200), (3.20, 0.950), (3.30, 1.745), (2.80, 1.785)], [(3.20, 0.950), (3.72, 0.923), (3.80, 1.630), (3.30, 1.745)],
            [(3.72, 0.923), (4.17, 0.900), (4.15, 1.250), (3.80, 1.630)], [(3.80, 1.630), (4.00, 1.413), (4.97, 1.300), (4.97, 1.352)],
            [(3.20, 0.950), (3.60, 0.330), (3.90, 0.330), (3.72, 0.923)], [(3.72, 0.923), (3.90, 0.330), (4.17, 0.900)]]
    below = [[(1.92, -1.040), (2.60, -0.940), (2.60, -1.375), (1.92, -1.180)], [(2.60, -0.940), (3.25, -0.580), (3.30, -1.405), (2.60, -1.375)],
             [(3.25, -0.580), (3.70, -0.600), (3.90, -1.310), (3.30, -1.405)], [(3.70, -0.600), (4.22, -0.620), (4.22, -1.250), (3.90, -1.310)],
             [(4.22, -1.250), (4.22, -1.140), (4.52, -1.200), (4.52, -1.240)], [(3.25, -0.580), (3.55, -0.170), (3.93, -0.170), (3.70, -0.600)], [(3.70, -0.600), (3.93, -0.170), (4.22, -0.620)]]
    spread = np.linspace(-1, 1, 17)     # short, with a rounded hind edge and marked corners
    far = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.88, 1.0], [LENGTH, LENGTH - 0.018, LENGTH - 0.080, LENGTH - 0.175, LENGTH - 0.310])
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.35, 0.65, 0.88, 1.0], [0, 0.235, 0.445, 0.590, 0.625])
    caudal = [((3.95 + 0.03 * (1 - abs(t)), AXIS + 0.290 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a broad fan, longest near its upper edge
        length = np.interp(t, [-1, -0.6, 0, 0.5, 0.85, 1], [0.44, 0.60, 0.760, 0.835, 0.815, 0.70])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-40, -5, 25]))
        base = np.array([0.015 * t, 0.115 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.16, 0.030), (1.00, -0.025), (0.80, -0.075), (0.62, -0.115), (0.45, -0.140), (0.30, -0.140)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.034, -0.034, 6), pelvic_tips)]
    return {
        "dorsal_1": Sheet(front, sweep([(0.90, 0.95), (1.50, 1.28), (2.10, 1.40), (2.85, 1.24)], [(CREST[:7], 13)])),
        "dorsal_2": Sheet(back, sweep([(2.60, 1.36), (2.90, 1.22), (3.20, 0.98), (3.45, 0.70), (3.62, 0.44)], [(CREST[6:], 14), (DORSAL_HIND, 14)])),
        "anal": Sheet(below, sweep([(1.92, -1.08), (2.50, -1.05), (2.90, -0.90), (3.20, -0.68), (3.45, -0.42), (3.62, -0.23)], [(KEEL, 14), (ANAL_HIND, 10)])),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.352, AXIS_Y - 0.270, z(1.13)])
PECTORAL_ALONG = unit([0.40, 0.36, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.14, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.120, AXIS_Y - 1.035, z(1.24)])
PELVIC_ALONG = unit([0.13, -0.255, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.89, 0]), PELVIC_ALONG))
# The spine at the corner of the cheek: upper and lower end of its foot, and its tip, as (d, h).
SPINE = ((0.60, -0.345), (0.57, -0.445), (0.93, -0.470))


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
    body = model.bone("body", "root", (0, AXIS_Y, z(1.75)))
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
            mesh.add(points, uv, inside=(0, AXIS_Y + 0.4, z(0.1)), island="mouth")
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
    # Without mipmaps the yellow scale edges would glitter on a fish of a few pixels. Its far skin therefore
    # shows a small picture in which they are already blended with the dark between them.
    near, small = np.array(LAYOUT["skin"]), np.array(LAYOUT["skin_far"])
    for mesh in model.far.values():
        for face in mesh.faces:
            if face.island == "skin":
                face.uvs = [tuple(small + (np.array(uv) - near) / FAR_SHARE) for uv in face.uvs]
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

YELLOW, GOLD, ORANGE = (252, 204, 44), (232, 198, 74), (246, 172, 30)
WHITISH = (206, 214, 222)
MOUTH_LINE = (58, 50, 62)


def scales(d, h):
    """The scales of the flank: how far in from its free, rounded hind edge a place lies on its scale, how far from the
    middle of its height (-1..1), and a number for each scale. As on the fish each lies over the one behind it."""
    pitch, height = 0.100, 0.132
    # The columns bow like the edge of the gill cover, and the rows draw together towards the tail stalk, where the
    # scales are smaller. Neither is quite regular, or a fish far away would show the stripes of a moire.
    d = d + 0.15 * (h - 0.1) ** 2 + 0.10 * (noise(d * 2.2, h * 2.2, 51) - 0.5)
    h = (h - 0.08 + 0.08 * (noise(d * 2.0, h * 2.0, 52) - 0.5)) * np.interp(d, [2.6, 3.3, 3.9], [1.0, 1.15, 1.6])
    column = np.floor(d / pitch).astype(int)
    depth, side, number = np.full(np.shape(d), 0.10), np.zeros(np.shape(d)), np.zeros(np.shape(d))
    for back in (0, 1, 2):        # the scales further in front are drawn last, on top
        i = column + 1 - back
        shift = 0.5 * (i % 2) + 0.30 * (paintkit.cell_random(i, 0, 3) - 0.5)
        row = np.round(h / height - shift)
        off = (h / height - shift - row) / 0.5      # -1..1 over the height of the scale
        edge = (i + 0.95) * pitch + 0.070 * (np.sqrt(np.maximum(1 - (off * 0.96) ** 2, 0)) - 1) + 0.030 * (paintkit.cell_random(i, row, 19) - 0.5)
        on = d <= edge
        depth = np.where(on, edge - d, depth)
        side = np.where(on, off, side)
        number = np.where(on, paintkit.cell_random(i, row, 7), number)
    return depth, side, number


def coat(d, h):
    """Colour of the trunk and the scaled fins at a place of the side view: blue-black, each scale of the flank edged yellow."""
    crest, keel = np.interp(d, *np.array(CREST).T), np.interp(d, *np.array(KEEL).T, left=-1.25)
    back, belly = OUTLINE("top", d), OUTLINE("bot", d)
    soft = noise(d * 2.4, h * 2.4, 11) - 0.5
    ground = ramp(h + 0.14 * soft, [-1.30, -0.95, -0.50, 0.05, 0.60, 1.10, 1.45, 1.75],
                  [(38, 44, 58), (43, 51, 67), (50, 61, 79), (56, 69, 90), (60, 75, 97), (67, 84, 106), (78, 96, 117), (90, 107, 122)])
    # the nape is the grey-blue of the face, which darkens into the trunk
    ground = mix(ground, (78, 100, 124), 0.85 * step(1.55, 0.75, d + 0.10 * soft) * step(-0.15, 0.55, h))
    # the blades of both fins are darkest behind
    ground = mix(ground, (38, 47, 64), 0.60 * step(3.3, 4.0, d) * step(1.55, 1.2, h))

    # The yellow edges start behind the gill cover and the pectoral fin, leave the breast and belly bare and
    # shrink to pale specks in rows on the bases of the fins.
    depth, side, number = scales(d, h)
    front = np.interp(h, [-1.0, -0.70, -0.35, 0.10, 0.60, 1.00, 1.35], [2.25, 1.85, 1.50, 1.38, 1.24, 1.26, 1.50])
    clear = step(front - 0.10, front + 0.10, d + 0.10 * soft)
    inner = np.minimum(back - 0.02 - h, h - belly - np.interp(d, [2.2, 2.9, 3.5], [0.16, 0.10, 0.03]))
    size = step(0.0, 0.30, inner) * step(4.16, 3.80, d + 0.10 * soft) ** 0.5
    size = np.where(np.abs(h - 0.08) < 0.27, np.maximum(size, step(4.12, 3.85, d)), size)
    reach = 0.34 + 0.42 * size                                      # of the height of the scale, how much is yellow
    width = (0.012 + 0.016 * size) * np.sqrt(np.maximum(1 - (side / reach) ** 2, 0))
    tone = mix(np.broadcast_to(np.array(GOLD, float), (*np.shape(d), 3)), (222, 212, 140), 0.55 * step(0.5, 1.3, h) + 0.25 * step(2.0, 1.3, d))
    tone = tone * (0.92 + 0.12 * number)[..., None]
    sheen = step(0.090, 0.030, depth)                               # each scale is a little lighter towards its free edge
    colour = ground * (0.92 + 0.13 * sheen)[..., None]
    marked = clear * step(0.08, 0.28, size)
    colour = mix(colour, tone, (0.72 + 0.22 * number) * (depth < width) * marked)
    colour = mix(colour, tone, 0.32 * ((depth >= width) & (depth < width + 0.015) & (np.abs(side) < reach)) * marked)
    # specks on the fins
    away = np.maximum(h - back, belly - h)
    speck = (np.abs(side) < 0.30) & (depth < 0.020) & (away > -0.10) & (number > 0.12)
    fade = step(0.42, 0.05, away) * step(1.7, 2.3, d) * ((away > 0) | (d < 3.55)) * (0.30 + 0.70 * (h > 0))
    colour = mix(colour, (166, 176, 172), 0.72 * speck * fade * (marked < 0.5))

    # The crest: an olive seam that turns yellow and runs out into the thread.
    under = crest - h
    seam = step(np.interp(d, [0.9, 2.0, 3.2, 3.8, 4.1], [0.03, 0.05, 0.09, 0.115, 0.115]), 0.0, under + 0.02 * soft) * (h > 0.9) * step(0.95, 1.2, d)
    amount = np.interp(d, [1.0, 1.8, 2.8, 3.4, 3.75, 4.05], [0.10, 0.30, 0.50, 0.85, 1.0, 1.0])
    seam = np.where(d > 3.93, h > np.interp(d, [3.93, 4.10, 4.25], [1.44, 1.41, 1.25]), seam)
    hue = ramp(d, [1.0, 2.2, 3.0, 3.6, 4.1, 4.95], [(112, 116, 100), (142, 132, 92), (170, 148, 78), (214, 174, 56), YELLOW, (255, 188, 34)])
    colour = mix(colour, hue, amount * seam)
    # the drawn out point of the anal fin is a dull brown
    return mix(colour, (128, 88, 48), 0.75 * step(3.95, 4.45, d) * (h < -1.10))


# The edge of the gill cover by height, and the crease between cheek and gill cover in front of it.
CREASE = ([-0.46, -0.36, -0.20, 0.00, 0.20, 0.34], [0.60, 0.70, 0.775, 0.810, 0.815, 0.800])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = coat(d, h)
    head = paint_head(d, h, colour, ring, k)
    colour = np.where((ring < GILL_RING + 0.5)[..., None], head, colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.0], [0.96, 1.00, 1.07, 1.10, 1.05, 0.96, 0.90, 0.92])
    colour = colour * form[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.34 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(3.0, 3.8, k) * step(5.3, 4.6, k))[..., None]
    return paint_mouth(colour, y, d, ring)


def paint_head(d, h, colour, ring, k):
    """A plain blue-grey face: paler round the mouth, small dark pores on the gill cover, and a yellow seam along its lower edge."""
    soft = noise(d * 5, h * 5, 44) - 0.5
    face = ramp(h + 0.06 * soft, [-0.55, -0.30, 0.0, 0.35, 0.70, 1.0], [(72, 88, 108), (90, 112, 136), (98, 124, 150), (92, 118, 144), (82, 106, 130), (76, 98, 122)])
    on = np.maximum(step(1.0, 0.6, h), 0.6) * step(1.30, 0.95, d + 0.10 * soft - 0.25 * step(0.75, 0.40, h))
    throat = np.interp(d, [0.20, 0.35, 0.50, 0.62, 0.75], [-0.34, -0.42, -0.475, -0.500, -0.500])     # below it the dark breast begins
    head = mix(colour, face, on * step(-0.012, 0.012, h - throat))
    crease = d - np.interp(h, *CREASE)
    low = (h > throat) & (h < 0.40)
    head = mix(head, (112, 134, 156), 0.30 * step(0.10, 0.02, -crease) * (crease < 0) * low)
    head = mix(head, (52, 64, 82), 0.60 * (np.abs(crease - 0.006) < 0.008) * low * step(0.40, 0.25, h))
    cover = (crease > 0.03) & (h < 0.42) & (h > throat)
    pores = cover & (paintkit.cell_random(np.floor(d * DENSITY), np.floor(h * DENSITY), 23) < 0.17)
    head = mix(head, (62, 78, 98), 0.36 * pores)
    # the seam of yellow skin along the lower edge of the gill cover
    seam = (ring > GILL_RING - 0.16) & (ring <= GILL_RING + 0.05) & (k > 4.12) & (k < 5.05) & (h > throat - 0.02) & (h < 0.05)
    head = np.where(seam[..., None], (206, 186, 62), head)
    # a pale mark in front of the eye, round the nostrils
    pale = step(1.15, 0.75, np.hypot((d - 0.400) / 0.070, (h - 0.300 - 0.25 * (d - 0.4)) / 0.040))
    head = mix(head, (188, 204, 216), 0.85 * pale)
    return np.where((np.hypot(d - 0.392, h - 0.300) < 0.014)[..., None], (54, 64, 80), head)


def paint_mouth(colour, y, d, ring):
    """Thick whitish lips around a small mouth; the pale skin runs back over the chin."""
    h, cleft = y - AXIS_Y, mouth(d)
    reach = np.interp(h, [-0.46, -0.36, -0.20, 0.0, 0.12, 0.24], [0.420, 0.400, 0.325, 0.255, 0.225, 0.170])
    colour = mix(colour, WHITISH, 0.94 * step(reach + 0.035, reach - 0.030, d + 0.03 * noise(h * 14, d * 14, 9)) * (ring < CORNER_RING + 1.3) * (h > -0.47))
    colour = mix(colour, (156, 170, 186), 0.55 * (np.abs(d - 0.185) < 0.010) * (h > cleft - AXIS_Y + 0.02) * (h < 0.20))      # the fold behind the lip
    return mix(colour, MOUTH_LINE, 0.90 * (d < MOUTH_CORNER + 0.02) * (y > cleft - 0.026) * (y < cleft + 0.010))


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(212, 218, 226), (204, 212, 220), (180, 190, 202), (164, 174, 188)])
    return mix(colour, MOUTH_LINE, 0.65 * (k < 1.10))


def paint_eye(attrs):
    """A yellow iris round a dark pupil edged pale blue, with a narrow blue rim below."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.50, 0.70, 0.98], [(255, 200, 34), (255, 206, 40), (238, 176, 26)])
    colour = np.where((radius > 1.0)[..., None], np.where((b > -0.25)[..., None], (74, 94, 116), (74, 128, 206)), colour)
    colour = np.where((radius <= 0.56)[..., None], (112, 136, 166), colour)
    colour = np.where((radius <= 0.47)[..., None], (12, 13, 22), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.115)[..., None], (226, 234, 246), colour)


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
    """What both great fins share: the coat runs on over them, crossed by the rays; a thin paler seam behind."""
    colour = coat(p, h)
    away = step(0.15, 0.55, m.along) * step(2.7, 3.3, p) * (p < 4.2)
    streak = np.abs(np.mod(m.position * (m.count - 1), 1.0) - 0.5) < 0.18
    colour = mix(colour, (74, 90, 110), 0.22 * away * (streak & (m.cell >= 0)))
    inner = paintkit.polyline_distance(p, h, hind)[0]
    colour = mix(colour, (92, 112, 134), 0.45 * (inner < 0.020) * (p < 4.2) * (p > 3.86))
    return colour, within(p, h, [*crest, *hind[1:], *root])


def paint_dorsal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = blade(p, h, m, CREST, DORSAL_HIND, [(3.50, 0.30), (3.10, 0.75), (2.60, 1.10), (1.80, 1.10), (0.80, 0.85)])
    notch = 0.016 * np.mod((p - 0.92) / 0.155, 1.0) * step(2.6, 2.2, p)       # the tips of the ten spines
    return colour, alpha & (h < np.interp(p, *np.array(CREST).T) - notch)


def paint_anal(p, q, m):
    return blade(p, q - AXIS_Y, m, KEEL, ANAL_HIND, [(3.45, -0.12), (3.00, -0.55), (2.50, -0.90), (1.90, -1.00)])


def paint_caudal(p, q, m):
    """Dark, with fine paler rays, specks near the root and a thin pale hind edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(50, 58, 72), (44, 53, 69), (38, 46, 62), (44, 53, 70)])
    lines = (m.ray < 0.0076) | ((np.abs(m.across - 0.5) * m.gap < 0.0076) & (m.along > 0.45))
    colour = mix(colour, (82, 98, 118), 0.30 * lines * step(0.05, 0.35, m.along))
    depth, side, number = scales(p, q - AXIS_Y)
    colour = mix(colour, (186, 170, 96), 0.62 * ((depth < 0.018) & (np.abs(side) < 0.5) & (number > 0.2)) * step(0.36, 0.12, m.along))
    colour = mix(colour, (104, 124, 146), 0.55 * (m.along > 0.965))
    return colour, scalloped(m, 0.015)


def paint_pectoral(p, q, m):
    """Dark, with a broad orange-yellow bar across the root."""
    colour = ramp(m.along, [0.0, 0.40, 0.75, 1.0], [(46, 54, 68), (52, 62, 78), (58, 70, 88), (66, 80, 98)])
    colour = np.where((m.ray < 0.0090)[..., None], mix(colour, (92, 108, 128), 0.45), colour)
    colour = np.where((p < 0.140 - 0.9 * q * q)[..., None], ORANGE, colour)
    colour = np.where((p < 0.115 - 0.9 * q * q)[..., None], (254, 190, 36), colour)
    return colour, scalloped(m, 0.035) | ((m.ray < 0.0090) & m.inside & (m.along <= 1.0))


def paint_pelvic(p, q, m):
    """Dark, the first soft ray drawn out, its edge a little paler."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(36, 42, 55), (31, 37, 50), (42, 47, 56)])
    colour = np.where((m.ray < 0.0085)[..., None], mix(colour, (66, 78, 94), 0.45), colour)
    return colour, scalloped(m, 0.05)


# ---------------------------------------------------------------------------------------------
# The young: velvet black with lemon-yellow bars, on the same model. The bars are outlines on the side view, (d, h),
# measured from a photograph of a young fish exactly from the side, so they too run on over joints and fins.

LEMON, LEMON_DEEP = (255, 247, 104), (232, 216, 70)
BLUE, PALE_BLUE = (30, 92, 244), (112, 160, 226)
# Each bar: its front edge downwards, then its hind edge upwards.
FIRST_BAR = [(1.02, 1.30), (1.02, 1.05), (1.00, 0.85), (0.965, 0.60), (0.91, 0.30), (0.81, 0.00), (0.745, -0.20), (0.71, -0.40), (0.70, -0.60), (0.75, -0.80), (0.82, -1.15),
             (1.05, -1.15), (1.02, -0.95), (1.01, -0.60), (1.00, -0.35), (1.03, -0.20), (1.08, 0.00), (1.14, 0.40), (1.17, 0.80), (1.16, 1.05), (1.14, 1.35)]
SECOND_BAR = [(3.36, 1.85), (2.42, 1.85), (2.20, 1.630), (2.06, 1.450), (1.97, 1.20), (1.87, 0.80), (1.75, 0.40), (1.68, 0.00), (1.67, -0.60), (1.68, -1.30),
              (2.05, -1.30), (1.99, -0.90), (1.95, -0.30), (1.96, 0.10), (2.03, 0.50), (2.11, 0.90), (2.21, 1.27), (2.36, 1.480), (2.60, 1.620), (2.90, 1.678), (3.20, 1.682), (3.36, 1.690)]
THIRD_BAR = [(4.20, 1.360), (3.90, 1.325), (3.65, 1.235), (3.40, 1.050), (3.15, 0.750), (2.98, 0.450), (2.87, 0.20), (2.84, -0.10), (2.85, -0.45), (2.90, -0.70), (3.02, -0.880), (3.22, -1.020), (3.50, -1.115), (3.90, -1.170), (4.20, -1.180),
             (4.20, -1.060), (3.90, -1.060), (3.60, -1.000), (3.36, -0.880), (3.19, -0.710), (3.09, -0.50), (3.04, -0.15), (3.07, 0.20), (3.16, 0.45), (3.30, 0.690), (3.50, 0.920), (3.75, 1.110), (3.95, 1.205), (4.20, 1.240)]


def young_coat(d, h, stalk=False):
    """Colour of the trunk and the scaled fins of a young one at a place of the side view, on the skin with the band round the `stalk`."""
    soft = noise(d * 2.4, h * 2.4, 11) - 0.5
    colour = ramp(h + 0.12 * soft, [-1.30, -0.80, 0.05, 0.80, 1.40, 1.75], [(23, 25, 36), (27, 30, 44), (35, 40, 57), (36, 41, 59), (31, 36, 52), (27, 30, 43)])
    depth, side, number = scales(d, h)
    colour = colour * (0.92 + 0.14 * step(0.090, 0.030, depth))[..., None]        # the scales only just show in the velvet
    colour = mix(colour, (74, 72, 50), step(3.75, 4.40, d) * (h > 1.25))          # the thread stays dull
    for bar in (FIRST_BAR, SECOND_BAR, THIRD_BAR):
        colour = np.where(within(d, h, bar)[..., None], LEMON, colour)
    return np.where((stalk & (d > 3.79) & (d < tail_band(h)))[..., None], LEMON, colour)


def tail_band(h):
    """Where the yellow band round the root of the tail fin ends: on the last scales and on the fin below them alike."""
    return 4.02 + 0.55 * (h + AXIS_Y - AXIS) ** 2


def paint_young_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = young_coat(d, h, stalk=True)
    head = ring < GILL_RING + 0.5
    crease = np.abs(d - np.interp(h, *CREASE) - 0.006) < 0.008
    colour = mix(colour, (18, 20, 29), 0.35 * (crease & head & (h > -0.45) & (h < 0.25)))
    # Down the middle of the forehead to the upper lip, where the line forks round the sides of the mouth. It ends
    # beside the chin, which stays black: on the young grey angelfish the line crosses it.
    line = (t < 0.30) & (d > 0.14) & (d < 0.76) & (np.abs(x) < np.interp(d, [0.14, 0.24, 0.40, 0.65, 0.76], [0.105, 0.082, 0.066, 0.055, 0.030]))
    front, behind = (np.interp(h, [-0.46, -0.20, 0.00, 0.20], edge) for edge in ([0.290, 0.205, 0.175, 0.140], [0.390, 0.350, 0.315, 0.245]))
    fork = (d > front) & (d < behind) & (h < 0.27) & (h > -0.47) & (np.abs(x) > 0.055)
    colour = np.where(((line | fork) & (ring < CORNER_RING + 2.5))[..., None], LEMON, colour)
    colour = np.where(((d < front) & ~line & (h < 0.27))[..., None], (44, 48, 62), colour)        # dusky lips
    form = np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.0], [0.96, 1.00, 1.05, 1.07, 1.04, 0.97, 0.92, 0.94])
    colour = colour * form[..., None]
    colour *= (1 - 0.25 * step(GILL_RING + 1.15, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(3.0, 3.8, k) * step(5.3, 4.6, k))[..., None]
    return mix(colour, (14, 13, 20), 0.90 * (d < MOUTH_CORNER + 0.02) * (y > mouth(d) - 0.026) * (y < mouth(d) + 0.010))


def paint_young_jaw(attrs):
    k = attrs[..., 3]
    return mix(ramp(k, [1.0, 2.0, 4.0], [(46, 50, 64), (40, 44, 58), (30, 33, 45)]), (14, 13, 20), 0.65 * (k < 1.10))


def paint_young_eye(attrs):
    """A dark eye with a thin ring of dull yellow round the pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.55, 0.80, 1.05, 1.22], [(52, 44, 34), (38, 36, 42), (46, 50, 64), (33, 37, 52)])
    colour = np.where(((radius > 0.52) & (radius < 0.66))[..., None], (132, 108, 40), colour)
    colour = np.where((radius <= 0.52)[..., None], (8, 9, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.115)[..., None], (196, 208, 228), colour)


def paint_young_dorsal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = young_coat(p, h), paint_dorsal(p, q, m)[1]
    edge = (paintkit.polyline_distance(p, h, DORSAL_HIND[5:-2])[0] < 0.034) & (h < 1.35)
    return np.where(edge[..., None], mix(np.broadcast_to(np.array(LEMON, float), colour.shape), PALE_BLUE, step(0.75, 0.50, h)), colour), alpha


def paint_young_anal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = young_coat(p, h), paint_anal(p, q, m)[1]
    edge = (paintkit.polyline_distance(p, h, ANAL_HIND[2:-1])[0] < 0.034) & (h > -1.08)
    colour = np.where(edge[..., None], mix(np.broadcast_to(np.array(LEMON, float), colour.shape), PALE_BLUE, step(-0.70, -0.45, h)), colour)
    # the point of the fin is bright blue
    point = (p > 3.98 + 0.5 * (h + 1.25)) & (h < -1.045)
    return np.where(point[..., None], mix(np.broadcast_to(np.array(BLUE, float), colour.shape), (18, 40, 120), 0.8 * step(4.25, 4.50, p)), colour), alpha


def paint_young_caudal(p, q, m):
    """Black in a complete, narrow ring of yellow, by which it is told from the young grey angelfish."""
    colour = ramp(m.along, [0.0, 1.0], [(24, 27, 39), (31, 35, 50)])
    colour = mix(colour, (50, 56, 76), 0.35 * (m.ray < 0.0076))
    rays = fins()["caudal"].rays
    edge = paintkit.polyline_distance(p, q, [rays[0, 0], *rays[:, 1], rays[-1, 0]])[0]
    root = p < tail_band(q - AXIS_Y)
    return np.where(((edge < 0.085) | root)[..., None], LEMON, colour), scalloped(m, 0.015)


def paint_young_pectoral(p, q, m):
    """Dark and held shorter: the clear outer membrane is left out, or it would cut the second bar in two."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(30, 33, 46), (38, 42, 58), (50, 56, 74)])
    colour = np.where((m.ray < 0.0090)[..., None], mix(colour, (70, 78, 100), 0.45), colour)
    return colour, m.inside & (m.along <= 0.80 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_young_pelvic(p, q, m):
    """Bright blue behind a black root and front edge."""
    colour = np.where((m.ray < 0.0085)[..., None], (20, 66, 196), BLUE).astype(float)
    dark = (m.along < 0.16) | (m.position < 0.09)
    return np.where(dark[..., None], (24, 27, 39), colour), scalloped(m, 0.05)


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ring = attrs[..., 4]
    colour[skin] = (paint_young_skin if young else paint_skin)(attrs[skin][:, None])[:, 0]        # only the texels in use
    alpha |= skin
    # The small skin for afar: blocks of the great one, blended.
    wide, known = paintkit.bleed(colour, skin, 8)
    (x, y), (u, v) = LAYOUT["skin"], LAYOUT["skin_far"]
    low, high = np.argwhere(skin).min(axis=0), np.argwhere(skin).max(axis=0)
    columns, rows = -(-(high[1] + 1 - x) // FAR_SHARE), -(-(high[0] + 1 - y) // FAR_SHARE)
    blocks = lambda a: a[y:y + rows * FAR_SHARE, x:x + columns * FAR_SHARE].reshape(rows, FAR_SHARE, columns, FAR_SHARE, -1).sum(axis=(1, 3))
    weight = blocks(known.astype(float))[..., 0]
    small = blocks(wide * known[..., None]) / np.maximum(weight, 1)[..., None]
    if young:       # each block is wholly bar or wholly black, whichever has more of it, so that the bars stay crisp
        bar = known & (wide[..., 0] > 130)
        share = blocks(bar.astype(float))[..., 0]
        kinds = [blocks(wide * kind[..., None]) / np.maximum(blocks(kind.astype(float)), 1) for kind in (bar, known & ~bar)]
        small = np.where((share * 2 >= weight)[..., None], *kinds)
    # Even these would shimmer, so the flank is blended half with its neighbours once more.
    round_about = sum(np.roll(small, (j, i), (0, 1)) * np.roll(weight > 0, (j, i), (0, 1))[..., None] for i in (-1, 0, 1) for j in (-1, 0, 1))
    count = sum(1.0 * np.roll(weight > 0, (j, i), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1))
    behind = np.arange(columns) * FAR_SHARE / DENSITY > 1.30
    small = small if young else np.where(behind[None, :, None], 0.5 * small + 0.5 * round_about / np.maximum(count, 1)[..., None], small)
    assert v + rows <= HEIGHT and u + columns < LAYOUT["eye"][0], "the small skin runs into its neighbours"

    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = (paint_young_jaw if young else paint_jaw)(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 104, 104)), ("gills", (22, 24, 34) if young else (30, 35, 46))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["throat"]     # from the lining of the mouth to the skin under the chin
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (36, 40, 54) if young else (176, 186, 198), True
    colour[y:y + PATCH // 2, x:x + PATCH] = (150, 104, 104)
    x, y = LAYOUT["spine"]
    colour[y:y + 9, x:x + 28], alpha[y:y + 9, x:x + 28] = (255, 204, 40), True
    colour[y + 5:y + 9, x:x + 28] = (232, 168, 30)
    if young:       # the spine shows only where it crosses the first bar, a little deeper than that
        colour[y:y + 9, x:x + 28], colour[y:y + 9, x:x + 10] = LEMON_DEEP, (27, 30, 44)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = (paint_young_eye if young else paint_eye)(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    alpha &= ~(ring > FIRST_CAUDAL + 0.35 + 0.55 * tongues)
    x, y = LAYOUT["skin"]
    end = np.s_[y + int(0.8 * DENSITY):y + int(2.2 * DENSITY), x + int((JOINTS[2] + 0.02) * DENSITY):x + int((JOINTS[2] + 0.24) * DENSITY)]
    alpha[end] &= skin[end]
    colour[v:v + rows, u:u + columns], alpha[v:v + rows, u:u + columns] = small, weight > 0
    painters = {"dorsal_1": paint_dorsal, "dorsal_2": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    if young:
        painters = {"dorsal_1": paint_young_dorsal, "dorsal_2": paint_young_dorsal, "anal": paint_young_anal, "pelvic": paint_young_pelvic, "caudal": paint_young_caudal, "pectoral": paint_young_pectoral}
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
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 2.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-15 + 21 * animkit.sine(phase, 3, l)), s * 11 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.2 * animkit.sine(phase, 1, 130), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.2 * animkit.sine(phase, 1, 140), 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising slowly: the pectoral fins row nearly together, a quick stroke back and a slow one forward; the
    # stiff disc of the trunk hardly moves and the tail follows with small beats.
    swim = animkit.Clip(0.72, 18)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 2.0, 50), ("tail", 5.0, 105), ("caudal_fin", 10.0, 160), ("dorsal_fin_2", 1.5, 120), ("anal_fin", 1.5, 130)])

    def stroke(phase, lag):
        return animkit.sine(phase, 1, lag) + 0.22 * animkit.sine(phase, 2, 2 * lag)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 25)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-17 + 28 * stroke(phase, l)), s * 14 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 3))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, paired fins pressed on. The scaled dorsal fin cannot fold away; it only settles.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.5, 50), ("tail", 14.0, 105), ("caudal_fin", 20.0, 165), ("dorsal_fin_2", 2.0, 130), ("anal_fin", 2.0, 130)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 3, sign * 3))
    dart.hold("dorsal_fin_1", "position", (0, -0.04, 0)).hold("dorsal_fin_2", "position", (0, -0.04, 0)).hold("anal_fin", "position", (0, 0.04, 0))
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
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
