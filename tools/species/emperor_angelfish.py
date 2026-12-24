"""Emperor angelfish (Pomacanthus imperator), adult and young: model, textures and animations.

    python tools/species/emperor_angelfish.py            writes the asset files, with a second texture for the young
    python tools/species/emperor_angelfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the
end of the tail. Lengths below are `d`, units behind the tip of the snout; heights in the tables are `h`
above the long axis of the fish, which lies `AXIS_Y` above the entity's origin, so that the belly is at
0.2. Proportions are measured from photographs of living fish exactly from the side: the body is 50 %
of the total length deep, 55 % with its fins, and 17.5 % wide.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "emperor_angelfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 78        # texels per unit: a yellow line is 3 to 4 texels wide, the blue between two of them 5 to 7
EYE_DENSITY = 120
LENGTH = 4.8
AXIS_Y = 1.45


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width. Behind the shoulder it takes in the
# thick, scaled lower parts of the dorsal and anal fin, which are flesh and not a sheet; only their
# margins stand on it as fins.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.060, -0.098, 0.086),
    (0.05, 0.145, -0.172, 0.128),
    (0.10, 0.180, -0.245, 0.166),
    (0.17, 0.238, -0.335, 0.208),
    (0.26, 0.290, -0.418, 0.244),
    (0.36, 0.345, -0.490, 0.273),
    (0.56, 0.578, -0.690, 0.318),
    (0.78, 0.805, -0.890, 0.360),
    (1.00, 0.975, -1.045, 0.394),
    (1.25, 1.098, -1.160, 0.415),
    (1.50, 1.162, -1.222, 0.420),
    (1.80, 1.195, -1.250, 0.412),
    (2.10, 1.200, -1.256, 0.396),
    (2.45, 1.175, -1.250, 0.360),
    (2.90, 1.075, -1.215, 0.292),
    (3.10, 0.990, -1.150, 0.252),
    (3.38, 0.790, -0.985, 0.200),
    (3.60, 0.500, -0.725, 0.158),
    (3.74, 0.318, -0.510, 0.132),
    (3.92, 0.205, -0.375, 0.098),
    (4.08, 0.190, -0.345, 0.066),
])
MOUTH_CORNER = 0.17
JOINTS = (2.90, 3.74, 4.08)       # body | rear | tail | caudal fin
AXIS = AXIS_Y - 0.078             # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The front is a rounded box; behind it
# back and belly run out into wedges, which pass without a step into the scaled fins.
BODY_SHAPE = [(0.33, 0.030), (0.67, 0.115), (0.91, 0.255), (1.00, 0.45), (0.89, 0.69), (0.53, 0.925)]
REAR_SHAPE = [(0.21, 0.105), (0.55, 0.220), (0.86, 0.345), (1.00, 0.49), (0.78, 0.69), (0.27, 0.890)]
TAIL_SHAPE = [(0.42, 0.060), (0.78, 0.180), (0.97, 0.340), (1.00, 0.50), (0.94, 0.67), (0.58, 0.880)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.010, 0.030, 0.040, 0.026, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS_Y + OUTLINE("top", d)


def bot(d):
    return AXIS_Y + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a tiny mouth at the very front, sloping down a little."""
    return AXIS_Y - 0.020 - d * 0.040 / MOUTH_CORNER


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
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.10], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.02), (0.76, 0.085), (0.97, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # Between these two rings the forehead rises in one steep line, and the eye sits on their flat upper side.
    muzzle = section([0.36, 0.36, 0.36, 0.36, 0.37, 0.37, 0.35, 0.33], [(0.40, 0.025), (0.76, 0.09), (0.95, 0.20), (1.0, 0.55), (0.88, 0.80), (0.50, 0.95)])
    cheek = section([0.78, 0.78, 0.78, 0.78, 0.76, 0.72, 0.62, 0.52], [(0.36, 0.022), (0.70, 0.085), (0.93, 0.205), (1.0, 0.55), (0.89, 0.78), (0.52, 0.95)])
    gill = section([1.10, 1.10, 1.10, 1.09, 1.06, 0.98, 0.80, 0.60], [(0.34, 0.026), (0.68, 0.10), (0.92, 0.235), (1.0, 0.48), (0.90, 0.72), (0.53, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (0.10, 0.13, 0.16, 0.18, 0.18, 0.16, 0.13, 0.10)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.50, 0.05), (0.84, 0.22), (0.99, 0.55)])
    lip[:4] = [(0, AXIS_Y + 0.150, z(0.030)), (0.066, AXIS_Y + 0.143, z(0.034)), (0.108, AXIS_Y + 0.112, z(0.045)), (0.130, mouth(0.05) + 0.064, z(0.062))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.10, [(0.44, 0.03), (0.78, 0.13), (0.94, 0.36)]),
        corner,
        muzzle,
        cheek,
        gill,
        shoulder,
        section([1.44, 1.44, 1.44, 1.44, 1.44, 1.44, 1.38, 1.30], BODY_SHAPE),
        section(1.80, BODY_SHAPE),
        section(2.45, between(BODY_SHAPE, REAR_SHAPE, 0.5)),
        section(JOINTS[0], REAR_SHAPE),
        section(3.38, REAR_SHAPE),
        section(JOINTS[1], between(REAR_SHAPE, TAIL_SHAPE, 0.6)),
        section(3.92, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 11, 13, 15
EYE = dict(d=0.578, y=AXIS_Y + 0.292, radius=0.102)
SOCKET = 1.22    # the raised rim of the socket reaches this far beyond the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (346, 2), "eye": (440, 71), "jaw": (420, 2), "mouth": (420, 60), "gills": (429, 60), "throat": (429, 72),
          "pectoral": (440, 2), "pelvic": (346, 194), "dorsal_1": (2, 210), "dorsal_2": (346, 103), "anal": (178, 157)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

FRONT_RAYS = 13                 # rays of the dorsal fin before the joint
SHARED = FRONT_RAYS - 1         # both parts show the membrane behind the last of them, so no slit opens between them


def along_line(points, share):
    """Points at the given shares of the length of a line."""
    points = np.asarray(points, float)
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    return np.stack([np.interp(np.asarray(share) * way[-1], way, points[:, i]) for i in range(2)], axis=1)


# Outer edges of the two great fins, as (d, h). The dorsal fin carries on the line of the back and ends in a point.
DORSAL_FRONT = [(1.20, 1.080), (1.40, 1.165), (1.60, 1.215), (1.85, 1.255), (2.15, 1.275), (2.50, 1.272), (2.80, 1.250), (3.02, 1.225)]
DORSAL_REAR = [(3.02, 1.225), (3.30, 1.185), (3.60, 1.130), (3.90, 1.060), (4.15, 0.985), (4.35, 0.900), (4.54, 0.812), (4.53, 0.785),
               (4.34, 0.795), (4.240, 0.735), (4.20, 0.600), (4.17, 0.450), (4.12, 0.320), (4.03, 0.215)]
ANAL_EDGE = [(2.20, -1.266), (2.45, -1.318), (2.75, -1.355), (3.05, -1.372), (3.35, -1.358), (3.62, -1.305), (3.85, -1.195), (4.01, -1.040),
             (4.09, -0.850), (4.105, -0.650), (4.06, -0.480), (3.97, -0.385)]


def dorsal_rays():
    front_tips = along_line(DORSAL_FRONT, np.linspace(0, 1, FRONT_RAYS))
    rear_tips = along_line(DORSAL_REAR, np.linspace(0, 1, 21))
    # the rays gather towards the hind end of the fin, where they fan out into its point and down its rear edge
    bases = np.concatenate([np.linspace(1.19, JOINTS[0], FRONT_RAYS), np.interp(np.linspace(0, 1, 21), [0, 0.5, 1], [JOINTS[0], 3.50, 3.93])[1:]])
    tips = np.concatenate([front_tips, rear_tips[1:]])
    return [((d, float(top(d)) - 0.006), (tip[0], AXIS_Y + tip[1])) for d, tip in zip(bases, tips)]


def anal_rays():
    tips = along_line(ANAL_EDGE, np.linspace(0, 1, 22))
    bases = np.interp(np.linspace(0, 1, 22), [0, 0.5, 1], [2.14, 3.36, 3.93])
    return [((d, float(bot(d)) + 0.006), (tip[0], AXIS_Y + tip[1])) for d, tip in zip(bases, tips)]


class Margin(Fin):
    """The margin of a scaled fin: a low strip whose rays leave the flesh at a flat angle. Its outer edge gets
    its room square to the outline; along such rays the corners would shoot far out."""

    def __init__(self, rays, columns, pad=0.02, embed=0.07):
        self.rays, self.columns = np.asarray(rays, float), list(columns)
        base, tip = self.rays[:, 0], self.rays[:, 1]
        way = np.gradient(tip, axis=0)
        out = np.stack([way[:, 1], -way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True)
        out *= np.sign(np.sum(out * (tip - base), axis=1).sum())
        ray = (tip - base) / np.maximum(np.linalg.norm(tip - base, axis=1, keepdims=True), 1e-6)
        self.inner, self.outer = base - embed * ray, tip + pad * out
        for _ in range(8):
            for a, b in zip(self.columns, self.columns[1:]):
                edge = self.outer[b] - self.outer[a]
                normal = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
                normal *= np.sign(normal @ (out[a] + out[b]))
                over = max(float((tip[i] - self.outer[a]) @ normal) for i in range(a, b + 1)) + pad * 0.5
                if over > 0:
                    self.outer[a] += over * out[a]
                    self.outer[b] += over * out[b]
        every = np.concatenate([self.inner[self.columns], self.outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 1.0], [LENGTH + 0.004, LENGTH - 0.004, LENGTH - 0.045, LENGTH - 0.115, LENGTH - 0.225])
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 1.0], [0, 0.200, 0.380, 0.488, 0.545])
    caudal = [((4.05 + 0.03 * (1 - abs(t)), AXIS + 0.245 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a broad, rounded fan
        length = np.interp(t, [-1, -0.6, 0, 0.5, 0.85, 1], [0.44, 0.60, 0.735, 0.78, 0.74, 0.66])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -8, 24]))
        base = np.array([0.015 * t, 0.095 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(1.20, 0.060), (1.02, 0.010), (0.80, -0.045), (0.60, -0.090), (0.42, -0.120), (0.28, -0.125)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.055, -0.055, 6), pelvic_tips)]
    first, second = dorsal[:FRONT_RAYS + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, 7, FRONT_RAYS]),
        "dorsal_2": Fin(second, [0, 5, 9, 11, 13, 16, len(second) - 1]),
        "anal": Margin(anal, [0, 5, 10, 13, 16, 19, 21]),
        "caudal": Fin(caudal, [0, 3, 6, 10, 13, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.378, AXIS_Y - 0.33, z(1.13)])
PECTORAL_ALONG = unit([0.42, -0.04, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.18, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.125, AXIS_Y - 1.165, z(1.25)])
PELVIC_ALONG = unit([0.15, -0.30, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.89, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS_Y, 0))
    body = model.bone("body", "root", (0, AXIS_Y, z(1.7)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS_Y - 0.09, z(0.19)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.19)), z(1.19)))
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

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.024):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.96, tongue=0.002), jaw_ring(0.060), jaw_ring(0.120, 1.03) - (0, 0.005, 0), jaw_ring(0.195, 1.04) - (0, 0.013, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS_Y - 0.06, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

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

    foot, dome = circle(SOCKET, -0.010), circle(0.74, 0.036)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.08, 0.022)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. The coat is a function of the place on the side view, (d, h). Trunk and scaled fins all ask
# it, so lines and colours run from one into the other wherever the mesh or its bones end.

YELLOW, YELLOW_SOFT = (255, 212, 44), (150, 164, 112)      # a line and the texel at its edge
ELECTRIC, ELECTRIC_SOFT = (62, 146, 255), (30, 74, 190)
BLACK, BREAST = (15, 14, 32), (38, 25, 38)

# The yellow lines: height of some of them, by number from the top, at stations along the fish.
LINE_AT = [1.10, 1.35, 2.00, 2.60, 3.10, 3.60, 3.85, 4.05, 4.40]
LINES = {
    0: [0.68, 0.86, 1.13, 1.265, 1.30, 1.22, 1.16, 1.10, 1.00],
    3: [0.41, 0.53, 0.79, 0.97, 1.05, 1.03, 1.00, 0.97, 0.90],
    6: [0.13, 0.20, 0.37, 0.53, 0.66, 0.78, 0.83, 0.85, 0.84],
    9: [-0.15, -0.13, -0.07, 0.045, 0.16, 0.32, 0.48, 0.62, 0.72],
    11: [-0.35, -0.35, -0.35, -0.295, -0.20, -0.03, 0.09, 0.125, 0.14],
    13: [-0.55, -0.57, -0.62, -0.660, -0.63, -0.44, -0.25, -0.16, -0.14],
    14: [-0.65, -0.68, -0.75, -0.810, -0.80, -0.62, -0.40, -0.29, -0.28],
    15: [-0.76, -0.80, -0.88, -0.960, -0.97, -0.81, -0.58, -0.44, -0.40],
    17: [-0.97, -1.02, -1.12, -1.215, -1.24, -1.11, -0.90, -0.76, -0.68],
    19: [-1.18, -1.23, -1.34, -1.420, -1.46, -1.38, -1.20, -1.05, -0.95],
}

# Borders of the markings of the head and shoulder: length `d` by height.
MUZZLE = ([-0.60, -0.53, -0.47, -0.42, -0.28, -0.10, 0.08, 0.20, 0.30, 0.36], [0.33, 0.39, 0.465, 0.520, 0.565, 0.582, 0.555, 0.475, 0.385, 0.325])
MASK = ([-0.42, -0.25, -0.10, 0.10, 0.25, 0.45, 0.60, 0.70], [0.545, 0.605, 0.660, 0.715, 0.725, 0.690, 0.620, 0.560])
PATCH_FRONT = ([-0.44, -0.30, -0.15, 0.05, 0.20, 0.40, 0.58, 0.68, 0.72], [0.600, 0.690, 0.775, 0.862, 0.905, 0.945, 1.030, 1.135, 1.215])
PATCH_REAR = ([-1.36, -1.25, -1.15, -1.05, -0.90, -0.70, -0.50, -0.15, 0.00, 0.20, 0.40, 0.58, 0.68, 0.72], [3.60, 3.00, 2.30, 1.90, 1.62, 1.45, 1.39, 1.34, 1.31, 1.315, 1.330, 1.315, 1.270, 1.215])


def smooth(x, at, values):
    """Interpolation without corners and without overshoot (Fritsch and Carlson)."""
    at, values = np.asarray(at, float), np.asarray(values, float)
    step_x, slope = np.diff(at), np.diff(values) / np.diff(at)
    tangent = np.concatenate([[slope[0]], np.zeros(len(at) - 2), [slope[-1]]])
    for i in range(1, len(at) - 1):
        if slope[i - 1] * slope[i] > 0:
            a, b = 2 * step_x[i] + step_x[i - 1], step_x[i] + 2 * step_x[i - 1]
            tangent[i] = (a + b) / (a / slope[i - 1] + b / slope[i])
    x = np.clip(x, at[0], at[-1])
    i = np.clip(np.searchsorted(at, x) - 1, 0, len(at) - 2)
    t, w = (x - at[i]) / step_x[i], step_x[i]
    return (values[i] * (1 + 2 * t) * (1 - t) ** 2 + tangent[i] * w * t * (1 - t) ** 2
            + values[i + 1] * t * t * (3 - 2 * t) + tangent[i + 1] * w * t * t * (t - 1))


def line_table():
    """Heights of every half line on a fine grid along the fish."""
    keys = sorted(LINES)
    every = np.arange(keys[0], keys[-1] + 0.01, 0.5)
    table = np.array([smooth(every, keys, [LINES[key][i] for key in keys]) for i in range(len(LINE_AT))])     # stations x half lines
    grid = np.linspace(0.8, 4.8, 401)
    return grid, every, [sum(smooth(grid + shift, LINE_AT, column) for shift in (-0.18, -0.06, 0.06, 0.18)) / 4 for column in table.T]


GRID, EVERY, HEIGHTS = line_table()


def line_number(d, h):
    """Which line a place lies on; whole numbers are lines, what lies between them is blue."""
    upper = np.interp(d, GRID, HEIGHTS[0])
    number = np.where(h > upper, EVERY[0] - (h - upper) / 0.1, EVERY[-1])
    for start, line in zip(EVERY, HEIGHTS[1:]):
        lower = np.interp(d, GRID, line)
        number = np.where((h <= upper) & (h > lower), start + 0.5 * (upper - h) / (upper - lower), number)
        upper = lower
    return number


# Where a line forks or ends between two others: place, and to which side.
FORKS = [(2.02, 0.515, 1), (3.42, 0.375, -1), (1.78, -0.255, -1), (2.95, -0.43, 1)]


def line_phase(d, h):
    wave = 0.011 * np.sin(d * 5.2 + h * 2.4) + 0.020 * (noise(d * 3.1, h * 3.6, 41) - 0.5)
    number = line_number(d, h + wave)
    phase = number
    for at_d, at_h, way in FORKS:
        # A turn of the phase around one point is just what a fork is.
        phase = phase + way * np.arctan2(h - at_h, (d - at_d) * 0.45) / (2 * np.pi)
    return number, phase


def coat(d, h, texel=1 / DENSITY):
    """Colour of the trunk and the scaled fins at a place of the side view."""
    number, phase = line_phase(d, h)
    change = [line_phase(d + a, h + b)[1] - line_phase(d - a, h - b)[1] for a, b in ((0.004, 0), (0, 0.004))]
    slope = np.clip(np.hypot(*(c - np.round(c) for c in change)) / 0.008, 6.0, 14.0)      # lines per unit; at a fork the phase jumps by one
    off = np.abs(phase - np.round(phase)) / slope                                 # distance from the nearest line, in units

    # Ground: brilliant blue, turning violet and dark towards belly and anal fin.
    ground = ramp(h, [-1.38, -1.15, -0.90, -0.55, 0.0, 0.55, 1.0], [(18, 16, 58), (24, 22, 92), (34, 38, 146), (42, 64, 190), (44, 88, 216), (56, 112, 224), (72, 134, 224)])
    ground = ground * (1 + 0.07 * (noise(d * 9, h * 9, 42) - 0.5))[..., None]
    low = step(-0.80, -1.12, h)

    # Lines: full yellow with one softer texel on either side, thinner towards the back and fading below.
    half = np.interp(number, [0, 3, 6, 13, 16], [0.013, 0.018, 0.0215, 0.0215, 0.015])
    core, edge = off < half, off < half + 0.95 * texel
    tone = mix(np.broadcast_to(np.array(YELLOW, float), (*d.shape, 3)), (206, 150, 64), step(13.6, 16.2, number))
    strength = step(16.9, 15.2, number)
    colour = mix(ground, YELLOW_SOFT, 0.85 * edge * strength)
    colour = np.where(core[..., None], mix(ground, tone, strength), colour)
    # in the anal fin the lines go on in blue
    inner = step(14.8, 15.9, number) * step(3.0, 3.5, d)
    colour = np.where((off < 0.012)[..., None], mix(colour, (44, 84, 232), 0.75 * inner), colour)

    # Yellow of the back: the nape, then a seam under the edge of the dorsal fin that widens into its hind end.
    rim = np.interp(d, *np.array(DORSAL_FRONT + DORSAL_REAR[1:7]).T) - h
    nape = ramp(h, [0.0, 0.6, 1.0, 1.12], [(236, 200, 40), (222, 196, 52), (188, 174, 66), (172, 164, 74)])
    seam = ramp(d, [1.3, 2.0, 3.0, 3.7, 4.1], [(184, 176, 78), (196, 200, 118), (212, 208, 108), (244, 200, 52), (255, 184, 24)])
    colour = mix(colour, seam, 0.92 * step(np.interp(d, [1.3, 2.2, 3.4, 4.0], [0.34, 0.31, 0.24, 0.28]), 0.04, rim) * (h > 0))
    hind = d - np.interp(h, [0.15, 0.32, 0.45, 0.60, 0.80, 1.05], [3.93, 3.985, 4.02, 4.04, 4.03, 3.92])
    colour = mix(colour, (255, 186, 26), step(-0.05, 0.05, hind) * step(0.13, 0.19, h) * (d < 4.6))
    colour = mix(colour, nape, step(1.46, 1.24, d - 0.10 * (h - 0.72)) * step(0.66, 0.72, h))

    # tail stalk: the lines run out into the yellow of the fin
    colour = mix(colour, (255, 186, 26), step(3.99, 4.075, d + 0.05 * (noise(d * 4, h * 26, 46) - 0.5)) * step(0.24, 0.20, h) * step(-0.40, -0.36, h))

    # Shoulder patch, and the dark breast into which it dissolves.
    soft = np.interp(h, [-1.0, -0.5, -0.1, 0.1], [0.16, 0.10, 0.03, 0.008])
    rear = np.interp(h, *PATCH_REAR) + 0.03 * (noise(d * 8, h * 14, 43) - 0.5) * step(0.0, -0.3, h)
    dark = step(soft, -soft, d - rear) * (h < 0.72)
    shade = ramp(h, [-1.2, -0.75, -0.35, 0.0, 0.6], [(24, 17, 40), BREAST, (26, 19, 34), BLACK, (18, 18, 54)])
    colour = mix(colour, shade, dark)
    frame = np.abs(d - rear - 0.022)
    colour = np.where(((frame < 0.021) & (h > -0.12) & (h < 0.70))[..., None], YELLOW, colour)
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = coat(d, h)
    head = paint_head(d, h, colour, t, ring)
    colour = np.where((d < 1.25)[..., None], head, colour)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.06, 0.18, 0.34, 0.52, 0.70, 0.86, 1.0], [0.97, 0.97, 1.02, 1.06, 1.03, 0.96, 0.90, 0.92])
    colour = colour * form[..., None]
    # shadow behind the gill cover and at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.25, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(1.5, 2.6, k))[..., None]
    return paint_mouth(colour, y, d, ring)


def paint_head(d, h, colour, t, ring):
    """Pale muzzle, black mask, yellow band and shoulder patch, each lined with electric blue."""
    muzzle, mask, front = (d - np.interp(h, *line) for line in (MUZZLE, MASK, PATCH_FRONT))
    # yellow band and nape
    gold = ramp(h, [-0.45, 0.0, 0.6, 1.0, 1.12], [(240, 204, 36), (236, 200, 40), (222, 196, 52), (188, 174, 66), (172, 164, 74)])
    gold = gold * (1 + 0.07 * (noise(d * 16, h * 16, 44) - 0.5))[..., None]
    behind = (front > 0) & (h < 0.72) | (h < -0.44)
    head = np.where(behind[..., None], colour, gold)
    head = np.where((mask < 0)[..., None], np.where((h < -0.44)[..., None], ramp(h, [-1.2, -0.75, -0.44], [(24, 17, 40), BREAST, (26, 19, 34)]), np.array(BLACK, float)), head)

    # muzzle: whitish blue, yellower towards its hind edge, with soft folds around the lips
    pale = ramp(h, [-0.55, -0.30, 0.0, 0.30], [(150, 172, 222), (188, 204, 236), (208, 220, 242), (176, 198, 236)])
    pale = mix(pale, (232, 214, 128), 0.55 * step(-0.17, -0.06, muzzle) * step(-0.34, -0.12, h) * step(0.22, 0.06, h))
    pale = pale * (1 + 0.05 * (noise(d * 18, h * 18, 45) - 0.5))[..., None]
    fold, _ = paintkit.polyline_distance(d, h, [(0.205, 0.105), (0.225, 0.02), (0.205, -0.075), (0.235, -0.150)])
    pale = mix(pale, (138, 160, 212), 0.50 * step(0.030, 0.008, fold))
    head = np.where((muzzle < 0)[..., None], pale, head)

    # the blue lines, brightest in the middle
    def line(off, width, where):
        nonlocal head
        head = np.where(((np.abs(off) < width + 0.008) & where)[..., None], ELECTRIC_SOFT, head)
        head = np.where(((np.abs(off) < width - 0.004) & where)[..., None], ELECTRIC, head)
    line(muzzle - 0.006, 0.026, (h < 0.36) & (h > -0.52))
    line(mask, 0.026, (h > -0.40) & (h < 0.70))
    line(front, 0.024, (h > -0.42) & (h < 0.705) & (d < 1.21))
    spine, share = paintkit.segment_distance(d, h, (0.52, -0.432), (0.88, -0.545))
    width = np.interp(share, [0, 0.35, 1], [0.040, 0.034, 0.010])
    head = np.where((spine < width)[..., None], np.where((spine < width - 0.012)[..., None], (98, 164, 255), ELECTRIC_SOFT), head)
    # nostril in the mask, edge of the gill cover in the black behind the band
    head = np.where((np.hypot(d - 0.425, h - 0.315) < 0.012)[..., None], (46, 42, 66), head)
    edge = (np.abs(ring - GILL_RING) < 0.10) & (h < 0.55) & (h > -0.62)
    return mix(head, (48, 46, 84), 0.75 * edge)


def paint_mouth(colour, y, d, ring):
    """Thick pale lips around a small mouth."""
    cleft = mouth(d)
    front = (y > cleft - 0.014) & (d < MOUTH_CORNER + 0.02)
    height = np.interp(d, [0.06, 0.12, 0.19], [0.075, 0.060, 0.020])
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & (ring < 1.25)
    colour = mix(colour, (222, 226, 242), 0.85 * lip)
    colour = mix(colour, (132, 150, 204), 0.45 * fold)
    return mix(colour, (92, 78, 112), 0.85 * (d < MOUTH_CORNER + 0.02) * (y > cleft - 0.024) * (y < cleft + 0.009))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(222, 226, 242), (212, 220, 242), (190, 206, 236), (168, 188, 230), (150, 172, 222)])
    return mix(colour, (92, 78, 112), 0.6 * (k < 1.10))


def paint_eye(attrs):
    """A dark eye in the dark mask: brown iris with a paler, faintly blue ring, black pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(84, 62, 62), (72, 52, 54), (54, 40, 48)])
    colour = np.where(((radius > 0.50) & (radius < 0.64))[..., None], (112, 88, 92), colour)
    colour = np.where((radius <= 0.50)[..., None], (6, 6, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (32, 26, 42), colour)
    colour = np.where((radius > 1.06)[..., None], np.array(BLACK, float), colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.026)) < 0.0115)[..., None], (214, 226, 250), colour)


def within(p, h, corners):
    """Which points lie inside a polygon."""
    inside = np.zeros(np.shape(p), bool)
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        if ay != by:
            inside ^= ((ay > h) != (by > h)) & (p < ax + (h - ay) * (bx - ax) / (by - ay))
    return inside


def scalloped(m, depth):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def edge_distance(p, h, line):
    return paintkit.polyline_distance(p, h, line)[0]


def paint_dorsal(p, q, m):
    """The coat runs on over the scaled fin; a white line follows its edge, with black under it at the rear."""
    h, outline = q - AXIS_Y, DORSAL_FRONT + DORSAL_REAR[1:]
    colour = coat(p, h)
    edge = edge_distance(p, h, outline)
    rear = (p > 4.0) & (h < 0.74)
    crest = edge_distance(p, h, DORSAL_FRONT + DORSAL_REAR[1:7]) < edge + 1e-6
    colour = np.where(((edge < 0.050) & rear)[..., None], (26, 30, 62), colour)
    colour = np.where(((edge < 0.040) & crest & ~rear)[..., None], (206, 220, 214), colour)
    colour = np.where(((edge < 0.027) & (crest | rear))[..., None], (240, 247, 255), colour)
    return colour, within(p, h, [*outline, (3.90, 0.10), (3.0, 0.60), (1.20, 0.90)])


def paint_anal(p, q, m):
    h = q - AXIS_Y
    colour = coat(p, h)
    edge = edge_distance(p, h, ANAL_EDGE)
    colour = mix(colour, (22, 18, 66), 0.90 * step(0.27, 0.15, edge))      # the lines of the trunk end before the arcs along the edge
    for at in (0.105, 0.180):
        colour = mix(colour, (38, 70, 214), 0.60 * (np.abs(edge - at) < 0.0105) * step(2.9, 3.4, p))
    colour = np.where((edge < 0.048)[..., None], (24, 58, 190), colour)
    colour = np.where((edge < 0.035)[..., None], (46, 122, 255), colour)
    return colour, within(p, h, [*ANAL_EDGE, (3.88, -0.25), (3.0, -0.80), (2.12, -1.10)])


def paint_caudal(p, q, m):
    """Plain yellow, deeper towards the edge, with faint rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(255, 188, 28), (255, 196, 26), (255, 178, 18), (246, 158, 14)])
    colour = colour * (1 + 0.05 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0068) | ((np.abs(m.across - 0.5) * m.gap < 0.0068) & (m.along > 0.5))
    colour = np.where(lines[..., None], mix(colour, (232, 134, 8), 0.28 * step(0.05, 0.4, m.along)), colour)
    return colour, scalloped(m, 0.02)


def paint_pectoral(p, q, m):
    """Blackish and see-through: the rays stand alone at the margin, where the membrane is clear."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(18, 16, 34), (30, 28, 58), (42, 44, 84), (62, 68, 118)])
    ray = m.ray < 0.0095
    colour = np.where(ray[..., None], ramp(m.along, [0.0, 0.4, 1.0], [(22, 18, 36), (18, 16, 38), (28, 28, 62)]), colour)
    return colour, scalloped(m, 0.07) | (ray & m.inside & (m.along <= 1.0))


def paint_pelvic(p, q, m):
    """Blackish with orange rays and a blue front edge."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(52, 32, 40), (82, 48, 46), (48, 34, 62)])
    ray = (m.ray < 0.0085) & (m.cell + m.across > 0.6) & (m.cell + m.across < 4.5)
    colour = np.where(ray[..., None], ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(70, 42, 40), (164, 92, 38), (184, 106, 38), (118, 74, 62)]), colour)
    colour = np.where((m.position < 0.085)[..., None], (46, 122, 255), colour)
    return colour, scalloped(m, 0.05)


# ---------------------------------------------------------------------------------------------
# The young: white and blue rings on blue-black, on the same model. Every line is a smooth curve on the side view,
# (d, h), so it too runs on over joints and fins. They are fewer and bolder than in life: the young are small and
# mostly seen from some way off, where the many fine lines of a real one would flicker.

INK, INK_LIGHT = (15, 18, 50), (24, 29, 72)
WHITE, SKY, AZURE = (255, 255, 255), (136, 208, 255), (40, 108, 255)
EYE_OF_RINGS = (3.20, -0.04)


def curve(points, closed=False):
    """A smooth line through the given points (Catmull and Rom)."""
    points = np.asarray(points, float)
    around = np.concatenate([points[-1:], points, points[:2]]) if closed else np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    t = np.linspace(0, 1, 7)[:-1, None]
    pieces = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3)
              for a, b, c, e in zip(around, around[1:], around[2:], around[3:])]
    return np.concatenate([*pieces, around[-2:-1]])


ANGLES = np.radians(np.arange(0, 360, 30))
# Each line: half its width, its colour, the line itself. White over blue, so the blue ones come first.
RINGS = [
    # short blue dashes between the great rings
    (0.017, AZURE, curve([(1.79, 0.66), (1.71, 0.40), (1.70, 0.14)])),
    (0.017, AZURE, curve([(1.77, -0.36), (1.86, -0.68), (2.00, -0.92)])),
    (0.017, AZURE, curve([(1.36, 0.80), (1.335, 0.50), (1.335, 0.20)])),
    # the arc round the small ring, open towards the tail
    (0.030, AZURE, curve([(3.44, 0.545), (3.18, 0.560), (2.88, 0.430), (2.69, 0.180), (2.64, -0.080), (2.71, -0.370), (2.91, -0.600), (3.20, -0.690), (3.42, -0.660)])),
    # the arc outside the great ring; behind, it runs out in the notches beside the tail
    (0.036, SKY, curve([(3.98, 0.600), (3.82, 0.830), (3.52, 0.985), (3.15, 1.045), (2.75, 1.010), (2.35, 0.830), (2.06, 0.520), (1.93, 0.140), (1.94, -0.260), (2.08, -0.640), (2.36, -0.960), (2.75, -1.130), (3.15, -1.150), (3.50, -1.070), (3.80, -0.910), (3.96, -0.680)])),
    # in front of the white bar: along the gill cover, and on the breast
    (0.034, SKY, curve([(1.42, 1.260), (1.22, 0.950), (1.15, 0.600), (1.165, 0.250), (1.13, -0.080), (1.02, -0.360), (0.98, -0.500)])),
    (0.030, AZURE, curve([(1.32, -0.480), (1.38, -0.760), (1.52, -1.030), (1.72, -1.300)])),
    (0.034, SKY, curve([(1.03, -0.600), (1.10, -0.830), (1.24, -1.030), (1.46, -1.270)])),
    # the great ring round the root of the tail, the small one in it, and the bar behind the pectoral fin
    (0.054, WHITE, curve([(3.93, -0.080), (3.86, 0.260), (3.68, 0.560), (3.34, 0.770), (2.95, 0.780), (2.60, 0.600), (2.36, 0.290), (2.28, -0.060), (2.35, -0.420), (2.58, -0.740), (2.95, -0.930), (3.36, -0.890),
                          (3.68, -0.690), (3.86, -0.400)], closed=True)),
    (0.054, WHITE, curve([(EYE_OF_RINGS[0] + 0.235 * np.cos(a), EYE_OF_RINGS[1] + 0.300 * np.sin(a)) for a in ANGLES], closed=True)),
    (0.064, WHITE, curve([(2.30, 1.300), (1.96, 1.090), (1.69, 0.780), (1.54, 0.420), (1.50, 0.040), (1.545, -0.360), (1.67, -0.760), (1.86, -1.080), (2.08, -1.360)])),
]
HEAD_LINES = [
    (0.024, SKY, curve([(0.38, 0.420), (0.52, 0.462), (0.66, 0.440), (0.735, 0.350)])),                  # over the eye
    (0.024, AZURE, curve([(0.655, 0.130), (0.700, -0.060), (0.690, -0.300), (0.620, -0.520), (0.560, -0.720)])),
    (0.030, SKY, curve([(0.330, 0.330), (0.395, 0.180), (0.470, 0.020), (0.500, -0.170), (0.470, -0.360), (0.400, -0.560)])),
    (0.027, SKY, curve([(0.160, 0.260), (0.245, 0.130), (0.285, -0.030), (0.280, -0.200), (0.230, -0.420)])),
    (0.046, WHITE, curve([(0.80, 0.880), (0.875, 0.640), (0.915, 0.360), (0.905, 0.080), (0.850, -0.200), (0.780, -0.440), (0.735, -0.640), (0.710, -0.820), (0.700, -1.000)])),
]


def draw_lines(colour, d, h, lines, texel=1 / DENSITY):
    """The lines with one softer texel at either edge."""
    for half, tone, line in lines:
        near = (d > line[:, 0].min() - 0.1) & (d < line[:, 0].max() + 0.1)
        off = np.full(np.shape(d), np.inf)
        off[near] = paintkit.polyline_distance(d[near], h[near], line)[0]
        colour = mix(colour, tone, step(half + 0.5 * texel, half - 0.5 * texel, off))
    return colour


def net(d, h):
    """How far a place lies from the nearest mesh of the net on the fins behind: borders between uneven cells."""
    size = 0.235
    u, v = d / size, h / (size * 0.87)
    row, found = np.floor(v), []
    for j in (-2, -1, 0, 1, 2):
        shift = 0.5 * ((row + j) % 2)
        column = np.floor(u - shift)
        for i in (-1, 0, 1, 2):
            a, b = column + i, row + j
            x = (a + shift + 0.5 + 0.60 * (paintkit.cell_random(a, b, 51) - 0.5)) * size
            y = (b + 0.5 + 0.60 * (paintkit.cell_random(a, b, 52) - 0.5)) * size * 0.87
            found.append((np.hypot(d - x, h - y), x, y))
    away, xs, ys = (np.stack(part) for part in zip(*found))
    first = np.argmin(away, axis=0)[None]
    x, y, own = (np.take_along_axis(part, first, 0) for part in (xs, ys, away))
    apart = np.hypot(xs - x, ys - y)
    border = np.where(apart > 1e-6, (away ** 2 - own ** 2) / (2 * np.maximum(apart, 1e-6)), np.inf)
    return border.min(axis=0)


def young_coat(d, h, texel=1 / DENSITY):
    """Colour of the trunk and the scaled fins of a young one at a place of the side view."""
    colour = ramp(h + 0.10 * (noise(d * 2.4, h * 2.4, 53) - 0.5), [-1.35, -0.70, 0.10, 0.75, 1.30], [(15, 20, 66), INK, INK_LIGHT, INK_LIGHT, (18, 22, 56)])
    # the net, only outside the arcs
    great, outer = RINGS[-3][2], RINGS[4][2]
    outside = ~within(d, h, [tuple(p) for p in outer]) & ~within(d, h, [tuple(p) for p in great[:-1]])
    region = outside & (d > np.interp(np.abs(h), [0.9, 1.15, 1.3], [3.35, 2.75, 2.35])) & (np.abs(h + 0.08) > 0.32)
    if region.any():
        lines = step(0.021 + 0.5 * texel, 0.021 - 0.5 * texel, net(d[region], h[region]))
        colour[region] = mix(colour[region], np.where((h > 0)[region][:, None], (74, 164, 255), (44, 116, 255)), lines)
    return draw_lines(colour, d, h, RINGS)


def paint_young_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS_Y
    colour = young_coat(d, h)
    colour = np.where((d < 1.30)[..., None], draw_lines(colour, d, h, HEAD_LINES), colour)
    # the blue seam along the belly, from the throat to the anal fin
    colour = mix(colour, AZURE, np.abs(x) < np.interp(d, [1.00, 1.20, 2.00, 2.35], [0.0, 0.060, 0.055, 0.0]) * (h < -0.6))
    # pale lips round a dark cleft
    lip = (d < 0.105) & (h > -0.30)
    colour = mix(colour, (112, 176, 236), 0.80 * lip)
    form = np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.0], [0.96, 0.99, 1.03, 1.06, 1.03, 0.97, 0.92, 0.94])
    colour = colour * form[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.25, GILL_RING + 1.0, ring) * (ring > GILL_RING) * step(1.5, 2.6, k))[..., None]
    cleft = mouth(d)
    return mix(colour, (20, 18, 40), 0.90 * (d < MOUTH_CORNER + 0.02) * (y > cleft - 0.024) * (y < cleft + 0.009))


def paint_young_jaw(attrs):
    """The chin: a pale lip, and under it the foremost line of the snout, closed below the mouth."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.7, 2.0, 4.0], [(112, 176, 236), (92, 150, 220), INK_LIGHT, INK])
    colour = mix(colour, SKY, step(0.040, 0.026, np.abs(d - 0.150)) * (k > 1.9))
    return mix(colour, (20, 18, 40), 0.7 * (k < 1.10))


def paint_young_eye(attrs):
    """A black eye, told from the dark head by a broken ring of pale blue."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.50, 0.95, 1.22], [(30, 28, 54), (22, 24, 56), INK_LIGHT])
    colour = np.where(((radius > 0.62) & (radius < 0.86) & (np.abs(np.sin(angle)) < 0.87))[..., None], (150, 214, 250), colour)
    colour = np.where((radius <= 0.50)[..., None], (8, 9, 22), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.24)) < 0.115)[..., None], (226, 238, 255), colour)


def paint_young_dorsal(p, q, m):
    """The front edge is whitish; behind, it turns into the blue seam that runs all round the fish."""
    h, outline = q - AXIS_Y, DORSAL_FRONT + DORSAL_REAR[1:]
    colour, alpha = young_coat(p, h), paint_dorsal(p, q, m)[1]
    edge = edge_distance(p, h, outline)
    seam = mix(ramp(p, [2.6, 3.8, 4.4], [(238, 246, 250), (206, 234, 255), SKY]), (84, 176, 255), step(0.85, 0.60, h) * (p > 3.9))
    wide = np.interp(p, [1.3, 1.6, 3.0, 4.0], [0.055, 0.080, 0.075, 0.052])
    return mix(colour, seam, step(wide + 0.006, wide - 0.006, edge)), alpha


def paint_young_anal(p, q, m):
    h = q - AXIS_Y
    colour, alpha = young_coat(p, h), paint_anal(p, q, m)[1]
    seam = ramp(h, [-1.30, -0.80, -0.45], [(46, 122, 255), (66, 150, 255), SKY])
    return mix(colour, seam, step(0.056, 0.044, edge_distance(p, h, ANAL_EDGE))), alpha


def paint_young_caudal(p, q, m):
    """Dark at the root behind a pale blue line, beyond it a smoky grey that is clear in life."""
    h = q - AXIS
    end = 4.30 - 0.10 * (h / 0.45) ** 2
    colour = ramp(m.along, [0.3, 0.7, 1.0], [(52, 62, 100), (74, 86, 126), (96, 110, 150)])
    lines = (m.ray < 0.0075)
    colour = mix(colour, (134, 150, 188), 0.25 * lines)
    colour = np.where((p < end)[..., None], np.array(INK, float), colour)
    colour = mix(colour, SKY, step(0.040, 0.028, np.abs(p - end)))
    return colour, scalloped(m, 0.02)


def paint_young_pectoral(p, q, m):
    """Nearly clear in life. Held shorter, and beyond its root only the rays are left, so that the white bar behind it stays whole."""
    colour = ramp(m.along, [0.0, 0.3, 0.8], [(26, 34, 84), (36, 50, 112), (84, 108, 172)])
    ray = (m.ray < 0.0095) & (np.rint(m.cell + m.across) % 2 == 0)      # every other one, or they close to a grey veil from afar
    colour = np.where(ray[..., None], mix(colour, (92, 140, 224), 0.5), colour)
    return colour, m.inside & ((m.along < 0.26) | (ray & (m.along <= 0.80)))


def paint_young_pelvic(p, q, m):
    colour = ramp(m.along, [0.0, 1.0], [INK_LIGHT, (28, 42, 112)])
    colour = np.where((m.ray < 0.0085)[..., None], (34, 74, 190), colour)
    edge = (m.position < 0.14) | (m.along > 0.90) & (m.position < 0.5)
    return np.where(edge[..., None], (52, 130, 255), colour), scalloped(m, 0.05)


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ring = attrs[..., 4]
    colour[skin] = (paint_young_skin if young else paint_skin)(attrs[skin][:, None])[:, 0]        # only the texels in use: the coat is costly
    alpha |= skin
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = (paint_young_jaw if young else paint_jaw)(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (126, 92, 118)), ("gills", (12, 14, 38) if young else (10, 9, 22))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["throat"]     # from the lining of the mouth to the skin under the chin
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = INK_LIGHT if young else (160, 180, 224), True
    colour[y:y + PATCH // 2, x:x + PATCH] = (126, 92, 118)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = (paint_young_eye if young else paint_eye)(attrs)[mask], True
    # The coarse faces seen from afar reach past the outline of the head: bleed wider there, and only
    # there, or the colour would run into the fins next to it.
    wide_colour, wide_alpha = paintkit.bleed(colour, alpha, 7)
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    head = np.s_[:LAYOUT["dorsal_1"][1] - 3, :LAYOUT["skin"][0] + int(1.3 * DENSITY)]
    colour[head], alpha[head] = wide_colour[head], wide_alpha[head]
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    alpha &= ~(ring > FIRST_CAUDAL + 0.35 + 0.55 * tongues)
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

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 20 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * (-4 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 0.8 * animkit.sine(phase, 1, 100)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.2 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, majestic: not quite two beats a second. The deep trunk stays stiff, the wave runs through
    # the rear third, and both pectoral fins row, out and back once with every beat.
    swim = animkit.Clip(0.56, 14)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.6, 50), ("tail", 8.5, 105), ("caudal_fin", 14.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 25)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 20 * animkit.sine(phase, 1, l)), s * 9 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 3))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, paired fins pressed on. The scaled dorsal fin cannot fold away; it only settles.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -2.6, 0), ("rear", 7.5, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 6, sign * 4))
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
    flop.track("root", "position", lambda phase: (0, 0.43 - AXIS_Y + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -18), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (6 + 6 * max(0.0, curl(phase))), 0))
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
