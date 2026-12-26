"""Queen coris (Coris formosa): model, textures and animations.

    python tools/species/queen_coris.py            writes the geometry, the animations and three textures
    python tools/species/queen_coris.py --layout   writes pictures that show the texture's layout instead

An adult of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to the end of
the tail fin. Everything below is in hundredths of that length: `d` lies behind the tip of the snout, `y`
above the middle of the tail stalk; `to_units` turns it into game units at the end. Outline, head bands, bars,
saddles and spots are measured from photographs of living fish seen from the side; D IX,12, A III,12.

One model carries three textures: the usual adult is a female, dark with black spots, two turquoise bands on an
orange head and a red tail with a broad pale hem. A large male is blue-green with dark bars, the first spine of
its dorsal fin is a long thread, its pelvic fins reach the anal fin and its tail ends in two points. A young one
is orange-red with five white saddles. What only one of them has is cut out of the others by their textures.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json

NAME = "queen_coris"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
LENGTH = 100.0
UNIT = 45 * 0.16 / LENGTH   # game units in a hundredth of the length
GROUND = -14.2              # the entity's origin: the belly hangs 0.2 units above it
DENSITY = 4.2               # texels per hundredth: a texel is 1.1 mm of fish
FAR_SHRINK = 3              # so many texels of the skin become one of the skin seen from afar
EYE_DENSITY = 7.0


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, -0.9, -3.7, 1.25),
    (1.8, 1.0, -4.6, 2.05),
    (3.8, 2.8, -5.4, 2.75),
    (6.0, 4.7, -6.2, 3.5),
    (9.3, 7.1, -7.3, 4.35),
    (13.0, 9.5, -8.4, 5.1),
    (17.0, 11.5, -9.4, 5.7),
    (21.0, 13.0, -10.2, 6.05),
    (26.0, 14.0, -10.9, 6.25),
    (33.0, 14.5, -11.3, 6.3),
    (40.0, 14.2, -11.4, 6.15),
    (48.0, 13.2, -11.0, 5.75),
    (56.0, 11.7, -10.2, 5.1),
    (64.0, 9.9, -9.0, 4.3),
    (71.0, 8.2, -7.7, 3.4),
    (78.0, 6.9, -6.7, 2.5),
    (83.0, 6.35, -6.25, 1.85),
    (85.5, 6.3, -6.2, 1.5),
])
MOUTH_CORNER = 3.8
JOINTS = (46.0, 69.0, 85.5)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. An oval, fullest a little above the middle: seven facets a side.
BODY_SHAPE = [(0.40, 0.034), (0.75, 0.135), (0.96, 0.300), (1.00, 0.49), (0.89, 0.72), (0.53, 0.930)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array((0.0, 0.0, 0.0, 0.0, 0.45, 0.60, 0.40, 0.0))  # how far the gill cover stands out from the shoulder; on the nape there is no edge


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the tip of the pointed snout, slanting down a little."""
    return -2.35 - d * 0.95 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, shoulder, side):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), (*roof, z(d)), (*shoulder, z(d)), (w, side, z(d)), (w, m, z(d)),
                     (0.6 * w, m - 0.12, z(d)), (0.3 * w, m - 0.15, z(d)), (0, m - 0.15, z(d))])


def caudal_rays():
    return [((86.5 - 0.8 * t * t, 5.7 * t), (LENGTH, 9.3 * t)) for t in np.linspace(-1, 1, 15)]


# The rear edge of the gill cover: furthest back at the pectoral fin, from there it slants forward to the throat.
GILL_SWEEP = [17.0, 17.2, 18.4, 20.2, 21.9, 20.2, 16.8, 14.6]
FAN = (1.0, 0.88, 0.66, 0.34, 0.0, -0.40, -0.80, -1.0)     # where on the hind edge of the tail fin its strips end


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.040), (0.80, 0.16), (0.98, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.40, 0.036), (0.76, 0.140), (0.965, 0.30), (1.0, 0.55), (0.90, 0.75), (0.55, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), -0.15 * (STEP > 0)], axis=1)
    # The tail fin is the end of the skin and not a sheet of its own: the stalk runs out thin to the tips of its rays.
    # So there is no edge where the one ends and the other begins, neither in colour nor in shade.
    fan = np.array([(0, 9.3 * s, z(LENGTH)) for s in FAN])
    return [
        snout(0.2, (0.52, -0.95), (0.95, -1.3), -1.75),
        corner,
        section(5.6, [(0.42, 0.036), (0.79, 0.110), (0.96, 0.185), (1.0, 0.54), (0.88, 0.77), (0.53, 0.935)]),
        # the eye sits on the flat between this ring and the one before
        section([12.8, 12.8, 12.8, 12.8, 12.8, 12.4, 11.6, 11.0], [(0.40, 0.032), (0.76, 0.125), (0.965, 0.235), (1.0, 0.55), (0.90, 0.76), (0.55, 0.94)]),
        gill,
        shoulder,
        section([22.2, 22.2, 22.9, 24.2, 25.2, 24.0, 21.6, 20.4], BODY_SHAPE),
        section([29.0, 29.0, 29.2, 29.7, 30.0, 29.4, 28.4, 27.8], BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(53.0, BODY_SHAPE),
        section(61.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(77.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        np.array([(0.62 * a, 0.5 * (b + c), z(92.0)) for (a, b, _), (_, c, _) in zip(section(JOINTS[2], TAIL_SHAPE), fan)]),
        fan,
    ]


GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 9, 12, 14
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=9.2, y=1.75, radius=1.5)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (2, 135), "anal": (284, 135), "far": (284, 209), "pectoral": (430, 2), "pelvic": (2, 238),
          "jaw": (430, 56), "eye": (430, 90), "mouth": (470, 112), "tooth": (480, 112)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the teeth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 20.5, 77.0, 41.5, 77.0
# The first spine is drawn out: a small flag in the female, a long thread in the male. Its line, and its width at both ends.
FLAG = {"female": ([(20.6, 12.4), (24.4, 16.0), (28.4, 18.9), (33.0, 21.4)], 0.95, 0.24),
        "male": ([(20.6, 12.4), (24.2, 16.2), (29.5, 20.2), (36.5, 23.0), (45.0, 24.3)], 0.95, 0.22)}


class Upright:
    """A fin on the midline: a strip between upright cuts, high enough to hold all its rays, which the texture
    cuts out of it. Where a joint is, there is a cut, so that both parts turn about the same line."""

    def __init__(self, rays, cuts, base, extra=(), pad=0.45, embed=1.6):
        self.rays, self.cuts = np.asarray(rays, float), np.asarray(cuts, float)
        points = np.concatenate([self.rays[:, 1], np.reshape(extra, (-1, 2))])
        self.sign = np.sign(self.rays[0, 1, 1] - self.rays[0, 0, 1])
        self.inner = np.array([base(d) for d in cuts]) - embed * self.sign
        out, points = np.array([base(d) for d in cuts]) * self.sign + 0.8, points * (1, self.sign) + (0, pad)
        for _ in range(30):
            for i in range(len(cuts) - 1):
                here = points[(points[:, 0] >= cuts[i] - 0.3) & (points[:, 0] <= cuts[i + 1] + 0.3)]
                for d, y in here:
                    s = np.clip((d - cuts[i]) / (cuts[i + 1] - cuts[i]), 0, 1)
                    over = y - (out[i] * (1 - s) + out[i + 1] * s)
                    if over > 1e-3:
                        size = (1 - s) ** 2 + s * s
                        out[i] += over * (1 - s) / size
                        out[i + 1] += over * s / size
        for i in [*range(len(cuts))] * 3:       # and back down wherever there is room left
            spare = [out[i] - 0.5 - base(cuts[i]) * self.sign]
            for a, b in ((i - 1, i), (i, i + 1)):
                if a >= 0 and b < len(cuts):
                    for d, y in points[(points[:, 0] >= cuts[a]) & (points[:, 0] <= cuts[b])]:
                        s = (d - cuts[a]) / (cuts[b] - cuts[a])
                        part = s if b == i else 1 - s
                        spare.append((out[a] * (1 - s) + out[b] * s - y) / max(part, 0.15))
            out[i] -= max(0.0, min(spare))
        self.outer = out * self.sign
        every = np.concatenate([self.inner, self.outer])
        self.low, self.high = np.array([self.cuts[0], every.min()]), np.array([self.cuts[-1], every.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, meshes, corner, island):
        """`meshes` tells for each strip which mesh it goes to."""
        for i, mesh in enumerate(meshes):
            corners = [(self.cuts[i], self.inner[i]), (self.cuts[i + 1], self.inner[i + 1]), (self.cuts[i + 1], self.outer[i + 1]), (self.cuts[i], self.outer[i])]
            mesh.add([(0, y, z(d)) for d, y in corners], [self.pixel(p, DENSITY, corner) for p in corners], outward=(-1, 0, 0), island=island, attrs=corners)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    count = np.arange(21)               # IX,12
    dorsal = lean(np.linspace(DORSAL_START + 0.8, DORSAL_END, 21), np.interp(count, [0, 2, 5, 9, 14, 18, 20], [3.2, 5.2, 7.6, 9.0, 9.6, 9.0, 7.6]),
                  np.interp(count, [0, 9, 15, 20], [42, 40, 46, 64]))
    count = np.arange(15)               # III,12
    anal = lean(np.linspace(ANAL_START, ANAL_END, 15), np.interp(count, [0, 1, 2, 4, 9, 13, 14], [3.0, 5.0, 6.6, 7.8, 8.6, 8.2, 7.2]),
                np.interp(count, [0, 8, 14], [44, 46, 64]), down=True)

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad fan with
    # an almost straight end, its upper rays the longest.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [7.4, 9.6, 12.0, 13.9, 14.8, 14.0])
        angle = np.radians(-6 + 22 * t)
        base = np.array([0.3 * t, 1.6 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(19.0, 1.3), (17.0, 0.3), (10.0, 0.1), (7.6, -0.7), (6.0, -1.3), (4.6, -1.7)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 6), pelvic_tips)]
    flags = [point for line, _, _ in FLAG.values() for point in line]
    return {
        "dorsal": Upright(dorsal, [19.4, 25.0, 34.0, JOINTS[0], 57.5, 69.0, 77.0, 84.6], top, flags),
        "anal": Upright(anal, [40.6, 49.0, 60.0, 72.0, 84.6], bot),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], pad=0.5, embed=1.0),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.5, embed=1.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.45, -3.3, z(22.9)])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.38, 0.16, 0.90], [-0.05, 1, -0.10])
PELVIC_ORIGIN = np.array([1.6, -9.75, z(24.0)])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.12, -0.27, 0.95], [0.50, 0.85, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base and pivot at its hind end; they fold
# by shrinking towards it.
DORSAL_1_PIVOT = (0, 13.2, z(37.0))
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.8, z(DORSAL_END))
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.8, z(ANAL_END))
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin


def build():
    """The model in hundredths of the length."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0, z(33.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -3.4, z(4.1)))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    SKIN_CORNER[:] = corner

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 1 and k >= 4:            # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 4.0, z(1.9)), island="mouth")
        elif i == GILL_RING:            # the step under the edge of the gill cover: a dark crease
            mesh.add(points, patch("mouth", 4), outward=(side, 0, 1), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in corners], outward=(0, 0, -1),   # below the lip the skin has no texels
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It narrows just enough to stay under the skin in front at a bend of 20 degrees: the steeper it is, the more its
    # shade differs from that skin and shows as a line.
    for index, mesh, depth, narrow, lower in ((FIRST_REAR, rear, 2.5, 0.893, 0.93), (FIRST_TAIL, tail, 1.4, 0.893, 0.94), (FIRST_CAUDAL, caudal, 0.8, 0.893, 0.96)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, lower, 1) + centre - (0, 0, depth)
        flat = loft.flat[index]
        for a, b in zip(range(POINTS), range(1, POINTS)):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                         [uv + corner for uv in (flat[a] - (depth * DENSITY, 0), flat[a], flat[b], flat[b] - (depth * DENSITY, 0))],
                         inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.4):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.06, z(d)), *below]
    chin = Loft([jaw_ring(0.1, tongue=0.1), jaw_ring(MOUTH_CORNER + 0.15, 1.02)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -3.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # The canines at the tip of both jaws stick out between the lips.
    for mesh, y, size, near, far in ((body, mouth(0.2) + 0.25, -0.95, 0.08, 0.62), (jaw, mouth(0.1) - 0.25, 0.80, 0.62, 1.10)):
        for side in (1, -1):
            mesh.add([(side * near, y, z(0.12)), (side * far, y, z(0.3)), (side * (near + far) / 2, y + size, z(-0.55))], patch("tooth", 3), outward=(0, 0, -1), island="tooth")

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 3), (EYE_QUAD + 1, 3), (EYE_QUAD + 1, 4), (EYE_QUAD, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.40) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.62, a, 0.50) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    parts["dorsal"].add_to([model.mesh("dorsal_fin_1")] * 3 + [model.mesh("dorsal_fin_2")] * 4, LAYOUT["dorsal"], "dorsal")
    parts["anal"].add_to([model.mesh("anal_fin")] * 4, LAYOUT["anal"], "anal")
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1 if name == "pelvic" else -1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the skin shows its own small picture, FAR_SHRINK times smaller and without the narrow bars.
    small = Loft(loft.rings, DENSITY / FAR_SHRINK, anchor=WIDEST)
    model.add_far(small, corner / FAR_SHRINK + LAYOUT["far"],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=1, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",))
    return model, parts


def to_units(model):
    """Turns hundredths of the length into the game's units, with the origin on the ground below the belly."""
    place = lambda p: tuple(float(c) * UNIT for c in (p[0], p[1] - GROUND, p[2]))
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # both skins share some faces
        face.points = [place(p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

CYAN, LIME, BLACK = (120, 250, 255), (170, 250, 70), (22, 22, 30)


def at_share(line):
    """Turns points (d, h) into (d, y)."""
    return [(d, float(top(d) - h * (top(d) - bot(d)))) for d, h in line]


# The bands of the head: half width at the front and at the back, then the points of the line.
BANDS = {
    "female": [
        (0.62, 0.90, at_share([(7.0, 0.93), (7.7, 0.80), (9.3, 0.69), (11.6, 0.55), (14.6, 0.42), (17.2, 0.28), (19.6, 0.09)])),   # the broad one, from the corner of the mouth to the dorsal fin
        (0.42, 0.48, at_share([(9.9, 0.26), (11.2, 0.20), (13.2, 0.14), (15.6, 0.10)])),                                          # from the eye to the nape
        (0.45, 0.40, at_share([(3.2, 0.62), (3.9, 0.44), (5.6, 0.38), (7.8, 0.33)])),                                             # over the snout to the eye
        (0.34, 0.34, at_share([(5.4, 0.34), (5.5, 0.16)])),
    ],
    "male": [
        (0.55, 0.62, at_share([(5.2, 0.97), (6.2, 0.80), (7.8, 0.62), (9.8, 0.50), (12.0, 0.42), (15.0, 0.32), (18.5, 0.27), (23.0, 0.25)])),
        (0.42, 0.55, at_share([(9.9, 0.25), (11.6, 0.19), (14.5, 0.13), (18.0, 0.085), (21.5, 0.07)])),
        (0.45, 0.50, at_share([(2.8, 0.80), (3.2, 0.55), (4.4, 0.38), (6.0, 0.36), (7.8, 0.36)])),
        (0.34, 0.34, at_share([(6.9, 0.30), (6.9, 0.14)])),
        (0.60, 0.55, at_share([(16.6, 0.44), (18.8, 0.50), (20.0, 0.60), (19.0, 0.72), (15.5, 0.84), (11.8, 0.93), (8.4, 0.91), (6.4, 0.84)])),   # round the cheek
    ],
}
MARK = at_share([(18.9, 0.545), (19.9, 0.61), (19.6, 0.71), (18.2, 0.79)])   # in front of the edge of the gill cover
FLAP = [(21.9, 0.2), (21.6, -1.0), (20.2, -4.6), (17.6, -7.6), (15.2, -9.2)]
BARS = [32.2, 37.4, 42.4, 47.2, 51.8, 56.2, 60.4, 64.4, 68.2, 71.8]          # of the male
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.86, 0.91, 0.97, 1.03, 1.03, 1.0, 0.96, 0.96, 0.96])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def dots(u, v, across, down, radius, jitter, seed, keep=1.0, first=-1e9, last=1e9):
    """How far inside a round spot each texel lies, in units; the spots stand in staggered columns
    and a little out of line, and only those with their middle between `first` and `last` are drawn."""
    best = np.full(np.shape(u), -9.0)
    column = np.floor(u / across)
    for i in (-1, 0, 1):
        c = column + i
        shift = 0.5 * (c % 2)
        row = np.floor(v / down - shift)
        for j in (-1, 0, 1):
            r = row + j
            du = u - (c + 0.5 + jitter * (paintkit.cell_random(c, r, seed) - 0.5)) * across
            dv = v - (r + 0.5 + shift + jitter * (paintkit.cell_random(c, r, seed + 1) - 0.5)) * down
            size = radius * (0.78 + 0.44 * paintkit.cell_random(c, r, seed + 2))
            there = (paintkit.cell_random(c, r, seed + 3) < keep) & ((c + 0.5) * across >= first) & ((c + 0.5) * across < last)
            best = np.where(there, np.maximum(best, size - np.hypot(du, dv)), best)
    return best


def scales(u, v):
    """Faint scales: a shade 0..1 that is deepest along their hind edges."""
    row = np.floor(v / 1.45)
    along = (u / 1.9 + 0.5 * (row % 2)) % 1
    return paintkit.step(0.55, 0.95, along + 0.35 * np.abs(v / 1.45 - row - 0.5))


def saddles(d, h):
    """How far inside a white saddle of the young each texel lies, in units; `h` below 0 is in the dorsal fin."""
    depth = top(d) - bot(d)
    best = np.full(np.shape(d), -9.0)
    for left, right, end in (((2.3, 3.0), (6.5, 6.6), 0.80), ((12.5, 13.6), (17.4, 16.4), 0.50), ((28.4, 32.6), (39.0, 36.6), 1.3), ((57.6, 62.2), (68.6, 65.0), 0.66)):
        s = np.clip(h / min(end, 1.0), 0, 1)
        a, b = left[0] + (left[1] - left[0]) * s, right[0] + (right[1] - right[0]) * s
        sides = np.stack([d - a, b - d, (end - h) * depth * 0.8])
        best = np.maximum(best, -0.7 * np.log(np.exp(np.clip(-sides / 0.7, -60, 60)).sum(axis=0)))     # the least of the three, with round corners
    blob = 3.1 * (1 - np.hypot((d - 79.3) / 3.6, (h - 0.27) * depth / 3.0))
    return np.maximum(best, blob)


def in_saddles(colour, d, h, u, v):
    inside = saddles(d, h) + 0.35 * (paintkit.noise(u * 0.8, v * 0.8, 31) - 0.5)
    colour = paintkit.mix(colour, BLACK, paintkit.step(-1.35, -1.0, inside))
    return paintkit.mix(colour, (255, 255, 255), paintkit.step(-0.10, 0.12, inside))


def trunk(form, d, y, h, t, u, v, blend):
    net = scales(u, v) * paintkit.step(0.02, 0.10, h) * paintkit.step(0.98, 0.90, h)
    mottle = paintkit.noise(u * 0.35, v * 0.35, 3) - 0.5
    if form == "female":
        front = paintkit.ramp(h, [0.0, 0.15, 0.45, 0.75, 0.92, 1.0], [(62, 64, 42), (72, 84, 52), (84, 106, 72), (98, 100, 78), (128, 88, 74), (150, 92, 72)])
        rear = paintkit.ramp(h, [0.0, 0.15, 0.45, 0.75, 1.0], [(80, 98, 96), (102, 130, 132), (132, 166, 176), (142, 164, 182), (134, 142, 154)])
        colour = paintkit.mix(front, rear, paintkit.step(27, 70, d + 10 * mottle))
        colour = colour * (1 - 0.13 * net * paintkit.step(24, 50, d))[..., None]
        # black spots, from behind the shoulder to the root of the tail, where they are smaller and closer
        near = dots(u, v + 1.0, 4.1, 5.0, 0.95, 0.5, 41, 0.93, 28, 71) - 0.50 * paintkit.step(38, 27, d)
        close = dots(u, v, 3.0, 3.5, 0.80, 0.45, 57, first=71.5)
        spot = np.maximum(near, close) - 1.2 * paintkit.step(0.93, 0.99, h)
        return paintkit.mix(colour, BLACK, 0.95 * paintkit.step(-0.12, 0.10, spot))
    if form == "male":
        colour = paintkit.ramp(h, [0.0, 0.12, 0.40, 0.70, 0.88, 1.0], [(30, 96, 116), (40, 130, 146), (56, 168, 178), (74, 178, 194), (120, 184, 204), (150, 186, 200)])
        colour = paintkit.mix(colour, (72, 134, 214), 0.75 * paintkit.step(70, 86, d))
        # the shoulder still has some of the orange of the head
        colour = paintkit.mix(colour, (168, 122, 86), 0.85 * paintkit.step(31, 21, d + 5 * mottle))
        colour = paintkit.mix(colour, (30, 86, 104), 0.45 * paintkit.step(3.4, 1.0, np.abs(d - 28.5)) * paintkit.step(0.75, 0.5, h))
        # the bars, narrow and dark, the first one the darkest; they end above the belly
        for i, at in enumerate(BARS):
            place = d - at + 0.9 * (h - 0.4) + 0.5 * (paintkit.noise(h * 6, i * 5.0 + d * 0, 19) - 0.5)
            half = np.interp(h, [0.0, 0.3, 0.8, 0.92], [1.35, 1.35, 1.05, 0.5])
            bar = paintkit.step(half + 0.35, half - 0.35, np.abs(place)) * paintkit.step(0.93, 0.76, h)
            colour = paintkit.mix(colour, (18, 44, 78), bar * (0.92 if i == 0 else 0.80 - 0.035 * i))
        # two pale patches on the back beside the first bar
        for at, strength in ((29.3, 0.95), (34.8, 0.75)):
            patch = np.hypot((d - at) / 1.5, (h - 0.12) / 0.12)
            colour = paintkit.mix(colour, (176, 240, 238), strength * paintkit.step(1.5, 0.3, patch))
        green = dots(u, v, 1.7, 1.9, 0.32, 0.6, 71, 0.8)
        green = paintkit.step(-0.14, 0.10, green) * paintkit.step(0.04, 0.12, h) * paintkit.step(0.97, 0.85, h) * paintkit.step(82, 74, d)
        return paintkit.mix(colour, (72, 226, 176), (0.20 * green.mean() if blend else green) * 0.62)
    colour = paintkit.ramp(h, [0.0, 0.10, 0.45, 0.85, 1.0], [(200, 68, 22), (228, 86, 28), (255, 110, 38), (255, 120, 46), (240, 110, 50)])
    colour = colour * (1 - 0.06 * net * paintkit.step(20, 30, d) + 0.10 * mottle)[..., None]
    colour = paintkit.mix(colour, (150, 74, 30), 0.35 * paintkit.step(26, 12, d))
    colour = in_saddles(colour, d, h, u, v)
    colour = paintkit.mix(colour, BLACK, 0.9 * paintkit.step(0.035, 0.012, h) * (saddles(d, h) < 0) * (d > 18))     # along the foot of the dorsal fin
    return paintkit.mix(colour, BLACK, paintkit.step(85.2, 86.2, d + 0.06 * y * y))    # the black root of the tail


def head(form, d, y, h, t):
    if form == "female":    # yellow over the snout and forehead, orange on the cheek
        colour = paintkit.ramp(h, [0.0, 0.18, 0.45, 0.70, 1.0], [(196, 142, 50), (222, 158, 62), (246, 146, 74), (250, 128, 84), (240, 134, 104)])
        colour = paintkit.mix(colour, (250, 170, 104), 0.7 * paintkit.step(6, 2, d))
        rim, band = (226, 96, 60), CYAN
    else:
        colour = paintkit.ramp(h, [0.0, 0.18, 0.45, 0.70, 1.0], [(200, 112, 70), (222, 130, 88), (226, 138, 104), (204, 138, 116), (170, 170, 140)])
        rim, band = (186, 112, 110), (70, 218, 158)
    sway = 0.36 * (paintkit.noise(d * 0.6, y * 0.6, 23) - 0.5)
    near = np.full(d.shape, np.inf)
    for index, (first, last, line) in enumerate(BANDS[form]):
        away, along = paintkit.polyline_distance(d + 0.4 * sway, y + sway, line)
        near = np.minimum(near, away - (first + (last - first) * along))
    colour = paintkit.mix(colour, rim, 0.45 * paintkit.step(0.75, 0.35, near))
    band = np.broadcast_to(np.array(band, float), colour.shape)
    if form == "male":      # bluer under the chin
        band = paintkit.mix(band, (96, 200, 224), paintkit.step(0.70, 0.92, h))
    return paintkit.mix(colour, band, paintkit.step(0.14, -0.10, near))


def head_end(form, d, y, h):
    """1 on the head, 0 on the trunk. In the female the broad band is the border above, the gill cover below."""
    if form == "female":
        line = np.interp(h, [0.0, 0.09, 0.28, 0.42, 0.50, 0.60, 0.72, 0.90, 1.0], [20.6, 20.4, 18.2, 17.0, 18.8, 20.8, 20.8, 20.6, 22.0])
        return paintkit.step(line + 1.0 + 1.6 * paintkit.step(0.35, 0.5, h), line - 0.5, d)
    line = np.interp(h, [0.0, 0.2, 0.45, 0.6, 1.0], [21, 22, 20.5, 21.5, 19])
    return paintkit.step(line + 3.5, line - 1.5, d)


def paint_skin(form, mask, attrs, blend=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    h = share(d, y)
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]     # the unrolled skin, in units: round is round on it, also on the back
    u, v = (columns + 0.5 - SKIN_CORNER[0]) / DENSITY + LENGTH / 2, (rows + 0.5 - SKIN_CORNER[1]) / DENSITY
    colour = trunk(form, d, y, h, t, u, v, blend)
    if form == "young":
        colour = paintkit.mix(colour, BLACK, paintkit.step(2.0, 1.4, d))    # the lips
    else:
        front = head_end(form, d, y, h)
        colour = paintkit.mix(colour, head(form, d, y, h, t), front)
        if form == "male":  # the band behind the eye breaks up into spots on the shoulder
            for line in ([(22.5, 0.25), (28.0, 0.24)], [(21.5, 0.13), (27.0, 0.15)], [(22.5, 0.36), (27.5, 0.38)]):
                away, along = paintkit.polyline_distance(d, y, at_share(line))
                beat = 0.5 * np.cos(2 * np.pi * (u + 0.7 * v) / 1.35)
                colour = paintkit.mix(colour, (120, 226, 140), 0.62 * paintkit.step(0.80, 0.30, away - 0.4 * beat + 0.45 * along))
        else:               # a green bow before the edge of the gill cover, red behind it
            away, _ = paintkit.polyline_distance(d, y, [(a + 1.15, b - 0.1) for a, b in MARK])
            colour = paintkit.mix(colour, (222, 58, 40), 0.85 * paintkit.step(0.80, 0.45, away))
            away, _ = paintkit.polyline_distance(d, y, MARK)
            colour = paintkit.mix(colour, (112, 224, 130), 0.95 * paintkit.step(0.62, 0.38, away))
        # the black root of the pectoral fin under a bright bow
        a, b = d - 23.6, y + 3.1
        away = np.hypot(a, b)
        colour = paintkit.mix(colour, BLACK, 0.9 * paintkit.step(2.0, 1.6, away) * (ring > GILL_RING))
        colour = paintkit.mix(colour, LIME, 0.95 * paintkit.step(0.42, 0.22, np.abs(away - 2.05)) * paintkit.step(-0.1, 0.4, b) * (ring > GILL_RING))
    colour = colour * (1 + 0.05 * (paintkit.noise(d * 0.5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.14 * (t < 0.014) * (d > DORSAL_START) * paintkit.step(78, 70, d) - 0.10 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the fin behind it stands upright and gets less light than the back of the stalk: the shades meet half way
    colour *= (1 - 0.32 * paintkit.step(74, 85, d) * paintkit.step(0.34, 0.24, t))[..., None]
    fan = caudal_map(d, y, np.array(caudal_rays()))
    fin, _ = paintkit.bleed(paint_caudal(form, fan, d, y, u, v, colour), fan.inside, 8)
    fin = fin * (1 - 0.34 * paintkit.step(94, 91, d) * paintkit.step(0.34, 0.24, t))[..., None]      # its root still slopes upwards
    colour = np.where((d > JOINTS[2] - 0.5)[..., None], fin, colour)
    # shadow under the edge of the gill cover, on the skin behind it only
    colour *= (1 - 0.24 * paintkit.step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * paintkit.step(3.0, 4.0, k) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], relief(form, colour, d, y, k, ring, t), colour)


def tail_edge(form, y):
    """Where the tail fin ends: rounded in the female and the young, with drawn out corners in the male."""
    y = np.abs(y)
    if form == "male":
        return np.interp(y, [0, 4.5, 7.2, 9.3], [97.0, 97.3, 98.3, LENGTH])
    return np.interp(y, [0, 3.5, 6.0, 7.6, 8.6], [LENGTH, 99.6, 98.4, 96.4, 93.0])


def tail_cut(form, attrs):
    """The texels of the skin behind the hind edge of the tail fin."""
    return attrs[..., 2] + LENGTH / 2 > tail_edge(form, attrs[..., 1])


def relief(form, colour, d, y, k, ring, t):
    """Form of the head: the cheek bulges below and behind the eye; the socket, the thick lips, the nostril and the free edge of the gill cover."""
    colour = colour * (1 + 0.06 * np.clip(1 - np.hypot(d - 14, (y + 2.4) * 1.2) / 5, 0, 1))[..., None]
    edge, _ = paintkit.polyline_distance(d, y, FLAP)
    colour *= (1 - 0.10 * paintkit.step(1.0, 0.2, edge))[..., None]
    colour = paintkit.mix(colour, (70, 40, 40), 0.65 * (ring > GILL_RING - 0.050) * (k > 3.95) * (k < 6.9))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour *= (1 - 0.20 * paintkit.step(1.45, 1.12, socket))[..., None]
    # Fleshy lips: a pale roll over the mouth, set off by a line; the cleft; a nostril.
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    roll = lip + np.interp(d, [0.0, 2.2, 4.1], [0.95, 1.0, 0.2])
    tone = {"female": (255, 176, 124), "male": (232, 156, 140), "young": (40, 34, 36)}[form]
    colour = paintkit.mix(colour, tone, 0.8 * (d < (4.1 if form != "young" else 1.8)) * (y > lip) * (y < roll))
    colour *= (1 - 0.20 * (d < 4.2) * (np.abs(y - roll - 0.12) < 0.14))[..., None]
    colour = paintkit.mix(colour, (72, 40, 44), 0.75 * (d > 0.3) * (d < MOUTH_CORNER + 0.5) * (y > lip - np.where(d > MOUTH_CORNER, 0.2, 0.7)) * (y < lip + 0.12))
    return paintkit.mix(colour, (90, 56, 40), 0.55 * (np.hypot((d - 6.6) / 1.2, y - 3.0) < 0.26))


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin, throat = {"female": ((255, 172, 122), (246, 150, 100), (240, 140, 110)), "male": ((226, 160, 146), (190, 164, 146), (150, 190, 180)),
                         "young": ((40, 34, 36), (60, 44, 40), (230, 214, 206))}[form]
    colour = paintkit.ramp(k, [1.0, 1.7, 1.9, 3.0, 4.0], [lip, lip, chin, chin, throat])
    colour = paintkit.mix(colour, throat if form != "young" else (246, 248, 250), paintkit.step(2.0, 3.0, d) * (k > (1.8 if form != "young" else 0.5)))
    colour *= (1 - 0.15 * (np.abs(k - 1.8) < 0.12) * (d > 0.5))[..., None]  # the lower lip ends in a fold
    return paintkit.mix(colour, (72, 40, 44), 0.5 * (k < 1.10) * (d > 0.4)) * np.where(d < 0.4, 0.84, 1.0)[..., None]  # the front of the jaw faces the light


def paint_eye(form, attrs):
    """A coloured iris with a bright narrow ring round a dark pupil that sits a little forward; one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer = {"female": [(226, 132, 66), (196, 120, 56), (150, 110, 56)], "male": [(196, 120, 84), (112, 150, 96), (70, 120, 96)], "young": [(200, 74, 30), (150, 52, 24), (110, 40, 22)]}[form]
    colour = paintkit.ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], outer)
    pupil = np.hypot(a + 0.10, b + 0.03) / EYE["radius"]
    colour = np.where((pupil < 0.64)[..., None], np.array({"female": (255, 216, 120), "male": (240, 220, 80), "young": (240, 110, 40)}[form], float), colour)
    colour = np.where((pupil < 0.45)[..., None], np.array((14, 14, 20), float), colour)
    colour = np.where((np.maximum(np.abs(a + 0.36), np.abs(b - 0.36)) < 0.15)[..., None], np.array((248, 252, 250), float), colour)
    return colour, radius <= 1.03


THIN = 0.135  # half the width of a ray one texel thick


def paint_dorsal(form, m, d, y):
    along, number = m.along, m.cell + m.across
    streak = paintkit.noise(number * 2.2, along * 5, 7) - 0.5
    if form == "female":    # spotted like the back, then a fine turquoise line, a red band and a dark edge
        foot = paintkit.mix(np.broadcast_to(np.array((112, 104, 66), float), (*d.shape, 3)), (126, 142, 134), paintkit.step(30, 70, d))
        colour = foot * (1 + 0.10 * streak)[..., None]
        spot = dots(number * 1.7, along * 8, 1.0, 1.9, 0.44, 0.35, 91) - 0.3 * paintkit.step(5, 2, number)
        colour = paintkit.mix(colour, BLACK, 0.92 * paintkit.step(-0.06, 0.10, spot) * (along < 0.52) * (along > 0.02))
        red = paintkit.ramp(along, [0.62, 0.80, 0.92], [(212, 78, 44), (240, 74, 40), (226, 66, 42)]) * (1 + 0.10 * streak)[..., None]
        colour = paintkit.mix(colour, red, paintkit.step(0.60, 0.64, along))
        beads = np.cos(2 * np.pi * number * 1.5) > -0.55
        colour = paintkit.mix(colour, (70, 206, 204), 0.9 * paintkit.step(0.055, 0.035, np.abs(along - 0.60)) * beads)
        colour = paintkit.mix(colour, (52, 60, 70), 0.8 * paintkit.step(0.93, 0.96, along))
        flag = (232, 84, 44)
    elif form == "male":    # dark, with slanting orange streaks and a red edge
        colour = paintkit.ramp(along, [0.0, 0.25, 0.70, 0.86, 0.90, 1.0], [(38, 104, 124), (56, 92, 124), (92, 80, 118), (120, 82, 106), (206, 98, 74), (222, 112, 80)])
        slant = (number * 2.0 + along * 0.8) % 1
        colour = paintkit.mix(colour, (208, 134, 96), 0.42 * paintkit.step(0.26, 0.12, np.abs(slant - 0.5)) * paintkit.step(0.15, 0.35, along) * paintkit.step(0.88, 0.80, along))
        colour = paintkit.mix(colour, (72, 210, 190), 0.8 * (np.abs(along - 0.10) < 0.05) * (np.cos(2 * np.pi * number * 1.5) > 0))
        flag = (238, 142, 74)
    else:                   # orange-red with the saddles of the back, a black border and a pale blue edge
        colour = np.broadcast_to(np.array((222, 84, 30), float), (*d.shape, 3)) * (1 + 0.10 * streak)[..., None]
        colour = in_saddles(colour, d - 0.35 * (y - top(d)), np.minimum(0.0, share(d, y)), d, y)
        colour = paintkit.mix(colour, BLACK, paintkit.step(0.66, 0.74, along))
        eye = np.hypot((d - 52.0) / 2.7, (y - top(50.0) - 2.9) / 2.1)
        colour = paintkit.mix(colour, (250, 250, 246), paintkit.step(1.34, 1.22, eye) * (along < 0.97))
        colour = paintkit.mix(colour, (16, 16, 22), paintkit.step(1.04, 0.94, eye))
        colour = paintkit.mix(colour, (150, 206, 240), 0.9 * paintkit.step(0.93, 0.96, along))
        flag = None
    colour = paintkit.mix(colour, (96, 48, 44), 0.18 * (m.ray < THIN))
    colour = colour * (1 - 0.12 * paintkit.step(0.10, 0.0, along))[..., None]
    notch = np.interp(number, [0, 8.5, 10], [0.09, 0.05, 0.02])  # the membrane dips between the tips of the spines
    shown = m.inside & (along <= 1 - notch * 4 * m.across * (1 - m.across))
    if flag:
        line, thick, thin = FLAG[form]
        away, reach = paintkit.polyline_distance(d, y, line)
        thread = (away < thick + (thin - thick) * reach) & (y > top(d) - 1.5)
        colour = np.where(thread[..., None], np.array(flag, float) * (1 - 0.10 * reach)[..., None], colour)
        shown = shown | thread
    return colour, shown


def paint_anal(form, m, d, y):
    along, number = m.along, m.cell + m.across
    streak = paintkit.noise(m.position * 30, along * 5, 11) - 0.5
    beads = np.cos(2 * np.pi * number * 1.5)
    if form == "female":    # spots at the foot, then turquoise lines and beads on orange-brown and a bright blue edge
        colour = paintkit.ramp(along, [0.0, 0.40, 0.48, 1.0], [(122, 126, 104), (136, 116, 82), (206, 104, 60), (228, 98, 58)]) * (1 + 0.10 * streak)[..., None]
        spot = dots(number * 1.4, along * 6, 1.0, 1.9, 0.42, 0.3, 97)
        colour = paintkit.mix(colour, BLACK, 0.92 * paintkit.step(-0.06, 0.10, spot) * (along < 0.40))
        colour = paintkit.mix(colour, (70, 208, 204), 0.9 * paintkit.step(0.055, 0.035, np.abs(along - 0.47)))
        colour = paintkit.mix(colour, (84, 190, 224), 0.85 * (np.abs(along - 0.71) < 0.05) * (beads > 0.1))
        colour = paintkit.mix(colour, (52, 176, 250), paintkit.step(0.89, 0.92, along))
    elif form == "male":
        colour = paintkit.ramp(along, [0.0, 0.15, 0.5, 0.92, 1.0], [(120, 176, 190), (196, 142, 120), (222, 142, 108), (214, 128, 106), (84, 150, 220)]) * (1 + 0.10 * streak)[..., None]
        for at in (0.22, 0.48, 0.74):
            colour = paintkit.mix(colour, (84, 196, 170), 0.75 * paintkit.step(0.055, 0.035, np.abs(along - at)))
    else:
        colour = np.broadcast_to(np.array((224, 86, 32), float), (*d.shape, 3)) * (1 + 0.10 * streak)[..., None]
        colour = paintkit.mix(colour, BLACK, paintkit.step(0.50, 0.60, along))
        colour = paintkit.mix(colour, (150, 206, 240), 0.9 * paintkit.step(0.90, 0.94, along))
    colour = paintkit.mix(colour, (96, 60, 54), 0.18 * (m.ray < THIN))
    return colour, m.inside & (along <= 1 - 0.04 * np.sin(np.pi * m.across))


def caudal_map(p, q, rays):
    """The strips between the outermost rays are so skewed that they also claim single texels in the middle
    of the fin. So the middle strips are asked first."""
    every, middle = paintkit.FinMap(p, q, rays), paintkit.FinMap(p, q, rays[2:-2])
    known = middle.inside
    every.cell[known] = middle.cell[known] + 2
    for value in ("across", "along", "gap"):
        getattr(every, value)[known] = getattr(middle, value)[known]
    every.position = (every.cell + every.across) / (every.count - 1)
    return every



def paint_caudal(form, m, d, y, u, v, stalk):
    """`stalk` is the colour of the skin before it: the scales of the body run out over the root of the fin."""
    streak = (paintkit.noise(m.position * 34, m.along * 4, 12) - 0.5)
    if form == "female":    # a red field with a round front edge, a dark line and a broad pale hem
        hem = tail_edge(form, y) - 5.0 - d
        red = paintkit.ramp(d, [87, 90, 95], [(196, 40, 40), (240, 40, 36), (250, 52, 40)]) * (1 + 0.14 * streak)[..., None]
        red = paintkit.mix(red, (150, 20, 24), 0.35 * (m.ray < THIN))
        blue = paintkit.mix(stalk, (60, 62, 120), 0.7 * paintkit.step(85.5, 88.0, d + 1.2 * np.cos(m.position * 14 * 2 * np.pi)))
        colour = paintkit.mix(blue, red, paintkit.step(0.0, 0.9, d - 88.6 + 0.045 * y * y + 0.7 * np.cos(m.position * 14 * 2 * np.pi)))
        beads = dots(u, v, 2.3, 2.6, 0.34, 0.5, 103, 0.7)
        colour = paintkit.mix(colour, (150, 170, 240), 0.85 * paintkit.step(-0.10, 0.08, beads) * (d > 88.5) * (d < 92))
        colour = paintkit.mix(colour, (66, 24, 30), 0.9 * paintkit.step(0.45, 0.25, np.abs(hem)))
        pale = np.broadcast_to(np.array((214, 224, 224), float), colour.shape) * (1 + 0.05 * streak)[..., None]
        pale = paintkit.mix(pale, (166, 182, 186), 0.45 * (m.ray < THIN))
        return paintkit.mix(colour, pale, hem < -0.35)
    if form == "male":      # violet blue with pale blue spots inside a red border
        colour = paintkit.ramp(d, [85, 88, 97], [(72, 138, 212), (70, 114, 212), (76, 92, 206)]) * (1 + 0.10 * streak)[..., None]
        colour = paintkit.mix(stalk, colour, paintkit.step(84.5, 87.0, d))
        spots = dots(u, v, 1.75, 2.0, 0.44, 0.5, 109, first=86.5)
        colour = paintkit.mix(colour, (164, 220, 252), 0.9 * paintkit.step(-0.10, 0.10, spots) * paintkit.step(84, 86, d))
        rim = np.minimum(tail_edge(form, y) - d - 0.3, 1.6 * (np.interp(d, [JOINTS[2], LENGTH], [6.2, 9.3]) - np.abs(y)) + 9 * (d < 87))
        return paintkit.mix(colour, (232, 84, 62), paintkit.step(1.15, 0.80, rim))
    colour = np.broadcast_to(np.array((226, 234, 236), float), (*d.shape, 3)) * (1 + 0.05 * streak)[..., None]
    colour = paintkit.mix(colour, (168, 186, 194), 0.5 * (m.ray < THIN))
    return paintkit.mix(colour, BLACK, paintkit.step(89.6, 89.0, d + 0.05 * y * y))


def paint_pectoral(form, m, p, q):
    """Mostly clear in life, so there are slits between the outer rays."""
    base, web, ray = {"female": ((214, 88, 46), (208, 170, 120), (150, 112, 86)), "male": ((150, 96, 110), (232, 196, 164), (178, 134, 120)), "young": ((214, 96, 40), (236, 222, 196), (190, 170, 140))}[form]
    colour = paintkit.ramp(m.along, [0.0, 0.14, 0.34, 1.0], [base, base, web, web])
    colour = paintkit.mix(colour, (70, 50, 90) if form != "young" else base, 0.65 * paintkit.step(0.14, 0.05, m.position))     # the leading ray is dark
    colour = paintkit.mix(colour, ray, 0.55 * (m.ray < THIN))
    slit = (m.along > 0.50) & (m.along < 0.93) & (m.ray > 0.36) & (m.position > 0.14) & (form != "male")
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1))) & ~slit


def paint_pelvic(form, m, p, q):
    colour = {"female": [(218, 104, 56), (232, 112, 60), (96, 196, 200)], "male": [(170, 150, 90), (156, 190, 104), (112, 186, 110)], "young": [(214, 86, 34), (60, 36, 34), (30, 28, 34)]}[form]
    reach = {"female": 0.72, "male": 1.0, "young": 0.60}[form]
    colour = paintkit.ramp(m.along / reach, [0.0, 0.45, 1.0], colour)
    if form == "female":    # a turquoise stripe and a blue edge as on the anal fin
        colour = paintkit.mix(colour, (70, 208, 200), 0.85 * paintkit.step(0.10, 0.05, np.abs(m.position - 0.32)))
        colour = paintkit.mix(colour, (52, 176, 250), paintkit.step(0.08, 0.04, m.position))
    colour = paintkit.mix(colour, (110, 76, 70), 0.30 * (m.ray < THIN))
    return colour, m.inside & (m.along <= reach - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
MOUTH = {"female": (150, 84, 76), "male": (134, 88, 84), "young": (120, 70, 60)}


def shrink(colour, mask, cut):
    """The skin at 1 / FAR_SHRINK of its size: each texel is the mean of those it stands for. Returns it at the corner of the picture."""
    n = FAR_SHRINK
    rows, columns = HEIGHT // n, WIDTH // n
    blocks = lambda a: a[:rows * n, :columns * n].reshape(rows, n, columns, n, *a.shape[2:]).sum(axis=(1, 3))
    whole, weight = blocks(mask.astype(float)), blocks((mask & ~cut).astype(float))
    return blocks(colour * (mask & ~cut)[..., None]) / np.maximum(weight, 1)[..., None], (weight > 0) & (weight >= 0.45 * whole)


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, places = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    cut = tail_cut(form, places) & skin
    colour[skin] = paint_skin(form, skin, places)[skin]
    alpha |= skin
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = MOUTH[form], True
    x, y = LAYOUT["tooth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (246, 244, 226), form != "young"   # the young show no teeth
    small, small_mask = shrink(np.clip(paint_skin(form, skin, places, blend=True), 0, 255), skin, cut)
    rows, columns = np.nonzero(small_mask)
    x, y = LAYOUT["far"]
    colour[rows + y, columns + x], alpha[rows + y, columns + x] = small[rows, columns], True
    _, every = shrink(colour, skin, np.zeros_like(skin))
    far, gone = np.zeros_like(skin), np.zeros_like(skin)
    far[y:y + every.shape[0], x:x + every.shape[1]] = every[:HEIGHT - y, :WIDTH - x]
    gone[y:y + every.shape[0], x:x + every.shape[1]] = (every & ~small_mask)[:HEIGHT - y, :WIDTH - x]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for away, whole in ((cut, skin), (gone, far)):      # what is cut away stays clear, and so does the margin beside it
        alpha &= ~(away | paintkit.grow(away, 3) & ~whole)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fin_turn(side, along, across):
    """The rotation, in Bedrock's degrees, that brings a pectoral fin from its place in the model into the
    plane given by its direction and the direction across it, both for the right side.

    The game turns a bone about X, then Y, then Z. A paddling fin has to swing out, beat and tilt at once,
    so the three angles are worked out from the pose instead of guessed one by one."""
    frame = lambda a, b: np.stack([a, b, np.cross(a, b)], axis=1)
    turn = frame(*fin_axes(along, across)) @ frame(PECTORAL_ALONG, PECTORAL_ACROSS).T
    x, y, roll = np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(-turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])
    sign = 1 if side == "right" else -1
    return tuple(np.degrees([-x, -y * sign, roll * sign]))


def paddle(clip, cycles, swing, beat, tilt, lift=0.0, offset=0.0):
    """Both pectoral fins beat up and down together: `swing` is how far they stand out from the flank,
    `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes backwards on the
    way down and on the way up."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            lean = np.radians(48 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(lean), -np.sin(lean)))
        clip.rotate(f"pectoral_{side}", pose)


def animations():
    clips = {}

    def fold(clip, height, below):
        """Lowers the dorsal and anal fins to the given shares of their height. Shrinking also flattens the slope of
        the hind part's base; a turn about its hind end brings the front end back up to where the two parts meet."""
        clip.hold("dorsal_fin_1", "scale", (1, height, 1))
        clip.hold("dorsal_fin_2", "scale", (1, height, 1))
        base, length = float(top(JOINTS[0])), DORSAL_END - JOINTS[0]
        rise = height * (base - DORSAL_2_PIVOT[1])
        wanted = DORSAL_1_PIVOT[1] + height * (base - DORSAL_1_PIVOT[1]) - DORSAL_2_PIVOT[1]
        turn = np.arcsin(wanted / np.hypot(length, rise)) - np.arctan2(rise, length)
        middle = rise + height * 4.4   # half way up the cut
        clip.hold("dorsal_fin_2", "rotation", (-np.degrees(turn), 0, 0))
        clip.hold("dorsal_fin_2", "position", (0, 0, (-length * (1 - np.cos(turn)) - middle * np.sin(turn)) * UNIT))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: small strokes of the pectoral fins, one a little after the other; the tail sways, the fish breathes.
    idle = animkit.Clip(2.8, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 5.0, 150)])
    paddle(idle, 4, 46, 18, 18, lift=-4, offset=50)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    fold(idle, 0.85, 0.95)
    clips["idle"] = idle

    # Cruising: the fish rows. Two strong strokes of the pectoral fins a second lift it a hair each time; the
    # body stays almost straight and the folded tail only trails.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.2, 60), ("tail", 2.2, 115), ("caudal_fin", 4.0, 175)], cycles=2)
    paddle(swim, 2, 60, 44, 26)
    swim.track("root", "position", lambda phase: (0, -0.05 * animkit.sine(phase, 2, 60), 0))
    swim.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 2, 150), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.55, 0.72)
    clips["swim"] = swim

    # Fleeing: now the tail drives it; the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.2, 10)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 11.0, 55), ("tail", 16.0, 115), ("caudal_fin", 19.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.08, -0.05, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 9, sign * 6))
    fold(dart, 0.22, 0.42)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (GROUND + half_width(33)) * UNIT + 0.45 * max(0.0, -curl(phase)) + 0.16 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 12), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.10, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.6, 0.8)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def far_island(model):
    """The texels of the small skin."""
    skin, _ = paintkit.bake(model.faces(), "skin", WIDTH, HEIGHT)
    _, small = shrink(np.zeros((HEIGHT, WIDTH, 3)), skin, np.zeros_like(skin))
    rows, columns = np.nonzero(small)
    assert rows.max() + LAYOUT["far"][1] + 2 < HEIGHT and columns.max() + LAYOUT["far"][0] + 2 < WIDTH, "the small skin leaves the texture"
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[rows + LAYOUT["far"][1], columns + LAYOUT["far"][0]] = True
    return paintkit.grow(mask, 1)


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT) + far_island(model)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    else:
        check_layout(fish)
    for look, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(look, fish, fin_parts)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", to_units(fish).json(bounds=(1, 1, 0.05)))
