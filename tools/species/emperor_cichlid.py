"""Emperor or giant cichlid (Boulengerochromis microlepis): model, texture and animations.

    python tools/species/emperor_cichlid.py            writes the three asset files
    python tools/species/emperor_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the lower
jaw to the tips of the tail fin. Everything is authored in shares of that length and enlarged at the very end:
`d` is the way behind the tip of the jaw, `h` or `y` the height above it. The outline is the mean of three side
views that agree within about two percent of the length: a living fish in the water, a fresh catch on a measuring
board and an old coloured plate. The body is only 24 % of the total length deep, the gill
cover ends at 26.5 %, the single dorsal fin stands from 27 to 69.5 %, the scales end at 84 %. The width follows
the photographs of heads and fish seen at an angle. Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "emperor_cichlid"
WIDTH, HEIGHT = 512, 256
LENGTH = 9.6
DENSITY = 470       # texels per length of the fish: a texel is a little more than a millimetre of it
EYE_DENSITY = 620
SNOUT = 0.2 / LENGTH + 0.082    # height of the tip of the jaw above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.009, -0.015, 0.0140),
    (0.007, 0.0145, -0.020, 0.0175),
    (0.036, 0.040, -0.031, 0.0280),
    (0.050, 0.051, -0.035, 0.0325),
    (0.078, 0.072, -0.041, 0.0400),
    (0.125, 0.101, -0.049, 0.0510),
    (0.180, 0.129, -0.059, 0.0605),
    (0.220, 0.144, -0.067, 0.0650),
    (0.265, 0.153, -0.075, 0.0690),
    (0.300, 0.157, -0.080, 0.0710),
    (0.350, 0.159, -0.082, 0.0720),
    (0.400, 0.157, -0.081, 0.0710),
    (0.450, 0.152, -0.077, 0.0685),
    (0.500, 0.145, -0.071, 0.0640),
    (0.525, 0.140, -0.067, 0.0610),
    (0.570, 0.127, -0.057, 0.0545),
    (0.615, 0.110, -0.043, 0.0475),
    (0.660, 0.092, -0.027, 0.0400),
    (0.700, 0.079, -0.014, 0.0335),
    (0.750, 0.070, -0.005, 0.0260),
    (0.800, 0.067, -0.001, 0.0185),
    (0.838, 0.070, -0.004, 0.0120),
    (0.875, 0.074, -0.008, 0.0100),
])
MOUTH_CORNER = 0.078
JOINTS = (0.525, 0.700, 0.838)      # body | rear | tail | caudal fin
AXIS = 0.033                        # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Eight facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.36, 0.020), (0.66, 0.080), (0.86, 0.180), (0.970, 0.320), (1.00, 0.520), (0.860, 0.770), (0.49, 0.955)]
REAR_SHAPE = [(0.37, 0.026), (0.67, 0.095), (0.87, 0.200), (0.970, 0.335), (1.00, 0.515), (0.845, 0.765), (0.48, 0.950)]
# The slender tail makes do with six facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.50, 0.055), (0.50, 0.055), (0.82, 0.170), (0.97, 0.315), (1.00, 0.510), (0.70, 0.870), (0.70, 0.870)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there, and on the upper jaw it is the lip
STEP = (0.0, 0.0, 0.0, 0.0030, 0.0052, 0.0062, 0.0058, 0.0035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a large mouth that slopes down to a corner below the front of the eye."""
    return SNOUT - 0.001 - np.asarray(d) * 0.024 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0, bulge=0.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the
    mouth: the lip, its lower fold, the side of the chin, the middle of the chin."""
    w, m, b = half_width(d) * scale, float(mouth(d)), float(bot(d))
    return [(w + 0.4 * bulge, m, z(d)), (0.98 * w + bulge, b + 0.52 * (m - b), z(d)), (0.60 * w, b + 0.07 * (m - b), z(d)), (0, b, z(d))]


SWEEP = 0.012       # how far the lips draw back from their middle to their sides, seen from above


def rounded(ring, d):
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.040], [SWEEP, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives four points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), float(top(d))
    middle = (0, m - 0.0006, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 3], d)


CHEEK_AT = 0.186
GILLS = [0.236, 0.237, 0.241, 0.248, 0.259, 0.268, 0.254, 0.206, 0.158]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.015), (0.72, 0.050), (0.89, 0.095), (0.96, 0.145), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.184, 0.185, 0.185, 0.186, CHEEK_AT, 0.185, 0.178, 0.152, 0.122],
                    [(0.38, 0.020), (0.68, 0.066), (0.87, 0.125), (0.955, 0.195), (1.0, 0.640), (0.865, 0.850), (0.48, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 4 and 5 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, at, 0.119, 0.108, 0.096], [(0.40, 0.017), (0.72, 0.056), (0.90, 0.108), (0.96, 0.165), (1.0, 0.7), (0.875, 0.855), (0.50, 0.975)])
    for k in (4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.36, 0.020), (0.67, 0.076), (0.87, 0.165), (0.970, 0.290), (1.0, 0.505), (0.870, 0.775), (0.49, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.02
    end[:, 2] += (0.022, 0.030, 0.030, 0.032, 0.035, 0.036, 0.030, 0.030, 0.022)
    return [
        snout(0.0070, [(0.42, 0.06), (0.74, 0.22), (0.92, 0.46), (0.98, 0.72)]),
        snout(0.036, [(0.40, 0.04), (0.72, 0.13), (0.90, 0.28), (0.97, 0.48)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.345, 0.345, 0.345, 0.346, 0.348, 0.350, 0.346, 0.334, 0.322], BODY_SHAPE),
        section(0.440, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.615, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.768, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.126, h=0.0515, radius=0.0225)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "eye": (418, 136), "jaw": (456, 136), "mouth": (418, 174), "throat": (426, 174), "gills": (434, 174),
          "dorsal_1": (2, 158), "dorsal_2": (152, 158), "anal": (274, 160), "pectoral": (2, 216), "pelvic": (356, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 13           # rays of the dorsal fin
SPLIT = 14                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long, low row of spines that passes without a notch into soft rays, which rise to a point over the tail stalk."""
    spines = [0.018, 0.030, 0.038, 0.042, 0.044, 0.044, 0.043, 0.042, 0.041, 0.040, 0.040, 0.040, 0.041, 0.042, 0.044, 0.046]
    soft = [0.049, 0.053, 0.058, 0.063, 0.069, 0.076, 0.085, 0.095, 0.104, 0.084, 0.062, 0.046, 0.034]
    bases = np.concatenate([np.linspace(0.272, 0.525, SPINES), np.linspace(0.538, 0.694, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 8, 15, 23, 28], [28, 36, 42, 46, 55, 66]))


def anal_rays():
    """Three spines, each longer than the one before, and soft rays that end in a short point."""
    lengths = [0.016, 0.027, 0.036, 0.045, 0.054, 0.064, 0.075, 0.085, 0.083, 0.070, 0.057, 0.046]
    bases = np.concatenate([[0.577, 0.588, 0.599], np.linspace(0.610, 0.690, 9)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 3, 7, 11], [44, 48, 42, 34]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is forked for some two fifths of its length, its lobes pointed.
    spread = np.linspace(-1, 1, 23)
    # The outermost rays end one after the other along the front edge, which makes that edge round.
    share = [0, 0.18, 0.45, 0.66, 0.82, 0.91, 1.0]
    far = np.interp(np.abs(spread), share, [0.930, 0.934, 0.950, 0.974, 1.000, 0.955, 0.896])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.025, 0.066, 0.098, 0.130, 0.122, 0.092])
    caudal = [((0.840 + 0.006 * (1 - abs(t)), SNOUT + AXIS + 0.036 * t), (d, SNOUT + AXIS - 0.002 + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 10):  # long and pointed: the upper rays are the longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.040, 0.066, 0.098, 0.134, 0.172, 0.194, 0.182])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -9, 3]))
        base = np.array([-0.005 * t * t, 0.013 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.098, 0.024), (0.142, 0.018), (0.122, -0.006), (0.100, -0.022), (0.078, -0.032), (0.056, -0.035)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.013, -0.013, 6), pelvic_tips)]
    more = dict(pad=0.006, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 3, 8, SPLIT + 1], pad=0.006, embed=0.018),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 5, 9, 11, SPINES + SOFT - SPLIT - 1], pad=0.006, embed=0.018),
        "anal": Fin(anal, [0, 3, 7, 8, 11], **more),
        "caudal": Fin(caudal, [0, 1, 2, 6, 11, 16, 20, 21, 22], pad=0.005, embed=0.016),
        "pectoral": Fin(pectoral, [0, 1, 5, 9], **more),
        "pelvic": Fin(pelvic, [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0625, SNOUT - 0.014, z(0.281)])
PECTORAL_ALONG = unit([0.24, 0.03, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.024, SNOUT - 0.070, z(0.302)])
PELVIC_ALONG = unit([0.19, -0.22, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.68, 0]), PELVIC_ALONG))

GAPE = 30           # degrees of a wide strike
LIP_HEIGHT = ([0.0, 0.007, 0.036, 0.062, MOUTH_CORNER], [0.0090, 0.0092, 0.0120, 0.0125, 0.0080])     # of the upper lip, along the mouth


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.03, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.03, z(0.39)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)) - 0.004, z(0.082)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.272)), z(0.272)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.577)), z(0.577)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0] + (1, 0)

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 0.5
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.017)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            name = "throat" if i == CORNER_RING - 1 and k > WIDEST else "mouth"
            mesh.add(points, patch(name, 4), inside=(0, SNOUT + 0.08, z(0.035)), island=name)
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    add_lips(body, loft, corner)
    # The lips do not reach up to the tip of the forehead: this closes the snout above them.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, WIDEST)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 3)] + corner + (1, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.91, 0.96, 1) + centre - (0, 0, 0.027)
        chosen = range(POINTS) if index < FIRST_CAUDAL else [0, WIDEST - 1, WIDEST, POINTS - 1]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                # it shows the skin that lies over it
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                     [loft.flat[index][a] - (9, 0), loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - (9, 0)],
                     [(*ring[j], j, index, loft.girth[index][j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 4), (4, 5), (5, 8)):
        caudal.add([ring[a], ring[a] * (-1, 1, 1), ring[b] * (-1, 1, 1), ring[b]], [flat[4] + corner - (2, 0)] * 4,
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip bulges as the upper one does.
    def jaw_ring(d, scale=1.0, bulge=0.0, tongue=0.0060):
        lip, *below = chin_points(d, scale, bulge)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    front = jaw_ring(0.0, 1.0, 0.002, tongue=0.0006)
    front[3, 2] += 0.007        # the chin recedes below the lip
    front[4, 2] += 0.009
    chin = Loft([front, jaw_ring(0.036, 1.0, 0.0030), jaw_ring(MOUTH_CORNER + 0.007, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([ring[[1, 4], 1].mean() for ring in chin.rings[i:i + 2]])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", mirrored=True)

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
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    tip, hinge, flip = loft.rings[0], loft.rings[CORNER_RING], np.array([-1, 1, 1])
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    lip_at = loft.flat[0][WIDEST] + corner + (1, -2)
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [lip_at] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_lips(body, loft, corner):
    """The fleshy upper lip: a roll that runs from the middle of the snout to the corner of the mouth and closes
    the snout in front. It shows the texels of the skin it lies on, so the lip is painted only once."""
    def on_skin(ring, height):
        """Place on the side of the upper jaw at a height above the mouth."""
        side = ring[:WIDEST + 1][::-1]
        high = side[0, 1] + height
        return np.array([np.interp(high, side[:, 1], side[:, 0]), min(high, side[-1, 1]), np.interp(high, side[:, 1], side[:, 2])])

    row, stations = -float(mouth(MOUTH_CORNER)) * DENSITY, []
    for ring, d, out, ahead in ((loft.rings[0], 0.007, 0.0025, 0.0020), (loft.rings[1], 0.036, 0.0042, 0.0010), (loft.rings[2], MOUTH_CORNER, 0.0012, 0.0)):
        high = float(np.interp(d, *LIP_HEIGHT))
        upper, bulge, edge = on_skin(ring, high), on_skin(ring, 0.55 * high), on_skin(ring, 0.0)
        stations.append([(upper, high), (bulge + (out, 0, -ahead), 0.55 * high), (edge + (0.7 * out, -0.0002, -0.7 * ahead), 0.0)])
    tip, high = loft.rings[0], float(LIP_HEIGHT[1][0])
    centre = [(tip[0], tip[0, 1] - tip[WIDEST, 1]), (np.array([0, tip[WIDEST, 1] + 0.55 * high, z(0.0010)]), 0.55 * high), (np.array([0, tip[WIDEST, 1], z(0.0016)]), 0.0)]
    first = loft.flat[0][WIDEST, 0] + 0.6     # the tip itself is not wide enough to show all rows of the lip

    def place(point, height):
        return np.array([max(point[2] * DENSITY, first), row - height * DENSITY]) + corner

    line = [centre, *stations]
    for a, b in zip(line, line[1:]):
        for k in (0, 1):
            quad = [a[k], b[k], b[k + 1], a[k + 1]]
            for side in (1, -1):
                body.add([p * (side, 1, 1) for p, _ in quad], [place(p, h) for p, h in quad], outward=(side * 0.5, 0.2, -0.3), island="skin", mirrored=True)


def enlarge(model):
    """From shares of the length to the size in the game. Only once everything is painted, as the painters think in shares."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # near and far skin share some
        face.points = [tuple(c * LENGTH for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * LENGTH for c in bone.pivot)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 4), (CORNER_RING + 2, 4), (CORNER_RING + 2, 5), (CORNER_RING, 5))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.0035), circle(0.80, 0.0090)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.005, np.arange(4) * 90 + 45)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as they should.

YELLOW = np.array((255, 208, 44), float)
INK = np.array((30, 32, 34), float)
BAR = np.array((74, 82, 46), float)
FLECK = np.array((140, 168, 204), float)
# From the back to the belly, by the share of the girth: olive green, golden, silver, white with a breath of yellow.
SKIN = ([0.00, 0.08, 0.17, 0.26, 0.36, 0.48, 0.62, 0.76, 0.90, 1.00],
        [(88, 98, 42), (98, 110, 46), (128, 138, 62), (176, 184, 104), (226, 230, 176), (244, 248, 230), (248, 252, 246), (250, 252, 240), (254, 250, 218), (254, 248, 208)])
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 0.96, 1.04, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0, 8.0], [0.92, 0.93, 0.95, 0.92, 0.98, 0.92, 1.04, 0.95, 1.08, 1.02, 1.06, 1.03, 1.06, 1.02, 1.0])

# One scale, in texels. They are very small in this species, as its Latin name says.
SCALE = np.array([[0.1, 0.1, -0.6, -0.4], [0.4, 0.6, 0.1, -1.0], [0.4, 0.6, 0.1, -1.0], [0.1, 0.1, -0.6, -0.4]])


def scales(xs, ys):
    """Light and shade -1..1 of the net of scales, and a random number for each scale."""
    rows, columns = SCALE.shape
    row = ys // rows
    along = xs + row % 2 * 2
    return SCALE[ys % rows, along % columns], paintkit.cell_random(along // columns, row, 5)


# The dark blotches along the middle of the flank: place, height, half length, half height, strength.
BLOTCHES = [(0.350, 0.037, 0.0175, 0.018, 0.78), (0.478, 0.040, 0.0270, 0.026, 0.95), (0.655, 0.039, 0.0230, 0.022, 0.95), (0.818, 0.036, 0.0130, 0.026, 0.90)]
# The faint bars above them: place, half width, strength.
BARS = [(0.212, 0.011, 0.70), (0.258, 0.011, 0.80), (0.303, 0.012, 0.85), (0.350, 0.013, 1.00), (0.408, 0.014, 0.85), (0.476, 0.018, 1.00), (0.535, 0.014, 0.80), (0.594, 0.015, 0.90), (0.656, 0.016, 1.00), (0.732, 0.014, 0.60)]


def blotches(d, h):
    dark = np.zeros(np.shape(d))
    rough = 0.42 * (noise(d * 110, h * 110, 24) - 0.5)
    for at, high, along, up, strength in BLOTCHES:
        away = (np.abs((d - at) / along) ** 2.6 + np.abs((h - high) / up) ** 2.6) ** (1 / 2.6)
        dark = np.maximum(dark, strength * step(1.12, 0.84, away + rough))
    return dark


def bars(d, h):
    """Broad on the back, thinner and paler below the middle of the flank."""
    place = d + 0.012 * (noise(h * 30, d * 6, 25) - 0.5)
    dark = np.zeros(np.shape(d))
    for at, reach, strength in BARS:
        dark = np.maximum(dark, strength * step(1.35, 0.60, np.abs(place - at) / reach))
    return dark * np.interp(h, [-0.045, 0.005, 0.045, 0.095], [0.0, 0.42, 0.72, 1.0]) * (0.80 + 0.4 * noise(d * 60, h * 40, 27))


def lateral_line(d, h):
    """Of cichlids in two parts: the front one runs high, the rear one along the middle of the stalk."""
    front = np.abs(h - np.interp(d, [0.265, 0.33, 0.42, 0.50, 0.60, 0.68], [0.108, 0.116, 0.114, 0.104, 0.083, 0.070])) < 0.0011
    rear = np.abs(h - np.interp(d, [0.60, 0.70, 0.84], [0.044, 0.036, 0.034])) < 0.0011
    return front & (d < 0.665) | rear & (d > 0.60)


def flank(d, y, h, k, t, xs, ys):
    """The scaled skin of trunk and nape. `h` is the height on the unrolled skin, `y` the true one."""
    colour = ramp(np.clip(t + 0.05 * (noise(d * 22, t * 5, 1) - 0.5), 0, 1), *SKIN)
    # On the slender stalk the olive back reaches further round.
    colour = mix(colour, ramp(np.clip(t - 0.10, 0, 1), *SKIN), 0.7 * step(0.64, 0.78, d) * step(0.75, 0.5, t))
    # silver with cool violet and warm golden clouds
    cloud = noise(d * 15, t * 5, 2)
    side = step(0.26, 0.42, t) * step(0.90, 0.70, t)
    colour = mix(colour, (206, 214, 244), 0.40 * side * step(0.50, 0.90, cloud))
    colour = mix(colour, (250, 236, 150), 0.40 * side * step(0.48, 0.10, cloud))
    # the breast behind the gill cover is yellow
    colour = mix(colour, YELLOW + (0, 16, 40), 0.62 * step(0.36, 0.24, d + 0.05 * (noise(d * 50, t * 14, 8) - 0.5)) * step(0.66, 0.84, t))
    dark = bars(d, h)
    colour = mix(colour, (236, 214, 92), 0.30 * (1 - dark) * step(0.10, 0.20, t) * step(0.44, 0.24, t))       # gold between the bars
    colour = mix(colour, BAR, 0.62 * dark)
    net, chance = scales(xs, ys)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.75, 0.92], [0.12, 0.17, 0.17, 0.12, 0.07, 0.0])
    colour *= (1 + strength * net + 0.07 * step(0.94, 0.7, t) * (chance - 0.5))[..., None]
    shine = step(0.12, 0.26, t) * step(0.74, 0.50, t) * (net > 0.3) * step(0.45, 1.0, chance)
    colour = mix(colour, (238, 246, 250), 0.42 * shine)
    colour = mix(colour, INK, 0.90 * blotches(d, h))
    colour *= (1 - 0.20 * lateral_line(d, h) * (d > 0.25))[..., None]
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.86, 1.0], [0.88, 0.95, 1.02, 1.04, 1.03, 1.0, 0.96, 0.98])[..., None]
    return colour


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT
    body = flank(d, y, h, k, t, xs, ys)
    end = CAUDAL[0] * np.interp(t, [0.0, 0.25, 0.45, 1.0], [0.62, 0.70, 0.92, 1.0])[..., None]
    colour = mix(body, end, 0.92 * step(0.822, 0.850, d + 0.012 * (noise(d * 90, t * 22, 44) - 0.5)))      # the last scales take on the tone of the fin
    colour *= (1 - 0.18 * step(0.022, 0.0, t) * (d > 0.270) * (d < 0.696))[..., None]     # the foot of the dorsal fin
    # the root of the pectoral fin: yellow, with a dark spot above it
    colour = mix(colour, YELLOW, 0.75 * step(1.1, 0.7, np.hypot((d - 0.284) / 0.013, (y + 0.016) / 0.020)))
    colour = mix(colour, INK, 0.55 * step(1.1, 0.5, np.hypot((d - 0.281) / 0.011, (y - 0.008) / 0.009)))
    colour *= (1 - 0.32 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 7.4))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, t, h, xs, ys, body), colour)
    return colour * np.interp(k, *FACET_EASE)[..., None]


PREOPERCLE = [(0.186, 0.068), (0.191, 0.030), (0.189, -0.010), (0.178, -0.036), (0.154, -0.050), (0.122, -0.056)]
HEAD = ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 0.86, 1.00],
        [(82, 90, 44), (94, 102, 48), (124, 130, 62), (184, 182, 92), (230, 220, 128), (248, 232, 134), (255, 226, 92), (255, 216, 48), (255, 224, 96)])
LIP = np.array((168, 172, 136), float)


def flecks(d, y):
    """Blue-grey spots, small on the cheek and larger on the gill cover: 0..1."""
    result = np.zeros(np.shape(d))
    for size, seed, first, last in ((0.0105, 3, 0.085, 0.196), (0.0125, 9, 0.186, 0.275)):
        row = np.floor(y / size)
        column = np.floor(d / size + 0.5 * (row % 2))
        dx = 0.60 * (paintkit.cell_random(column, row, seed) - 0.5)
        dy = 0.50 * (paintkit.cell_random(column, row, seed + 1) - 0.5)
        big = 0.16 + 0.26 * paintkit.cell_random(column, row, seed + 2)
        away = np.hypot(d / size + 0.5 * (row % 2) - column - 0.5 - dx, (y / size - row - 0.5 - dy) * 1.15)
        result = np.maximum(result, step(big + 0.10, big - 0.06, away) * (d > first) * (d < last) * (paintkit.cell_random(column, row, seed + 3) > 0.35))
    return result


def paint_head(d, y, k, ring, t, h, xs, ys, body):
    head = ramp(np.clip(t + 0.06 * (noise(d * 46, t * 9, 4) - 0.5), 0, 1), *HEAD)
    mottle = noise(d * 60, h * 56, 2)
    head *= (1 + 0.10 * (mottle - 0.5))[..., None]
    above = h - (float(mouth(MOUTH_CORNER)) - SNOUT)
    # The upper jaw has no throat below it: before the corner of the mouth height counts, not the girth.
    roof = np.interp(d, [0.0, 0.035, MOUTH_CORNER, 0.12], [0.040, 0.063, 0.100, 0.130])
    snout = ramp(np.clip(above / roof, 0, 1), [0.0, 0.25, 0.5, 0.75, 1.0], [(222, 214, 138), (196, 192, 112), (156, 160, 88), (108, 116, 58), (84, 92, 46)])
    head = mix(head, snout, np.where(ring < CORNER_RING, 1.0, step(CORNER_RING + 1.0, CORNER_RING, ring) * (above > 0)))
    sides = step(0.96, 0.86, t)     # on the level throat a height says nothing about the place

    # The nape is scaled like the back.
    nape = step(0.150, 0.190, d + 0.02 * (mottle - 0.5)) * step(0.080, 0.100, h + 0.10 * (d - 0.18))
    head = mix(head, body, nape)

    # Cheek and gill cover: relief from soft light and shade, blue-grey flecks over the yellow.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.056, -0.050, -0.036, -0.010, 0.030, 0.068], [0.122, 0.154, 0.178, 0.189, 0.191, 0.186])) & (y < 0.090)
    cheek = ~behind & (d > 0.080) & (y < 0.034)
    head = mix(head, (206, 214, 214), 0.42 * behind * sides * step(0.052, 0.012, np.hypot(d - 0.226, (y - 0.020) * 0.8)))       # silver on the gill cover
    head = mix(head, (232, 226, 158), 0.36 * cheek * step(0.050, 0.010, np.hypot(d - 0.140, (y + 0.004) * 1.2)))
    spots = flecks(d, y) * step(-0.004, -0.014, y - np.interp(d, [0.08, 0.13, 0.17], [0.040, 0.050, 0.078])) * step(0.90, 0.76, t) * (np.hypot(d - EYE["d"], y - EYE["h"]) > 0.030) * (above > 0.012)
    head = mix(head, FLECK, 0.55 * spots)
    head *= (1 - 0.12 * sides * cheek * step(0.014, 0.002, line))[..., None]
    head = mix(head, (104, 98, 48), 0.52 * sides * (line < 0.0017) * step(0.078, 0.050, y))
    head = mix(head, (250, 244, 196), 0.34 * sides * behind * (line > 0.0024) * (line < 0.0060) * step(0.070, 0.04, y))
    # a dark spot on the upper corner of the gill cover, and the dark rim with the light catching it just before
    head = mix(head, INK, 0.66 * step(1.10, 0.70, np.hypot((d - 0.250) / 0.014, (y - 0.056) / 0.013) + 0.4 * (noise(d * 110, y * 110, 26) - 0.5)))
    rim = (k > 2.7) * (k < 7.6) * sides
    head = mix(head, (255, 246, 190), 0.42 * rim * (ring > GILL_RING - 0.085) * (ring < GILL_RING - 0.028))
    head = mix(head, (110, 92, 40), 0.45 * rim * (ring > GILL_RING - 0.028))

    # Blue-grey streaks from the eye towards the lip.
    for points in ([(0.108, 0.038), (0.088, 0.026), (0.066, 0.022), (0.050, 0.021)], [(0.116, 0.026), (0.100, 0.012), (0.088, 0.004)]):
        head = mix(head, FLECK, 0.62 * step(0.0036, 0.0016, paintkit.polyline_distance(d, y, points)[0]))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.98, 1.03, 1.03, 1.0, 0.97, 0.98])[..., None]

    # Fleshy lips, a fold behind them, a nostril on each side. Before the corner of the mouth the texture is
    # straightened: there the height above the mouth is counted on it.
    height = np.interp(d, *LIP_HEIGHT)
    front = (above > -0.002) & (d < MOUTH_CORNER + 0.006)
    end = MOUTH_CORNER + 0.006 - 0.8 * np.maximum(0, above - 0.004)
    lip = front & (above < height) & (d < end)
    fold = (above > -0.002) & ~lip & (above < height + 0.0030) & (d < end + 0.0035)
    head = mix(head, LIP, 0.90 * lip)
    head = mix(head, LIP + np.array([34, 34, 26]), 0.55 * lip * (above > 0.40 * height) * (above < 0.80 * height))
    head = mix(head, (92, 88, 48), 0.60 * fold)
    head = mix(head, (62, 50, 34), 0.85 * step(MOUTH_CORNER + 0.007, MOUTH_CORNER + 0.001, d) * (above > -0.004) * (above < 0.0014))
    # Both lips end together in a rounded lobe just behind the lower jaw.
    lobe = np.hypot((d - MOUTH_CORNER - 0.002) / 0.0120, (y + 0.0275) / 0.0070)
    here = (d > MOUTH_CORNER - 0.0005) & (y < -0.018)
    head = mix(head, LIP + np.array([20, 18, 8]), 0.85 * here * (lobe < 1))
    head = mix(head, (120, 104, 48), 0.50 * here * (lobe >= 1) * (lobe < 1.35))
    return mix(head, (48, 48, 34), 0.80 * (np.hypot(d - 0.071, y - 0.052) < 0.0030))


def paint_jaw(attrs):
    """A greyish lip, a pale side, the yellow of the throat below."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 2.6, 3.0, 4.0], [(226, 222, 188), (240, 232, 178), (250, 220, 92), (255, 212, 52), (255, 222, 90)])
    colour *= (1 + 0.07 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 1.80
    colour = mix(colour, LIP + np.array([16, 16, 12]), 0.85 * lip)
    colour = mix(colour, LIP + np.array([44, 44, 36]), 0.45 * lip * (k > 1.30) * (k < 1.62))
    colour = mix(colour, (150, 128, 62), 0.45 * (k > 1.80) * (k < 2.05) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, (62, 50, 34), 0.55 * (k < 1.12))


def paint_eye(attrs):
    """A large dark pupil in a thin golden ring; the iris dusky above and silvery yellow below; around it the rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.3, 0.9], [(206, 194, 128), (164, 152, 92), (110, 104, 62), (66, 66, 44)])
    colour = np.where((radius < 0.68)[..., None], ramp(b, [-0.6, 0.6], [(255, 236, 150), (238, 204, 98)]), colour)
    colour = np.where((radius < 0.55)[..., None], (14, 16, 24), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(208, 194, 104), (170, 162, 84), (126, 126, 66), (104, 110, 58)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.93) & (radius <= 1.05))[..., None], (60, 58, 36), colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.085)[..., None], (248, 250, 250), colour)


THIN = 0.0014   # half a ray
CAUDAL = np.array(((186, 192, 164), (134, 142, 124), (100, 106, 98)), float)      # tone of the tail fin at its root, in its middle and at its edge


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: olive, golden behind, with pale spines."""
    place = m.cell + m.across
    soft = m.cell >= SPINES - 1
    behind = step(SPINES - 4, SPINES + 6, place)
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(128, 132, 66), (150, 154, 84), (166, 168, 92), (150, 148, 74)])
    colour = mix(colour, ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(140, 142, 66), (172, 170, 78), (212, 196, 76), (232, 204, 72)]), behind)
    # dusky streaks in the membranes
    colour = mix(colour, (104, 112, 66), 0.42 * step(0.25, 0.45, m.across) * step(1.0, 0.8, m.across) * step(0.05, 0.2, m.along) * step(0.85, 0.6, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.14 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (240, 224, 128), THIN, 0.42, first=SPINES), colour)
    colour = np.where(((m.ray < THIN) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(178, 176, 112), (214, 208, 142), (236, 224, 150)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.30, 0.24, 0.16])
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, (92, 94, 52), 0.55 * (limit - m.along < 0.09) * ~soft * (m.ray > THIN))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02))


def paint_anal(m):
    """Yellow with fine rays, a bluish breath at the foot."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(236, 236, 206), (252, 232, 138), (255, 220, 88), (255, 208, 70)])
    colour *= (1 + 0.08 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (212, 170, 66), THIN, 0.45, first=2)
    limit = np.where(m.cell < 3, 1 - 0.26 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.030 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = np.where(((m.ray < THIN) & (m.cell + m.across < 2.4))[..., None], (252, 240, 184), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_pelvic(m):
    """Yellow with a pale front edge, whitish towards the body."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(226, 212, 146), (216, 188, 88), (206, 172, 66), (194, 162, 68)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (170, 138, 58), THIN, 0.45, first=1)
    colour = mix(colour, (232, 226, 190), 0.80 * (m.inside & (m.cell == 0) & (m.across < 0.40)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m):
    """Dusky, darker towards the edge, with an olive yellow breath on the outer rays."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.35, 1.0], CAUDAL)
    colour = mix(colour, (178, 170, 88), 0.50 * step(0.70, 0.95, outer) * step(0.05, 0.3, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 172, 146), THIN, 0.38, branch=2)
    colour = mix(colour, (62, 68, 64), 0.60 * step(0.86, 0.98, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: only a yellowish grey tinge over the flank behind it, with fine rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(250, 216, 96), (240, 228, 156), (236, 234, 186), (230, 230, 192)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 164, 116), THIN, 0.45, branch=2)
    colour = mix(colour, (150, 150, 98), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = (("mouth", (222, 170, 150)), ("throat", (226, 196, 130)), ("gills", (104, 88, 50)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in PLAIN:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = dict(PLAIN)["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    last = int(np.nonzero(skin)[1].max())
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.35 + 0.58 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SPLIT), "dorsal_2": lambda m: paint_dorsal(m, SPLIT, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Distances are shares of the length here as well.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.272
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull in turn, while the soft dorsal, the anal and the tail fin ripple
    # against each other to hold the fish in place.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.3, 50), ("tail", 2.6, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-22 + 24 * sine(phase, 2, l)), s * 14 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.8 * sine(phase, 2, 40), 1.8 * sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.4 * sine(phase, 2, 70), 3.2 * sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.007 * LENGTH * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: three easy tail beats in two seconds. The front half stays calm, the
    # tail does the work; an open-water hunter keeps its pectoral fins nearly still.
    swim = animkit.Clip(1.3, 40)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.5, 50), ("tail", 8.5, 105), ("caudal_fin", 12.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 4 * sine(phase, 2, l)), s * 3 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 4))
    fold_dorsal(swim, 0.010, 0.007)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 5, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (7, sign * 9, sign * 6))
    fold_dorsal(dart, 0.030, 0.028)
    dart.hold("anal_fin", "position", (0, 0.014 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.074 - SNOUT - 0.03 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -14, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 5 + 3 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
