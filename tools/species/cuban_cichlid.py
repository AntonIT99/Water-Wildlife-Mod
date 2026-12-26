"""Cuban cichlid (Nandopsis tetracanthus), the biajaca of Cuba: model, texture and animations.

    python tools/species/cuban_cichlid.py            writes the three asset files
    python tools/species/cuban_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the tip of the lower jaw
to the end of the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is
the way behind the tip of the snout, `h` or `y` the height above it. The outline is measured on the one photograph
that shows the living fish level and from the side: scales end at 80 % of the total length, the body is 41 % of
that standard length deep, the gill cover ends at 36 % of it. The marbling follows two fish seen half from above.
The numbers of fin rays are not taken from a source but from general knowledge of the species; the four spines of the anal
fin gave it its name.

Both sexes wear the same broken black bands on cream, so there is one texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "cuban_cichlid"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
DENSITY = 400       # texels per length of the fish: a texel is half a millimetre of it, a scale 7 texels long
EYE_DENSITY = 560
SNOUT = 0.2 / LENGTH + 0.137    # height of the tip of the snout above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. The forehead rises evenly over the eye and
# rounds off into a high nape; the back falls steeply below the hind part of the dorsal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.022, -0.024, 0.0200),
    (0.038, 0.057, -0.046, 0.0350),
    (0.055, 0.072, -0.055, 0.0425),
    (0.075, 0.088, -0.065, 0.0490),
    (0.100, 0.107, -0.077, 0.0550),
    (0.122, 0.126, -0.085, 0.0590),
    (0.150, 0.147, -0.095, 0.0630),
    (0.190, 0.169, -0.107, 0.0675),
    (0.230, 0.182, -0.117, 0.0705),
    (0.270, 0.189, -0.125, 0.0725),
    (0.310, 0.192, -0.131, 0.0735),
    (0.360, 0.191, -0.135, 0.0735),
    (0.400, 0.188, -0.137, 0.0720),
    (0.440, 0.182, -0.137, 0.0700),
    (0.490, 0.169, -0.134, 0.0660),
    (0.530, 0.154, -0.128, 0.0610),
    (0.570, 0.135, -0.120, 0.0550),
    (0.610, 0.113, -0.109, 0.0480),
    (0.650, 0.090, -0.096, 0.0405),
    (0.690, 0.067, -0.082, 0.0325),
    (0.720, 0.054, -0.074, 0.0270),
    (0.755, 0.047, -0.068, 0.0200),
    (0.800, 0.047, -0.067, 0.0130),
    (0.840, 0.050, -0.070, 0.0100),
])
MOUTH_CORNER = 0.075
MOUTH_DROP = 0.022                  # how much lower the corner of the mouth lies than its front
UPPER_TIP = 0.011                   # the lower jaw reaches out before the upper one
JOINTS = (0.530, 0.690, 0.800)      # body | rear | tail | caudal fin
AXIS = -0.0100                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.41, 0.026), (0.76, 0.118), (0.955, 0.280), (1.00, 0.505), (0.850, 0.765), (0.48, 0.955)]
REAR_SHAPE = [(0.42, 0.032), (0.77, 0.135), (0.955, 0.295), (1.00, 0.505), (0.845, 0.765), (0.48, 0.950)]
# The slender tail makes do with five facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.95, 0.280), (1.00, 0.505), (0.70, 0.870), (0.70, 0.870)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the upper jaw it is the lip
STEP = (0.0, 0.0, 0.0, 0.0065, 0.0080, 0.0075, 0.0045, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a mouth of middling size that slopes down to a corner before the eye."""
    return SNOUT - 0.001 - np.asarray(d) * MOUTH_DROP / MOUTH_CORNER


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


SWEEP = 0.011       # how far the lips draw back from their middle to their sides, seen from above


def rounded(ring, d):
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.038], [SWEEP, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), float(top(d))
    middle = (0, m - 0.0006, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 3], d)


CHEEK_AT = 0.190
GILLS = [0.258, 0.262, 0.272, 0.284, 0.289, 0.272, 0.222, 0.166]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.022), (0.80, 0.066), (0.96, 0.135), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.194, 0.194, 0.192, CHEEK_AT, 0.189, 0.182, 0.160, 0.122],
                    [(0.41, 0.026), (0.75, 0.088), (0.945, 0.175), (1.0, 0.640), (0.865, 0.850), (0.48, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, 0.114, 0.102, 0.088], [(0.43, 0.024), (0.79, 0.078), (0.955, 0.160), (1.0, 0.7), (0.875, 0.855), (0.50, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.41, 0.026), (0.76, 0.112), (0.955, 0.265), (1.0, 0.505), (0.870, 0.775), (0.49, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.02
    end[:, 2] += (0.020, 0.028, 0.028, 0.034, 0.036, 0.028, 0.028, 0.020)
    return [
        snout(UPPER_TIP, [(0.46, 0.08), (0.80, 0.30), (0.97, 0.66)]),
        snout(0.038, [(0.45, 0.05), (0.81, 0.18), (0.96, 0.42)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.360, 0.360, 0.360, 0.362, 0.366, 0.360, 0.345, 0.330], BODY_SHAPE),
        section(0.450, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.610, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.742, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.123, h=0.056, radius=0.0250)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (346, 2), "jaw": (346, 42), "mouth": (392, 2), "throat": (392, 10), "gills": (392, 18),
          "dorsal_1": (2, 176), "dorsal_2": (150, 176), "anal": (290, 176), "pectoral": (400, 116), "pelvic": (408, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 11           # rays of the dorsal fin
SPLIT = 12                      # both parts show the membrane behind this spine, so no slit opens between them
DORSAL_AT, DORSAL_END = 0.268, 0.692
ANAL_AT, ANAL_END = 0.548, 0.688


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long row of spines that grow quickly and then stay level, and soft rays that end in a point over the tail."""
    spines = [0.020, 0.032, 0.042, 0.049, 0.053, 0.055, 0.056, 0.056, 0.056, 0.056, 0.057, 0.058, 0.059, 0.061, 0.064, 0.068]
    soft = [0.077, 0.090, 0.108, 0.132, 0.162, 0.196, 0.160, 0.120, 0.090, 0.068, 0.052]
    bases = np.concatenate([np.linspace(DORSAL_AT, 0.566, SPINES), np.linspace(0.578, DORSAL_END, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 8, 15, 20, 26], [30, 40, 48, 56, 72, 84]))


ANAL_SPINES = 4


def anal_rays():
    """Four strong spines, each longer than the one before, and soft rays that end in a point below the tail."""
    lengths = [0.022, 0.036, 0.048, 0.058, 0.074, 0.096, 0.124, 0.154, 0.148, 0.112, 0.084, 0.064, 0.050]
    bases = np.concatenate([np.linspace(ANAL_AT, 0.590, ANAL_SPINES), np.linspace(0.602, ANAL_END, 9)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 3, 7, 12], [38, 50, 66, 84]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is a rounded fan.
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.25, 0.50, 0.70, 0.85, 0.95, 1.0]
    far = np.interp(np.abs(spread), share, [1.000, 0.998, 0.990, 0.976, 0.956, 0.934, 0.915])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.030, 0.060, 0.083, 0.099, 0.107, 0.109])
    caudal = [((0.802 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.050 * t), (d, SNOUT + AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 9):  # a broad, rounded fan
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.070, 0.102, 0.132, 0.152, 0.160, 0.154, 0.138])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -9, 10]))
        base = np.array([-0.006 * t * t, 0.014 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.112, 0.026), (0.160, 0.016), (0.142, -0.008), (0.120, -0.024), (0.096, -0.036), (0.070, -0.040)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.013, -0.013, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 3, 8, SPLIT + 1], pad=0.007, embed=0.020),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 4, 8, 10, SPINES + SOFT - SPLIT - 1], pad=0.007, embed=0.020),
        "anal": Fin(anal, [0, 3, 7, 9, 12], **more),
        "caudal": Fin(caudal, [0, 2, 7, 13, 18, 20], pad=0.006, embed=0.018),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic, [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0640, SNOUT - 0.040, z(0.304)])
PECTORAL_ALONG = unit([0.32, -0.04, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.024, SNOUT - 0.122, z(0.326)])
PELVIC_ALONG = unit([0.19, -0.13, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.68, 0]), PELVIC_ALONG))

GAPE = 32           # degrees of a wide strike
LIP_HEIGHT = ([0.0, UPPER_TIP, 0.038, 0.058, MOUTH_CORNER], [0.0180, 0.0185, 0.0205, 0.0175, 0.0100])     # of the upper lip, along the mouth


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.03, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.02, z(0.39)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)) - 0.004, z(0.079)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_AT)), z(DORSAL_AT)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_AT)), z(ANAL_AT)))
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
            mesh.add(points, patch(name, 4), inside=(0, SNOUT + 0.08, z(0.030)), island=name)
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    add_lips(body, loft, corner)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.74, 0.95, 1) + centre - (0, 0, 0.027)
        chosen = range(POINTS) if index < FIRST_CAUDAL else [0, 3, 4, 7]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                # it shows the skin that lies over it
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                     [loft.flat[index][a] - (9, 0), loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - (9, 0)],
                     [(*ring[j], j, index, loft.girth[index][j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 3), (3, 4), (4, 7)):
        caudal.add([ring[a], ring[a] * (-1, 1, 1), ring[b] * (-1, 1, 1), ring[b]], [flat[3] + corner - (2, 0)] * 4,
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip bulges as the upper one does.
    def jaw_ring(d, scale=1.0, bulge=0.0, tongue=0.0060):
        lip, *below = chin_points(d, scale, bulge)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    front = jaw_ring(0.0, 1.0, 0.002, tongue=0.0006)
    front[3, 2] += 0.007        # the chin recedes below the lip
    front[4, 2] += 0.009
    chin = Loft([front, jaw_ring(0.036, 1.0, 0.0045), jaw_ring(MOUTH_CORNER + 0.006, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            # the tip that reaches out before the upper jaw shows its lip from above
            inside = [patch("throat", 4)[n] for n in (1, 0, 3, 2)] if i == 0 else patch("mouth", 4)
            jaw.add(points, inside, outward=(0, 1, 0), island="throat" if i == 0 else "mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.028, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    """The thick upper lip: a roll that runs from the middle of the snout to the corner of the mouth and closes
    the snout in front. It shows the texels of the skin it lies on, so the lip is painted only once."""
    def on_skin(ring, height):
        """Place on the side of the upper jaw at a height above the mouth."""
        side = ring[:WIDEST + 1][::-1]
        high = side[0, 1] + height
        return np.array([np.interp(high, side[:, 1], side[:, 0]), min(high, side[-1, 1]), np.interp(high, side[:, 1], side[:, 2])])

    row, stations = -float(mouth(MOUTH_CORNER)) * DENSITY, []
    for ring, d, out, ahead in ((loft.rings[0], UPPER_TIP, 0.0045, 0.0030), (loft.rings[1], 0.038, 0.0066, 0.0012), (loft.rings[2], MOUTH_CORNER, 0.0012, 0.0)):
        high = float(np.interp(d, *LIP_HEIGHT))
        upper, bulge, edge = on_skin(ring, high), on_skin(ring, 0.55 * high), on_skin(ring, 0.0)
        stations.append([(upper, high), (bulge + (out, 0, -ahead), 0.55 * high), (edge + (0.7 * out, -0.0002, -0.7 * ahead), 0.0)])
    tip, high = loft.rings[0], float(LIP_HEIGHT[1][0])
    centre = [(tip[0], tip[0, 1] - tip[WIDEST, 1]), (np.array([0, tip[WIDEST, 1] + 0.55 * high, z(UPPER_TIP - 0.004)]), 0.55 * high), (np.array([0, tip[WIDEST, 1], z(UPPER_TIP - 0.003)]), 0.0)]
    first = loft.flat[0][WIDEST, 0] + 0.6     # the tip itself is not wide enough to show all rows of the lip

    def place(point, height):
        return np.array([max(point[2] * DENSITY, first), row - height * DENSITY]) + corner

    # The snout is rounder than the upper edge of the lip; this closes the gap between them.
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in (tip[0], tip[1], tip[2], stations[0][0][0])], [loft.flat[0][1] + corner + (2, 1)] * 4, outward=(0, 0.2, -1), island="skin", mirrored=True)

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
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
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

# From the back to the belly, by the share of the girth: the pale ground and the black of the marbling.
SKIN_AT = [0.00, 0.12, 0.26, 0.42, 0.58, 0.72, 0.84, 0.92, 1.00]
PALE = [(214, 182, 126), (240, 210, 158), (255, 232, 188), (255, 238, 202), (255, 240, 206), (252, 236, 200), (232, 218, 184), (206, 194, 166), (196, 184, 158)]
BLACK = [(48, 42, 34), (50, 44, 37), (54, 48, 42), (58, 52, 46), (60, 54, 47), (66, 60, 51), (92, 84, 72), (124, 114, 98), (134, 124, 107)]
SNOUT_GREY = np.array((204, 196, 172))
OLIVE = np.array((214, 196, 134))

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.42, 0.56, 0.68, 0.81], [0.024, 0.016, 0.004, -0.008, -0.0100])
ROW_WIDTH = ([0.25, 0.42, 0.56, 0.68, 0.81], [0.0200, 0.0200, 0.0176, 0.0144, 0.0125])
SCALE_LENGTH = ([0.0, 0.30, 0.52, 0.68, 0.81], [0.0190, 0.0190, 0.0180, 0.0160, 0.0140])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
BULGE = 0.95     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths


def scales(d, h):
    """Scales lie like tiles in alternating rows, each covering the root of the next one behind. Returns the
    row and column of the scale on top at each place, how far the place lies behind the edge of the scale in
    front, and how far before the free edge of its own, both as shares of a scale's length."""
    rows = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    shape = np.shape(d)
    root, ahead, row, column = np.full(shape, 9.0), np.full(shape, 9.0), np.zeros(shape), np.zeros(shape)
    for near in (-1, 0, 1):
        r = np.round(rows) + near
        off = rows - r
        behind = along + 0.5 * (r % 2) + BULGE * off ** 2     # behind the round edges of this row
        seen = np.abs(off) < 0.5 + 0.25 / BULGE     # there the edge of the next row takes over
        share = behind - np.floor(behind)
        closer = seen & (share < root)
        row, column = np.where(closer, r, row), np.where(closer, np.floor(behind), column)
        root = np.where(closer, share, root)
        ahead = np.where(seen, np.minimum(ahead, 1 - share), ahead)
    return row, column, root, ahead


def unrolled(d, t):
    """Height on the unrolled flank of the place that lies the share `t` of the way from the back to the belly."""
    ring = section(d, BODY_SHAPE)
    share, height = Loft.share(ring), -(np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]))
    return float(np.interp(t, share, height) - height[WIDEST] + ring[WIDEST, 1] - SNOUT)


# What the black of the flank leaves free: crooked pale lanes, as (d, share of the way round from back to belly, half the width).
LANES = [
    [(0.256, 0.00, 0.014), (0.272, 0.16, 0.017), (0.290, 0.29, 0.014), (0.324, 0.40, 0.016), (0.356, 0.52, 0.020), (0.376, 0.63, 0.013)],
    [(0.352, 0.09, 0.016), (0.368, 0.19, 0.014), (0.366, 0.25, 0.007)],
    [(0.428, 0.08, 0.015), (0.436, 0.18, 0.013), (0.424, 0.27, 0.007), (0.408, 0.34, 0.009)],
    [(0.446, 0.90, 0.012), (0.436, 0.76, 0.017), (0.430, 0.62, 0.016), (0.442, 0.49, 0.013), (0.472, 0.40, 0.013), (0.502, 0.42, 0.015),
     (0.524, 0.52, 0.015), (0.526, 0.66, 0.014), (0.508, 0.80, 0.014)],
    [(0.494, 0.40, 0.013), (0.502, 0.24, 0.011), (0.512, 0.06, 0.019)],
    [(0.590, 0.05, 0.018), (0.578, 0.20, 0.010), (0.584, 0.34, 0.015), (0.580, 0.46, 0.006), (0.572, 0.60, 0.014), (0.560, 0.72, 0.017), (0.548, 0.86, 0.011)],
    [(0.650, 0.05, 0.011), (0.636, 0.22, 0.016), (0.640, 0.40, 0.012), (0.630, 0.52, 0.004)],
    [(0.626, 0.62, 0.008), (0.622, 0.76, 0.015), (0.608, 0.90, 0.010)],
    [(0.706, 0.04, 0.016), (0.690, 0.26, 0.013), (0.692, 0.44, 0.007), (0.684, 0.62, 0.014), (0.668, 0.90, 0.010)],
    [(0.780, 0.10, 0.010), (0.752, 0.16, 0.013), (0.738, 0.40, 0.009), (0.740, 0.66, 0.012), (0.760, 0.90, 0.009)],
    [(0.296, 0.58, 0.010), (0.312, 0.72, 0.014), (0.306, 0.86, 0.012)],
    [(0.374, 0.72, 0.011), (0.384, 0.86, 0.013)],
]
LANES = [[(d, unrolled(d, t), width) for d, t, width in lane] for lane in LANES]
# The black of the head in the same form, but with heights: two bars over the forehead to the eye, broken blotches on the
# nape, and crooked lines over cheek and gill cover that run together here and there.
HEAD_BARS = [
    [(0.106, 0.060, 0.012), (0.086, 0.072, 0.0085), (0.074, 0.094, 0.0095), (0.070, 0.122, 0.0060), (0.069, 0.160, 0.0070)],
    [(0.132, 0.074, 0.011), (0.118, 0.096, 0.0060), (0.109, 0.118, 0.0085), (0.116, 0.150, 0.0050), (0.112, 0.190, 0.0100)],
    [(0.146, 0.215, 0.007), (0.150, 0.172, 0.0110), (0.158, 0.146, 0.0055), (0.152, 0.120, 0.0080), (0.168, 0.096, 0.0095), (0.190, 0.082, 0.0050)],
    [(0.192, 0.260, 0.016), (0.200, 0.180, 0.0190), (0.216, 0.142, 0.0130), (0.240, 0.112, 0.0190), (0.274, 0.090, 0.0230)],
    [(0.146, 0.050, 0.012), (0.170, 0.054, 0.0070), (0.196, 0.042, 0.0105), (0.216, 0.030, 0.0060), (0.242, 0.040, 0.0110), (0.284, 0.036, 0.0130)],
    [(0.122, 0.032, 0.010), (0.136, 0.014, 0.0055), (0.158, 0.008, 0.0080), (0.180, 0.014, 0.0045), (0.200, -0.006, 0.0075), (0.226, -0.012, 0.0050), (0.250, -0.004, 0.0095), (0.284, -0.014, 0.0110)],
    [(0.226, -0.012, 0.005), (0.232, -0.034, 0.0065), (0.254, -0.050, 0.0100), (0.262, -0.070, 0.0060)],
    [(0.106, 0.022, 0.0045), (0.104, 0.002, 0.0060), (0.118, -0.018, 0.0045), (0.142, -0.022, 0.0080), (0.160, -0.034, 0.0045)],
    [(0.178, -0.028, 0.004), (0.192, -0.044, 0.0070), (0.212, -0.062, 0.0045)],
]


def scale_middle(d, h):
    """The middle of the scale on top at each place."""
    row, column, _, _ = scales(d, h)
    return np.interp(column + 0.5 - 0.5 * (row % 2) - 0.10, _COLUMNS, _AT), np.interp(d, *ROW_ZERO) - row * np.interp(d, *ROW_WIDTH)


def by_scale(pattern, d, h):
    """A pattern whose edges run along the scales, as each scale takes one colour or the other almost as a whole."""
    return 0.55 * pattern(*scale_middle(d, h)) + 0.45 * pattern(d, h)


def strokes(lines, d, h, wider=0.0):
    """Bands of changing width along the given lines: 1 inside, 0 outside."""
    shown = np.zeros(np.shape(d))
    for line in lines:
        for (d1, h1, w1), (d2, h2, w2) in zip(line, line[1:]):
            away, where = paintkit.segment_distance(d, h, (d1, h1), (d2, h2))
            shown = np.maximum(shown, step(1.14, 0.86, away / (w1 + (w2 - w1) * where + wider)))
    return shown


def marbling(d, h):
    """How strongly the black shows on the flank, 0..1. The lanes have ragged edges, which follow the scales."""
    def pattern(d, h):
        d, h = d + 0.017 * (noise(d * 48, h * 48, 24) - 0.5), h + 0.017 * (noise(d * 44, h * 44, 29) - 0.5)
        return 1 - strokes(LANES, d, h, 0.0022)
    return by_scale(pattern, d, h)


def head_marks(d, h):
    d, h = d + 0.016 * (noise(d * 62, h * 62, 51) - 0.5), h + 0.016 * (noise(d * 58, h * 58, 53) - 0.5)
    return strokes(HEAD_BARS, d, h, 0.0018) * np.maximum(step(0.10, 0.20, noise(d * 40, h * 40, 57)), step(0.105, 0.120, h))      # broken here and there, but not on the ridge


def specks(x, y, size, share, seed):
    """Small black dots of uneven size, strewn over a grid of cells: 0..1."""
    ix, iy = np.floor(x / size), np.floor(y / size)
    chance = paintkit.cell_random(ix, iy, seed)
    a = x / size - ix - 0.30 - 0.40 * paintkit.cell_random(ix, iy, seed + 1)
    b = y / size - iy - 0.30 - 0.40 * paintkit.cell_random(ix, iy, seed + 2)
    return step(0.34, 0.20, np.hypot(a, b)) * (chance < share)


def flank(d, h, t, shown, dark):
    """Ground and marbling, with the scales as a calm net: a darker root behind the edge of the scale in front, a paler
    free edge. In the pale lanes some scales carry a black dot."""
    row, column, root, ahead = scales(d, h)
    chance, dot = paintkit.cell_random(column, row + 40, 5), paintkit.cell_random(column, row + 40, 9)
    pale, black = ramp(t, SKIN_AT, PALE), ramp(t, SKIN_AT, BLACK)
    colour = mix(pale, black, dark)
    colour = colour * (1 + 0.08 * (chance - 0.5) * shown)[..., None]
    deep = step(0.50, 0.10, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.80, 0.90], [0.16, 0.26, 0.28, 0.26, 0.18, 0.05])
    colour = mix(colour, mix(np.broadcast_to(np.array((176, 138, 88), float), colour.shape), (26, 22, 20), dark), shown * deep * (0.8 + 0.4 * chance))
    light = step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.85], [0.10, 0.18, 0.30, 0.30, 0.12])
    colour = mix(colour, mix(np.broadcast_to(np.array((255, 248, 226), float), colour.shape), (112, 100, 82), dark), shown * light)
    spot = (root > 0.10) & (root < 0.52) & (ahead > 0.40) & (dot < 0.30)
    return mix(colour, (92, 76, 58), 0.62 * spot * shown * (1 - dark) * step(0.90, 0.80, t))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT
    dark = marbling(d, h)
    # the round spot at the root of the tail fin
    dark = np.maximum(dark, step(1.12, 0.85, np.hypot((d - 0.782) / 0.021, (h + 0.004) / 0.027)))
    colour = flank(d, h, t, step(0.96, 0.88, t) * step(0.012, 0.03, t), dark)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.90, 0.96, 1.01, 1.02, 1.01, 0.99, 0.95, 0.95, 0.98])[..., None]
    colour *= (1 + 0.06 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    colour = mix(colour, CAUDAL[0], 0.50 * step(0.803, 0.826, d))      # the last scales take on the tone of the fin
    colour *= (1 - 0.14 * step(0.03, 0.0, t) * (d > DORSAL_AT) * (d < DORSAL_END))[..., None]     # the foot of the dorsal fin
    root = step(1.1, 0.7, np.hypot((d - 0.309) / 0.013, (y + 0.040) / 0.024))       # the fleshy root of the pectoral fin
    colour = mix(colour, (216, 190, 138), 0.60 * root)
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 6.4))[..., None]     # shadow behind the gill cover
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, t, h), colour)


PREOPERCLE = [(0.192, 0.068), (0.198, 0.026), (0.195, -0.026), (0.183, -0.060), (0.158, -0.080), (0.122, -0.085)]
HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
HEAD = [(204, 178, 128), (220, 196, 148), (238, 218, 174), (250, 234, 198), (252, 238, 204), (246, 232, 198), (214, 202, 172), (190, 180, 154)]
LIP, CHIN = np.array((188, 176, 146)), np.array((182, 172, 146))
FOLD, GAP = (78, 66, 50), (52, 40, 34)
INK = (50, 44, 38)


def paint_head(d, y, k, ring, t, h):
    # The texture before the corner of the mouth is straightened; this is the height on the unrolled skin without that.
    high = h + np.where(d < MOUTH_CORNER, mouth(d) - float(mouth(MOUTH_CORNER)), 0)
    head = ramp(t, HEAD_AT, HEAD)
    head = mix(head, SNOUT_GREY, 0.85 * step(0.100, 0.062, d + 0.12 * np.maximum(0, -high)))      # the plain grey snout
    head *= (1 + 0.09 * (noise(d * 60, h * 56, 2) - 0.5))[..., None]
    head = mix(head, CHIN + 12, 0.85 * step(0.62, 0.82, t) * step(0.145, 0.080, d))      # the throat takes over the tone of the chin
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.085, -0.080, -0.060, -0.026, 0.026, 0.068], [0.122, 0.158, 0.183, 0.195, 0.198, 0.192])) & (y < 0.080)
    cheek = ~behind & (d > 0.084) & (y < 0.030)
    head = mix(head, (255, 246, 218), sides * cheek * 0.55 * step(0.056, 0.012, np.hypot(d - 0.146, (y + 0.022) * 1.1)))
    head *= (1 - sides * cheek * 0.13 * step(0.014, 0.002, line))[..., None]
    shine = behind * sides * step(0.004, 0.012, line) * step(0.054, 0.012, np.hypot(d - 0.236, (y + 0.002) * 0.75))
    head = mix(head, (240, 206, 142), 0.42 * shine * (0.5 + 0.7 * noise(d * 50, y * 50, 28)))

    # The nape is scaled like the flank; bars and lines run over it all.
    nape = step(0.176, 0.208, d) * step(0.088, 0.108, h + 0.10 * (d - 0.20))
    marks = np.maximum(head_marks(d, high) * sides, marbling(d, h) * step(0.262, 0.284, d) * step(0.02, 0.05, h))
    head = mix(head, flank(d, h, t, step(0.012, 0.03, t), marks), nape)
    head = mix(head, INK, 0.93 * marks * (1 - nape))
    small = np.maximum(0.7 * specks(d, high, 0.0125, 0.40, 70), specks(d + 0.3 * high, high - 0.2 * d, 0.0190, 0.45, 75)) * step(0.088, 0.104, d) * step(-0.112, -0.090, high) * step(0.070, 0.035, high)
    head = mix(head, INK, 0.66 * small * (1 - nape) * step(0.97, 0.90, t))

    head = mix(head, FOLD, 0.42 * sides * (line < 0.0019) * step(0.070, 0.040, y))
    head = mix(head, (255, 250, 230), 0.30 * sides * behind * (line > 0.0028) * (line < 0.0070) * step(0.060, 0.03, y) * (1 - marks))
    # The edge of the gill cover is dark, with the light catching it just before.
    rim = (k > 2.5) * (k < 6.4) * sides
    head = mix(head, (252, 240, 210), 0.36 * rim * (ring > GILL_RING - 0.085) * (ring < GILL_RING - 0.03) * (1 - 0.85 * marks))
    head = mix(head, FOLD, 0.48 * rim * (ring > GILL_RING - 0.028))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.98, 1.02, 1.02, 1.0, 0.96, 0.97])[..., None]

    # Fleshy lips, a fold behind them, a nostril on each side (cichlids have but one). Before the corner of the mouth
    # the height above the mouth is counted on the straightened texture.
    above = h - (float(mouth(MOUTH_CORNER)) - SNOUT)
    height = np.interp(d, *LIP_HEIGHT)
    front = (above > -0.002) & (d < MOUTH_CORNER + 0.006)
    end = MOUTH_CORNER + 0.005 - 0.8 * np.maximum(0, above - 0.005)
    lip = front & (above < height) & (d < end)
    fold = (above > -0.002) & ~lip & (above < height + 0.0038) & (d < end + 0.0040)
    head = mix(head, LIP, 0.92 * lip)
    head = mix(head, LIP + np.array([28, 26, 22]), 0.55 * lip * (above > 0.40 * height) * (above < 0.78 * height))
    head = mix(head, LIP * 0.70, 0.45 * lip * (above < 0.22 * height))
    head = mix(head, FOLD, 0.55 * fold)
    head = mix(head, GAP, 0.85 * step(MOUTH_CORNER + 0.006, MOUTH_CORNER, d) * (above > -0.004) * (above < 0.0014))
    # Both lips end together in a rounded lobe just behind the lower jaw.
    lobe = np.hypot((d - MOUTH_CORNER - 0.002) / 0.0130, (y + MOUTH_DROP + 0.007) / 0.0095)
    here = (d > MOUTH_CORNER - 0.0005) & (y < 0.006 - MOUTH_DROP)
    head = mix(head, LIP * 0.90, 0.90 * here * (lobe < 1))
    head = mix(head, FOLD, 0.50 * here * (lobe >= 1) * (lobe < 1.32))
    return mix(head, FOLD, 0.85 * (np.hypot(d - 0.064, high - 0.045) < 0.0034))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [CHIN + 14, CHIN + 6, CHIN + 10, CHIN + 14])
    colour *= (1 + 0.10 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 2.04
    colour = mix(colour, LIP * 0.92, 0.88 * lip)
    colour = mix(colour, LIP * 1.12, 0.50 * lip * (k > 1.35) * (k < 1.75))
    colour = mix(colour, FOLD, 0.50 * (k > 2.04) * (k < 2.30) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, GAP, 0.55 * (k < 1.12))


def paint_eye(attrs):
    """A large dark pupil in a thin golden ring and a bronze iris, dusky where the bars of the head reach it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(116, 92, 56), (86, 68, 46), (70, 56, 38)])
    colour = np.where((radius < 0.66)[..., None], ramp(b, [-0.6, 0.6], [(255, 226, 146), (228, 190, 112)]), colour)
    colour = np.where((radius < 0.53)[..., None], (14, 15, 22), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(232, 214, 176), (196, 178, 140), (150, 134, 104), (150, 134, 104)])
    barred = np.zeros(np.shape(a))
    for angle, wide in ((168, 32), (75, 36), (345, 32), (270, 22)):       # to the snout, the forehead, the gill cover, the cheek; the head points to 180
        turn = (np.degrees(np.arctan2(b, a)) - angle + 180) % 360 - 180
        barred = np.maximum(barred, step(wide + 6, wide - 6, np.abs(turn)))
    colour = np.where((radius > 1.02)[..., None], mix(rim, INK, 0.90 * barred), colour)
    colour = np.where(((radius > 0.92) & (radius <= 1.05))[..., None], (46, 40, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.09)[..., None], (248, 248, 244), colour)


THIN = 0.0016   # half a ray, a little more than half a texel
SPINE = 0.0019
CAUDAL = np.array([(186, 166, 108), (204, 186, 124), (216, 200, 142)], float)      # the tail fin at its root, in its middle, at its edge


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def ray_lengths(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays))


def rows_of_spots(m, rays, size, start, seed):
    """Dark spots between the rays, side by side in slanting, uneven rows: 0..1."""
    out = (m.along * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays)) - start) / size
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * (out + 0.10 * (m.cell % 2)))
    missing = paintkit.cell_random(m.cell, np.round(out), seed) < 0.18
    return step(0.42, 0.70, wave) * (out > -0.3) * (np.abs(m.across - 0.5) < 0.36) * ~missing


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`. Olive yellow, blackened at its foot where the
    black of the back runs into it, with slanting dark streaks between the spines and rows of dots on the soft part."""
    place, rays = m.cell + m.across, dorsal_rays()
    soft = m.cell >= SPINES - 1
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(168, 146, 92), (190, 168, 104), (206, 186, 120), (222, 204, 146)])
    streak = step(0.24, 0.44, m.across + 0.12 * m.along) * step(1.02, 0.84, m.across) * step(0.02, 0.12, m.along) * step(0.84, 0.62, m.along)
    colour = mix(colour, (66, 56, 42), 0.80 * streak * ~soft)
    foot = np.interp(place, [0, SPINES - 1, SPINES + SOFT - 1], [DORSAL_AT, 0.566, DORSAL_END])
    under = np.ones(np.shape(place))        # only the pale lanes that reach the back leave the foot free
    for lane in LANES:
        if lane[0][0] < 0.72 and lane[0][1] > unrolled(lane[0][0], 0.10):
            under = np.minimum(under, step(0.75, 1.25, np.abs(foot - lane[0][0]) / lane[0][2]))
    reach = np.interp(place, [0, 6, SPINES, SPINES + SOFT], [0.85, 0.62, 0.42, 0.26])
    colour = mix(colour, (54, 47, 38), 0.90 * under * step(reach, 0.45 * reach, m.along + 0.22 * (noise(place * 1.3, m.along * 4, 8) - 0.5)))
    colour = mix(colour, (72, 60, 44), 0.72 * rows_of_spots(m, rays, 0.020, 0.022, 3) * soft * step(1.0, 0.85, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.10 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (232, 214, 150), THIN, 0.38, first=SPINES), colour)
    colour = np.where(((m.ray < SPINE) & ~soft)[..., None], ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(84, 72, 54), (150, 130, 88), (228, 206, 142), (244, 226, 168)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.30, 0.24, 0.16])
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    border = from_edge(m, rays) - (1 - limit) * 0.058
    colour = mix(colour, (238, 220, 158), 0.55 * (border < 0.0050) * (m.cell >= 0))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, SPINE)) & (m.along <= 1.02))


def paint_anal(m):
    """Dusky with yellowish spines and rays and rows of dark dots."""
    rays = anal_rays()
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [(96, 84, 62), (134, 118, 80), (172, 154, 102), (196, 178, 122)])
    colour = mix(colour, (62, 53, 40), 0.70 * rows_of_spots(m, rays, 0.020, 0.012, 4) * step(1.0, 0.85, m.along))
    colour = rays_of(m, colour, (222, 204, 144), THIN, 0.38, first=ANAL_SPINES)
    colour *= (1 + 0.08 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    spiny = m.cell < ANAL_SPINES
    limit = np.where(spiny, 1 - 0.26 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.030 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = np.where(((m.ray < SPINE) & (m.cell + m.across < ANAL_SPINES - 0.6))[..., None], (240, 224, 172), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_pelvic(m):
    """Smoky, with a pale front edge."""
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(170, 156, 122), (132, 120, 92), (112, 102, 80), (138, 126, 98)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (194, 178, 134), THIN, 0.45, first=1)
    colour = mix(colour, (236, 222, 176), 0.80 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m, rays):
    """Olive yellow with pale rays; dark dots stand in curved rows on its front half."""
    colour = ramp(m.along, [0.0, 0.40, 1.0], CAUDAL)
    colour = mix(colour, (84, 70, 48), 0.66 * rows_of_spots(m, rays, 0.022, 0.030, 5) * step(0.86, 0.45, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (240, 224, 164), THIN, 0.50, branch=0.45)
    colour = mix(colour, (150, 132, 88), 0.40 * step(0.95, 1.0, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m):
    """Clear in life: only a yellowish tinge over the flank behind it."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(212, 190, 132), (220, 200, 144), (222, 204, 152), (226, 210, 164)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 130, 84), THIN, 0.55, branch=0.45)
    colour = mix(colour, (156, 136, 88), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = {"mouth": (204, 150, 130), "throat": (188, 176, 148), "gills": (92, 72, 54)}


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
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = PLAIN["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    last = int(np.nonzero(skin)[1].max())
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 40) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.35 + 0.58 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SPLIT), "dorsal_2": lambda m: paint_dorsal(m, SPLIT, len(whole)), "anal": paint_anal,
                "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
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
    reach = JOINTS[0] - DORSAL_AT
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the broad pectoral fins scull in turn, while the points of dorsal and anal fin and the tail fin
    # ripple against each other to hold the fish in place.
    idle = animkit.Clip(2.6, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.9, 50), ("tail", 1.8, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-18 + 16 * sine(phase, 2, l)), s * 10 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.3 * sine(phase, 2, 40), 1.3 * sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -1.7 * sine(phase, 2, 70), 2.0 * sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.004 * LENGTH * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two tail beats a second. The deep front half stays stiff, the
    # tail does the work, and the pectoral fins keep sculling a little.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.5, 50), ("tail", 9.5, 100), ("caudal_fin", 13.5, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 11 * sine(phase, 2, l)), s * 7 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 4))
    fold_dorsal(swim, 0.012, 0.008)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 16.5, 100), ("caudal_fin", 19.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (7, sign * 9, sign * 6))
    fold_dorsal(dart, 0.040, 0.034)
    dart.hold("anal_fin", "position", (0, 0.018 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.080 - SNOUT - 0.03 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, 16, 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
