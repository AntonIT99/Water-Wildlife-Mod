"""Livingstone's cichlid (Nimbochromis livingstonii) of Lake Malawi: model, two textures and animations.

    python tools/species/livingstones_cichlid.py            writes the four asset files
    python tools/species/livingstones_cichlid.py --layout   writes textures that show the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the lips to the tips
of the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is the
way behind the tip of the snout, `h` or `y` the height above it. Proportions come from two photographs from the
side, a male in the water and the front half of a blotched fish, and agree with the measurements FishBase gives
(Ref. 55922): head 34 to 37 % of the standard length, head width 41 to 47 % of that, depth 33 to 38 %, 15 to 16
spines and 10 to 11 soft rays in the dorsal fin. The gill cover ends at 30 % of the total length, the dorsal
fin stands from 30 to 73 %, the scales end at 84 %. No picture shows the blotches of the hind part.

One model carries two textures. Females, young and most males are silvery white with the large brown blotches of
a rotting carcass, for which small fish take it as it lies on the bottom. A courting male is steel-blue with the
blotches still showing, and has an orange anal fin and a white and orange hem on the dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "livingstones_cichlid"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
DENSITY = 400       # texels per length of the fish: a texel is half a millimetre of it, a scale 8 texels long
EYE_DENSITY = 560
SNOUT = 0.2 / LENGTH + 0.143    # height of the tip of the snout above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. The forehead is straight, a little hollow
# before the eye, and bends only at the nape.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.027, -0.026, 0.0215),
    (0.040, 0.050, -0.052, 0.0370),
    (0.066, 0.062, -0.065, 0.0440),
    (0.092, 0.077, -0.076, 0.0500),
    (0.120, 0.095, -0.085, 0.0550),
    (0.146, 0.116, -0.094, 0.0595),
    (0.180, 0.137, -0.105, 0.0635),
    (0.220, 0.152, -0.117, 0.0665),
    (0.260, 0.162, -0.126, 0.0685),
    (0.300, 0.169, -0.133, 0.0700),
    (0.350, 0.174, -0.139, 0.0705),
    (0.400, 0.174, -0.143, 0.0700),
    (0.460, 0.168, -0.143, 0.0675),
    (0.510, 0.157, -0.139, 0.0635),
    (0.560, 0.141, -0.131, 0.0580),
    (0.605, 0.119, -0.119, 0.0515),
    (0.645, 0.096, -0.105, 0.0445),
    (0.690, 0.068, -0.088, 0.0360),
    (0.725, 0.052, -0.074, 0.0300),
    (0.760, 0.043, -0.063, 0.0250),
    (0.800, 0.039, -0.057, 0.0185),
    (0.840, 0.040, -0.057, 0.0125),
    (0.875, 0.044, -0.061, 0.0100),
])
MOUTH_CORNER = 0.092
MOUTH_DROP = 0.043                  # how much lower the corner of the mouth lies than its front
JOINTS = (0.560, 0.725, 0.840)      # body | rear | tail | caudal fin
AXIS = -0.0085                      # height of the middle of the tail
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
    """Height of the line where the jaws meet: a very large mouth that slopes steeply down to a corner before the eye."""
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


SWEEP = 0.012       # how far the lips draw back from their middle to their sides, seen from above


def rounded(ring, d):
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.040], [SWEEP, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), float(top(d))
    middle = (0, m - 0.0006, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 3], d)


CHEEK_AT = 0.208
GILLS = [0.284, 0.286, 0.293, 0.302, 0.306, 0.290, 0.240, 0.186]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.43, 0.020), (0.79, 0.070), (0.95, 0.150), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.212, 0.212, 0.210, CHEEK_AT, 0.207, 0.200, 0.178, 0.140],
                    [(0.40, 0.024), (0.74, 0.085), (0.935, 0.180), (1.0, 0.640), (0.865, 0.850), (0.48, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, 0.137, 0.124, 0.107], [(0.42, 0.022), (0.78, 0.078), (0.95, 0.170), (1.0, 0.7), (0.875, 0.855), (0.50, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.40, 0.025), (0.75, 0.110), (0.95, 0.265), (1.0, 0.505), (0.870, 0.775), (0.49, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.02
    end[:, 2] += (0.022, 0.030, 0.030, 0.034, 0.036, 0.030, 0.030, 0.022)
    return [
        snout(0.0035, [(0.46, 0.08), (0.80, 0.30), (0.97, 0.66)]),
        snout(0.040, [(0.44, 0.05), (0.80, 0.18), (0.96, 0.42)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.378, 0.378, 0.378, 0.380, 0.384, 0.379, 0.364, 0.350], BODY_SHAPE),
        section(0.465, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.645, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.775, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.146, h=0.046, radius=0.0275)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "eye": (358, 2), "jaw": (358, 46), "mouth": (406, 2), "throat": (406, 10), "gills": (406, 18),
          "dorsal_1": (2, 172), "dorsal_2": (168, 172), "anal": (300, 178), "pectoral": (404, 132), "pelvic": (414, 196)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 11           # rays of the dorsal fin
SPLIT = 13                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long row of spines of even height that passes without a notch into soft rays, which end in a point over the tail."""
    spines = [0.022, 0.034, 0.043, 0.049, 0.053, 0.055, 0.056, 0.057, 0.057, 0.057, 0.058, 0.058, 0.059, 0.061, 0.064, 0.068]
    soft = [0.074, 0.083, 0.095, 0.110, 0.130, 0.152, 0.158, 0.136, 0.106, 0.080, 0.060]
    bases = np.concatenate([np.linspace(0.298, 0.610, SPINES), np.linspace(0.622, 0.732, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 8, 15, 21, 26], [28, 36, 43, 52, 74, 80]))


ANAL_SPINES = 3


def anal_rays():
    """Three spines, each longer than the one before, and soft rays with a rounded point."""
    lengths = [0.024, 0.040, 0.054, 0.070, 0.086, 0.102, 0.117, 0.128, 0.126, 0.110, 0.088, 0.066]
    bases = np.concatenate([[0.588, 0.601, 0.614], np.linspace(0.627, 0.718, 9)])
    return lean(bases, lengths, np.interp(np.arange(12), [0, 3, 7, 11], [36, 48, 68, 84]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The edge of the tail fin is all but straight, its corners are rounded off.
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.30, 0.60, 0.80, 0.92, 1.0]
    far = np.interp(np.abs(spread), share, [0.990, 0.992, 0.996, 1.000, 0.998, 0.980])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.036, 0.073, 0.098, 0.113, 0.120])
    caudal = [((0.841 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.047 * t), (d, SNOUT + AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 9):  # pointed: the upper rays are the longest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.050, 0.084, 0.122, 0.158, 0.186, 0.200, 0.188])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 4]))
        base = np.array([-0.006 * t * t, 0.013 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.140, 0.026), (0.184, 0.018), (0.160, -0.008), (0.132, -0.026), (0.104, -0.038), (0.076, -0.042)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.013, -0.013, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 3, 8, SPLIT + 1], pad=0.007, embed=0.020),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 4, 7, 8, 10, SPINES + SOFT - SPLIT - 1], pad=0.007, embed=0.020),
        "anal": Fin(anal, [0, 3, 6, 7, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 7, 13, 18, 20], pad=0.006, embed=0.018),
        "pectoral": Fin(pectoral, [0, 1, 5, 8], **more),
        "pelvic": Fin(pelvic, [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0610, SNOUT - 0.046, z(0.320)])
PECTORAL_ALONG = unit([0.28, 0.12, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.023, SNOUT - 0.128, z(0.342)])
PELVIC_ALONG = unit([0.19, -0.11, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.68, 0]), PELVIC_ALONG))

GAPE = 32           # degrees of a wide strike
LIP_HEIGHT = ([0.0, 0.004, 0.040, 0.074, MOUTH_CORNER], [0.0205, 0.0210, 0.0240, 0.0205, 0.0110])     # of the upper lip, along the mouth


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.03, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.02, z(0.41)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)) - 0.004, z(0.096)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.298)), z(0.298)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.588)), z(0.588)))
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
    chin = Loft([front, jaw_ring(0.040, 1.0, 0.0045), jaw_ring(MOUTH_CORNER + 0.007, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.030, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    for ring, d, out, ahead in ((loft.rings[0], 0.004, 0.0045, 0.0030), (loft.rings[1], 0.040, 0.0072, 0.0012), (loft.rings[2], MOUTH_CORNER, 0.0012, 0.0)):
        high = float(np.interp(d, *LIP_HEIGHT))
        upper, bulge, edge = on_skin(ring, high), on_skin(ring, 0.55 * high), on_skin(ring, 0.0)
        stations.append([(upper, high), (bulge + (out, 0, -ahead), 0.55 * high), (edge + (0.7 * out, -0.0002, -0.7 * ahead), 0.0)])
    tip, high = loft.rings[0], float(LIP_HEIGHT[1][0])
    centre = [(tip[0], tip[0, 1] - tip[WIDEST, 1]), (np.array([0, tip[WIDEST, 1] + 0.55 * high, z(0.0)]), 0.55 * high), (np.array([0, tip[WIDEST, 1], z(0.0008)]), 0.0)]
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

# From the back to the belly, by the share of the girth.
SKIN_AT = [0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.80, 0.90, 1.00]
SKIN = {
    "female": [(206, 200, 178), (222, 216, 196), (238, 235, 220), (248, 247, 238), (252, 251, 245), (252, 251, 246), (250, 249, 243), (250, 249, 242), (250, 248, 240)],
    "male": [(172, 194, 204), (180, 204, 214), (176, 206, 222), (160, 194, 226), (146, 180, 220), (138, 168, 210), (120, 142, 176), (104, 120, 146), (108, 120, 138)],
}
BASE = {"female": (184, 174, 150), "male": (92, 118, 226)}      # the root of each scale: dusky, or the violet-blue spot of the male
RIM = {"female": (255, 255, 252), "male": (170, 174, 128)}      # its free edge
BLOTCH = {"female": (82, 64, 44), "male": (46, 62, 82)}

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.018, 0.012, 0.002, -0.008, -0.0085])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.0200, 0.0200, 0.0176, 0.0140, 0.0125])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.85], [0.0195, 0.0195, 0.0185, 0.0162, 0.0145])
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


# The blotches: place, reach along and up, strength; height as on the unrolled flank. Few and large, they run into
# each other in some places and leave crooked white lanes in others.
BLOTCHES = [
    (0.291, 0.186, 0.050, 0.060, 1.00), (0.424, 0.190, 0.048, 0.062, 1.00), (0.560, 0.166, 0.046, 0.050, 1.00), (0.684, 0.090, 0.036, 0.044, 1.00),
    (0.476, 0.082, 0.056, 0.080, 1.00), (0.520, 0.028, 0.050, 0.044, 1.00), (0.322, 0.050, 0.019, 0.058, 0.85), (0.348, 0.082, 0.026, 0.026, 0.75),
    (0.640, 0.020, 0.044, 0.050, 1.00), (0.610, 0.080, 0.022, 0.034, 0.90), (0.730, -0.002, 0.034, 0.026, 0.95), (0.814, -0.004, 0.027, 0.033, 1.00), (0.786, 0.026, 0.018, 0.018, 0.90),
    (0.404, -0.066, 0.058, 0.042, 1.00), (0.446, -0.100, 0.030, 0.026, 0.90), (0.560, -0.080, 0.050, 0.036, 1.00), (0.668, -0.074, 0.030, 0.022, 0.80),
]
# Dark bars that run out from the eye, as (d, height) points with half the width and the strength: down to the corner of
# the mouth, forward over the snout, up to the nape and back to the gill cover.
EYE_BARS = [
    ([(0.132, 0.024), (0.112, 0.002), (0.100, -0.026)], 0.0125, 1.00),
    ([(0.126, 0.064), (0.106, 0.078), (0.098, 0.130)], 0.0085, 1.00),
    ([(0.154, 0.078), (0.166, 0.104), (0.166, 0.190)], 0.0100, 1.00),
    ([(0.172, 0.050), (0.205, 0.052), (0.236, 0.046), (0.274, 0.040)], 0.0095, 0.85),
]


def scale_middle(d, h):
    """The middle of the scale on top at each place."""
    row, column, _, _ = scales(d, h)
    return np.interp(column + 0.5 - 0.5 * (row % 2) - 0.10, _COLUMNS, _AT), np.interp(d, *ROW_ZERO) - row * np.interp(d, *ROW_WIDTH)


def by_scale(pattern, d, h):
    """A pattern whose edges run along the scales, as each scale takes one colour or the other almost as a whole."""
    return 0.55 * pattern(*scale_middle(d, h)) + 0.45 * pattern(d, h)


def blotches(d, h):
    """How strongly the brown shows: large patches of uneven outline, some of them grown together."""
    def pattern(d, h):
        # bends the round patches out of shape
        d, h = d + 0.048 * (noise(d * 19, h * 19, 24) - 0.5), h + 0.052 * (noise(d * 17, h * 17, 29) - 0.5)
        dark = np.zeros(np.shape(d))
        for at, high, along, up, strength in BLOTCHES:
            away = (np.abs((d - at) / along) ** 2.6 + np.abs((h - high) / up) ** 2.6) ** (1 / 2.6)
            dark = np.maximum(dark, strength * step(1.06, 0.88, away))
        return dark
    return by_scale(pattern, d, h)


def head_marks(d, y, high):
    """The dark drawing of the head, the same on both sexes."""
    wobble = noise(d * 70, high * 70, 51) - 0.5
    dark = np.zeros(np.shape(d))
    for points, width, strength in EYE_BARS:
        away, _ = paintkit.polyline_distance(d, high, points)
        dark = np.maximum(dark, strength * step(1.12, 0.82, away / width + 0.5 * wobble))
    # a long blotch on the lower cheek, and one on the upper corner of the gill cover
    for at, low, along, up, rise, strength in ((0.186, -0.074, 0.025, 0.0115, 0.35, 0.95), (0.279, 0.034, 0.016, 0.026, 0.0, 1.0)):
        a, b = d - at, y - low
        dark = np.maximum(dark, strength * step(1.12, 0.80, np.hypot(a / along, (b - rise * a) / up) + 0.4 * wobble))
    return dark


def scaled(form, colour, d, h, t, shown, dark):
    """Large scales as a calm net: a darker root behind the edge of the scale in front, a pale free edge. On the
    male the root is the violet-blue spot of each scale of the flank, and the edge is olive."""
    row, column, root, ahead = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    colour = colour * (1 + 0.07 * (chance - 0.5) * shown)[..., None]
    if form == "female":
        deep = step(0.50, 0.10, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.80, 0.90], [0.20, 0.30, 0.34, 0.30, 0.20, 0.05])
        pale = step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.85], [0.10, 0.20, 0.34, 0.34, 0.14])
        colour = mix(colour, mix(np.broadcast_to(np.array(BASE[form], float), colour.shape), (42, 32, 24), dark), shown * deep * (0.80 + 0.4 * chance))
        return mix(colour, mix(np.broadcast_to(np.array(RIM[form], float), colour.shape), (164, 138, 100), dark), shown * pale * (1 - 0.45 * dark))
    blue = step(0.66, 0.36, root) * np.interp(t, [0.16, 0.30, 0.42, 0.72, 0.86, 0.94], [0.0, 0.22, 0.56, 0.52, 0.22, 0.0]) * step(0.86, 0.70, d)
    colour = mix(colour, BASE[form], shown * blue * (0.75 + 0.5 * chance) * (1 - 0.35 * dark))
    deep = step(0.40, 0.08, root) * np.interp(t, [0.03, 0.12, 0.30, 0.40, 0.8, 0.9], [0.14, 0.24, 0.26, 0.10, 0.20, 0.05])
    colour = mix(colour, (52, 70, 96), shown * deep)
    pale = step(0.42, 0.12, ahead) * step(0.12, 0.30, root) * np.interp(t, [0.03, 0.24, 0.38, 0.65, 0.85], [0.10, 0.18, 0.52, 0.46, 0.12])
    return mix(colour, RIM[form], shown * pale * (1 - 0.30 * dark))


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT
    male = form == "male"

    colour = ramp(t, SKIN_AT, SKIN[form])
    dark = blotches(d, h)
    if male:
        # turquoise lights in clouds, a pale lane along the upper flank; the blotches show through, faintly on the violet flank
        colour = mix(colour, (112, 206, 232), 0.42 * step(0.50, 0.85, noise(d * 26, h * 24, 42)) * step(0.16, 0.30, t) * step(0.92, 0.80, t))
        dark = dark * np.interp(t, [0.0, 0.30, 0.42, 0.65, 0.80, 1.0], [0.86, 0.88, 0.78, 0.78, 0.84, 0.70])
        colour = mix(colour, (76, 88, 108), 0.35 * step(0.74, 0.90, t))
    colour = mix(colour, BLOTCH[form], (0.76 if male else 0.90) * dark)
    if not male:    # the brown is cloudy, not a flat colour
        colour = mix(colour, (124, 100, 70), 0.36 * dark * step(0.35, 0.80, noise(d * 44, h * 44, 61)))
    colour = scaled(form, colour, d, h, t, step(0.96, 0.88, t) * step(0.012, 0.03, t), dark)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.90, 0.96, 1.01, 1.02, 1.01, 0.99, 0.95, 0.95, 0.98])[..., None]
    colour *= (1 + 0.05 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    colour = mix(colour, CAUDAL[form][0], 0.45 * step(0.835, 0.862, d))      # the last scales take on the tone of the fin
    colour *= (1 - 0.14 * step(0.03, 0.0, t) * (d > 0.298) * (d < 0.732))[..., None]     # the foot of the dorsal fin
    # shadow behind the gill cover, the fleshy root of the pectoral fin
    root = step(1.1, 0.7, np.hypot((d - 0.325) / 0.014, (y + 0.046) / 0.026))
    colour = mix(colour, (206, 178, 150) if not male else (124, 146, 172), 0.60 * root)
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, y, k, ring, t, h), colour)


PREOPERCLE = [(0.212, 0.062), (0.217, 0.022), (0.214, -0.030), (0.202, -0.066), (0.178, -0.087), (0.140, -0.094)]
HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
HEAD = {
    "female": [(190, 178, 156), (200, 188, 168), (212, 202, 184), (238, 232, 219), (249, 246, 238), (250, 248, 241), (240, 236, 224), (228, 222, 210)],
    "male": [(186, 206, 218), (186, 210, 224), (170, 208, 228), (156, 214, 242), (150, 212, 248), (124, 186, 226), (72, 104, 140), (64, 84, 112)],
}
LIP = {"female": np.array((186, 176, 158)), "male": np.array((108, 200, 228))}
CHIN = {"female": np.array((172, 160, 142)), "male": np.array((82, 104, 132))}
FOLD = {"female": (92, 76, 58), "male": (34, 56, 84)}
GAP = {"female": (58, 42, 36), "male": (22, 32, 50)}


def paint_head(form, d, y, k, ring, t, h):
    male = form == "male"
    # The texture before the corner of the mouth is straightened; this is the height on the unrolled skin without that.
    high = h + np.where(d < MOUTH_CORNER, mouth(d) - float(mouth(MOUTH_CORNER)), 0)
    head = ramp(t, HEAD_AT, HEAD[form])
    mottle = noise(d * 60, h * 56, 2)
    if male:
        head = mix(head, (92, 214, 238), 0.45 * step(0.45, 0.80, mottle) * step(0.20, 0.40, t))
        head = mix(head, (204, 218, 224), 0.55 * step(0.12, 0.07, d) * step(0.55, 0.30, t))                # the whitish snout
    else:
        head = mix(head, (170, 152, 126), 0.45 * step(0.12, 0.05, d) * step(0.70, 0.30, t))                # the drab snout
        head *= (1 + 0.09 * (mottle - 0.5))[..., None]
    head = mix(head, CHIN[form] + 20, 0.85 * step(0.62, 0.82, t) * step(0.165, 0.095, d))      # the throat takes over the tone of the chin
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.094, -0.087, -0.066, -0.030, 0.022, 0.062], [0.140, 0.178, 0.202, 0.214, 0.217, 0.212])) & (y < 0.080)
    cheek = ~behind & (d > 0.100) & (y < 0.026)
    glow = step(0.060, 0.012, np.hypot(d - 0.165, (y + 0.028) * 1.1))
    head = mix(head, (255, 255, 252) if not male else (132, 224, 252), sides * cheek * 0.60 * glow)
    head *= (1 - sides * cheek * 0.12 * step(0.014, 0.002, line))[..., None]
    shine = behind * sides * step(0.004, 0.012, line) * step(0.054, 0.012, np.hypot(d - 0.250, (y + 0.006) * 0.75))
    head = mix(head, (184, 171, 148) if not male else (84, 110, 246), (0.50 if not male else 0.72) * shine * (0.5 + 0.7 * noise(d * 50, y * 50, 28)))

    # The nape is scaled like the flank.
    nape = step(0.200, 0.235, d) * step(0.088, 0.106, h + 0.10 * (d - 0.22))
    dark = blotches(d, h)
    body = mix(ramp(t, SKIN_AT, SKIN[form]), BLOTCH[form], (0.90 if not male else 0.60) * dark)
    head = mix(head, scaled(form, body, d, h, t, step(0.012, 0.03, t), dark), nape)
    marks = head_marks(d, y, high) * sides
    head = mix(head, BLOTCH[form], (0.88 if not male else 0.82) * marks)

    head = mix(head, FOLD[form], 0.42 * sides * (line < 0.0019) * step(0.070, 0.040, y))
    head = mix(head, RIM["female"] if not male else (156, 224, 248), 0.30 * sides * behind * (line > 0.0028) * (line < 0.0070) * step(0.060, 0.03, y) * (1 - marks))
    # The edge of the gill cover is dark, with the light catching it just before.
    rim = (k > 2.5) * (k < 6.4) * sides
    head = mix(head, (250, 244, 224) if not male else (130, 190, 240), 0.38 * rim * (ring > GILL_RING - 0.085) * (ring < GILL_RING - 0.03) * (1 - 0.8 * marks))
    head = mix(head, FOLD[form], 0.45 * rim * (ring > GILL_RING - 0.028))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.98, 1.02, 1.02, 1.0, 0.96, 0.97])[..., None]

    # Thick lips around a large mouth, a fold behind them, a nostril on each side. Before the corner of the mouth
    # the height above the mouth is counted on the straightened texture.
    above = h - (float(mouth(MOUTH_CORNER)) - SNOUT)
    height = np.interp(d, *LIP_HEIGHT)
    front = (above > -0.002) & (d < MOUTH_CORNER + 0.006)
    end = MOUTH_CORNER + 0.006 - 0.8 * np.maximum(0, above - 0.005)
    lip = front & (above < height) & (d < end)
    fold = (above > -0.002) & ~lip & (above < height + 0.0040) & (d < end + 0.0045)
    head = mix(head, LIP[form], 0.92 * lip)
    head = mix(head, LIP[form] + np.array([30, 28, 26]), 0.55 * lip * (above > 0.40 * height) * (above < 0.78 * height))
    head = mix(head, LIP[form] * 0.70, 0.45 * lip * (above < 0.22 * height))
    head = mix(head, FOLD[form], 0.62 * fold)
    head = mix(head, GAP[form], 0.85 * step(MOUTH_CORNER + 0.007, MOUTH_CORNER + 0.001, d) * (above > -0.004) * (above < 0.0014))
    # Both lips end together in a rounded lobe just behind the lower jaw.
    lobe = np.hypot((d - MOUTH_CORNER - 0.002) / 0.0160, (y + MOUTH_DROP + 0.008) / 0.0110)
    here = (d > MOUTH_CORNER - 0.0005) & (y < 0.007 - MOUTH_DROP)
    head = mix(head, LIP[form] * 0.90, 0.90 * here * (lobe < 1))
    head = mix(head, FOLD[form], 0.55 * here * (lobe >= 1) * (lobe < 1.30))
    return mix(head, FOLD[form], 0.85 * (np.hypot(d - 0.080, high - 0.046) < 0.0036))


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [CHIN[form] + 14, CHIN[form] + 6, CHIN[form] + 14, CHIN[form] + 26])
    colour *= (1 + 0.10 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 2.04
    colour = mix(colour, LIP[form] * (0.90 if form == "female" else 0.62), 0.88 * lip)
    colour = mix(colour, LIP[form] * (1.10 if form == "female" else 0.86), 0.50 * lip * (k > 1.35) * (k < 1.75))
    colour = mix(colour, FOLD[form], 0.50 * (k > 2.04) * (k < 2.30) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, GAP[form], 0.55 * (k < 1.12))


def paint_eye(form, attrs):
    """A large dark pupil in a thin golden ring, on the male an orange one, with a dark iris around it that belongs to the bars."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    male = form == "male"
    colour = ramp(b, [-0.9, 0.0, 0.9], [(104, 84, 56), (74, 58, 42), (48, 38, 30)] if not male else [(66, 62, 62), (46, 44, 50), (32, 34, 44)])
    colour = np.where((radius < 0.68)[..., None], ramp(b, [-0.6, 0.6], [(244, 214, 138), (206, 170, 98)] if not male else [(255, 178, 76), (244, 150, 54)]), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 15, 24), colour)
    # the rim of the socket: skin below, crossed by the bars
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(214, 208, 192), (184, 174, 154), (150, 138, 118), (150, 138, 118)] if not male else [(120, 190, 220), (104, 166, 200), (110, 140, 162), (130, 154, 172)])
    barred = np.zeros(np.shape(a))
    for angle in (225, 150, 75, 8):       # to the mouth, over the snout, to the nape, to the gill cover; the head points to 180
        turn = (np.degrees(np.arctan2(b, a)) - angle + 180) % 360 - 180
        barred = np.maximum(barred, step(26, 16, np.abs(turn)))
    colour = np.where((radius > 1.02)[..., None], mix(rim, BLOTCH[form], 0.86 * barred), colour)
    colour = np.where(((radius > 0.94) & (radius <= 1.05))[..., None], (56, 44, 34) if not male else (28, 36, 50), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.09)[..., None], (248, 248, 244), colour)


THIN = 0.0016   # half a ray, a little more than half a texel
# Tone of the tail fin at its root, in its middle and at its edge, and of its rays.
CAUDAL = {"female": ((196, 184, 152), (214, 208, 180), (222, 220, 200), (240, 236, 214)), "male": ((116, 128, 126), (132, 162, 178), (142, 206, 226), (190, 230, 250))}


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


def rows_of_spots(m, rays, size, start):
    """Spots between the soft rays, side by side in slanting rows: 0..1."""
    out = (m.along * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays)) - start) / size
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * (out + 0.10 * (m.cell % 2)))
    return step(0.45, 0.72, wave) * (out > -0.3) * (0.35 + 0.65 * (np.abs(m.across - 0.5) < 0.36))


def paint_dorsal(form, m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`. An orange-red band below a pale
    edge runs along it. Female: clear and drab, with the saddles of the back reaching into its foot. Male: steel-blue."""
    male = form == "male"
    place = m.cell + m.across
    rays = dorsal_rays()
    soft = m.cell >= SPINES - 1
    if male:
        colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(104, 122, 142), (112, 136, 172), (136, 166, 208), (158, 192, 226)])
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(196, 188, 164), (212, 206, 182), (214, 208, 182), (220, 214, 190)])
    window = step(0.26, 0.46, m.across + 0.10 * m.along) * step(1.02, 0.84, m.across) * step(0.04, 0.16, m.along) * step(0.80, 0.55, m.along)
    colour = mix(colour, (140, 128, 102) if not male else (84, 98, 128), 0.45 * window * ~soft)
    foot = np.interp(place, [0, SPINES - 1, SPINES + SOFT - 1], [0.298, 0.610, 0.732])
    under = np.zeros(np.shape(place))
    for at, _, along, _, _ in BLOTCHES[:4]:
        under = np.maximum(under, step(1.10, 0.75, np.abs(foot - at) / along))
    colour = mix(colour, BLOTCH[form], (0.70 if not male else 0.45) * under * step(0.50, 0.12, m.along + 0.25 * (noise(place * 1.3, m.along * 4, 8) - 0.5)))
    if not male:
        colour = mix(colour, (164, 140, 98), 0.50 * rows_of_spots(m, rays, 0.024, 0.026) * soft)
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (240, 234, 210) if not male else (188, 214, 246), THIN, 0.42, first=SPINES), colour)
    spine = 0.0019
    colour = np.where(((m.ray < spine) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(204, 194, 168), (238, 232, 212), (240, 232, 208)] if not male else [(108, 128, 158), (164, 188, 222), (206, 220, 236)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.28, 0.20, 0.12])
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    border = from_edge(m, rays) - (1 - limit) * 0.060
    fade = np.interp(place, [0, 2, SPINES, SPINES + 6, SPINES + 8], [0.5, 1, 1, 0.9, 0.3])
    colour = mix(colour, (250, 250, 244), (0.60 if not male else 0.88) * (border < np.where(male, 0.0135, 0.0125)) * (m.cell >= 0) * fade)
    colour = mix(colour, (246, 126, 62) if not male else (255, 140, 48), (0.84 if not male else 0.94) * (border < (0.0098 if not male else 0.0070)) * (border > (0.0032 if not male else -1)) * (m.cell >= 0) * fade)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, spine)) & (m.along <= 1.02))


def paint_anal(form, m, p, q):
    """Female: clear and drab with a tinge of orange. Male: glowing orange, dusky at its foot, with a few pale egg spots behind."""
    male = form == "male"
    rays = anal_rays()
    if male:
        colour = ramp(m.along, [0.0, 0.18, 0.50, 1.0], [(112, 92, 98), (168, 92, 62), (238, 116, 44), (252, 132, 40)])
        colour = rays_of(m, colour, (152, 74, 44), THIN, 0.50, first=2)
        for d, y, radius in EGG_SPOTS:
            away = np.hypot(p - d, (q - SNOUT - y) * 1.1)
            colour = mix(colour, (250, 218, 132), 0.70 * step(radius + 0.0012, radius - 0.0030, away))
        colour = mix(colour, (255, 208, 150), 0.60 * (from_edge(m, rays) < 0.005))
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(204, 194, 170), (216, 204, 174), (228, 192, 142), (234, 176, 116)])
        colour = mix(colour, (164, 140, 98), 0.42 * rows_of_spots(m, rays, 0.024, 0.018) * step(3, 5, m.cell + m.across))
        colour = rays_of(m, colour, (242, 236, 214), THIN, 0.42, first=3)
    colour *= (1 + 0.08 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    limit = np.where(m.cell < 3, 1 - 0.26 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.030 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = np.where(((m.ray < 0.0019) & (m.cell + m.across < 2.4))[..., None], (240, 232, 206) if not male else (250, 176, 104), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


# Egg spots of the male's anal fin: d, height above the snout, radius.
EGG_SPOTS = [(0.728, -0.128, 0.0062), (0.756, -0.132, 0.0068), (0.752, -0.112, 0.0052)]


def paint_pelvic(form, m):
    """Drab with dusky membranes, or almost black with a bluish white front edge."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(206, 196, 174), (180, 168, 142), (150, 138, 114), (162, 150, 126)] if not male else [(112, 126, 146), (72, 82, 108), (58, 64, 92), (64, 72, 102)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (216, 208, 184) if not male else (112, 130, 176), THIN, 0.45, first=1)
    colour = mix(colour, (246, 242, 228) if not male else (216, 230, 246), 0.85 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m, d, rays):
    male = form == "male"
    root, middle, edge, ray = CAUDAL[form]
    colour = ramp(m.along, [0.0, 0.18, 0.60, 1.0], [root, mix(np.array(root, float), middle, 0.6), middle, edge])
    if male:    # pale blue rays over a dusky membrane, darker towards the lower corner
        colour = mix(colour, (112, 98, 84), 0.42 * step(0.42, 0.10, m.position) * step(0.95, 0.60, m.along))
    else:       # faint streaks
        colour = mix(colour, (158, 140, 106), 0.45 * rows_of_spots(m, rays, 0.026, 0.030) * step(0.94, 0.75, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.45 if not male else 0.50, branch=0.45 if not male else 2.0)
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(form, m):
    """Clear in life: only a tinge over the flank behind it, with yellowish rays and faint rows of spots."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(222, 206, 166), (232, 220, 176), (236, 226, 188), (238, 232, 204)] if not male else [(116, 136, 160), (126, 150, 184), (142, 166, 200), (160, 184, 212)])
    if not male:
        rows = 0.5 + 0.5 * np.cos(2 * np.pi * (m.along * 6 + 0.25 * m.position))
        colour = mix(colour, (176, 146, 88), 0.40 * step(0.50, 0.85, rows) * step(0.10, 0.2, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (168, 146, 98) if not male else (86, 104, 138), THIN, 0.55, branch=0.45)
    colour = mix(colour, (172, 148, 102) if not male else (88, 108, 142), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = {"female": (("mouth", (206, 146, 130)), ("throat", (206, 178, 154)), ("gills", (116, 92, 68))),
         "male": (("mouth", (176, 126, 132)), ("throat", (96, 118, 146)), ("gills", (30, 46, 74)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(form, skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = dict(PLAIN[form])["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    last = int(np.nonzero(skin)[1].max())
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 40) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.35 + 0.58 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(form, m, 0, SPLIT), "dorsal_2": lambda m: paint_dorsal(form, m, SPLIT, len(whole)),
                "anal": lambda m: paint_anal(form, m, attrs[..., 0], attrs[..., 1]), "pelvic": lambda m: paint_pelvic(form, m),
                "caudal": lambda m: paint_caudal(form, m, attrs[..., 0], parts["caudal"].rays), "pectoral": lambda m: paint_pectoral(form, m)}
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
    reach = JOINTS[0] - 0.298
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Lurking over the bottom, all but still: the pectoral fins scull slowly in turn, while the soft dorsal, the anal and the tail fin ripple
    # against each other to hold the fish in place.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.3, 0), ("rear", 0.7, 50), ("tail", 1.4, 100), ("caudal_fin", 3.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-20 + 14 * sine(phase, 2, l)), s * 9 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.2 * sine(phase, 2, 40), 1.2 * sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -1.6 * sine(phase, 2, 70), 2.0 * sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.003 * LENGTH * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second: two easy tail beats a second. The deep front half stays stiff, the
    # tail does the work, and the pectoral fins keep sculling.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 8.5, 100), ("caudal_fin", 12.5, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 14 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 4))
    fold_dorsal(swim, 0.012, 0.008)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 12, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (7, sign * 9, sign * 6))
    fold_dorsal(dart, 0.042, 0.036)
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
    flop.track("root", "position", lambda phase: (0, (0.077 - SNOUT - 0.03 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
