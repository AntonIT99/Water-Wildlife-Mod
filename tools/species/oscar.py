"""Oscar (Astronotus ocellatus): model, texture and animations. The wild form, not one of the red or white breeds.

    python tools/species/oscar.py            writes the three asset files
    python tools/species/oscar.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the lips to the end of
the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is the way
behind the tip of the snout, `h` or `y` the height above it. The outline is measured on two landed fish lying
flat and one in the water, turned until their axes were level: the body is 36 % of the total length deep, the
gill cover ends at 28 %, the dorsal fin stands from 27 to 72 %, the scales end at 78 %. No picture shows the
fish from above; its width follows those seen half from the front. Fin counts are rounded from the species'
usual ones (D XII-XIV,19-21; A III,15-17).

The soft parts of the dorsal and the anal fin are large round lobes that reach over the round tail fin, so that
the fish seems to end in a single broad fan. Males and females look the same.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "oscar"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.0
DENSITY = 372       # texels per length of the fish: a texel is 0.7 mm of it, a scale of the flank 8 texels long
EYE_DENSITY = 540
SNOUT = 0.2 / LENGTH + 0.157    # height of the tip of the snout above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.018, -0.024, 0.0230),
    (0.028, 0.038, -0.044, 0.0400),
    (0.050, 0.056, -0.057, 0.0480),
    (0.078, 0.079, -0.070, 0.0550),
    (0.112, 0.106, -0.085, 0.0615),
    (0.150, 0.134, -0.101, 0.0670),
    (0.200, 0.164, -0.121, 0.0725),
    (0.250, 0.185, -0.137, 0.0760),
    (0.300, 0.198, -0.148, 0.0780),
    (0.350, 0.205, -0.155, 0.0780),
    (0.400, 0.206, -0.157, 0.0765),
    (0.450, 0.203, -0.156, 0.0740),
    (0.500, 0.195, -0.151, 0.0695),
    (0.530, 0.187, -0.146, 0.0660),
    (0.570, 0.171, -0.133, 0.0605),
    (0.620, 0.140, -0.108, 0.0520),
    (0.660, 0.111, -0.084, 0.0440),
    (0.700, 0.083, -0.064, 0.0360),
    (0.735, 0.070, -0.057, 0.0280),
    (0.775, 0.067, -0.056, 0.0180),
    (0.815, 0.070, -0.059, 0.0130),
])
MOUTH_CORNER = 0.078
JOINTS = (0.530, 0.700, 0.775)      # body | rear | tail | caudal fin
AXIS = 0.005                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.42, 0.028), (0.77, 0.125), (0.955, 0.285), (1.00, 0.505), (0.870, 0.765), (0.50, 0.950)]
REAR_SHAPE = [(0.42, 0.032), (0.77, 0.135), (0.955, 0.295), (1.00, 0.505), (0.845, 0.765), (0.48, 0.950)]
# The slender tail makes do with five facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.95, 0.280), (1.00, 0.505), (0.70, 0.900), (0.70, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the upper jaw it is the lip
STEP = (0.0, 0.0, 0.0, 0.0070, 0.0085, 0.0080, 0.0050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a wide mouth that slopes down to a corner just before the eye."""
    return SNOUT - 0.002 - np.asarray(d) * 0.029 / MOUTH_CORNER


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


CHEEK_AT = 0.186
GILLS = [0.264, 0.265, 0.270, 0.279, 0.284, 0.270, 0.224, 0.170]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.43, 0.018), (0.78, 0.055), (0.95, 0.115), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.190, 0.190, 0.188, CHEEK_AT, 0.185, 0.178, 0.156, 0.122],
                    [(0.41, 0.022), (0.76, 0.075), (0.94, 0.155), (1.0, 0.640), (0.880, 0.850), (0.50, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, 0.112, 0.102, 0.090], [(0.42, 0.020), (0.78, 0.065), (0.95, 0.150), (1.0, 0.7), (0.880, 0.855), (0.50, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.41, 0.026), (0.76, 0.115), (0.95, 0.270), (1.0, 0.505), (0.885, 0.775), (0.51, 0.955)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.04
    end[:, 2] += (0.022, 0.032, 0.032, 0.038, 0.040, 0.032, 0.032, 0.022)
    return [
        snout(0.0035, [(0.48, 0.08), (0.82, 0.30), (0.98, 0.66)]),
        snout(0.034, [(0.46, 0.05), (0.82, 0.17), (0.97, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.360, 0.360, 0.360, 0.362, 0.365, 0.361, 0.349, 0.337], BODY_SHAPE),
        section(0.450, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.615, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.738, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.114, h=0.047, radius=0.0305)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (312, 2), "eye": (410, 2), "jaw": (452, 2), "mouth": (490, 2), "throat": (490, 10), "gills": (490, 18),
          "dorsal_2": (2, 172), "anal": (150, 172), "dorsal_1": (312, 210), "pectoral": (410, 104), "pelvic": (312, 172)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 13, 20           # rays of the dorsal fin
SPLIT = 12                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A row of low spines that passes without a notch into a tall round lobe, which reaches far over the tail fin."""
    spines = [0.024, 0.038, 0.047, 0.053, 0.056, 0.057, 0.057, 0.056, 0.055, 0.054, 0.054, 0.055, 0.057]
    n = np.arange(SOFT)
    soft = np.interp(n, [0, 4, 8, 11, 14, 16, 18, 19], [0.061, 0.088, 0.126, 0.154, 0.174, 0.170, 0.140, 0.104])
    bases = np.concatenate([np.linspace(0.272, 0.505, SPINES), np.linspace(0.518, 0.724, SOFT)])
    angles = np.concatenate([np.interp(np.arange(SPINES), [0, 3, 12], [22, 32, 42]), np.interp(n, [0, 8, 12, 15, 17, 19], [43, 47, 54, 62, 71, 80])])
    return lean(bases, [*spines, *soft], angles)


ANAL_SPINES = 3


def anal_rays():
    """Three short spines and a round lobe, the counterpart of the one on the back."""
    n = np.arange(15)
    soft = np.interp(n, [0, 3, 6, 9, 11, 13, 14], [0.062, 0.096, 0.134, 0.162, 0.164, 0.132, 0.096])
    bases = np.concatenate([[0.498, 0.513, 0.528], np.linspace(0.542, 0.720, 15)])
    angles = np.concatenate([[36, 40, 44], np.interp(n, [0, 6, 9, 11, 14], [46, 51, 58, 66, 80])])
    return lean(bases, [0.022, 0.036, 0.049, *soft], angles, down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is a round fan: its tips lie on an arc about a point in the root of the fin.
    caudal = []
    for t in np.linspace(-1, 1, 19):
        angle, reach = np.radians(74 * t), np.interp(abs(t), [0, 0.35, 0.67, 0.89, 1], [0.201, 0.200, 0.191, 0.175, 0.146])
        caudal.append(((0.777 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.052 * t), (0.799 + reach * np.cos(angle), SNOUT + AXIS - 0.004 + reach * np.sin(angle))))

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 10):  # broad and round
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [0.078, 0.124, 0.160, 0.182, 0.184, 0.150])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-40, -10, 10]))
        base = np.array([-0.006 * t * t, 0.017 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.108, 0.026), (0.205, 0.010), (0.160, -0.012), (0.132, -0.030), (0.102, -0.042), (0.072, -0.046)]     # the first soft ray is drawn out to a point
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.014, -0.014, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    last = SPINES + SOFT - SPLIT - 1
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 3, 8, SPLIT + 1], pad=0.007, embed=0.020),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 6, 11, 14, 16, 18, last], pad=0.007, embed=0.020),
        "anal": Fin(anal, [0, 3, 8, 11, 13, 15, 17], **more),
        "caudal": Fin(caudal, [0, 1, 4, 7, 11, 14, 17, 18], pad=0.006, embed=0.018),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 9], **more),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0655, SNOUT - 0.044, z(0.296)])
PECTORAL_ALONG = unit([0.30, -0.02, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, SNOUT - 0.140, z(0.322)])
PELVIC_ALONG = unit([0.21, -0.36, 0.91])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.68, 0]), PELVIC_ALONG))
ASIDE = 0.0025      # the lobes of dorsal and anal fin pass the tail fin on either side, so that they do not lie in one plane

LIP_HEIGHT = ([0.0, 0.004, 0.034, 0.060, MOUTH_CORNER], [0.0165, 0.0170, 0.0200, 0.0180, 0.0095])     # of the upper lip, along the mouth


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
    model.bone("anal_fin", "rear", (0, float(bot(0.498)), z(0.498)))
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
        caudal.add([ring[a], ring[a] * (-1, 1, 1), ring[b] * (-1, 1, 1), ring[b]], [flat[5] + corner - (4, 0)] * 4,
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip bulges as the upper one does, and it juts out a little.
    def jaw_ring(d, scale=1.0, bulge=0.0, tongue=0.0060):
        lip, *below = chin_points(d, scale, bulge)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    front = jaw_ring(0.0, 1.0, 0.002, tongue=0.0006)
    front[3, 2] += 0.007        # the chin recedes below the lip
    front[4, 2] += 0.009
    chin = Loft([front, jaw_ring(0.034, 1.0, 0.0045), jaw_ring(MOUTH_CORNER + 0.007, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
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
        aside = 0 if name == "caudal" else -ASIDE if name == "anal" else ASIDE
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **{**midline, "origin": (aside, 0, z(0))})
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.016)
    # From afar the blunt snout is closed by four faces across it; below the lip they follow the jaw as add_far shapes it.
    tip, hinge, flip = loft.rings[0], loft.rings[CORNER_RING], np.array([-1, 1, 1])
    front = [tip[k] for k in (0, 2, WIDEST)]
    for k in (WIDEST + 2, POINTS - 1):
        front.append(np.array([tip[WIDEST, 0] * hinge[k, 0] / hinge[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]))
    lip_at = loft.flat[0][WIDEST] + corner + (1, -2)
    for a, b in zip(front, front[1:]):
        model.far["body"].add([a, b, b * flip, a * flip], [lip_at] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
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
    for ring, d, out, ahead in ((loft.rings[0], 0.004, 0.0040, 0.0026), (loft.rings[1], 0.034, 0.0062, 0.0012), (loft.rings[2], MOUTH_CORNER, 0.0012, 0.0)):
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

# From the back to the belly, by the share of the girth: olive-brown, yellowish below.
SKIN_AT = [0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.80, 0.90, 1.00]
SKIN = [(60, 55, 36), (68, 63, 40), (90, 83, 53), (112, 101, 63), (124, 109, 67), (136, 113, 66), (156, 122, 67), (172, 134, 74), (180, 144, 86)]
DARK = (40, 37, 32)         # the bars
RUST = (226, 112, 38)
YELLOW = (218, 164, 74)
RING = (248, 100, 36)       # around the eyespots
SPOT = (20, 19, 22)
FIN = (72, 66, 53)
EDGE = (158, 92, 54)        # the narrow edge of the great fins

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.030, 0.028, 0.018, 0.008, 0.005])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.0186, 0.0184, 0.0165, 0.0138, 0.0128])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.85], [0.0190, 0.0190, 0.0178, 0.0155, 0.0142])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
BULGE = 0.95     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths
# Two lateral lines, as in all cichlids: one follows the back, the other the middle of the tail.
LATERAL_LINES = [([0.29, 0.36, 0.46, 0.56, 0.61], [0.100, 0.116, 0.118, 0.098, 0.080]), ([0.55, 0.66, 0.77], [0.016, 0.010, 0.007])]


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


def scale_middle(d, h):
    """The middle of the scale on top at each place."""
    row, column, _, _ = scales(d, h)
    return np.interp(column + 0.5 - 0.5 * (row % 2) - 0.10, _COLUMNS, _AT), np.interp(d, *ROW_ZERO) - row * np.interp(d, *ROW_WIDTH)


def by_scale(pattern, d, h):
    """A pattern whose edges run along the scales, as each scale takes one colour or the other almost as a whole."""
    return 0.6 * pattern(*scale_middle(d, h)) + 0.4 * pattern(d, h)


# The dark bars: place on the middle of the flank, half width, strength.
BARS = [(0.318, 0.026, 0.80), (0.424, 0.036, 1.00), (0.560, 0.043, 1.00), (0.668, 0.028, 0.90), (0.742, 0.020, 0.85)]


def bars(d, h):
    """How strongly the irregular bars show, 0..1. They bend, break up below and here and there run together."""
    place = d + 0.050 * (noise(d * 9, h * 13, 24) - 0.5) + 0.022 * (noise(d * 34, h * 34, 25) - 0.5) + 0.10 * np.maximum(0, h - 0.08)
    dark = np.zeros(np.shape(d))
    for at, wide, strength in BARS:
        dark = np.maximum(dark, strength * step(1.25, 0.75, np.abs(place - at) / wide))
    link = step(0.66, 0.80, noise(d * 13 + 3, h * 20, 27)) * step(-0.09, -0.03, h) * step(0.16, 0.10, h)
    return np.maximum(dark * np.interp(h, [-0.15, -0.09, 0.0], [0.15, 0.65, 1.0]), 0.75 * link) * step(0.28, 0.31, d)


def rust(d, h):
    """Where the rusty blotches lie, 0..1: low on the flank and the belly, most of them between the bars."""
    patch = noise(d * 15 + 5, h * 17, 31) + 0.32 * (noise(d * 44, h * 44, 32) - 0.5)
    low = np.interp(h, [-0.16, -0.12, -0.02, 0.04, 0.09, 0.12], [0.10, 0.26, 0.24, 0.10, -0.30, -0.80])
    return step(0.55, 0.76, patch + low - 0.34 * bars(d, h) - 0.25 * step(0.66, 0.76, d))


# Eyespots, black in a ring of orange: the great one of the tail and three smaller on the scaly foot of the dorsal
# fin. Place, height, radius of the black, width of the ring.
OCELLI = [(0.789, SNOUT + AXIS + 0.024, 0.0195, 0.0085), (0.500, float(top(0.500)) + 0.011, 0.0080, 0.0025),
          (0.584, float(top(0.584)) + 0.013, 0.0125, 0.0050), (0.668, float(top(0.668)) + 0.019, 0.0115, 0.0045)]


def ocelli(colour, d, y, count=len(OCELLI)):
    """Paints the first `count` eyespots. That of the tail lies across the border between skin and fin, so both show it."""
    for number, (at, high, radius, ring) in enumerate(OCELLI[:count]):
        away = np.hypot(d - at, (y - high) / (1.12 if number == 0 else 0.80)) + (0.0045 if number == 0 else 0.0090) * (noise(d * 90, y * 90, 40 + number) - 0.5)
        colour = np.where((away < radius + ring)[..., None], RING, colour)
        colour = np.where((away < radius)[..., None], SPOT, colour)
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    level, d, y, h = y, d + 0.5, y - SNOUT, h - SNOUT

    colour = ramp(t, SKIN_AT, SKIN)
    # The stalk of the tail is as dark below as the flank, and leads over into the black of the fins.
    colour = mix(colour, ramp(np.clip(t - 0.25, 0, 1), SKIN_AT, SKIN), 0.9 * step(0.50, 0.66, d))
    row, column, root, ahead = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    dark = by_scale(bars, d, h)
    spots = by_scale(rust, d, h) * step(0.29, 0.31, d)
    colour = mix(colour, DARK, 0.88 * dark)
    colour = mix(colour, mix(np.broadcast_to(np.array(RUST, float), colour.shape), YELLOW, step(-0.06, -0.14, h)), 0.80 * spots * (0.75 + 0.25 * chance))
    # Single rusty scales are strewn over the middle of the flank.
    colour = mix(colour, RUST, 0.60 * (chance > 0.90) * step(0.10, 0.04, h) * step(-0.12, -0.05, h) * step(0.34, 0.40, d) * step(0.2, 0.4, root) * (1 - spots))
    # Large scales as a calm net: a dark root behind the edge of the scale in front, a paler free edge.
    shown = step(0.96, 0.88, t) * step(0.012, 0.03, t)
    colour *= (1 + 0.10 * (chance - 0.5) * shown)[..., None]
    net = step(0.46, 0.08, root) * np.interp(t, [0.03, 0.12, 0.60, 0.85, 0.95], [0.14, 0.24, 0.32, 0.20, 0.05])
    colour = mix(colour, (30, 27, 22), shown * net * (0.85 + 0.3 * chance))
    colour = mix(colour, colour * 1.22 + 10, shown * step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * 0.40)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 1.0], [0.82, 0.92, 1.05, 1.08, 1.03, 0.97, 0.93, 0.97])[..., None]
    colour *= (1 + 0.10 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    for line in LATERAL_LINES:
        near = (np.abs(y - np.interp(d, *line)) < 0.0024) & (d > line[0][0]) & (d < line[0][-1])
        colour = mix(colour, (24, 22, 18), 0.45 * near * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.55))
    colour = mix(colour, (80, 72, 51), 0.85 * step(0.745, 0.785, d))   # the last scales take on the tone of the fin's scaly foot
    colour = ocelli(colour, d, level, 1)
    # shadow behind the gill cover, the fleshy root of the pectoral fin
    foot = step(1.1, 0.7, np.hypot((d - 0.300) / 0.017, (y + 0.044) / 0.027))
    colour = mix(colour, (120, 108, 78), 0.60 * foot)
    colour *= (1 - 0.34 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.8) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, t, h), colour)


HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
HEAD = [(62, 57, 37), (70, 65, 42), (90, 84, 55), (110, 101, 66), (122, 109, 69), (150, 121, 72), (178, 134, 70), (186, 147, 86)]
LIP = np.array((134, 116, 78), float)
PREOPERCLE = [(0.192, 0.052), (0.193, 0.010), (0.190, -0.040), (0.180, -0.070), (0.156, -0.086), (0.122, -0.080)]


def paint_head(d, y, k, ring, t, h):
    head = ramp(t, HEAD_AT, HEAD)
    head = mix(head, (80, 73, 47), 0.45 * step(0.085, 0.03, d) * step(0.60, 0.34, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.05, 1.04, 1.0, 0.95, 0.98])[..., None]
    head *= (1 + 0.12 * (noise(d * 40, h * 40, 2) - 0.5))[..., None]
    # Dark clouds on forehead and nape, where the first of the bars begins.
    head = mix(head, DARK, 0.42 * step(0.52, 0.80, noise(d * 17 + 2, y * 15, 33) + 0.25 * (noise(d * 50, y * 50, 34) - 0.5)) * step(0.74, 0.60, t))
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place

    # The nape is scaled like the flank.
    _, _, root, _ = scales(d, h)
    nape = step(0.150, 0.205, d) * step(0.070, 0.095, y) * step(0.012, 0.03, t)
    head = mix(head, (30, 27, 22), 0.30 * nape * step(0.46, 0.08, root))
    cheek_scales = step(0.140, 0.155, d) * step(0.186, 0.176, d) * step(0.045, 0.030, y) * step(-0.070, -0.055, y)
    head = mix(head, (40, 36, 26), 0.17 * cheek_scales * step(0.46, 0.08, root))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.086, -0.070, -0.040, 0.010, 0.052], [0.150, 0.180, 0.190, 0.193, 0.192])) & (y < 0.075)
    cheek = ~behind & (d > 0.080) & (y < 0.040)
    glow = step(0.055, 0.01, np.hypot(d - 0.150, (y + 0.035) * 1.2))
    head *= (1 + sides * cheek * (0.10 * glow - 0.12 * step(0.016, 0.002, line)))[..., None]
    # The upper gill cover has a dark smudge, the lower is rusty with black dots.
    cloud = noise(d * 24, y * 24, 28)
    smudge = np.hypot((d - 0.248) / 0.052, (y - 0.030) / 0.046) + 0.55 * (cloud - 0.5)
    head = mix(head, DARK, 0.70 * behind * sides * step(1.05, 0.55, smudge) * step(0.0, 0.010, line))
    orange = behind * sides * step(0.004, 0.010, line) * step(0.004, -0.018, y + 0.036 * (cloud - 0.5))
    head = mix(head, RUST, 0.74 * orange * (0.55 + 0.6 * cloud))
    low = step(-0.052, -0.080, y) * step(0.10, 0.15, d) * ~behind * sides
    head = mix(head, YELLOW, 0.40 * low)
    for at, high in ((0.207, -0.020), (0.222, -0.034), (0.238, -0.018), (0.212, -0.050), (0.233, -0.054), (0.252, -0.036), (0.218, -0.070), (0.262, -0.014)):
        head = mix(head, (38, 30, 26), 0.80 * (np.hypot(d - at, y - high) < 0.0042))
    head = mix(head, (40, 32, 24), 0.60 * sides * (line < 0.0021) * step(0.056, 0.036, y))
    head = mix(head, RUST, 0.55 * sides * behind * (line > 0.0026) * (line < 0.0070) * step(0.045, 0.02, y))
    # A pale membrane edges the gill cover.
    head = mix(head, (196, 140, 84), 0.45 * (ring > GILL_RING - 0.055) * (k > 3.4) * (k < 6.6))

    # Thick lips around a wide mouth, a fold behind them, a nostril on each side.
    cleft = mouth(np.minimum(d, MOUTH_CORNER)) - SNOUT
    height = np.interp(d, *LIP_HEIGHT)
    front = (y > cleft - 0.004) & (d < MOUTH_CORNER + 0.003)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.0040)
    head = mix(head, LIP, 0.85 * lip)
    head = mix(head, LIP + 16, 0.50 * lip * (y > cleft + 0.35 * height) * (y < cleft + 0.75 * height))
    head = mix(head, (52, 46, 32), 0.60 * fold)
    head = mix(head, (48, 36, 28), 0.85 * step(MOUTH_CORNER + 0.004, MOUTH_CORNER - 0.002, d) * (y > cleft - 0.006) * (y < cleft + 0.0026))
    return mix(head, (34, 31, 24), 0.80 * (np.hypot(d - 0.070, y - 0.044) < 0.0036))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(150, 136, 96), (168, 144, 92), (190, 154, 92), (200, 166, 106)])
    colour *= (1 + 0.09 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 2.04
    colour = mix(colour, LIP + 8, 0.88 * lip)
    colour = mix(colour, LIP + 18, 0.45 * lip * (k > 1.35) * (k < 1.75))
    colour = mix(colour, (70, 58, 38), 0.55 * (k > 2.04) * (k < 2.30) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, (48, 36, 28), 0.60 * (k < 1.12))


def paint_eye(attrs):
    """A black pupil in a thin golden ring; the broad iris around it glows orange-red, duskier above; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 104, 40), (178, 76, 34), (98, 46, 28)])
    colour = np.where((radius > 0.84)[..., None], ramp(b, [-0.9, 0.9], [(142, 72, 40), (72, 46, 34)]), colour)
    colour = np.where((radius < 0.60)[..., None], ramp(b, [-0.6, 0.6], [(255, 208, 92), (240, 172, 66)]), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 12, 16), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(156, 146, 106), (132, 126, 92), (96, 92, 66), (80, 77, 54)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.95) & (radius <= 1.05))[..., None], (44, 38, 28), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.09)[..., None], (246, 246, 240), colour)


THIN = 0.0017   # half a ray, a little more than half a texel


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


def scaly(colour, m, d, y, reach):
    """The foot of the great fins is covered with scales, in the dark tone of the skin beside it."""
    _, _, root, _ = scales(d, y - SNOUT)
    foot = step(reach + 0.12, reach - 0.10, m.along + 0.16 * (noise(d * 40, y * 40, 15) - 0.5))
    colour = mix(colour, (82, 74, 52), 0.85 * foot)
    return mix(colour, (36, 32, 26), 0.50 * foot * step(0.50, 0.10, root)), foot


def paint_dorsal(m, d, y, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: olive-brown with a dark
    streak on each membrane between the spines, blackish and scaly at its foot between the soft rays."""
    place = m.cell + m.across
    rays = dorsal_rays()
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(88, 80, 56), (112, 103, 76), (124, 114, 84)])
    colour = mix(colour, ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(80, 72, 52), FIN, (58, 53, 45), (52, 47, 41)]), step(SPINES - 4, SPINES + 3, place))
    colour *= (1 + 0.12 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    soft = m.cell >= SPINES - 1
    window = step(0.30, 0.48, m.across + 0.10 * m.along) * step(1.02, 0.84, m.across) * step(0.06, 0.20, m.along)
    colour = mix(colour, DARK, 0.62 * window * ~soft)
    colour = np.where(soft[..., None], rays_of(m, colour, (112, 100, 74), THIN, 0.50, first=SPINES), colour)
    covered, _ = scaly(colour, m, d, y, 0.30)
    colour = np.where(soft[..., None], covered, colour)
    spine = 0.0021
    colour = np.where(((m.ray < spine) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(98, 88, 62), (124, 111, 80), (118, 98, 66)]), colour)
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.40, 0.32, 0.20])
    limit = np.where(soft, 1 - 0.022 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, EDGE, 0.75 * soft * (from_edge(m, rays) < 0.0062))
    colour = ocelli(colour, d, y)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, spine)) & (m.along <= 1.02))


def paint_anal(m, d, y):
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(96, 84, 57), (80, 71, 53), (60, 54, 45), (52, 47, 41)])
    colour *= (1 + 0.12 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (116, 100, 72), THIN, 0.50, first=ANAL_SPINES)
    covered, _ = scaly(colour, m, d, y, 0.30)
    spines = m.cell < ANAL_SPINES
    colour = np.where(spines[..., None], colour, covered)
    colour = np.where(((m.ray < 0.0021) & (m.cell + m.across < ANAL_SPINES - 0.6))[..., None], (112, 97, 68), colour)
    limit = np.where(spines, 1 - 0.32 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.022 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = mix(colour, EDGE, 0.75 * ~spines * (from_edge(m, anal_rays()) < 0.0062))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_caudal(m, d, y, rays):
    """Blackish with fine paler rays, scaly at its root, narrowly edged with rust; the eyespot sits on the upper root."""
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(80, 72, 52), FIN, (58, 53, 45), (51, 47, 41)])
    colour *= (1 + 0.12 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (114, 101, 75), THIN, 0.50, branch=0.45)
    colour, _ = scaly(colour, m, d, y, 0.24)
    colour = mix(colour, EDGE, 0.75 * (from_edge(m, rays) < 0.0062))
    limit = 1 - 0.018 * np.sin(np.pi * m.across)
    return ocelli(colour, d, y), m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(90, 78, 53), (62, 56, 43), (48, 43, 36), (42, 38, 33)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (96, 85, 62), THIN, 0.50, first=1)
    colour = mix(colour, (88, 77, 55), 0.60 * (m.inside & (m.cell == 0) & (m.across < 0.40)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Dusky and half clear in life, so it is kept a little paler than the flank behind it, with fine dark rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.7, 1.0], [(120, 108, 78), (108, 99, 74), (100, 93, 72), (92, 85, 66)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (56, 50, 38), THIN, 0.60, branch=0.45)
    colour = mix(colour, (62, 56, 42), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1)))


PLAIN = (("mouth", (178, 120, 98)), ("throat", (170, 142, 92)), ("gills", (58, 40, 32)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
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
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 40) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.35 + 0.58 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, d, y: paint_dorsal(m, d, y, 0, SPLIT), "dorsal_2": lambda m, d, y: paint_dorsal(m, d, y, SPLIT, len(whole)),
                "anal": paint_anal, "caudal": lambda m, d, y: paint_caudal(m, d, y, parts["caudal"].rays),
                "pelvic": lambda m, p, q: paint_pelvic(m), "pectoral": lambda m, p, q: paint_pectoral(m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Distances are shares of the length here as well.

def fold_dorsal(clip, front, rear):
    """Lays the spines down by letting them sink into the back: by `front` at the first, by `rear` at the joint,
    where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.272
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}

    # Hovering, as an oscar does most of the day: slow strokes of the broad pectoral fins in turn, while the three
    # great fins at its end ripple against each other.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.3, 50), ("tail", 3.0, 100), ("caudal_fin", 7.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-24 + 24 * animkit.sine(phase, 2, l)), s * 15 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 40), 2.0 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.5 * animkit.sine(phase, 2, 70), 3.0 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * LENGTH * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.8 unhurried tail beats a second. The deep front half stays stiff, the fan at the end does the work.
    swim = animkit.Clip(1.1, 32)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.0, 50), ("tail", 9.0, 100), ("caudal_fin", 13.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 16 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 4))
    fold_dorsal(swim, 0.012, 0.006)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the spines folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    fold_dorsal(dart, 0.036, 0.028)
    dart.hold("anal_fin", "position", (0, 0.016 * LENGTH, 0))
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
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (5 + 3 * max(0.0, curl(phase))), 0))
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
    check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
