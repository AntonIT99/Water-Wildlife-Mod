"""Chanchito or chameleon cichlid (Australoheros facetus): model, texture and animations.

    python tools/species/chanchito.py            writes the three asset files
    python tools/species/chanchito.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the lips to the end of
the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is the way
behind the tip of the snout, `h` or `y` the height above it. The outline is the mean of three fish photographed
from the side and turned until snout and tail were level: the body is 39 % of the total length deep, the gill
cover ends at 28 %, the dorsal fin stands from 29 to 73 %, the scales end at 78 %. The width follows fish seen
half from above. Fin counts are the species' usual ones (D XVI,10; A VI,8).

It wears the dress of everyday life in the water: brassy yellow with six dark bars, two more across the forehead,
a blotch on the middle of the flank and another at the root of the tail, and smoky black fins. Males and females
look the same.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "chanchito"
WIDTH, HEIGHT = 384, 256
LENGTH = 2.24
DENSITY = 300       # texels per length of the fish: a scale of the flank is nearly 6 texels long
EYE_DENSITY = 430
SNOUT = 0.2 / LENGTH + 0.189    # height of the tip of the snout above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.013, -0.015, 0.0180),
    (0.026, 0.041, -0.038, 0.0340),
    (0.050, 0.062, -0.056, 0.0425),
    (0.080, 0.091, -0.082, 0.0510),
    (0.110, 0.116, -0.108, 0.0575),
    (0.150, 0.145, -0.136, 0.0650),
    (0.200, 0.171, -0.161, 0.0725),
    (0.250, 0.187, -0.177, 0.0775),
    (0.300, 0.196, -0.185, 0.0800),
    (0.370, 0.200, -0.189, 0.0800),
    (0.450, 0.195, -0.189, 0.0750),
    (0.530, 0.177, -0.180, 0.0660),
    (0.610, 0.139, -0.146, 0.0530),
    (0.660, 0.108, -0.116, 0.0440),
    (0.690, 0.090, -0.097, 0.0380),
    (0.730, 0.073, -0.078, 0.0290),
    (0.780, 0.066, -0.068, 0.0180),
    (0.825, 0.069, -0.071, 0.0130),
])
MOUTH_CORNER = 0.050
JOINTS = (0.530, 0.690, 0.780)      # body | rear | tail | caudal fin
AXIS = -0.001                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Six facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.46, 0.036), (0.82, 0.155), (1.00, 0.445), (0.85, 0.750), (0.48, 0.950)]
REAR_SHAPE = [(0.46, 0.042), (0.82, 0.170), (1.00, 0.460), (0.84, 0.755), (0.47, 0.945)]
TAIL_SHAPE = [(0.50, 0.060), (0.88, 0.220), (1.00, 0.480), (0.84, 0.780), (0.46, 0.950)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there, and on the upper jaw it is the lip
STEP = (0.0, 0.0, 0.0050, 0.0080, 0.0080, 0.0050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that slopes down a little and ends well before the eye."""
    return SNOUT - 0.002 - np.asarray(d) * 0.014 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0, bulge=0.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the
    mouth: the lip, its lower fold, the side of the chin, the middle of the chin."""
    w, m, b = half_width(d) * scale, float(mouth(d)), float(bot(d))
    return [(w + 0.4 * bulge, m, z(d)), (0.96 * w + bulge, b + 0.52 * (m - b), z(d)), (0.58 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


SWEEP = 0.010       # how far the lips draw back from their middle to their sides, seen from above


def rounded(ring, d):
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.030], [SWEEP, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), float(top(d))
    middle = (0, m - 0.0006, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 3], d)


CHEEK_AT = 0.172
GILLS = [0.250, 0.254, 0.270, 0.281, 0.271, 0.218, 0.168]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.50, 0.035), (0.88, 0.150), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.178, 0.178, 0.175, CHEEK_AT, 0.168, 0.140, 0.108],
                    [(0.45, 0.032), (0.86, 0.155), (1.0, 0.600), (0.88, 0.840), (0.50, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, 0.102, 0.088, 0.074], [(0.46, 0.034), (0.86, 0.150), (1.0, 0.7), (0.88, 0.850), (0.50, 0.970)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.45, 0.034), (0.83, 0.155), (1.0, 0.450), (0.865, 0.755), (0.50, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.04
    end[:, 2] += (0.022, 0.032, 0.038, 0.040, 0.038, 0.032, 0.022)
    return [
        snout(0.0030, [(0.55, 0.10), (0.92, 0.45)]),
        snout(0.024, [(0.52, 0.07), (0.90, 0.28)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([0.360, 0.360, 0.361, 0.364, 0.360, 0.345, 0.335], BODY_SHAPE),
        section(0.450, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.612, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=0.108, h=0.036, radius=0.0320)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (256, 2), "eye": (338, 2), "jaw": (338, 42), "mouth": (366, 42), "throat": (366, 50), "gills": (366, 58),
          "dorsal_2": (2, 144), "anal": (126, 144), "dorsal_1": (2, 206), "pectoral": (256, 112), "pelvic": (256, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 10           # rays of the dorsal fin
SPLIT = 11                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long row of spines that rises slowly and passes without a notch into a pointed lobe above the root of the tail fin."""
    n, m = np.arange(SPINES), np.arange(SOFT)
    spines = np.interp(n, [0, 1, 2, 4, 8, 15], [0.028, 0.044, 0.055, 0.068, 0.079, 0.096])
    soft = [0.104, 0.119, 0.140, 0.168, 0.200, 0.222, 0.166, 0.120, 0.086, 0.062]
    bases = np.concatenate([np.linspace(0.290, 0.612, SPINES), np.linspace(0.628, 0.732, SOFT)])
    angles = np.concatenate([np.interp(n, [0, 3, 15], [20, 32, 48]), np.interp(m, [0, 3, 5, 9], [50, 61, 68, 82])])
    return lean(bases, [*spines, *soft], angles)


ANAL_SPINES = 6


def anal_rays():
    """Six spines, each longer than the one before, and a pointed lobe, the counterpart of the one on the back."""
    spines = [0.026, 0.044, 0.057, 0.068, 0.078, 0.088]
    soft = [0.102, 0.130, 0.168, 0.212, 0.222, 0.160, 0.108, 0.070]
    bases = np.concatenate([np.linspace(0.500, 0.606, ANAL_SPINES), np.linspace(0.624, 0.732, 8)])
    angles = np.concatenate([np.linspace(34, 47, ANAL_SPINES), np.interp(np.arange(8), [0, 3, 4, 7], [49, 60, 64, 84])])
    return lean(bases, [*spines, *soft], angles, down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # The tail fin is a broad fan with a gently rounded edge and rounded corners.
    caudal = []
    for t in np.linspace(-1, 1, 17):
        a = abs(t)
        tip = (np.interp(a, [0, 0.25, 0.5, 0.75, 0.88, 1], [1.004, 1.002, 0.995, 0.980, 0.962, 0.929]),
               SNOUT + AXIS + np.sign(t) * np.interp(a, [0, 0.75, 0.88, 1], [0, 0.113, 0.130, 0.136]))
        caudal.append(((0.782 + 0.008 * (1 - a), SNOUT + AXIS + 0.056 * t), tip))

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [0.082, 0.128, 0.168, 0.194, 0.198, 0.164])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -9, 9]))
        base = np.array([-0.006 * t * t, 0.020 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.120, 0.022), (0.212, 0.004), (0.176, -0.016), (0.142, -0.032), (0.110, -0.042), (0.078, -0.044)]     # the first soft ray is drawn out to a point
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.014, -0.014, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    last = SPINES + SOFT - SPLIT - 1
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 2, 5, SPLIT + 1], pad=0.007, embed=0.020),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 5, 8, 10, 12, last], pad=0.007, embed=0.020),
        "anal": Fin(anal, [0, 2, 6, 9, 10, 11, 13], **more),
        "caudal": Fin(caudal, [0, 1, 3, 6, 10, 13, 15, 16], pad=0.006, embed=0.018),
        "pectoral": Fin(pectoral, [0, 2, 5, 9], **more),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0640, SNOUT - 0.056, z(0.300)])
PECTORAL_ALONG = unit([0.36, -0.06, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, SNOUT - 0.170, z(0.325)])
PELVIC_ALONG = unit([0.20, -0.30, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.68, 0]), PELVIC_ALONG))
ASIDE = 0.0025      # the lobes of dorsal and anal fin pass the tail fin on either side, so that they do not lie in one plane

LIP_HEIGHT = ([0.0, 0.003, 0.024, 0.040, MOUTH_CORNER], [0.0110, 0.0115, 0.0145, 0.0125, 0.0070])     # of the upper lip, along the mouth


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.01, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.01, z(0.39)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)) - 0.003, z(0.054)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.290)), z(0.290)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.500)), z(0.500)))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.014)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            name = "throat" if i == CORNER_RING - 1 and k > WIDEST else "mouth"
            mesh.add(points, patch(name, 4), inside=(0, SNOUT + 0.06, z(0.025)), island=name)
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
        chosen = range(POINTS) if index < FIRST_CAUDAL else [0, 2, 4, 6]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                # it shows the skin that lies over it
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                     [loft.flat[index][a] - (8, 0), loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - (8, 0)],
                     [(*ring[j], j, index, loft.girth[index][j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 4), (4, 6)):
        caudal.add([ring[a], ring[a] * (-1, 1, 1), ring[b] * (-1, 1, 1), ring[b]], patch("gills", 4), outward=(0, 0, 1), island="gills")

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip bulges as the upper one does.
    def jaw_ring(d, scale=1.0, bulge=0.0, tongue=0.0045):
        lip, *below = chin_points(d, scale, bulge)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    front = jaw_ring(0.0, 1.0, 0.0015, tongue=0.0006)
    front[3, 2] += 0.004        # the chin recedes below the lip
    front[4, 2] += 0.005
    chin = Loft([front, jaw_ring(0.024, 1.0, 0.0034), jaw_ring(MOUTH_CORNER + 0.005, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.020, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        aside = 0 if name == "caudal" else -ASIDE if name == "anal" else ASIDE
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, origin=(aside, 0, z(0)), **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.021)
    # From afar the blunt snout is closed by faces across it; below the lip they follow the jaw as add_far shapes it.
    tip, hinge, flip = loft.rings[0], loft.rings[CORNER_RING], np.array([-1, 1, 1])
    front = [tip[k] for k in (0, 1, WIDEST)]
    for k in (WIDEST + 2, POINTS - 1):
        front.append(np.array([tip[WIDEST, 0] * hinge[k, 0] / hinge[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]))
    lip_at = loft.flat[0][WIDEST] + corner + (1, -2)
    for a, b in zip(front, front[1:]):
        model.far["body"].add([a, b, b * flip, a * flip], [lip_at] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_lips(body, loft, corner):
    """The upper lip: a roll that runs from the middle of the snout to the corner of the mouth and closes
    the snout in front. It shows the texels of the skin it lies on, so the lip is painted only once."""
    def on_skin(ring, height):
        """Place on the side of the upper jaw at a height above the mouth."""
        side = ring[:WIDEST + 1][::-1]
        high = side[0, 1] + height
        return np.array([np.interp(high, side[:, 1], side[:, 0]), min(high, side[-1, 1]), np.interp(high, side[:, 1], side[:, 2])])

    row, stations = -float(mouth(MOUTH_CORNER)) * DENSITY, []
    for ring, d, out, ahead in ((loft.rings[0], 0.003, 0.0030, 0.0020), (loft.rings[1], 0.024, 0.0046, 0.0010), (loft.rings[2], MOUTH_CORNER, 0.0010, 0.0)):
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
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))]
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

    foot, dome = circle(SOCKET, -0.0035), circle(0.80, 0.0095)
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

# From the back to the belly, by the share of the girth: dark olive, brass, golden yellow.
SKIN_AT = [0.00, 0.10, 0.22, 0.36, 0.52, 0.68, 0.82, 0.92, 1.00]
SKIN = [(78, 74, 40), (90, 86, 45), (124, 118, 56), (184, 171, 76), (204, 184, 84), (206, 182, 88), (204, 176, 86), (206, 176, 92), (204, 176, 100)]
DARK = (43, 45, 36)         # the bars
BLACK = (24, 25, 24)        # the two blotches
TEAL = (74, 158, 128)       # the glitter of single scales
FIN = (84, 77, 62)
AMBER = (128, 92, 48)
EDGE = (46, 43, 42)

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.012, 0.010, 0.004, -0.001, -0.001])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.85], [0.0232, 0.0230, 0.0205, 0.0165, 0.0150])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.85], [0.0200, 0.0205, 0.0195, 0.0170, 0.0160])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
BULGE = 0.90     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths
# Two lateral lines, as in all cichlids: one follows the back, the other the middle of the tail.
LATERAL_LINES = [([0.29, 0.36, 0.46, 0.55, 0.60], [0.092, 0.112, 0.114, 0.094, 0.076]), ([0.55, 0.66, 0.775], [0.004, 0.000, -0.001])]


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
    return 0.55 * pattern(*scale_middle(d, h)) + 0.45 * pattern(d, h)


# The dark bars: place on the middle of the flank, half width, strength. The first runs down from the nape.
BARS = [(0.232, 0.016, 0.75), (0.318, 0.024, 0.90), (0.408, 0.025, 0.95), (0.496, 0.026, 1.00), (0.580, 0.024, 1.00), (0.652, 0.019, 0.95), (0.712, 0.014, 0.95)]
BLOTCH = (0.500, 0.012)
TAIL_SPOT = (0.768, 0.006)


def bars(d, h):
    """How strongly the bars show, 0..1. They stand upright with uneven edges, are widest on the middle of the
    flank, where their feet almost touch, and fade out on the belly."""
    place = d + 0.018 * (noise(d * 12, h * 15, 24) - 0.5) + 0.010 * (noise(d * 34, h * 34, 25) - 0.5) + 0.10 * np.maximum(0, h - 0.10)
    broad = np.interp(h, [-0.17, -0.10, -0.02, 0.02, 0.07, 0.20], [0.60, 0.84, 1.10, 1.14, 0.96, 0.92])
    dark = np.zeros(np.shape(d))
    for at, wide, strength in BARS:
        dark = np.maximum(dark, strength * step(1.22, 0.78, np.abs(place - at) / (wide * broad)))
    return dark * np.interp(h, [-0.19, -0.145, -0.08, 0.0], [0.05, 0.42, 0.86, 1.0]) * step(0.205, 0.225, d)


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT

    colour = ramp(t, SKIN_AT, SKIN)
    # The stalk of the tail is duskier and leads over into the black of the fins.
    colour = mix(colour, (150, 138, 68), 0.55 * step(0.62, 0.76, d))
    row, column, root, ahead = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    colour = mix(colour, (214, 196, 70), 0.30 * step(0.35, 0.65, noise(d * 13 + 7, h * 13, 21)) * step(0.10, 0.22, t) * step(0.95, 0.8, t))
    dark = by_scale(bars, d, h)
    colour = mix(colour, DARK, 0.88 * dark)
    # The nape and the back are dusky between the bars too.
    colour = mix(colour, (60, 60, 38), 0.42 * step(0.16, 0.04, t))
    # Single scales of the upper flank glitter blue-green, most of them within the bars.
    glitter = (paintkit.cell_random(column, row + 90, 8) > 0.52) * step(0.12, 0.30, t) * step(0.84, 0.62, t) * step(0.30, 0.36, d) * step(0.78, 0.70, d)
    colour = mix(colour, TEAL, glitter * step(0.15, 0.40, root) * step(0.02, 0.14, ahead) * (0.16 + 0.28 * dark))
    # Large scales as a calm net: a dark root behind the edge of the scale in front, a paler free edge.
    shown = step(0.97, 0.89, t) * step(0.012, 0.03, t)
    colour *= (1 + 0.10 * (chance - 0.5) * shown)[..., None]
    net = step(0.46, 0.08, root) * np.interp(t, [0.03, 0.12, 0.60, 0.85, 0.95], [0.12, 0.24, 0.36, 0.26, 0.08])
    colour = mix(colour, (52, 48, 28), shown * net * (0.85 + 0.3 * chance))
    colour = mix(colour, colour * 1.16 + 8, shown * step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * 0.40)
    # The blotches cover scales and bars.
    uneven = 0.55 * (noise(d * 85, h * 85, 41) - 0.5)
    colour = mix(colour, BLACK, 0.90 * step(1.12, 0.86, np.hypot((d - BLOTCH[0]) / 0.024, (h - BLOTCH[1]) / 0.030) + uneven))
    colour = mix(colour, BLACK, 0.90 * step(1.12, 0.86, np.hypot((d - TAIL_SPOT[0]) / 0.018, (h - TAIL_SPOT[1]) / 0.024) + uneven))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 1.0], [0.84, 0.94, 1.04, 1.07, 1.03, 0.98, 0.93, 0.95])[..., None]
    colour *= (1 + 0.08 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    for line in LATERAL_LINES:
        near = (np.abs(h - np.interp(d, *line)) < 0.0026) & (d > line[0][0]) & (d < line[0][-1])
        colour = mix(colour, (36, 34, 22), 0.36 * near * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.55))
    colour = mix(colour, (78, 70, 50), 0.80 * step(0.782, 0.800, d))   # the last scales take on the tone of the fin's root
    # shadow behind the gill cover, the dark fleshy root of the pectoral fin
    foot = step(1.1, 0.7, np.hypot((d - 0.302) / 0.014, (y + 0.056) / 0.028))
    colour = mix(colour, (112, 96, 60), 0.70 * foot)
    colour *= (1 - 0.32 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, t, h), colour)


HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
HEAD = [(94, 90, 44), (104, 100, 50), (136, 128, 62), (166, 152, 74), (188, 168, 80), (206, 180, 84), (216, 186, 92), (212, 184, 104)]
LIP = np.array((150, 136, 80), float)
PREOPERCLE = [(0.178, 0.050), (0.182, 0.010), (0.179, -0.040), (0.166, -0.072), (0.140, -0.088), (0.104, -0.080)]


def paint_head(d, y, k, ring, t, h):
    head = ramp(t, HEAD_AT, HEAD)
    head = mix(head, (120, 112, 58), 0.50 * step(0.075, 0.02, d))     # the duskier snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.05, 1.04, 1.0, 0.95, 0.96])[..., None]
    head *= (1 + 0.10 * (noise(d * 40, h * 40, 2) - 0.5))[..., None]
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place

    # Two dark bands cross the forehead between the eyes, a third the nape.
    wave = 0.010 * (noise(d * 30, h * 30, 33) - 0.5)
    for at, wide, reach, strength in ((0.076, 0.009, 0.30, 0.62), (0.124, 0.011, 0.24, 0.72), (0.178, 0.014, 0.40, 0.75)):
        head = mix(head, DARK, strength * step(1.3, 0.7, np.abs(d + wave - at) / wide) * step(reach, reach - 0.12, t))
    head = mix(head, DARK, 0.75 * by_scale(bars, d, h) * step(0.62, 0.42, t))

    # The nape is scaled like the flank, the cheek more finely.
    _, _, root, _ = scales(d, h)
    nape = step(0.150, 0.205, d) * step(0.070, 0.095, y) * step(0.012, 0.03, t)
    head = mix(head, (46, 42, 26), 0.28 * nape * step(0.46, 0.08, root))
    cheek_scales = step(0.120, 0.135, d) * step(0.176, 0.166, d) * step(0.000, -0.014, y) * step(-0.075, -0.060, y)
    head = mix(head, (84, 74, 36), 0.20 * cheek_scales * step(0.46, 0.08, root))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.088, -0.072, -0.040, 0.010, 0.050], [0.140, 0.166, 0.179, 0.182, 0.178])) & (y < 0.080)
    cheek = ~behind & (d > 0.060) & (y < 0.010)
    glow = step(0.050, 0.01, np.hypot(d - 0.135, (y + 0.040) * 1.2))
    head *= (1 + sides * cheek * (0.08 * glow - 0.12 * step(0.014, 0.002, line)))[..., None]
    # The upper gill cover is dusky and glitters blue-green; a few such flecks lie on the cheek.
    cloud = noise(d * 24, y * 24, 28)
    smudge = np.hypot((d - 0.236) / 0.052, (y - 0.030) / 0.044) + 0.45 * (cloud - 0.5)
    head = mix(head, (64, 66, 44), 0.60 * behind * sides * step(1.05, 0.50, smudge) * step(0.0, 0.010, line))
    fleck = noise(d * 115, y * 115, 29)
    head = mix(head, TEAL, 0.36 * sides * step(0.62, 0.76, fleck) * step(0.125, 0.155, d) * step(-0.080, -0.050, y) * step(0.075, 0.050, y) * step(0.002, 0.008, line))
    head = mix(head, (74, 64, 32), 0.42 * sides * (line < 0.0022) * step(0.054, 0.034, y))
    # A pale membrane edges the gill cover.
    head = mix(head, (214, 190, 104), 0.45 * (ring > GILL_RING - 0.055) * (k > 2.4) * (k < 5.6))

    # Lips around a small mouth, a fold behind them, a nostril on each side.
    cleft = mouth(np.minimum(d, MOUTH_CORNER)) - SNOUT
    height = np.interp(d, *LIP_HEIGHT)
    front = (y > cleft - 0.004) & (d < MOUTH_CORNER + 0.003)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.0044)
    head = mix(head, LIP, 0.85 * lip)
    head = mix(head, LIP + 16, 0.50 * lip * (y > cleft + 0.35 * height) * (y < cleft + 0.75 * height))
    head = mix(head, (78, 70, 38), 0.55 * fold)
    head = mix(head, (56, 44, 30), 0.85 * step(MOUTH_CORNER + 0.004, MOUTH_CORNER - 0.002, d) * (y > cleft - 0.005) * (y < cleft + 0.0030))
    return mix(head, (40, 38, 24), 0.80 * (np.hypot(d - 0.056, y - 0.034) < 0.0042))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(158, 142, 80), (182, 162, 84), (204, 178, 94), (206, 180, 104)])
    colour *= (1 + 0.08 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 2.04
    colour = mix(colour, LIP + 8, 0.88 * lip)
    colour = mix(colour, LIP + 18, 0.45 * lip * (k > 1.35) * (k < 1.75))
    colour = mix(colour, (86, 74, 42), 0.50 * (k > 2.04) * (k < 2.34) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, (56, 44, 30), 0.60 * (k < 1.14))


def paint_eye(attrs):
    """A black pupil in a thin golden ring; the broad iris around it is orange-red, duskier above; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(240, 116, 40), (222, 88, 34), (150, 62, 32)])
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-0.9, 0.9], [(150, 76, 38), (84, 48, 30)]), colour)
    colour = np.where((radius < 0.59)[..., None], ramp(b, [-0.6, 0.6], [(255, 206, 92), (240, 172, 66)]), colour)
    colour = np.where((radius < 0.49)[..., None], (12, 12, 16), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(194, 170, 80), (168, 150, 74), (110, 104, 54), (92, 88, 46)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.95) & (radius <= 1.05))[..., None], (52, 44, 28), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.09)[..., None], (246, 246, 240), colour)


THIN = 0.0019   # half a ray, a little more than half a texel


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def spiny_edge(m, spines, deep, shallow):
    """How far along the rays the membrane reaches: behind each spine it falls away from its tip, which gives
    the saw-toothed edge of the front part, while between soft rays the edge is only a little uneven."""
    notch = np.interp(m.cell, [0, spines - 2], [deep, shallow])
    return np.where(m.cell >= spines - 1, 1 - 0.022 * np.sin(np.pi * np.clip(m.across, 0, 1)), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)


def paint_dorsal(m, d, y, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: olive at its foot, smoky
    towards the edge, with blue-green flecks low on the membranes."""
    soft = m.cell >= SPINES - 1
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(116, 107, 62), (98, 90, 62), FIN, (70, 64, 55)])
    colour = mix(colour, AMBER, 0.24 * soft * step(0.25, 0.60, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 50, m.along * 5, 7) - 0.5))[..., None]
    # The bars of the flank run on into the foot of the fin.
    colour = mix(colour, DARK, 0.55 * bars(d - 0.4 * (y - top(d)), np.full(np.shape(d), 0.12)) * step(0.55, 0.15, m.along))
    fleck = step(0.58, 0.72, noise(d * 105, y * 105, 17)) * step(0.10, 0.25, m.along) * step(0.85, 0.55, m.along)
    colour = mix(colour, TEAL, 0.34 * fleck * step(0.34, 0.45, d) * step(0.84, 0.74, d))
    colour = np.where(soft[..., None], rays_of(m, colour, (140, 122, 78), THIN, 0.45, first=SPINES), colour)
    spine = 0.0023
    colour = np.where(((m.ray < spine) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(128, 116, 68), (150, 135, 86), (134, 118, 82)]), colour)
    colour = mix(colour, EDGE, 0.70 * soft * (from_edge(m, dorsal_rays()) < 0.0068))
    limit = spiny_edge(m, SPINES, 0.44, 0.20)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, spine)) & (m.along <= 1.02))


def paint_anal(m, d, y):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(118, 104, 62), (96, 87, 61), FIN, (68, 62, 55)])
    colour = mix(colour, AMBER, 0.16 * step(0.3, 0.7, m.along) * (m.cell >= ANAL_SPINES))
    colour *= (1 + 0.12 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    fleck = step(0.58, 0.72, noise(d * 105, y * 105, 18)) * step(0.10, 0.25, m.along) * step(0.85, 0.55, m.along)
    colour = mix(colour, TEAL, 0.32 * fleck * step(0.80, 0.72, d))
    colour = rays_of(m, colour, (138, 120, 78), THIN, 0.45, first=ANAL_SPINES)
    spine = (m.ray < 0.0023) & (m.cell + m.across < ANAL_SPINES - 0.6)
    colour = np.where(spine[..., None], (144, 127, 82), colour)
    colour = mix(colour, EDGE, 0.70 * (m.cell >= ANAL_SPINES) * (from_edge(m, anal_rays()) < 0.0068))
    return colour, m.inside & (m.along <= spiny_edge(m, ANAL_SPINES, 0.36, 0.22)) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_caudal(m, d, y, rays):
    """Smoky with an amber glow in its middle, fine paler rays and a black edge; the scaly root is as olive as the last scales."""
    colour = ramp(m.along, [0.0, 0.22, 0.75, 1.0], [(98, 88, 58), (90, 80, 58), (84, 74, 57), (70, 63, 53)])
    colour = mix(colour, AMBER, 0.34 * step(0.10, 0.35, m.along) * step(0.95, 0.60, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (148, 124, 74), THIN, 0.45, branch=0.45)
    colour = mix(colour, EDGE, 0.70 * (from_edge(m, rays) < 0.0080))
    # the blotch at the root of the tail reaches onto the fin
    colour = mix(colour, BLACK, 0.85 * step(1.12, 0.86, np.hypot((d - TAIL_SPOT[0]) / 0.018, (y - SNOUT - TAIL_SPOT[1]) / 0.024)))
    limit = 1 - 0.018 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.85, 1.0], [(116, 100, 60), (76, 70, 56), (58, 55, 50), (48, 46, 44)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 102, 76), THIN, 0.45, first=1)
    colour = mix(colour, (70, 92, 98), 0.60 * (m.inside & (m.cell == 0) & (m.across < 0.40)))      # a bluish front edge
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Clear and yellowish in life, so it is kept in the tone of the flank behind it, with fine darker rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.7, 1.0], [(152, 132, 70), (166, 148, 72), (168, 152, 78), (158, 144, 78)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (108, 96, 48), THIN, 0.60, branch=0.45)
    colour = mix(colour, (104, 92, 50), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.04 * (1 - np.abs(2 * m.across - 1)))


PLAIN = (("mouth", (178, 122, 100)), ("throat", (190, 164, 88)), ("gills", (66, 46, 32)))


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
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 30) & (ys < 120) & ~skin)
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
    reach = JOINTS[0] - 0.290
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}

    # Hovering between the plants close above the ground: the clear pectoral fins scull in turn, the soft lobes ripple.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.4, 50), ("tail", 3.0, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-22 + 24 * animkit.sine(phase, 3, l)), s * 14 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 40), 2.0 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.0 * animkit.sine(phase, 2, 70), 2.5 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * LENGTH * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second: two easy tail beats a second. The deep front half stays stiff.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 3.8, 50), ("tail", 8.5, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 15 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 4))
    fold_dorsal(swim, 0.014, 0.008)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the spines folded, paired fins pressed on.
    dart = animkit.Clip(0.166, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 8, sign * 6))
    fold_dorsal(dart, 0.050, 0.040)
    dart.hold("anal_fin", "position", (0, 0.024 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.082 - SNOUT - 0.01 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (6 + 3 * max(0.0, curl(phase))), 0))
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
