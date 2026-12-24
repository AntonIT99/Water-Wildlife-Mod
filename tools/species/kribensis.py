"""Kribensis (Pelvicachromis pulcher): model, textures of both sexes and animations.

    python tools/species/kribensis.py            writes the asset files
    python tools/species/kribensis.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 29 % of
the length deep, the scales end at 80 %, and the single dorsal fin runs from 23 to 70 %.

Male and female share the body. Their fins differ in shape: his dorsal and anal fin run out into points, his
pelvic fins are long and his tail has a corner above, hers are rounded. The sheets of the fins are as large as
his, and each texture cuts its own fins out of them; the bases of the rays are the same.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "kribensis"
WIDTH, HEIGHT = 384, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 3.8
SNOUT = 22.5            # height of the snout, which puts the tips of the male's anal and pelvic fins just above 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -2.0, 1.9),
    (1.0, 2.6, -2.5, 2.4),
    (2.6, 4.2, -3.3, 3.2),
    (5.0, 6.1, -4.3, 4.3),
    (10.0, 9.4, -6.5, 5.7),
    (14.0, 11.4, -8.0, 6.4),
    (18.0, 12.8, -9.3, 6.8),
    (23.0, 13.9, -11.0, 7.1),
    (28.0, 14.6, -12.4, 7.2),
    (33.0, 15.0, -13.4, 7.2),
    (38.0, 15.0, -14.0, 7.1),
    (44.0, 14.7, -14.2, 6.8),
    (50.0, 13.8, -13.5, 6.2),
    (55.0, 12.5, -12.0, 5.5),
    (60.0, 10.8, -10.0, 4.7),
    (65.0, 9.0, -8.1, 3.9),
    (70.0, 7.4, -6.7, 3.2),
    (74.0, 6.3, -5.8, 2.6),
    (79.0, 5.6, -5.3, 1.8),
    (84.0, 5.7, -5.4, 0.0),
])
MOUTH_CORNER = 5.0
JOINTS = (50.0, 70.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.50, 0.045), (0.90, 0.220), (1.00, 0.50), (0.70, 0.875)]
REAR_SHAPE = [(0.52, 0.050), (0.90, 0.225), (1.00, 0.50), (0.72, 0.865)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.240), (1.00, 0.50), (0.78, 0.830)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.40, 0.75, 0.65, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, sloping down a little."""
    return SNOUT + 0.5 - np.asarray(d) * 1.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.2):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 16.5
GILLS = [21.6, 22.6, 24.8, 25.2, 21.8, 18.4]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.82, 0.10), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 15.0, 13.8], [(0.44, 0.025), (0.84, 0.115), (1.0, 0.56), (0.72, 0.88)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.48, 0.040), (0.90, 0.200), (1.0, 0.49), (0.74, 0.870)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(84.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.8, 0.0, 0.4, -0.6, -2.0)
    tip = snout(0.5, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.7, 0.4, 0.15)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=10.2, y=SNOUT + 4.2, radius=3.2)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (262, 2), "eye": (344, 2), "jaw": (344, 36), "mouth": (374, 2), "gills": (374, 12),
          "dorsal_1": (2, 130), "dorsal_2": (106, 130), "anal": (252, 130), "pectoral": (2, 186), "pelvic": (252, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 9            # rays of the dorsal fin
SPLIT = 11                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
FRONT = 23.5                    # where the dorsal fin begins


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays(male=True):
    """Spines of nearly even height that lean back, then soft rays: hers end in a short corner, his in a long point over the tail."""
    if male:
        spines = [(25.6, 17.9), (28.2, 19.5), (33.0, 20.7), (40.0, 21.2), (48.0, 20.8), (56.0, 19.9), (62.8, 19.3)]
        upper, lower = [(65.2, 19.4), (72.0, 20.4), (80.0, 22.7), (88.0, 26.0)], [(88.0, 26.0), (80.6, 17.6), (76.0, 12.4), (72.6, 8.8)]
    else:
        spines = [(25.6, 17.6), (28.0, 18.7), (32.5, 19.6), (39.0, 19.9), (46.0, 19.4), (54.0, 18.2), (62.4, 17.1)]
        upper, lower = [(64.6, 17.1), (69.0, 17.6), (74.0, 18.6), (77.6, 18.8)], [(77.6, 18.8), (76.6, 14.6), (74.6, 11.0), (72.2, 8.6)]
    bases = np.concatenate([FRONT + (JOINTS[0] - FRONT) / SPLIT * np.arange(SPINES), np.linspace(61.6, 69.8, SOFT)])
    tips = np.vstack([spread(spines, SPINES), spread(upper, 6), spread(lower, 4)[1:]])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


ANAL_SPINES = 3


def anal_rays(male=True):
    """Three spines and seven soft rays, pointed like the dorsal fin above in the male."""
    tips = [(59.6, -13.9), (62.6, -15.2), (66.0, -16.2), (70.0, -16.9), (75.0, -17.8), (80.8, -19.2), (87.4, -20.8), (82.6, -14.4), (79.0, -10.9), (75.6, -7.8)]
    if not male:
        tips = [(59.4, -13.6), (62.2, -14.8), (65.4, -15.6), (69.0, -16.1), (72.6, -16.2), (76.0, -15.7), (78.6, -14.2), (79.2, -11.8), (77.6, -9.6), (75.4, -7.8)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(57.0, 71.4, len(tips)), tips)]


def caudal_rays(male=True):
    """Hers is a rounded fan, his is spade-shaped with a corner above."""
    if male:
        tips = [(84.6, 11.0), (90.4, 13.6), (95.4, 10.8), (98.8, 6.6), (100.0, 2.0), (99.4, -3.0), (96.8, -8.0), (92.4, -12.2), (86.4, -11.8)]
    else:
        tips = [(84.4, 9.6), (89.8, 11.2), (94.6, 9.8), (98.2, 6.0), (100.0, 1.4), (99.2, -3.4), (96.6, -7.8), (92.0, -11.4), (86.2, -10.6)]
    return [((79.0, AXIS + 5.0 * t), (tip[0], SNOUT + tip[1])) for t, tip in zip(np.linspace(1, -1, 17), spread(tips, 17))]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A round fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [10.0, 13.2, 16.2, 16.6, 14.2]), np.radians(25 * t - 4)
        base = np.array([0.0, 2.1 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays(male=True):
    """A spine and five soft rays, the first of them longest: drawn out in the male."""
    tips = [(10.4, 3.5), (22.0, 3.2), (17.0, 0.4), (12.6, -1.9), (9.4, -3.2), (6.8, -3.8)]
    if not male:
        tips = [(9.6, 3.3), (15.4, 2.5), (14.2, 0.1), (11.6, -1.9), (9.0, -3.1), (6.6, -3.7)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 6), tips)]


def fins():
    """The sheets of the fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 6, 11, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 6, 9], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6, 9], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.4, SNOUT - 4.2, z(26.6)])
PECTORAL_ALONG = unit([0.38, -0.12, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5, SNOUT - 11.6, z(30.5)])
PELVIC_ALONG = unit([0.16, -0.27, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.72, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 2, 0))
    body = model.bone("body", "root", (0, SNOUT + 2, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(FRONT)), z(FRONT)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(57.0)), z(57.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
        # The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth.
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (7.2, 0), flat[k], flat[k + 1], flat[k + 1] - (7.2, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[1:, 2] += (0.5, 1.0)       # a round chin
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], z(0.0))), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.020)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [uv + corner for uv in (loft.flat[0][0] + (1, 0), loft.flat[0][WIDEST] + (1, 0), loft.flat[CORNER_RING][-1] + (1, -1), loft.flat[0][WIDEST] + (1, 0))],
                          outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    foot, dome = circle(EYE_RIM, -0.30), circle(0.76, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the colours of the flank are painted
# brighter than they look on a living fish; in that light they come out as deep as they should.

ROW_ZERO = SNOUT + 0.2          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 50, 80], [2.9, 2.85, 2.10])
COLUMN = 2.35                   # length of a scale

# The stripes: a dark back, a pale stripe, the dark band from the snout to the tail. Heights from the snout.
AT = [6, 12, 20, 35, 50, 60, 70, 78, 84]
PALE_TOP = [6.5, 7.9, 9.4, 10.5, 10.1, 8.8, 6.9, 5.7, 5.5]
BAND_TOP = [5.5, 5.8, 5.9, 6.1, 5.6, 4.6, 3.1, 2.1, 2.0]
BAND_LOW = [2.6, 2.0, 1.0, 0.4, 0.0, -0.8, -1.8, -2.6, -2.8]

DARK = (48, 38, 36)
GOLD = (255, 204, 96)


def tones(male):
    """The colours in which the sexes differ."""
    if male:
        return dict(back=(98, 80, 62), stripe=(246, 230, 190), flank=(246, 226, 244), chest=(250, 242, 250), stern=(234, 212, 236),
                    belly=(255, 92, 112), halo=(255, 166, 190), cheek=(238, 214, 120), gill=(170, 236, 214))
    return dict(back=(96, 76, 48), stripe=(250, 212, 116), flank=(236, 222, 248), chest=(222, 240, 255), stern=(248, 228, 180),
                belly=(246, 42, 96), halo=(222, 120, 204), cheek=(255, 218, 48), gill=(150, 240, 150))


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def flat(colour, like):
    """One colour everywhere, as `mix` wants it."""
    return np.broadcast_to(np.array(colour, float), (*like.shape, 3))


def between(x, low, high, soft):
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def paint_skin(mask, attrs, male):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    tone = tones(male)
    # Lower flank: silvery lilac, whiter and bluer on the breast, beige towards the tail.
    colour = mix(flat(tone["flank"], d), tone["chest"], step(38, 24, d) * step(2, -4, y))
    colour = mix(colour, tone["stern"], step(54, 64, d))
    # The cherry belly between the breast and the vent, in a violet haze that reaches up over the band.
    ragged = 0.30 * (noise(d * 0.55, h * 0.55, 21) - 0.5)
    place = np.hypot((d - 46.5) / (11.0 if male else 11.5), (y + 6.5) / (8.0 if male else 9.6)) + ragged
    under = np.where(y < -6.5, np.abs(d - 46.5) / (11.0 if male else 11.5) + ragged, place)
    haze, red = step(1.50, 0.88, under), step(1.16, 0.70, under)
    colour = mix(mix(colour, tone["halo"], 0.85 * haze), tone["belly"], (0.90 if male else 0.97) * red)
    # Scales: each a little darker along its free, rounded edge.
    number, _, across, cx = scale_place(d, h)
    rim = (np.abs(across) / 1.0) ** 3 + (np.abs(cx - 0.5) / 0.5) ** 3 > 0.80
    trunk = (~head) * step(83, 80, d)
    # Dark back, pale stripe, dark band. The band is made of scales, so its edges follow them a little.
    jag = 0.55 * (np.abs(cx - 0.5) - 0.25) * trunk
    pale_top, band_top, band_low = (np.interp(d, AT, line) for line in (PALE_TOP, BAND_TOP, BAND_LOW))
    band = between(y + jag, band_low, band_top, 0.55)
    colour = mix(colour, DARK, band * np.where(head, 0, (0.88 if male else 0.92) - (0.10 if male else 0.32) * haze * step(34, 40, d)))
    colour = np.where((y + jag > band_top)[..., None], mix(flat(DARK, d), tone["stripe"], step(band_top - 0.3, band_top + 0.7, y + jag)), colour)
    colour = mix(colour, tone["back"], step(pale_top - 0.8, pale_top + 0.8, y + jag))
    colour = mix(colour, np.array(tone["back"]) * 0.72, step(0.14, 0.02, t) * (d > 12))
    colour *= (1 - np.where(y > band_low, 0.13, 0.10 + 0.06 * male) * (rim & ~head) * trunk * step(0.94, 0.84, t))[..., None]
    colour *= (1 + 0.08 * (noise(d * 0.25, t * 8, 1) - 0.5) + 0.06 * (noise(d * 0.8, h * 0.8, 2) - 0.5))[..., None]
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.90, 0.95, 0.98, 1.04, 1.04, 0.99, 0.94, 0.90])[..., None]
    # The end of the tail stalk takes the tone of the fin it runs out on.
    colour = mix(colour, (150, 132, 144) if male else (164, 150, 100), 0.85 * step(80.0, 84.0, d) * (1 - band))
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.22 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.22 * step(0.045, 0.015, t) * (d > FRONT) * (d < 70) - 0.14 * step(0.955, 0.985, t) * (d > 57) * (d < 71))[..., None]
    return paint_face(colour, d, y, k, ring, t, male, tone)


def paint_face(colour, d, y, k, ring, t, male, tone):
    """Dark forehead and snout, the band through the eye, a yellow cheek and a gill cover with a green sheen."""
    head = ring <= GILL_RING
    sides = step(0.95, 0.80, t)
    # From below: pale throat, yellow cheek, green-blue on the hind part of the gill cover.
    face = mix(flat(tone["cheek"], d), tone["gill"], step(15.2, 20.5, d) * step(3.0, -1.0, y))
    face = mix(face, (120, 226, 206), 0.75 * step(1.1, 0.4, np.hypot((d - 21.2) / 2.6, (y + 3.6) / 3.0) + 0.35 * (noise(d, y, 31) - 0.5)))
    face = mix(face, (166, 214, 232), 0.55 * between(np.hypot(d - EYE["d"], y - EYE["y"] + SNOUT) / EYE["radius"], 1.35, 1.75, 0.15) * (y < 2.2) * step(6, 9, d))
    face = mix(face, tone["chest"], step(0.80, 0.93, t))
    # the snout and the chin are duskier
    face = mix(face, (150, 122, 70), 0.55 * step(7.0, 2.0, d))
    forehead = np.interp(d, [0, 3, 6, 9, 14, 20, 26], [-1.0, 0.4, 2.1, 4.8, 8.8, 9.9, 10.1])
    dusk = np.array((92, 76, 58), float) if male else np.array((84, 68, 46), float)
    # behind the eye: the pale stripe begins above, the band runs over the gill cover to its black spot
    band = step(10.0, 12.5, d) * between(y, np.interp(d, [10, 25], [2.6, 1.0]), np.interp(d, [10, 25], [5.4, 6.0]), 0.45)
    face = np.where((y > 5.0)[..., None], mix(face, tone["stripe"] if male else GOLD, step(5.0, 6.2, y)), face)
    face = mix(face, DARK, 0.86 * band)
    face = mix(face, dusk, step(forehead - 0.7, forehead + 0.7, y))
    face = mix(face, (24, 18, 24), 0.92 * step(1.15, 0.85, np.hypot((d - 21.6) / 2.4, (y - 2.9) / 1.9)))
    face = mix(face, (246, 250, 220) if male else (226, 240, 150), 0.85 * (np.abs(d - 23.8 + 0.12 * (y + 1.2) ** 2 * 0.3) < 0.55) * between(y, -3.2, 1.6, 0.3))
    # Relief: the bone between cheek and gill cover, the rim of the gill cover, the fold of the throat.
    edge = [(15.2, 2.0), (16.0, -1.0), (15.8, -4.2), (14.0, -6.4), (10.6, -6.4)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-6.4, -4.2, -1.0, 2.0], [14.0, 15.8, 16.0, 15.2])
    face = mix(face, face * (0.60, 0.56, 0.52), 0.75 * sides * step(0.65, 0.20, line))
    face = mix(face, (255, 246, 170), 0.35 * sides * behind * step(0.5, 0.8, line) * step(1.9, 0.9, line))
    face = mix(face, face * 0.55, 0.65 * ((ring > GILL_RING - 0.07) & (k > 1.5) & (k < 4.9)))
    fold, _ = polyline_distance(d, y, [(21.6, -8.2), (17.6, -8.2), (12.6, -6.9)])
    face = mix(face, face * 0.66, 0.5 * step(0.6, 0.2, fold))
    # Lips, a little paler than the snout behind them.
    cleft = mouth(d) - SNOUT
    upper = (y >= cleft - 0.25) & (d < 5.4)
    lip = upper & (y < cleft + np.interp(d, [1.0, 2.6, 5.0], [1.4, 1.2, 0.6]))
    face = mix(face, (164, 134, 88) if not male else (176, 150, 128), 0.80 * lip)
    face = mix(face, (44, 30, 28), 0.85 * (np.abs(y - cleft) < 0.30) * (d < 5.6))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    face = mix(face, (50, 38, 30), 0.45 * step(1.45, 1.10, socket) * (y > 2.4))
    face = mix(face, (30, 22, 20), 0.75 * (np.hypot(d - 5.0, y - 3.7) < 0.40))
    face *= np.interp(t, [0, 0.2, 0.5, 0.8, 1], [0.90, 1.0, 1.03, 0.98, 0.92])[..., None]
    return np.where(head[..., None], face, colour)


def paint_jaw(mask, attrs, male):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    tone = tones(male)
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(170, 140, 84), (204, 172, 74), mix(np.array(tone["cheek"], float), (190, 160, 90), 0.3), tone["chest"]])
    colour = mix(colour, (120, 92, 52), 0.55 * (np.abs(k - 0.62) < 0.13) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (44, 30, 28), 0.6 * (k < 0.08))


def paint_eye(mask, attrs, male):
    """Large black pupil in a clear pale ring, a dusky iris that is golden above, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    above = (238, 208, 70) if male else (255, 170, 40)
    colour = ramp(b / EYE["radius"], [-0.8, 0.1, 0.55, 0.9], [(150, 142, 96), (128, 116, 84), above, above])
    colour = np.where((radius > 0.98)[..., None], (62, 50, 40), colour)
    colour = np.where((radius < 0.68)[..., None], (246, 246, 226), colour)
    colour = np.where((radius < 0.52)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.55)) < 0.27)[..., None], (238, 242, 246), colour)


THIN = 0.26                     # half a ray
RED, YELLOW, INK = (232, 56, 34), (255, 196, 40), (22, 18, 24)


def fin_base(m, stops, colours, seed, ray=0.72, spines=0):
    """Membrane from base to edge with somewhat darker rays."""
    colour = ramp(m.along, stops, colours)
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, THIN + 0.06, THIN)
    return mix(colour, colour * ray, lines * step(0.7, 1.3, m.gap) * step(0.03, 0.15, m.along))


def ocellus(colour, p, q, at, size, ring=YELLOW, width=0.75):
    """A round black spot with a pale rim."""
    far = np.hypot((p - at[0]) / size[0], (q - SNOUT - at[1]) / size[1])
    rim = width / min(size)
    colour = np.where((far < 1 + rim)[..., None], mix(colour, ring, 0.92), colour)
    return np.where((far < 1)[..., None], INK, colour)


def paint_dorsal(m, mask, p, q, male, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays = dorsal_rays(male)
    tips = [tip for _, tip in rays]
    edge, _ = polyline_distance(p, q, tips[:SPINES + 6])
    soft = step(SPINES + 1.5, SPINES + 4.5, m.cell + m.across)      # the clear hind part
    if male:
        colour = fin_base(m, [0, 0.35, 0.8, 1], [(58, 46, 42), (104, 92, 88), (124, 120, 116), (124, 112, 104)], 7, 0.66, SPINES - 1)
        # greenish silver between the front spines, dark towards the rear
        colour = mix(colour, (164, 186, 174), 0.55 * step(52, 34, p) * step(0.30, 0.55, m.along))
        colour = mix(colour, (120, 110, 104), 0.6 * soft)
        dark = between(edge, 2.3, 4.0, 0.35) * step(44, 54, p)
        colour = mix(colour, INK, 0.88 * dark * np.where(m.ray < THIN, 0.55, 1.0))
        colour = mix(colour, YELLOW, 0.95 * between(edge, 1.05, 2.15, 0.2) * step(32, 46, p))
        colour = mix(colour, (232, 236, 214), 0.85 * between(edge, 1.05, 2.0, 0.2) * step(46, 32, p))
        colour = mix(colour, RED, 0.95 * step(1.25, 0.95, edge))
    else:
        colour = fin_base(m, [0, 0.4, 1], [(56, 44, 38), (74, 60, 48), (98, 80, 58)], 7, 0.72, SPINES - 1)
        colour = mix(colour, (138, 128, 92), 0.75 * soft)
        # the metallic gold band below the dark tips of the spines
        gold = between(edge, 0.95, 2.35, 0.22) * step(73, 69, p)
        colour = mix(colour, ramp(p, [26, 40, 54, 66], [(255, 236, 170), (255, 222, 118), (255, 190, 50), (255, 176, 34)]), 0.97 * gold)
        colour = mix(colour, (92, 44, 32), 0.85 * step(0.95, 0.65, edge) * (p < 70))
        ink = between(edge, 2.6, 4.4, 0.3) * between(p, 50, 57, 1.5)
        colour = mix(colour, INK, 0.85 * ink)
        colour = ocellus(colour, p, q, (63.4, 13.7), (2.6, 1.6), width=0.55)
        colour = ocellus(colour, p, q, (69.4, 14.3), (1.8, 1.5), width=0.55)
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.17 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < FRONT + 0.40 * (q - top(FRONT))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > FRONT + 0.2) & (p < 69.8)
    colour = np.where((root & (m.cell < 0))[..., None], (56, 44, 38), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q, male):
    rays = anal_rays(male)
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays[:7]])
    if male:
        colour = fin_base(m, [0, 0.3, 1], [(196, 168, 190), (160, 134, 196), (132, 108, 188)], 11, 0.78, ANAL_SPINES - 1)
        colour = mix(colour, (104, 160, 226), 0.70 * step(0.9, 0.5, edge))
    else:
        colour = fin_base(m, [0, 0.25, 0.6, 1], [(206, 204, 196), (142, 176, 184), (104, 150, 164), (120, 132, 116)], 11, 0.70, ANAL_SPINES - 1)
        colour = mix(colour, (128, 118, 82), 0.6 * step(70, 77, p))
        colour = mix(colour, (88, 82, 64), 0.6 * step(0.8, 0.5, edge))
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q, male):
    """The band runs out on the middle of the fin; above it lie the black spots, in the male below a yellow and red margin."""
    rays = caudal_rays(male)
    y = q - SNOUT
    upper, _ = polyline_distance(p, q, [tip for _, tip in rays[:9]])
    top_edge = np.minimum(upper, polyline_distance(p, q, [rays[0][0], rays[0][1]])[0])
    if male:
        colour = fin_base(m, [0, 0.3, 1], [(176, 156, 150), (146, 128, 144), (128, 112, 146)], 13, 0.78)
        colour = mix(colour, (168, 156, 96), 0.55 * step(-4, -9, y))
        colour = mix(colour, YELLOW, 0.94 * step(3.0, 5.2, y - 0.25 * (p - 90)) * step(84.0, 87.5, p + 0.3 * y))
        colour = mix(colour, (246, 118, 30), 0.90 * step(1.9, 1.4, upper) * step(0.5, 2.5, y))
        colour = mix(colour, RED, 0.95 * step(1.1, 0.8, upper) * step(0.0, 2.0, y))
        spots = [((86.4, 6.6), (1.35, 1.5)), ((89.7, 8.6), (1.35, 1.6)), ((92.6, 6.4), (1.3, 1.45))]
    else:
        colour = fin_base(m, [0, 0.3, 1], [(196, 174, 128), (138, 126, 82), (126, 118, 70)], 13, 0.74)
        colour = mix(colour, (150, 142, 78), 0.45 * step(-3, -8, y))
        flecks = noise(p * 0.55, m.position * 24, 17) > 0.62
        colour = mix(colour, (250, 206, 66), 0.75 * flecks * step(1, 4, y) * between(m.along, 0.55, 0.92, 0.05))
        colour = mix(colour, (250, 198, 56), 0.85 * step(1.0, 0.6, top_edge) * (y > 4) * (p < 95))
        spots = [((88.6, 6.4), (2.3, 1.7)), ((90.4, 2.6), (1.8, 1.4))]
    band = between(y, np.interp(p, [80, 95], [-2.8, -1.8]), np.interp(p, [80, 95], [2.1, 0.8]), 0.5) * step(96, 84, p)
    colour = mix(colour, (52, 42, 40), (0.70 if male else 0.88) * band)
    for at, size in spots:
        colour = ocellus(colour, p, q, at, size, width=0.6)
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q, male):
    """Clear in life: here close to the tone of the flank behind it, with darker rays."""
    colours = [(226, 200, 200), (224, 196, 200), (226, 190, 196), (222, 184, 190)] if male else [(222, 214, 214), (212, 196, 206), (206, 178, 194), (204, 168, 184)]
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], colours) * 0.94
    colour = mix(colour, (118, 96, 98), 0.55 * (m.ray < THIN) * step(0.7, 1.1, m.gap))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q, male):
    """Cherry red in the female, violet in the male; in both a black front edge and bright blue behind it."""
    colour = fin_base(m, [0, 0.4, 1], [(226, 176, 196), (176, 108, 176), (138, 96, 178)] if male else [(204, 60, 92), (190, 36, 66), (176, 34, 62)], 12, 0.74)
    colour *= 0.78       # it looks up into the light
    front = m.cell + m.across
    colour = mix(colour, (96, 196, 236), 0.90 * m.inside * between(front, 0.55, 1.15, 0.12) * step(0.10, 0.25, m.along))
    colour = mix(colour, (26, 26, 40), 0.90 * m.inside * step(0.55, 0.40, front))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, male)[mask], True
    for name, plain in (("mouth", (134, 92, 80)), ("gills", (74, 52, 46))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays(male)
    rays = {"dorsal_1": whole, "dorsal_2": whole, "anal": anal_rays(male), "caudal": caudal_rays(male), "pectoral": pectoral_rays(), "pelvic": pelvic_rays(male)}
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, rays[name]), mask, p, q, male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - FRONT))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its ground: the round pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 24 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three beats a second that swell and ebb, two lively ones and two weaker ones, while the
    # pectoral fins go on sculling.
    swim = animkit.Clip(1.3333, 48)
    for bone, degrees, lag in (("body", -1.6, 0), ("rear", 5.0, 50), ("tail", 11.5, 105), ("caudal_fin", 17.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.78 + 0.30 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 17 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.6, 1.2)
    clips["swim"] = swim

    # Fleeing: seven beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1429, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 4.2, 3.6)
    dart.hold("dorsal_fin_2", "rotation", (-9, 0, 0))     # the long hind corner lies back over the tail
    dart.hold("anal_fin", "position", (0, 1.8 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 7.6 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, is_male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, is_male)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
