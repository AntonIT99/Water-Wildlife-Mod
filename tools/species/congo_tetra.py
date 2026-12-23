"""Congo tetra (Phenacogrammus interruptus): model, textures and animations.

    python tools/species/congo_tetra.py            writes the model, the animations and both textures
    python tools/species/congo_tetra.py --layout   writes textures that show the layout instead

An adult male of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are the mean of five photographs of living fish from the side, three males
and two females, turned so that the snout and the middle of the tail stalk lie on one level.

One model carries two textures. The male has an orange band above a turquoise flank and fins that grow out: a
sail on the back, a ragged anal fin and a dark fringe from the middle of the tail fin, which is what reaches
100 percent. The female is silvery gold-green with short clear fins; the sheets of the fins have the size of the
male's, and her texture leaves the long parts clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, polyline_distance, ramp, step

NAME = "congo_tetra"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 256
LENGTH = 1.12
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.5           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 19.5            # height of the snout, which puts the tip of the anal fin at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.1, 1.7),
    (1.5, 2.1, -2.3, 2.5),
    (3.5, 3.6, -3.8, 3.1),
    (7.0, 5.8, -5.8, 3.9),
    (9.7, 7.4, -7.2, 4.3),
    (13.0, 9.3, -8.7, 4.7),
    (17.0, 11.4, -10.2, 5.1),
    (22.0, 13.4, -12.1, 5.4),
    (27.0, 14.9, -13.6, 5.6),
    (33.0, 15.7, -14.5, 5.6),
    (39.0, 15.6, -14.7, 5.3),
    (45.0, 14.5, -14.2, 4.85),
    (50.0, 12.8, -13.1, 4.35),
    (56.0, 10.3, -10.9, 3.6),
    (62.0, 7.7, -7.9, 2.85),
    (69.0, 4.9, -5.0, 2.0),
    (74.0, 3.6, -3.6, 1.45),
    (77.5, 3.2, -3.3, 1.1),
    (81.0, 3.3, -3.5, 0.0),
])
MOUTH_CORNER = 3.5
JOINTS = (52.0, 69.0, 77.0)       # body | rear | tail | caudal fin
AXIS = SNOUT                      # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above and looks grey.
BODY_SHAPE = [(0.40, 0.040), (0.78, 0.235), (0.94, 0.430), (1.00, 0.68), (0.66, 0.905)]
REAR_SHAPE = [(0.42, 0.045), (0.79, 0.230), (0.95, 0.420), (1.00, 0.66), (0.66, 0.895)]
TAIL_SHAPE = [(0.55, 0.060), (0.86, 0.220), (0.98, 0.410), (1.00, 0.62), (0.76, 0.860)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, turned up a little."""
    return SNOUT + 0.1 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.5], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 17.5


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.02), (0.82, 0.12), (0.95, 0.28), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT - 1.5, CHEEK_AT - 0.5, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16, 14], [(0.44, 0.035), (0.82, 0.180), (0.93, 0.40), (1.0, 0.64), (0.70, 0.895)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 4 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.020), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(81.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.0, -0.6, -1.0, -1.2, -1.2, -0.7, 0.0)
    tip = snout(0.0, [(0.45, 0.08), (0.80, 0.30), (0.95, 0.62)])
    tip[:4, 2] += (0.6, 0.4, 0.2, 0.1)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.05), (0.80, 0.24), (0.95, 0.55)]),
        corner,
        eye,
        cheek,
        section([26, 26, 26, 26, 26, 25, 24], BODY_SHAPE),
        section(34.0, BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        # slants forward below, so that the belly under the front of the anal fin bends with that fin
        section([52, 52, 52, 51.8, 51.4, 51.2, 51.0], BODY_SHAPE),
        section(60.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 8, 10, 11
EYE = dict(d=9.8, y=SNOUT + 0.9, radius=3.85)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (214, 2), "jaw": (214, 32), "mouth": (240, 32), "adipose": (214, 48),
          "dorsal": (2, 98), "caudal": (126, 98), "anal": (2, 150), "pectoral": (194, 98), "pelvic": (194, 124)}
PATCH = 6  # side of the plain patch for the inside of the mouth
DORSAL_START, DORSAL_END = 41.5, 50.0
ANAL_START, ANAL_END = 52.0, 70.0


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


# The rays are fewer than in life, or there would be no room for the skin between them.

def dorsal_rays():
    """The male's sail: it leans back over the tail stalk; its longest rays are the hind ones."""
    tips = spread([(54.0, 19.0), (61.0, 17.6), (68.0, 14.6), (74.5, 10.6), (79.0, 7.4), (80.6, 5.7), (75.0, 6.6), (67.5, 9.0)], 11)
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(DORSAL_START, DORSAL_END, 11), tips)]


def anal_rays():
    """A long base, a deep lobe in front, and in the male long rays below the tail stalk too."""
    tips = spread([(60.0, -18.6), (65.5, -19.6), (72.0, -19.4), (79.0, -18.2), (77.6, -14.2), (75.6, -10.0), (73.4, -6.6)], 13)
    return [((d, float(bot(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(ANAL_START, ANAL_END, 13), tips)]


CAUDAL_AT = [-1.0, -0.86, -0.72, -0.58, -0.45, -0.32, -0.20, -0.08, 0.04, 0.16, 0.28, 0.41, 0.55, 0.70, 0.85, 1.0]


# How much of its length each ray of the male's tail fin has: those of the fringe differ.
FRINGE = [1, 1, 1, 1, 0.92, 0.98, 0.90, 1.0, 0.94, 1.0, 0.88, 1, 1, 1, 1, 1]


def caudal_rays():
    """Two broad lobes and between them the male's fringe, which hangs a little low."""
    far = np.interp(CAUDAL_AT, [-1, -0.86, -0.72, -0.58, -0.45, -0.32, -0.20, -0.08, 0.04, 0.16, 0.28, 0.41, 0.55, 0.70, 0.85, 1.0],
                    [91.0, 93.5, 93.0, 92.0, 92.5, 97.0, 99.2, 100.0, 99.8, 98.4, 95.4, 91.8, 91.8, 92.6, 93.4, 91.2])
    high = np.interp(CAUDAL_AT, [-1, -0.86, -0.72, -0.58, -0.45, -0.32, -0.20, -0.08, 0.04, 0.16, 0.28, 0.41, 0.55, 0.70, 0.85, 1.0],
                     [-13.6, -12.6, -10.4, -8.4, -7.2, -6.4, -4.8, -3.0, -1.2, 0.6, 2.2, 4.0, 6.4, 8.8, 11.4, 12.8])
    return [((77.3, AXIS + 2.9 * t), (a, AXIS + b)) for t, a, b in zip(CAUDAL_AT, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(14.0, 1.9), (13.0, -0.4), (10.6, -2.2), (7.6, -3.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 4), tips)]


def pelvic_rays():
    """As long as the male's, which trail below the anal fin."""
    tips = [(17.0, 1.8), (15.6, 0.0), (12.4, -2.0), (8.6, -3.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 4), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 7, 10], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 3, 7, 12], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 4, 9, 11, 15], pad=0.5, embed=1.2),
        "pectoral": Fin(pectoral_rays(), [0, 3], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.5, SNOUT - 6.9, z(18.5)])
PECTORAL_ALONG = unit([0.36, -0.16, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 13.6, z(37.0)])
PELVIC_ALONG = unit([0.17, -0.22, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))
ADIPOSE = [(67.8, -0.5), (71.6, 2.6), (74.0, 2.1), (71.8, -0.4)]    # places (d, height above the back)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(ADIPOSE[0][0])), z(ADIPOSE[0][0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = model.skin_corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, WIDEST, POINTS - 1)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[WIDEST], tip[WIDEST] * flip, lip[WIDEST] * flip, lip[WIDEST]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[WIDEST], lip[WIDEST] * flip, hinge[WIDEST] * flip, hinge[WIDEST]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[WIDEST], hinge[WIDEST] * flip, hinge[WIDEST + 1] * flip, hinge[WIDEST + 1]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 2, WIDEST, 5, POINTS - 1]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * ((0.84, 0.95, 1) if index == FIRST_REAR else (0.76, 0.90, 1)) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (2.2 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (2.2 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.03)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.6, z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    x, y = LAYOUT["adipose"]
    model.mesh("dorsal_fin_2").add([(0, float(top(d)) + h, z(d)) for d, h in ADIPOSE], [(x + (d - ADIPOSE[0][0]) * DENSITY, y + (2.6 - h) * DENSITY) for d, h in ADIPOSE],
                                   outward=(-1, 0, 0), island="adipose", attrs=ADIPOSE)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw", "dorsal_fin_2"), tolerance=0.014)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, WIDEST), (CORNER_RING, WIDEST))])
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

    # The eye is higher than the flat of the head: its foot goes deep enough to meet the throat below.
    foot, dome = circle(EYE_RIM, -0.7), circle(0.78, 0.55)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.06, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the colours are painted light and
# clear: what gleams in life in changing colours is given here as bands of one colour each.

ROW_AXIS = ([14, 25, 40, 60, 70, 81], [0.4, 0.2, 0.0, -0.1, 0.0, 0.0])          # height of the middle row of scales
ROW = ([16, 34, 50, 62, 72, 80], [3.2, 3.6, 3.2, 2.7, 2.2, 1.9])                # distance of the rows
COLUMN = 7                                                                      # texels from scale to scale

# The male's band along the upper flank: height of its middle and half its breadth.
BAND_D = [0, 6, 12, 20, 30, 40, 50, 60, 70, 81]
BAND_Y = [2.0, 5.0, 7.0, 8.0, 9.2, 9.2, 7.6, 5.0, 2.7, 1.8]
BAND_WIDE = [3.0, 3.0, 3.0, 3.2, 3.6, 3.7, 3.3, 2.5, 1.6, 1.2]

BACK = {"male": ([0, 25, 45, 60, 81], [(150, 128, 96), (146, 150, 176), (140, 146, 168), (156, 138, 110), (166, 140, 96)]),
        "female": ([0, 25, 45, 60, 81], [(118, 116, 72), (124, 126, 82), (126, 130, 86), (128, 132, 92), (132, 136, 98)])}
ORANGE = ([0, 14, 30, 50, 66, 81], [(255, 120, 44), (255, 128, 40), (255, 150, 44), (255, 132, 34), (255, 116, 30), (255, 140, 50)])
GOLD = {"male": ([16, 40, 60, 81], [(252, 232, 140), (244, 234, 130), (200, 236, 160), (120, 232, 220)]),
        "female": ([16, 40, 60, 81], [(236, 228, 156), (230, 230, 158), (216, 230, 172), (202, 228, 192)])}
FLANK = {"male": ([16, 30, 45, 60, 81], [(176, 228, 232), (124, 226, 240), (84, 222, 244), (56, 216, 246), (60, 212, 250)]),
         "female": ([16, 30, 45, 60, 81], [(236, 244, 214), (226, 242, 212), (212, 240, 220), (196, 234, 228), (188, 228, 232)])}
BELLY = {"male": (250, 236, 226), "female": (250, 250, 238)}
NET = {"male": ([0.0, 0.3, 0.6, 1.0], [(98, 92, 104), (168, 84, 40), (44, 116, 134), (112, 150, 156)]),
       "female": ([0.0, 0.3, 0.6, 1.0], [(84, 84, 50), (124, 126, 72), (122, 146, 118), (168, 176, 156)])}


def paint_trunk(form, d, y, height, t):
    """Bands of colour from back to belly, and over them the net of the scales, whose hind edges are dark."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    male = form == "male"
    middle, wide = np.interp(d, BAND_D, BAND_Y), np.interp(d, BAND_D, BAND_WIDE)
    over = (y - middle) / wide
    colour = ramp(d, *BACK[form])
    if male:
        colour = mix(colour, ramp(d, *ORANGE), step(1.25, 0.75, over))
        colour = mix(colour, ramp(d, *GOLD[form]), step(-0.65, -1.05, over))
        colour = mix(colour, ramp(d, *FLANK[form]), step(-1.15, -1.85, over))
    else:
        colour = mix(colour, ramp(d, *GOLD[form]), step(0.55, 0.0, over))
        colour = mix(colour, ramp(d, *FLANK[form]), step(-0.7, -1.7, over))
    colour = mix(colour, BELLY[form], step(0.74, 0.90, t) * step(66, 50, d) * (0.9 if male else 0.8))

    pitch = np.interp(d, *ROW)
    row = (height - np.interp(d, *ROW_AXIS)) / pitch + 0.5
    number = np.floor(row)
    v = (row - number) * 2 - 1
    # The hind edge of a scale is round: above and below its middle it lies further forward.
    column = (xs + (COLUMN // 2) * (number.astype(int) % 2) + (np.abs(v) > 0.40).astype(int) + (np.abs(v) > 0.78)) % COLUMN
    on = step(19.5, 23.0, d) * step(81.0, 77.0, d) * step(0.96, 0.84, t)
    net = ramp(t, *NET[form])
    colour = mix(colour, net, (0.46 if male else 0.40) * on * (column == COLUMN - 1))
    colour = mix(colour, net, (0.22 if male else 0.18) * on * (column == COLUMN - 2))
    gleam = np.array((255, 255, 255)) if not male else ramp(t, [0.2, 0.42, 0.55], [(255, 206, 110), (255, 252, 190), (206, 255, 255)])
    return mix(colour, gleam, (0.40 if male else 0.45) * on * ((column == 1) | (column == 2)) * (np.abs(v) < 0.6) * step(0.10, 0.22, t))


GILL_EDGE = ([-10.0, -7.6, -4.0, -1.0, 2.0, 5.0, 7.4], [13.4, 16.8, 19.2, 19.9, 19.4, 17.8, 15.6])


def paint_head(form, d, y, t):
    """Smooth, without scales. The male's crown and nape are orange, cheek and gill cover are silver."""
    male = form == "male"
    line = np.interp(d, [0, 4, 9, 14, 20], [0.4, 1.6, 3.2, 3.6, 4.2])     # lower edge of the crown
    low = bot(d) - SNOUT
    side = ramp(step(line, low, y), [0.0, 0.35, 0.7, 1.0], [(250, 206, 140), (226, 232, 226), (204, 232, 240), (246, 240, 232)] if male
                else [(232, 230, 160), (232, 238, 210), (238, 242, 232), (250, 250, 240)])
    crown = ramp(d, [0.0, 5.0, 12.0, 20.0], [(214, 116, 66), (250, 112, 46), (255, 118, 40), (255, 134, 44)] if male
                 else [(124, 118, 82), (122, 118, 76), (120, 118, 74), (122, 122, 78)])
    colour = mix(side, crown, step(line - 0.8, line + 0.8, y))
    if male:    # the nape is bluish over the orange
        colour = mix(colour, (164, 142, 140), 0.7 * step(0.16, 0.05, t) * step(8, 17, d))
    colour = mix(colour, (150, 120, 100) if male else (150, 146, 116), 0.45 * step(2.6, 0.6, d))
    # orange or gold behind the eye, silver on the gill cover
    spot = np.hypot((d - 15.4) / 2.4, (y - 2.2) / 2.6)
    colour = mix(colour, (255, 142, 44) if male else (244, 224, 120), 0.75 * step(1.3, 0.5, spot))
    plate = np.hypot((d - 16.6) / 2.6, (y + 3.2) / 3.6)
    colour = mix(colour, (190, 244, 255) if male else (246, 252, 246), 0.8 * step(1.2, 0.7, plate))
    # the edge of the preopercle, and the slit behind the gill cover
    fold, _ = polyline_distance(d, y, [(13.9, -2.6), (13.4, -5.0), (11.0, -6.6)])
    colour = mix(colour, (150, 146, 140) if male else (164, 164, 136), 0.50 * step(0.7, 0.3, fold))
    edge = np.interp(y, *GILL_EDGE)
    reach = step(7.4, 5.6, y) * step(-10.4, -8.6, y)
    colour = mix(colour, (255, 252, 240), 0.45 * reach * (d > edge - 1.0))
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (76, 58, 50), 0.75 * ((np.abs(y - cleft) < 0.28) & (d < 3.8)))
    return mix(colour, (96, 62, 44), 0.45 * ((np.abs(d - 4.6) < 0.40) & (np.abs(y - 2.7) < 0.36)))      # nostril


def paint_skin(form, attrs, height):
    y, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    edge = np.interp(y, *GILL_EDGE)
    trunk = paint_trunk(form, d, y, height, t)
    slit = step(1.5, 0.4, d - edge) * step(-10.4, -8.4, y) * step(7.4, 5.4, y)
    trunk = mix(trunk, (112, 98, 96) if form == "male" else (120, 118, 90), 0.55 * slit)
    head = paint_head(form, d, y, t)
    trunk = mix(head, trunk, np.maximum(step(0.0, 7.0, d - edge), step(6.6, 5.0, y)))       # the nape has no edge
    colour = np.where((d <= edge)[..., None], head, trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.92, 0.97, 1.0, 1.0, 0.99, 0.96])[..., None]
    on_fin = (d > DORSAL_START) & (d < DORSAL_END) & (t < 0.02) | (d > ANAL_START) & (d < ANAL_END) & (t > 0.98)
    colour = colour * (1 - 0.16 * on_fin)[..., None]
    # the skin runs out into the rays of the tail fin
    return mix(colour, FILM[form], 0.5 * step(77.4, 80.0, d - 0.25 * np.abs(y)))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(206, 176, 158), (226, 222, 216), (246, 240, 232)] if form == "male" else [(196, 194, 160), (232, 232, 208), (250, 250, 240)])
    colour = mix(colour, (140, 118, 104), 0.35 * step(2.0, 0.4, d))
    return mix(colour, (76, 58, 50), 0.6 * (k < 0.14))


def paint_eye(form, attrs):
    """A large black pupil in a silver iris, with a dusky ring around it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.9, -0.1, 0.4, 0.9], [(214, 226, 234), (176, 192, 202), (186, 178, 160), (226, 160, 96)] if form == "male"
                  else [(236, 240, 230), (204, 210, 192), (198, 196, 146), (180, 172, 108)])
    colour = np.where((radius < 0.62)[..., None], (255, 252, 236), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 14, 22), colour)
    rim = ramp(height, [-1.0, 0.0, 0.8], [(214, 222, 226), (140, 136, 132), (128, 84, 54)] if form == "male" else [(230, 234, 222), (146, 146, 118), (92, 88, 56)])
    colour = np.where((radius > 0.92)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.75), np.abs(b - 0.80)) < 0.36)[..., None], (250, 252, 255), colour)


FILM = {"male": (206, 194, 224), "female": (232, 234, 204)}     # skin between the rays
RAYS = {"male": (164, 148, 186), "female": (204, 206, 168)}
WHITE = (255, 255, 255)
DARK = (54, 46, 62)
THIN = 0.26     # half the breadth of a painted ray

# How much of each ray the female's short fins fill, from the first ray to the last.
FEMALE_REACH = {"dorsal": ([0.0, 0.18, 0.36, 0.52, 0.68, 0.84, 1.0], [0.96, 0.80, 0.62, 0.48, 0.36, 0.38, 0.46]),
                "anal": ([0.0, 0.17, 0.35, 0.52, 0.68, 0.84, 1.0], [0.97, 0.82, 0.65, 0.52, 0.55, 0.62, 0.74]),
                "pelvic": ([0.0, 1.0], [0.62, 0.74])}


def ragged(m, depth, seed):
    """Where the male's fins end: each ray a little longer or shorter than the next, the skin torn between them."""
    nearest = m.cell + (m.across > 0.5)
    length = 1 - 0.5 * depth * cell_random(nearest, 0 * nearest, seed)
    return length - depth * (np.abs(m.across - 0.5) < 0.20)


def paint_long(form, m, name):
    """Dorsal, anal and pelvic fin. The male's are smoky violet, long and torn, with white ends."""
    reach = np.interp(m.position, *FEMALE_REACH[name]) if form == "female" else ragged(m, {"dorsal": 0.05, "anal": 0.09, "pelvic": 0.09}[name], 3)
    colour = mix(np.broadcast_to(np.array(FILM[form], float), (*m.along.shape, 3)), RAYS[form], 0.8 * (m.ray < THIN))
    if form == "male":
        colour = mix(colour, (214, 150, 132), 0.45 * step(0.30, 0.0, m.along))
        length = np.maximum(np.hypot(*(np.diff(PARTS[name].rays, axis=1)[np.clip(m.cell, 0, None), 0].transpose(2, 0, 1))), 1)
        colour = mix(colour, WHITE, 0.9 * ((reach - m.along) * length < 0.75))
        if name in ("dorsal", "pelvic"):    # the leading ray is pale too
            colour = mix(colour, WHITE, 0.6 * (m.position < 0.03))
    else:
        colour = mix(colour, (248, 248, 230), 0.5 * step(0.80, 0.96, m.along / reach))
    if name == "pelvic":        # the light falls on it from above, not on its side as on the other fins
        colour = colour * 0.80
    return colour, m.inside & (m.along <= reach)


def paint_caudal(form, m):
    t = np.interp(m.position, np.linspace(0, 1, len(CAUDAL_AT)), CAUDAL_AT)
    colour = mix(np.broadcast_to(np.array(FILM[form], float), (*m.along.shape, 3)), RAYS[form], 0.8 * (m.ray < THIN))
    # what lies inside the tail stalk has the colour of its skin: it can show in the joint when that bends
    skin = np.where((t > 0.35)[..., None], ORANGE[1][-1], FLANK["male"][1][-1]) if form == "male" else np.array(FLANK["female"][1][-1])
    colour = np.where((m.along < -0.02)[..., None], skin, colour)
    if form == "female":
        # lightly forked: the middle rays end where the male's fringe begins
        full = np.interp(t, CAUDAL_AT, PARTS["caudal"].rays[:, 1, 0]) - 77.3
        reach = np.minimum(1, (np.interp(np.abs(t), [0.0, 0.35, 0.60, 0.80, 0.90], [89.9, 90.6, 91.9, 93.3, 94.0]) - 77.3) / full)
        colour = mix(colour, (248, 248, 230), 0.5 * step(0.80, 0.96, m.along / reach))
        return colour, m.inside & (m.along <= reach)
    fringe = step(0.40, 0.32, np.abs(t + 0.07))
    nearest = np.clip(m.cell + (m.across > 0.5), 0, len(CAUDAL_AT) - 1)
    torn = np.array(FRINGE)[nearest] - np.interp(np.abs(t + 0.07), [0.0, 0.35], [0.26, 0.14]) * (np.abs(m.across - 0.5) < 0.24)
    reach = np.where(fringe > 0, torn, ragged(m, 0.05, 7))
    colour = mix(colour, DARK, 0.85 * fringe * step(0.42, 0.62, m.along))
    return mix(colour, WHITE, 0.9 * ((reach - m.along) * 20 < np.where(fringe > 0, 1.3, 0.75))), m.inside & (m.along <= reach)


def paint_pectoral(form, m):
    """Clear and small, in nearly the tone of the flank behind it."""
    colour = ramp(m.along, [0.0, 1.0], [(168, 186, 192), (190, 200, 212)] if form == "male" else [(188, 194, 164), (206, 210, 184)])
    return mix(colour, colour * 0.84, m.ray < THIN), m.inside & (m.along <= 1)


PARTS = {}      # the fins, for painters that need the length of their rays


def paint(form, model, parts):
    PARTS.update(parts)
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    # The widest point of each ring sits on the texture at its true height: that gives the height of every texel.
    height = -(np.mgrid[0:HEIGHT, 0:WIDTH][0] + 0.5 - model.skin_corner[1]) / DENSITY - SNOUT
    colour[mask], alpha[mask] = paint_skin(form, attrs, height)[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    mask, attrs = paintkit.bake(faces, "adipose", WIDTH, HEIGHT)
    fat = mix(np.broadcast_to(np.array(FILM[form], float), (HEIGHT, WIDTH, 3)), WHITE if form == "male" else (248, 248, 230), 0.7 * step(1.0, 1.8, attrs[..., 1]))
    colour[mask], alpha[mask] = fat[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 104, 96), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = (paint_caudal(form, place) if name == "caudal" else paint_pectoral(form, place) if name == "pectoral" else paint_long(form, place, name))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull in turn, the tail hardly stirs, the long fins sway.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 17 * sine(phase, 6, l)), s * 10 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 2.5 * sine(phase, 2, 90), 0))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * sine(phase, 2, 120), 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.5 lengths a second: three small beats a second; the sail and the anal fin trail behind the wave.
    swim = animkit.Clip(1.0, 60)
    animkit.yaw_wave(swim, [("body", 1.4, 0), ("rear", 4.5, 50), ("tail", 7.0, 95), ("caudal_fin", 11.0, 145)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 10 * sine(phase, 3, l)), s * 6 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-4 + 3 * sine(phase, 3, 90 * s), 0, s * 3))
    swim.rotate("dorsal_fin_1", lambda phase: (-3, 4.0 * sine(phase, 3, 80), 0))
    swim.rotate("anal_fin", lambda phase: (0, 3.0 * sine(phase, 3, 140), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.0, 50), ("tail", 13.0, 95), ("caudal_fin", 17.0, 145)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-8, sign * 8, 0))
    dart.rotate("dorsal_fin_1", lambda phase: (-6, 6.0 * sine(phase, 2, 80), 0))
    dart.rotate("anal_fin", lambda phase: (8, 4.0 * sine(phase, 2, 140), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 6.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("dorsal_fin_1", lambda phase: (0, -5 * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
