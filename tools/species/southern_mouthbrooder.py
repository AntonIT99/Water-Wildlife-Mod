"""Southern mouthbrooder (Pseudocrenilabrus philander) of southern Africa: model, textures and animations.

    python tools/species/southern_mouthbrooder.py            writes the four asset files
    python tools/species/southern_mouthbrooder.py --layout   writes textures that show the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 31 % of
the length deep, the scales end at 80 %, and the single dorsal fin runs from 27 to 70 %. The large mouth
slants steeply down to below the front of the eye.

Both sexes share the model. The male is golden olive, with a light blue stroke on every scale, a blue lower
jaw, spotted fins and a red-orange spot on the hind tip of the anal fin; the female is a drab yellowish
brown with faint bars and clear yellowish fins. So small a fish gets few faces. They are spent on the round
cross-section, the head with the step behind its gill cover and the outline of the fins; lips, cheek, scales
and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "southern_mouthbrooder"
WIDTH, HEIGHT = 384, 192
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, or the strokes on the scales would run together: a scale is seven texels long
EYE_DENSITY = 3.6
SNOUT = 17.6            # height of the snout, which puts the tips of the lower fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.8, -1.3, 2.2),
    (1.0, 2.9, -2.2, 2.7),
    (2.8, 4.2, -3.9, 3.5),
    (6.3, 6.5, -6.4, 4.7),
    (9.0, 8.6, -7.8, 5.4),
    (12.0, 10.9, -9.1, 6.0),
    (15.0, 13.0, -10.3, 6.5),
    (18.0, 14.5, -11.2, 6.8),
    (22.0, 16.1, -12.2, 7.1),
    (27.0, 17.3, -13.0, 7.2),
    (32.0, 17.7, -13.4, 7.2),
    (38.0, 17.6, -13.4, 7.0),
    (44.0, 17.0, -12.9, 6.6),
    (50.0, 15.9, -12.0, 6.0),
    (55.0, 14.6, -10.9, 5.3),
    (60.0, 13.0, -9.5, 4.6),
    (65.0, 11.2, -7.8, 3.9),
    (70.0, 9.3, -6.3, 3.2),
    (75.0, 7.7, -5.0, 2.6),
    (80.5, 6.9, -4.4, 1.9),
    (84.0, 7.0, -4.5, 0.0),
])
MOUTH_CORNER = 6.3
JOINTS = (50.0, 70.0, 80.5)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.25               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.50, 0.045), (0.88, 0.220), (1.00, 0.51), (0.71, 0.885)]
REAR_SHAPE = [(0.52, 0.050), (0.88, 0.225), (1.00, 0.51), (0.72, 0.875)]
TAIL_SHAPE = [(0.60, 0.070), (0.91, 0.240), (1.00, 0.50), (0.78, 0.840)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.85, 0.75, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, slanting steeply down."""
    return SNOUT + 0.7 - np.asarray(d) * 4.2 / MOUTH_CORNER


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


CHEEK_AT = 18.6
GILLS = [24.0, 25.0, 27.6, 28.4, 25.0, 21.0]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.82, 0.10), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17.0, 16.0], [(0.44, 0.025), (0.82, 0.125), (1.0, 0.58), (0.72, 0.89)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.022), (0.84, 0.10), (1.0, 0.58), (0.72, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.48, 0.040), (0.88, 0.200), (1.0, 0.51), (0.74, 0.880)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(84.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.8, 0.0, 0.4, -0.6, -2.0)
    tip = snout(1.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.6, 0.4, 0.15)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.8, [(0.44, 0.06), (0.84, 0.30)]),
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
EYE = dict(d=12.0, y=SNOUT + 4.5, radius=3.3)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (264, 2), "pectoral": (264, 73), "eye": (327, 70), "jaw": (356, 70), "mouth": (358, 100), "gills": (368, 100),
          "pelvic": (317, 134), "dorsal_1": (2, 134), "dorsal_2": (94, 134), "anal": (224, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 14, 10           # rays of the dorsal fin
DORSAL, SPLIT = 27.4, 10        # where it begins, and the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines of nearly even height, the first ones short, then soft rays that end bluntly over the tail stalk."""
    spines = spread([(28.2, 20.6), (31.0, 22.6), (35.0, 24.1), (40.0, 24.7), (46.0, 24.3), (54.0, 23.1), (62.0, 21.8)], SPINES)
    upper = spread([(64.6, 21.4), (70.0, 20.9), (75.5, 20.2), (79.4, 19.2)], 5)
    lower = spread([(79.4, 19.2), (80.3, 16.6), (78.4, 13.0), (75.4, 10.4)], 6)[1:]
    bases = np.concatenate([DORSAL + (JOINTS[0] - DORSAL) / SPLIT * np.arange(SPINES), np.linspace(58.8, 70.2, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 3
ANAL = (54.8, 71.6)             # from where to where it stands on the belly
ANAL_TIP = (79.6, -11.8)        # the hind corner, which carries the male's spot


def anal_rays():
    """Three spines and eight soft rays, drawn out behind into a blunt corner."""
    tips = [(56.4, -13.4), (59.4, -15.4), (63.0, -16.6), (67.0, -16.4), (71.0, -15.6), (75.0, -14.4), (78.0, -13.0), ANAL_TIP, (80.2, -9.6), (78.8, -7.4), (76.0, -5.9)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL, len(tips)), tips)]


def caudal_rays():
    """A rounded fan, a little blunt behind."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        angle = np.radians(102 * t)
        along = np.sign(np.cos(angle)) * abs(np.cos(angle)) ** 0.85
        rays.append(((80.5, AXIS + 5.4 * t), (88.6 + 11.4 * along, AXIS + 10.7 * np.sin(angle))))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A round fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [10.0, 13.4, 17.0, 17.8, 15.4]), np.radians(23 * t - 3)
        base = np.array([0.0, 2.2 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them longest: a pointed fin."""
    tips = [(10.0, 3.2), (17.6, 2.4), (15.4, 0.0), (12.4, -2.0), (9.6, -3.2), (7.0, -3.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 5, 9, 12, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 2, 7, 10], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6, 9], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.3, SNOUT - 3.6, z(30.0)])
PECTORAL_ALONG = unit([0.38, -0.08, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5, SNOUT - 10.6, z(32.6)])
PELVIC_ALONG = unit([0.16, -0.24, 0.95])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL)), z(DORSAL)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[0])), z(ANAL[0])))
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
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        # The wide trunk needs less taper to stay hidden; a steeper sleeve would flash in the light when it shows.
        inner = (ring - centre) * (0.85 if index == FIRST_REAR else 0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (7.2, 0), flat[k], flat[k + 1], flat[k + 1] - (7.2, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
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
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so flank and fins are painted almost
# twice as bright as they look on a living fish, and the back, which gets all the light, as it is.

BLACK = (22, 19, 20)
GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.62, 0.80, 1.00]    # stops of the colours below, from the back to the belly
MALE = {
    "skin": [(66, 58, 36), (78, 68, 38), (112, 94, 42), (164, 134, 48), (204, 164, 52), (224, 180, 62), (222, 200, 124), (214, 218, 206)],
    "face": [(60, 54, 38), (70, 62, 40), (96, 82, 42), (138, 114, 48), (166, 138, 56), (188, 156, 76), (206, 176, 128), (204, 206, 204)],
    "gold": (246, 198, 54), "lip": (98, 118, 146), "blue": (134, 180, 250), "red": (244, 118, 74), "stripe": (52, 44, 34),
    "iris": [(150, 152, 130), (72, 80, 84)], "rim": [(222, 176, 74), (118, 98, 50)], "ring": (250, 178, 104)}
FEMALE = {
    "skin": [(88, 72, 44), (102, 84, 50), (140, 114, 64), (190, 154, 84), (222, 180, 100), (234, 194, 118), (242, 218, 164), (244, 236, 208)],
    "face": [(88, 72, 44), (102, 84, 50), (136, 110, 62), (184, 148, 80), (214, 172, 100), (228, 186, 122), (238, 210, 168), (242, 232, 208)],
    "gold": (226, 194, 116), "lip": (178, 148, 104), "blue": (190, 204, 226), "red": (232, 190, 160), "stripe": (92, 74, 50),
    "iris": [(236, 180, 84), (136, 98, 52)], "rim": [(168, 130, 76), (84, 66, 42)], "ring": (252, 208, 120)}

COLUMN = 7 / 3                  # length of a scale: seven texels
ROW_ZERO = SNOUT + 1.3          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 48, 80], [2.67, 2.67, 2.0])


def scale_place(d, h):
    """Row and column of the scale a place lies on, how far above (-1) or below (1) its middle, and how far along it."""
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def spot(colour, mask, p, q, at, size, tone, strength=1.0):
    """Sets one spot of the fins on the texture, squarely on its texels: a round spot of so few texels is
    only round if all are alike. Of three texels a side the corners are weaker."""
    where = np.where(mask, np.hypot(p - at[0], q - at[1]), np.inf)
    if where.min() > 0.6:
        return
    row, column = np.unravel_index(np.argmin(where), where.shape)
    first = -((size - 1) // 2)
    for x in range(first, first + size):
        for y in range(first, first + size):
            r, c = row + y, column + x
            if 0 <= r < HEIGHT and 0 <= c < WIDTH and mask[r, c]:
                colour[r, c] = mix(colour[r, c], tone, strength * (0.4 if size == 3 and x and y else 1.0))


def paint_skin(mask, attrs, male):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    tone = MALE if male else FEMALE
    head = ring <= GILL_RING
    colour = np.where(head[..., None], mix(ramp(t, GIRTH, tone["face"]), ramp(t, GIRTH, tone["skin"]), 0.4 * step(18, 27, d)), ramp(t, GIRTH, tone["skin"]))
    colour *= (1 + 0.14 * (noise(d * 0.16, t * 6, 1) - 0.5) + 0.06 * (noise(d * 0.6, t * 22, 2) - 0.5))[..., None]
    trunk = ~head
    if male:    # the stern is more olive, the breast behind the gill cover pale blue
        colour = mix(colour, colour * (0.80, 0.90, 0.92), step(50, 74, d))
        colour = mix(colour, (196, 206, 216), 0.70 * trunk * step(0.72, 0.90, t) * step(46, 34, d))
    colour = paint_bands(colour, d, y, t, trunk, male)
    colour = paint_scales(colour, d, h, t, y, trunk, male)
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.88, 0.95, 0.98, 1.05, 1.04, 0.98, 0.95, 1.0])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.26 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.075) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.22 * step(0.045, 0.015, t) * (d > DORSAL) * (d < 70.5) - 0.14 * step(0.955, 0.985, t) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]
    colour = mix(colour, (188, 130, 34) if male else (200, 166, 88), 0.9 * step(80.8, 82.6, d))    # over into the fin
    return paint_face(colour, d, y, k, ring, t, tone, male)


def paint_bands(colour, d, y, t, trunk, male):
    """The dark band along the middle of the flank, broken up into blotches, the spot that ends it at the
    root of the tail, and the bars across it. A dominant male shows little of them."""
    cloud = 0.7 * (noise(d * 0.45, y * 0.45, 4) - 0.5)
    middle = np.interp(d, [28, 50, 80], [4.2, 2.6, 1.3])
    dark = np.array((74, 60, 34) if male else (92, 70, 44), float)
    flank = trunk & (d < 80.5)
    band = step(1.35, 0.55, np.abs(y - middle) / np.interp(d, [28, 50, 80], [2.0, 1.9, 1.5]) + cloud)
    beat = 0.5 + 0.5 * np.cos(2 * np.pi * (d - 33.5) / 8.2)      # seven bars from the shoulder to the tail stalk
    bars = step(0.50, 0.95, beat + 0.5 * cloud) * np.interp(t, [0.04, 0.12, 0.45, 0.74], [0.8, 1.0, 0.8, 0.0])
    colour = mix(colour, dark, flank * (0.18 if male else 0.42) * bars)
    colour = mix(colour, dark, flank * band * (0.38 if male else 0.60) * (0.62 + 0.38 * beat))
    return mix(colour, (48, 40, 32), (0.80 if male else 0.72) * trunk * step(1.30, 0.60, np.hypot((d - 79.6) / 2.1, (y - 1.3) / 3.0) + 0.5 * cloud))


def paint_scales(colour, d, h, t, y, trunk, male):
    """On every scale of the male a light blue stroke, bent like its free edge: greener near the back, bluer
    below, and golden among them on the shoulder. The female's scales only have a slightly darker edge."""
    number, column, across, cx = scale_place(d, h)
    # The end of each stroke meets the bend of those in the rows above and below, which lie half a scale further on.
    edge = 0.90 - 0.46 * np.abs(across) ** 1.4
    line, shade = np.abs(cx - edge) / np.hypot(1, 1.1 * np.abs(across) ** 0.4), (cx > edge) & (cx < edge + 0.28)
    shown = trunk * step(0.6, 2.0, d - np.interp(y, [-10, -5, 0, 5, 12], [24.6, 27.4, 28.4, 28.0, 25.6])) * step(80.0, 77.0, d)
    colour = mix(colour, colour * (0.76, 0.74, 0.70), (0.60 if male else 0.60) * shade * shown * step(0.90, 0.78, t))
    if not male:
        return mix(colour, (240, 218, 176), 0.30 * step(0.115, 0.075, line) * shown * step(0.12, 0.25, t) * step(0.86, 0.70, t))
    blue = ramp(t, [0.10, 0.25, 0.45, 0.65, 0.80], [(94, 136, 104), (134, 206, 172), (150, 222, 226), (150, 206, 250), (176, 206, 240)])
    lively = 0.78 + 0.22 * paintkit.cell_random(number + 40, column, 3)
    strength = lively * np.interp(t, [0.07, 0.16, 0.30, 0.66, 0.78, 0.88], [0.0, 0.55, 0.90, 0.90, 0.55, 0.0])
    colour = mix(colour, blue, shown * strength * step(0.115, 0.075, line))
    # small red marks on the scales below the pectoral fin
    rust = (paintkit.cell_random(number + 40, column, 8) > 0.35) & (np.abs(cx - edge + 0.36) < 0.16) & (np.abs(across) < 0.5)
    return mix(colour, (206, 92, 58), 0.38 * rust * trunk * (d > 32) * step(60, 52, d) * (t > 0.60) * (t < 0.80))


def paint_face(colour, d, y, k, ring, t, tone, male):
    head, sides = ring <= GILL_RING, step(0.95, 0.80, t)
    if male:    # slate blue clouds on cheek and gill cover
        ragged = 0.6 * (noise(d * 0.6, y * 0.6, 21) - 0.5)
        for at, height, long, high in ((15.8, -3.8, 2.8, 2.6), (22.4, -3.0, 2.8, 4.2)):
            colour = mix(colour, (142, 156, 172), 0.48 * head * sides * step(1.25, 0.35, np.hypot((d - at) / long, (y - height) / high) + ragged))
    # gold on the cheek and along the hind edge of the gill cover
    colour = mix(colour, tone["gold"], 0.55 * head * step(1.2, 0.3, np.hypot((d - 12.6) / 5.0, (y + 2.4) / 3.6)))
    colour = mix(colour, tone["gold"], 0.55 * head * sides * step(2.6, 0.9, np.abs(d - np.interp(y, [-9, -5, 0, 4], [22.6, 25.6, 27.2, 26.4]))) * step(5, 2, y))
    # the preopercle: relief from soft shade and light on either side of its edge
    line, _ = polyline_distance(d, y, [(18.8, 4.0), (19.2, 0.0), (18.9, -4.2), (17.6, -7.4), (13.6, -8.0)])
    behind = d > np.interp(y, [-7.4, -4.2, 0.0, 4.0], [17.6, 18.9, 19.2, 18.8])
    colour = mix(colour, colour * (0.60, 0.58, 0.58), 0.80 * head * sides * step(0.62, 0.22, line))
    colour = mix(colour, np.minimum(colour * 1.16, 255), 0.70 * head * sides * behind * step(0.5, 0.8, line) * step(2.0, 0.9, line))
    # red along the throat and the lower edge of the gill cover, strongest in the male
    glow, _ = polyline_distance(d, y, [(10.5, -7.4), (15.0, -9.5), (19.0, -10.2), (22.8, -9.6)])
    colour = mix(colour, tone["red"], 0.80 * head * step(1.45, 0.4, glow))
    # the dark stripe from the forehead through the eye to the corner of the mouth, and its weak trace behind the eye
    stripe, _ = polyline_distance(d, y, [(14.0, 9.4), (12.0, 4.6), (9.4, 1.4), (7.2, -2.4)])
    colour = mix(colour, tone["stripe"], (0.86 if male else 0.72) * head * step(1.70, 0.85, stripe) * step(9.8, 6.8, y))
    trace, _ = polyline_distance(d, y, [(15.0, 4.8), (20.0, 4.9), (24.0, 4.6)])
    colour = mix(colour, tone["stripe"], (0.42 if male else 0.34) * head * step(1.5, 0.5, trace))
    # the black spot in the upper corner of the gill cover, with a golden glint below it
    colour = mix(colour, tone["gold"], 0.80 * head * step(1.15, 0.85, np.hypot((d - 26.4) / 1.5, (y - 2.0) / 1.3)))
    colour = mix(colour, (30, 28, 30), 0.92 * head * step(1.25, 0.75, np.hypot((d - 25.8) / 1.7, (y - 4.6) / 1.9)))
    # the crease before the free edge of the gill cover
    colour = mix(colour, colour * (0.56, 0.54, 0.54), 0.80 * (head & (ring > GILL_RING - 0.06) & (k > 1.5) & (k < 4.5)))
    # Lips, thick and dark above; from the corner of the mouth the blue of the lower jaw runs on below the cheek.
    cleft = mouth(d) - SNOUT
    upper = head & (y >= cleft - 0.25) & (d < MOUTH_CORNER + 0.2)
    lip = upper & (y < cleft + np.interp(d, [1.0, 2.8, 6.3], [1.9, 1.8, 1.0]))
    colour = mix(colour, tone["lip"], 0.80 * lip)
    colour = mix(colour, tone["stripe"], 0.60 * (upper & ~lip & (y < cleft + np.interp(d, [1.0, 2.8, 6.3], [2.5, 2.4, 1.6]))))
    colour = mix(colour, (44, 34, 32), 0.85 * (head & (np.abs(y - cleft) < 0.32) & (d < MOUTH_CORNER + 0.3)))
    streak, _ = polyline_distance(d, y, [(6.4, -4.7), (8.6, -5.6), (12.2, -6.3)])
    colour = mix(colour, tone["blue"], (0.90 if male else 0.55) * head * step(0.95, 0.55, streak))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, tone["stripe"], 0.55 * head * step(1.50, 1.12, socket))
    return mix(colour, (34, 28, 26), 0.8 * (head & (np.hypot(d - 6.6, y - 3.7) < 0.45)))


def paint_jaw(mask, attrs, male):
    """The lower lip, blue in the male, above a pale chin."""
    tone, d, k = MALE if male else FEMALE, attrs[..., 2] + 50, attrs[..., 3]
    blue = mix(np.array(tone["lip"], float), tone["blue"], 0.85 if male else 0.35)
    colour = ramp(k, [0.0, 0.55, 0.85, 1.3, 2.0], [blue, blue, mix(np.array(tone["skin"][6], float), blue, 0.3), tone["skin"][6], tone["skin"][7]])
    colour = mix(colour, tone["red"], 0.45 * step(0.9, 1.3, k) * step(2.0, 6.0, d))
    colour = mix(colour, colour * (0.55, 0.55, 0.60), 0.70 * (np.abs(k - 0.74) < 0.12) * step(0.6, 1.6, d))      # fold under the lip
    return mix(colour, (44, 34, 32), 0.6 * (k < 0.08))


def paint_eye(mask, attrs, male):
    """Large black pupil in a thin bright ring, the iris round it, one highlight."""
    tone = MALE if male else FEMALE
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], tone["iris"])
    colour = np.where((radius > 0.90)[..., None], ramp(b / EYE["radius"], [-0.9, 0.9], tone["rim"]), colour)
    colour = np.where((radius < 0.64)[..., None], tone["ring"], colour)
    colour = np.where((radius < 0.53)[..., None], (12, 11, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.28)[..., None], (238, 242, 246), colour)


THIN = 0.26                     # half a ray
AMBER = [(142, 98, 32), (198, 138, 34), (228, 166, 40), (236, 178, 54)]      # the male's fins, from base to edge
STRAW = [(178, 144, 72), (216, 184, 100), (234, 206, 124), (238, 216, 146)]     # the female's, which are clear in life
PEARL, MAROON, RIM, FLAME = (246, 255, 244), (176, 62, 48), (208, 200, 214), (255, 84, 36)


def paint_membrane(m, tones, seed, spines=0, rays=0.62):
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], tones)
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, THIN + 0.06, THIN)
    return mix(colour, colour * (0.68, 0.62, 0.56), rays * lines * step(0.7, 1.3, m.gap) * step(0.03, 0.15, m.along))


def rows_of_spots(colour, mask, p, q, rays, cells, places, size, tone, strength, shift=0.05):
    """Spots on the membranes between the rays, at the given shares of their height, those of every second one shifted."""
    rays = np.asarray(rays, float)
    for i in cells:
        base, tip = (rays[i] + rays[i + 1]) / 2
        for place in places:
            spot(colour, mask, p, q, base + (tip - base) * (place + (shift if i % 2 else -shift)), size, tone, strength)


def paint_dorsal(m, mask, p, q, male, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays, count = dorsal_rays(), SPINES + SOFT - 1
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    colour = paint_membrane(m, AMBER if male else STRAW, 7, SPINES - 1)
    if male:
        rows_of_spots(colour, mask, p, q, rays, range(3, count - 3), (0.36,), 2, MAROON, 0.65)
        rows_of_spots(colour, mask, p, q, rays, range(2, count - 3), (0.20, 0.52), 2, PEARL, 0.85)
        rows_of_spots(colour, mask, p, q, rays, range(SPINES - 1, count - 2), (0.74,), 2, PEARL, 0.85)
        colour = mix(colour, (232, 88, 46), 0.85 * step(2.6, 1.9, edge) * step(78, 68, p))
        colour = mix(colour, RIM, 0.85 * step(0.95, 0.65, edge))
        colour = mix(colour, (40, 34, 36), 0.90 * step(36.5, 32.0, p) * step(0.30, 0.60, m.along))
    else:
        rows_of_spots(colour, mask, p, q, rays, range(SPINES - 3, count - 2), (0.24, 0.50, 0.76), 2, (246, 240, 216), 0.60)
        colour = mix(colour, (150, 122, 78), 0.55 * step(0.95, 0.60, edge))
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.24 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < DORSAL + 0.30 * (q - top(DORSAL))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > DORSAL + 0.2) & (p < 70.2)
    colour = np.where((root & (m.cell < 0))[..., None], AMBER[0] if male else STRAW[0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q, male):
    rays = anal_rays()
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    if male:
        colour = paint_membrane(m, AMBER, 11, ANAL_SPINES - 1)
        rows_of_spots(colour, mask, p, q, rays, range(1, len(rays) - 2), (0.22, 0.50), 2, (176, 220, 250), 0.90)
        rows_of_spots(colour, mask, p, q, rays, range(3, len(rays) - 3), (0.36,), 2, MAROON, 0.50)
        colour = mix(colour, MAROON, 0.60 * step(1.9, 1.1, edge) * step(SNOUT - 10, SNOUT - 12, q))
        colour = mix(colour, RIM, 0.80 * step(0.80, 0.50, edge))
        # the spot fills the hind corner, between the rays that end there
        far = np.maximum(np.abs(m.position - 0.74) / 0.17, (1 - m.along) / 0.34)
        colour = mix(colour, FLAME, step(1.15, 0.90, far))
    else:   # the brightest of her fins
        colour = paint_membrane(m, [(196, 160, 72), (228, 194, 84), (240, 208, 96), (242, 218, 128)], 11, ANAL_SPINES - 1)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q, male):
    """Rows of spots between the rays, orange and pearly in turn in the male; its lower part is plain yellow."""
    rays = caudal_rays()
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    count = len(rays) - 1
    if male:
        colour = paint_membrane(m, [(176, 118, 34), (222, 156, 38), (244, 182, 46), (248, 196, 74)], 13)
        colour = mix(colour, (250, 176, 40), 0.6 * step(0.42, 0.20, m.position))
        rows_of_spots(colour, mask, p, q, rays, range(4, count - 1), (0.30, 0.50, 0.70), 2, (204, 78, 26), 0.80, 0.0)
        rows_of_spots(colour, mask, p, q, rays, range(7, count - 1), (0.40, 0.60, 0.80), 2, PEARL, 0.90, 0.0)
        colour = mix(colour, (232, 206, 196), 0.75 * step(1.5, 0.8, edge))
    else:
        colour = paint_membrane(m, STRAW, 13)
        rows_of_spots(colour, mask, p, q, rays, range(2, count - 1), (0.32, 0.50, 0.68, 0.84), 2, (255, 250, 228), 0.70, 0.0)
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q, male):
    """Clear and yellow in life: here close to the tone of the flank behind it, with darker rays."""
    tones = [(230, 168, 34), (238, 186, 48), (230, 186, 64), (218, 180, 78)] if male else [(214, 178, 84), (218, 186, 108), (216, 186, 122), (214, 186, 130)]
    colour = paint_membrane(m, tones, 14, rays=0.55)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q, male):
    """Pale with a dark leading edge and dark rays in the male, plain straw in the female. It looks up into the light."""
    colour = paint_membrane(m, [(132, 132, 122), (120, 124, 126), (114, 120, 128), (126, 132, 140)] if male else [(180, 156, 104)] * 3 + [(188, 166, 118)], 12, rays=0.9 if male else 0.5)
    if male:
        colour = mix(colour, (42, 42, 48), 0.90 * (m.inside & (m.cell == 0) | (m.ray < THIN) & (m.cell < 4) & (m.along > 0.2)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, male)[mask], True
    for name, plain in (("mouth", (186, 128, 112)), ("gills", (120, 62, 48))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), mask, p, q, male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering close above the ground: the pectoral fins scull by turns, the tail only trails after, and the
    # fish tips a little to look at the bottom.
    idle = animkit.Clip(2.5, 60)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 23 * sine(phase, 5, l)), s * 13 * sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 + 2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, stop and go: two or three strokes of the tail, then it nearly rests and the pectoral fins
    # row on alone. Five beats in two seconds.
    swim = animkit.Clip(2.0, 80)

    def push(phase, lag):
        return 0.62 + 0.42 * sine(phase, 1, lag / 5)
    for bone, degrees, lag in (("body", -1.7, 0), ("rear", 5.0, 50), ("tail", 11.5, 105), ("caudal_fin", 17.5, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * push(phase, l) * sine(phase, 5, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 18 * (1.25 - 0.6 * push(phase, 0)) * sine(phase, 4, l)), s * 9 * sine(phase, 4, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.8, 1.3)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 4.6, 3.8)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, male)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
