"""African jewelfish (Rubricatochromis letourneuxi, formerly Hemichromis): model, texture and animations.

    python tools/species/african_jewelfish.py            writes the three asset files
    python tools/species/african_jewelfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 31 % of
the length deep, the scales end at 80 %, and the single dorsal fin runs from 28 to 71 %.

It wears the red dress of the breeding season, which both sexes put on. So small a fish gets few faces.
They are spent on the round cross-section, the head with the step behind its gill cover and the outline of
the fins; lips, cheek and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "african_jewelfish"
WIDTH, HEIGHT = 384, 192
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, or a jewel of the flank would not be round: it is four texels wide
EYE_DENSITY = 3.8
SNOUT = 17.8            # height of the snout, which puts the belly at 0.05 units


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.9, -1.5, 2.3),
    (1.0, 3.0, -2.1, 2.8),
    (2.6, 4.2, -3.0, 3.5),
    (5.6, 6.1, -4.5, 4.6),
    (10.6, 9.2, -6.8, 5.8),
    (14.0, 11.1, -8.3, 6.3),
    (18.0, 13.0, -9.8, 6.7),
    (23.0, 15.0, -11.4, 7.1),
    (28.0, 16.5, -12.5, 7.2),
    (33.0, 17.4, -13.3, 7.2),
    (38.0, 17.7, -13.7, 7.1),
    (44.0, 17.4, -13.7, 6.8),
    (50.0, 16.4, -13.2, 6.2),
    (55.0, 15.0, -12.3, 5.6),
    (60.0, 13.2, -10.9, 4.9),
    (65.0, 11.2, -9.0, 4.1),
    (70.0, 9.2, -7.0, 3.3),
    (74.0, 8.2, -5.9, 2.7),
    (79.0, 7.9, -5.3, 1.9),
    (84.0, 8.0, -5.4, 0.0),
])
MOUTH_CORNER = 5.6
JOINTS = (50.0, 70.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.3                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.50, 0.045), (0.90, 0.220), (1.00, 0.50), (0.70, 0.875)]
REAR_SHAPE = [(0.52, 0.050), (0.90, 0.225), (1.00, 0.50), (0.72, 0.865)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.240), (1.00, 0.50), (0.78, 0.830)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.80, 0.70, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
    return SNOUT + 0.7 - np.asarray(d) * 1.9 / MOUTH_CORNER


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


CHEEK_AT = 18.0
GILLS = [24.0, 25.0, 27.4, 28.2, 24.4, 21.0]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.82, 0.10), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16.5, 15.5], [(0.44, 0.025), (0.84, 0.115), (1.0, 0.56), (0.72, 0.88)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.48, 0.040), (0.90, 0.200), (1.0, 0.49), (0.74, 0.870)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(84.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.8, 0.0, 0.4, -0.6, -2.0)
    tip = snout(1.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.6, 0.4, 0.15)      # the lips are the foremost part of the upper jaw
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
EYE = dict(d=10.7, y=SNOUT + 4.5, radius=3.1)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (264, 2), "pectoral": (264, 73), "eye": (327, 70), "jaw": (356, 70), "mouth": (377, 72), "gills": (377, 82),
          "pelvic": (317, 134), "dorsal_1": (2, 134), "dorsal_2": (94, 134), "anal": (224, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 14, 11           # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines of nearly even height that lean back, then soft rays that run out into a point over the tail."""
    spines = spread([(29.3, 19.6), (31.8, 21.9), (35.5, 23.1), (41.0, 23.7), (48.0, 23.6), (55.0, 23.0), (62.6, 22.3)], SPINES)
    upper = spread([(65.0, 22.2), (70.5, 21.9), (76.5, 21.0), (81.0, 19.6), (84.0, 18.2)], 7)
    lower = spread([(84.0, 18.2), (79.6, 14.8), (76.0, 12.4), (73.4, 10.6)], 5)[1:]
    bases = np.concatenate([28.0 + 22.0 / SPLIT * np.arange(SPINES), np.linspace(58.4, 70.4, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 3


def anal_rays():
    """Three spines and eight soft rays, pointed like the dorsal fin above."""
    tips = [(59.0, -14.2), (61.8, -15.9), (64.8, -16.7), (68.0, -17.0), (72.4, -16.8), (76.6, -15.9), (80.2, -14.5), (82.6, -13.2), (79.0, -10.3), (76.2, -8.6), (74.0, -7.5)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(57.6, 70.4, len(tips)), tips)]


def caudal_rays():
    """A rounded fan, a little blunt behind."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        angle = np.radians(104 * t)
        along = np.sign(np.cos(angle)) * abs(np.cos(angle)) ** 0.72
        rays.append(((79.0, AXIS + 6.2 * t), (87.8 + 12.2 * along, AXIS + 10.0 * np.sin(angle))))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A round fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [10.5, 13.8, 16.8, 17.4, 15.4]), np.radians(24 * t - 4)
        base = np.array([0.0, 2.3 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them longest: a pointed fin."""
    tips = [(9.4, 3.4), (17.0, 2.6), (14.6, 0.0), (11.8, -2.0), (9.2, -3.2), (6.8, -3.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 5, 11, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 7, 10], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6, 9], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.3, SNOUT - 4.6, z(29.4)])
PECTORAL_ALONG = unit([0.38, -0.12, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5, SNOUT - 10.7, z(33.0)])
PELVIC_ALONG = unit([0.16, -0.19, 0.96])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(28)), z(28)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(57.6)), z(57.6)))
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
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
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
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the reds are painted twice as
# bright as they look on a living fish; in that light they come out as deep as they should.

BLACK = (18, 15, 21)
SKIN = ([0.00, 0.10, 0.20, 0.32, 0.45, 0.62, 0.80, 1.00],
        [(58, 48, 36), (70, 52, 38), (98, 50, 38), (146, 43, 34), (174, 42, 34), (184, 47, 36), (204, 62, 46), (224, 86, 64)])
FACE = ([0.00, 0.12, 0.24, 0.42, 0.62, 0.82, 1.00],
        [(62, 48, 36), (76, 50, 38), (112, 44, 36), (170, 38, 33), (206, 39, 33), (216, 44, 36), (220, 62, 48)])
# A jewel: its bright middle and its deeper rim; those on the dark back are greener, those low on the flank bluer and dimmer.
JEWEL, RIM = (100, 232, 230), (64, 190, 206)
GREEN, BLUE = (112, 236, 190), (84, 168, 214)

ROW_ZERO = SNOUT + 1.4          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 50, 80], [3.0, 3.05, 2.30])
COLUMN = 2.67                   # length of a scale

# The jewels of the head, measured on a photograph of a fish in full colour: d, height above the snout,
# and size, where a pair of numbers is a dash: its reach along and up.
HEAD_JEWELS = [
    (7.0, 2.6, 2), (8.3, 0.5, (0.9, 0.8)), (11.0, 0.5, 3), (13.4, 0.9, 3), (15.6, 2.3, 4), (16.2, 7.5, 4), (19.6, 8.6, 3), (21.6, 8.4, 4), (21.6, 5.3, 4),
    (18.6, 3.2, (1.3, 0.2)), (22.0, 2.0, 4), (25.0, 0.6, 4), (18.4, 0.4, (1.2, 0.3)), (13.6, -1.7, 3), (10.2, -2.4, 3), (16.6, -2.2, 4), (22.0, -1.8, 5), (25.2, -2.8, (0.2, 1.0)),
    (12.2, -4.3, 4), (15.0, -4.5, 4), (19.2, -4.7, 5), (22.6, -6.0, 4), (17.2, -7.2, 3), (20.8, 12.0, 3)]


def stamp(size):
    """Offsets and strengths of the texels of a jewel: 1 in its bright middle, less on its rim, least on rounded corners."""
    reach = (size - 1) / 2
    cells = [(int(x), int(y)) for x in range(size) for y in range(size)]
    result = []
    for x, y in cells:
        far = np.hypot(x - reach, y - reach) / max(size / 2, 1)
        if far <= 1.0 or size == 2:
            result.append((x - (size - 1) // 2, y - (size - 1) // 2, 1.0 if far <= 0.62 or size == 2 else 0.35 if size == 3 and far > 0.9 else 0.8))
    return result


def jewel(colour, mask, across, up, at, size, bright, deep, strength=1.0):
    """Sets one jewel on the texture, squarely on its texels: a round spot of so few texels is only round
    if all are alike. `across` and `up` tell each texel's place on the fish, `at` is that of the jewel."""
    where = np.where(mask, np.hypot(across - at[0], up - at[1]), np.inf)
    if where.min() > 0.6:
        return
    if isinstance(size, tuple):     # a dash
        line, _ = paintkit.segment_distance(across, up, (at[0] - size[0], at[1] - size[1]), (at[0] + size[0], at[1] + size[1]))
        for reach, tone in ((0.62, deep), (0.34, bright)):
            colour[mask & (line < reach)] = tone
        return
    row, column = np.unravel_index(np.argmin(where), where.shape)
    for x, y, share in stamp(size):
        r, c = row + y, column + x
        if 0 <= r < HEIGHT and 0 <= c < WIDTH and mask[r, c]:
            tone = np.asarray(bright, float) if share == 1.0 else np.asarray(deep, float)
            colour[r, c] = mix(colour[r, c], tone, strength * share)


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def flank_jewels(colour, mask, d, h, t):
    """One jewel in the middle of each scale, from the gill cover to the tail."""
    for number in range(-6, 5):
        for column in range(9, 32):
            at = (column + 0.5 - 0.5 * (number % 2)) * COLUMN
            height = ROW_ZERO - number * np.interp(at, *ROW_WIDTH)
            where = np.where(mask, np.hypot(d - at, h - height), np.inf)
            row, place = np.unravel_index(np.argmin(where), where.shape)
            if where[row, place] > 0.6 or at > 80.6:
                continue
            edge = np.interp(height - SNOUT, [-12, -8, 2, 8, 14], [22.5, 24.5, 28.8, 28.6, 27.0]) + 1.2
            girth = t[row, place]
            if at < edge or girth < 0.10 or girth > 0.84:
                continue
            chance = paintkit.cell_random(column, number + 40, 5)
            low, high = step(0.58, 0.82, girth), step(0.32, 0.14, girth)
            bright = mix(mix(np.array(JEWEL, float), GREEN, 0.75 * high), BLUE, 0.80 * low)
            deep = mix(mix(np.array(RIM, float), (58, 160, 132), 0.75 * high), (92, 104, 158), 0.85 * low)
            size = 3 if girth < 0.20 or girth > 0.70 or at > 73 or chance < 0.12 else 4
            strength = 1.0 - 0.45 * low - 0.15 * high
            jewel(colour, mask, d, h, (at, height), size, bright, deep, strength)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = np.where(head[..., None], mix(ramp(t, *FACE), ramp(t, *SKIN), 0.35 * step(18, 27, d)), ramp(t, *SKIN))
    # Large, soft clouds of darker and brighter red, and a browner stern.
    colour *= (1 + 0.14 * (noise(d * 0.16, t * 6, 1) - 0.5) + 0.05 * (noise(d * 0.6, t * 22, 2) - 0.5))[..., None]
    colour = mix(colour, colour * (0.80, 0.92, 0.90), np.maximum(step(52, 72, d) * step(1.0, 0.6, t), 0.8 * step(0.50, 0.30, t)))
    # Scales: each a little darker along its free, rounded edge.
    number, _, across, cx = scale_place(d, h)
    rim = (np.abs(across) / 1.0) ** 3 + (np.abs(cx - 0.5) / 0.5) ** 3 > 0.80
    colour *= (1 - 0.10 * (rim & ~head) * step(0.88, 0.74, t) * step(82, 79, d))[..., None]
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.86, 0.94, 0.98, 1.05, 1.04, 0.98, 0.95, 1.0])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.24 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.075) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.22 * step(0.045, 0.015, t) * (d > 27) * (d < 71) - 0.16 * step(0.955, 0.985, t) * (d > 57) * (d < 71))[..., None]
    # The blotch in the middle of the flank, and the weak one at the root of the tail.
    cloud = 0.35 * (noise(d * 0.7, h * 0.7, 4) - 0.5)
    colour = mix(colour, BLACK, 0.90 * step(1.25, 0.60, np.hypot((d - 53.6) / 3.7, (y - 6.0) / 3.9) + cloud))
    colour = mix(colour, (114, 28, 34), 0.95 * step(80.2, 82.6, d))      # over into the red of the fin
    colour = mix(colour, BLACK, 0.52 * step(1.30, 0.55, np.hypot((d - 79.4) / 2.0, (y - 1.4) / 4.0) + cloud))
    colour = paint_face(colour, d, y, k, ring, t)
    flank_jewels(colour, mask & (ring >= GILL_RING + 1), d, h, t)
    for at, height, size in HEAD_JEWELS:
        jewel(colour, mask & head, d, y, (at, height), size, JEWEL, RIM)
    return paint_gill_spot(colour, d, y, head)


def paint_gill_spot(colour, d, y, head):
    """The black spot of the gill cover, set in a gold and turquoise crescent behind and an orange one before."""
    far = np.hypot((d - 25.0) / 2.35, (y - 5.4) / 2.8)
    behind = d > 25.0
    colour = np.where((head & (far < 1.34) & ~behind & (y < 7.4))[..., None], mix(colour, (236, 92, 34), 0.60), colour)
    colour = np.where((head & (far < 1.26) & behind)[..., None], ramp(y, [3.0, 5.0, 7.5], [(226, 160, 62), (222, 192, 92), (104, 214, 188)]), colour)
    return np.where((head & (far < 1.0))[..., None], BLACK, colour)


def paint_face(colour, d, y, k, ring, t):
    """Lips, cheek, the edges of the gill cover and the nostril, from the same reds."""
    head, sides = ring <= GILL_RING, step(0.93, 0.78, t)
    # the dark mask from the lips over the eye to the nape
    colour = mix(colour, (66, 36, 33), 0.74 * head * step(3.2, 0.4, np.abs(y - np.interp(d, [0, 5, 12, 20], [2.4, 3.6, 6.4, 11.5]))) * step(24, 12, d))
    # Cheek and gill cover: relief from soft light and shade on either side of the bone between them.
    edge = [(16.2, 6.0), (17.4, 2.0), (17.2, -2.6), (15.6, -5.8), (12.0, -6.6)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-6.6, -5.8, -2.6, 2.0, 6.0], [12.0, 15.6, 17.2, 17.4, 16.2])
    colour = mix(colour, (120, 24, 28), 0.62 * head * sides * step(0.62, 0.20, line))
    colour = mix(colour, (250, 74, 50), 0.50 * head * sides * behind * step(0.5, 0.8, line) * step(1.9, 0.9, line))
    colour = mix(colour, (246, 66, 44), 0.35 * head * sides * step(3.6, 1.0, np.hypot(d - 21.4, (y + 3.4) * 0.8)))
    # the rim of the gill cover, a bright line before the dark crease
    colour = mix(colour, (112, 22, 28), 0.65 * (head & (ring > GILL_RING - 0.06) & (k > 1.5) & (k < 4.9)))
    # throat: the fold below the gill cover
    fold, _ = polyline_distance(d, y, [(24.0, -8.8), (20.0, -9.0), (14.5, -7.9)])
    colour = mix(colour, (152, 30, 32), 0.45 * head * sides * step(0.6, 0.2, fold))
    # Lips: thick, a little paler than the snout behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.6, 5.6], [1.55, 1.35, 0.7])
    upper = head & (y >= cleft - 0.25) & (d < 6.0)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (176, 62, 52), 0.80 * lip)
    colour = mix(colour, (52, 28, 28), 0.60 * (upper & ~lip & (y < cleft + height + 0.5)))
    colour = mix(colour, (54, 16, 20), 0.85 * (head & (np.abs(y - cleft) < 0.30) & (d < 6.2)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (58, 30, 30), 0.50 * head * step(1.55, 1.15, socket))
    return mix(colour, (30, 16, 18), 0.8 * (head & (np.hypot(d - 5.6, y - 3.9) < 0.42)))


def paint_jaw(mask, attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(184, 62, 52), (188, 50, 42), (212, 46, 38), (228, 62, 46)])
    colour = mix(colour, (104, 26, 28), 0.55 * (np.abs(k - 0.62) < 0.13) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (54, 16, 20), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """Large black pupil in a thin ring of gold and red, a dark iris round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(112, 34, 32), (56, 34, 34)])
    colour = np.where((radius > 0.98)[..., None], (76, 36, 34), colour)
    colour = np.where((radius < 0.73)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(226, 150, 66), (196, 62, 42)]), colour)
    colour = np.where((radius < 0.57)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.27)[..., None], (238, 242, 246), colour)


FIN = ([0.0, 0.25, 0.6, 1.0], [(120, 28, 34), (164, 28, 36), (196, 30, 38), (214, 34, 40)])
EDGE = (252, 58, 54)            # the narrow bright margin
THIN = 0.26                     # half a ray


def paint_fin(m, rays, p, q, dark, margin, seed, spines=0):
    """Red membrane, dark at the base, with darker rays and a narrow bright margin."""
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    colour = ramp(m.along, *FIN)
    colour = mix(colour, (74, 32, 34), dark * step(0.55, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, THIN + 0.06, THIN)
    colour = mix(colour, colour * (0.66, 0.62, 0.66), lines * step(0.7, 1.3, m.gap) * step(0.03, 0.15, m.along))
    colour = mix(colour, EDGE, 0.90 * step(margin + 0.15, margin - 0.15, edge))
    return colour, edge


def fin_jewels(colour, mask, p, q, rays, cells, places, size, strength=0.95, tones=((112, 226, 240), (92, 176, 222))):
    """Jewels on the membranes between the rays, at the given shares of their height."""
    rays = np.asarray(rays, float)
    for i in cells:
        base, tip = (rays[i] + rays[i + 1]) / 2
        for number, place in enumerate(places):
            at = base + (tip - base) * (place + (0.06 if i % 2 else -0.06))
            jewel(colour, mask, p, q, at, size, *tones, strength[number] if isinstance(strength, tuple) else strength)


def paint_dorsal(m, mask, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays = dorsal_rays()
    colour, _ = paint_fin(m, rays, p, q, np.interp(p, [50, 75], [0.85, 0.45]), 0.95, 7, spines=SPINES - 1)
    fin_jewels(colour, mask, p, q, rays, range(1, SPINES + SOFT - 5), (0.24, 0.52), 3)
    fin_jewels(colour, mask, p, q, rays, range(2, SPINES + SOFT - 5, 2), (0.76,), 2, 0.8)
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.24 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 28 + 0.40 * (q - top(28))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > 28.2) & (p < 70.4)
    colour = np.where((root & (m.cell < 0))[..., None], FIN[1][0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q):
    rays = anal_rays()
    colour, _ = paint_fin(m, rays, p, q, 0.30, 0.80, 11, spines=ANAL_SPINES - 1)
    fin_jewels(colour, mask, p, q, rays, range(2, len(rays) - 2), (0.22, 0.48), 3)
    fin_jewels(colour, mask, p, q, rays, range(3, len(rays) - 2, 2), (0.72,), 2, 0.8)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q):
    """The jewels run out from the scales into rows of smaller and smaller ones between the rays."""
    rays = caudal_rays()
    colour, _ = paint_fin(m, rays, p, q, 0.55, 0.95, 13)
    colour = mix(colour, (104, 26, 32), 0.35 * step(90, 82, p))
    fin_jewels(colour, mask, p, q, rays, range(1, len(rays) - 2), (0.33, 0.49, 0.65, 0.81), 2, (0.95, 0.80, 0.60, 0.40))
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q):
    """Clear and yellowish in life: here an amber close to the tone of the flank behind it, with darker rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(170, 46, 36), (194, 64, 38), (206, 82, 44), (210, 94, 52)])
    colour *= (1 + 0.05 * (noise(m.position * 20, m.along * 4, 14) - 0.5))[..., None]
    colour = mix(colour, (146, 44, 32), 0.60 * (m.ray < THIN) * step(0.7, 1.1, m.gap))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q):
    """Red, with the dark spine in front."""
    colour, _ = paint_fin(m, pelvic_rays(), p, q, 0.25, 0.5, 12)
    colour *= 0.70       # it looks up into the light
    colour = mix(colour, (96, 24, 34), 0.75 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (150, 54, 52)), ("gills", (134, 32, 30))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), mask, p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 28))), 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
