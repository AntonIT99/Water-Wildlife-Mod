"""Sardine cichlid (Cyprichromis leptosoma) of Lake Tanganyika: model, textures and animations.

    python tools/species/sardine_cichlid.py            writes the model, the animations and both textures
    python tools/species/sardine_cichlid.py --layout   writes textures that show the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the lower lip to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip lies at
SNOUT. Proportions are measured from photographs of living fish from the side and from the drawing of the type:
the body is 21 % of the length deep and 11 % wide, the eye 7 % across, the scales end at 82 %, and the single
dorsal fin runs from 27 to 72 %, low in front and highest over its hind end.

One model carries two textures. Females are silvery with a pink and violet sheen and have clear fins with a
breath of yellow at the edge. Males are violet with blue flecks, blue-black dorsal and anal fins hemmed with
light blue, and, in the form shown here, a bright yellow tail. The sheets of the fins are as large as the
male's; the female's texture leaves their ends clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, segment_distance, step

NAME = "sardine_cichlid"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 128
LENGTH = 1.6
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 18.6            # height of the snout, which puts the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -0.8, 1.2),
    (1.0, 1.6, -1.5, 1.6),
    (2.6, 2.4, -2.6, 2.1),
    (4.4, 3.2, -3.8, 2.6),
    (7.5, 4.5, -5.6, 3.4),
    (10.5, 5.7, -7.0, 4.0),
    (14.0, 6.9, -8.2, 4.5),
    (18.0, 8.0, -9.3, 5.0),
    (24.0, 9.3, -10.3, 5.4),
    (30.0, 10.1, -10.8, 5.6),
    (37.0, 10.2, -10.9, 5.5),
    (44.0, 9.8, -10.6, 5.2),
    (50.0, 9.1, -10.0, 4.8),
    (55.0, 8.3, -9.2, 4.4),
    (60.0, 7.3, -8.1, 3.9),
    (66.0, 5.9, -6.5, 3.3),
    (71.0, 4.9, -5.1, 2.8),
    (76.0, 4.1, -4.2, 2.2),
    (81.5, 3.7, -3.9, 1.6),
    (87.0, 3.9, -4.1, 0.0),
])
MOUTH_CORNER = 4.4
JOINTS = (50.0, 71.0, 81.5)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.48, 0.045), (0.84, 0.235), (1.00, 0.53), (0.70, 0.885)]
REAR_SHAPE = [(0.50, 0.050), (0.84, 0.240), (1.00, 0.53), (0.70, 0.880)]
TAIL_SHAPE = [(0.56, 0.065), (0.86, 0.245), (1.00, 0.52), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.35, 0.65, 0.50, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
    return SNOUT + 0.2 - np.asarray(d) * 1.3 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


FOREHEAD_AT, CHEEK_AT = 10.5, 18.0
GILLS = [21.0, 22.4, 25.2, 25.8, 22.6, 18.6]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.82, 0.14), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16.4, 15.0], [(0.42, 0.030), (0.80, 0.150), (1.0, 0.58), (0.70, 0.88)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.44, 0.022), (0.84, 0.08), (1.0, 0.58), (0.70, 0.88)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.46, 0.038), (0.83, 0.215), (1.0, 0.53), (0.71, 0.89)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.2, -1.0, 0.0, 0.4, -0.8, -2.2)
    end[:, 0] = (0, 0.28, 0.32, 0.32, 0.28, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.35, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.35, 0.2, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.4, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=11.8, y=SNOUT + 1.5, radius=3.5)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (270, 1), "dorsal_1": (1, 86), "dorsal_2": (340, 84), "anal": (340, 1), "pectoral": (340, 50), "pelvic": (440, 1),
          "eye": (450, 30), "jaw": (480, 60), "mouth": (480, 90), "gills": (490, 90)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 13, 13           # rays of the dorsal fin
DORSAL_START = 27.0
SPLIT = SPINES - 1              # the last spine stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Low spines that lean back and grow, then long soft rays that form a rounded lobe over the tail stalk."""
    spines = spread([(28.8, 12.6), (32.0, 14.8), (37.0, 16.4), (43.0, 17.3), (49.0, 17.7), (55.0, 17.7)], SPINES)
    soft = spread([(57.2, 17.6), (64.0, 16.9), (70.5, 15.4), (76.5, 13.0), (80.2, 10.6), (81.0, 8.8), (79.4, 7.0), (76.0, 5.6)], SOFT)
    bases = np.concatenate([np.linspace(DORSAL_START, JOINTS[0], SPINES), np.linspace(51.8, 72.0, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL_SPINES = 3
ANAL_START = 53.5


def anal_rays():
    """Three spines and eleven soft rays, with a rounded lobe behind like the dorsal fin above."""
    tips = spread([(55.0, -12.4), (57.4, -14.6), (60.5, -16.2), (64.5, -17.0), (69.0, -16.8), (73.4, -15.4), (77.2, -13.0), (78.4, -10.8), (77.0, -8.4), (73.8, -6.4)], 14)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(ANAL_START, 70.4, len(tips)), tips)]


def caudal_rays():
    """A forked fin with pointed lobes: its middle rays are two thirds as long as the outer ones."""
    half = [(97.8, 14.0), (100.0, 13.6), (99.2, 10.6), (97.2, 7.0), (94.8, 3.4), (93.4, 0.0)]
    tips = spread(half + [(d, -y) for d, y in half[-2::-1]], 19)
    return [((81.5, AXIS + 3.5 * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, 19), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A pointed fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [6.5, 9.0, 12.6, 15.4, 14.6]), np.radians(18 * t - 4)
        base = np.array([0.0, 1.5 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out: a slender, pointed fin."""
    tips = [(11.4, 2.4), (18.0, 2.4), (14.2, 0.2), (10.8, -1.4), (8.0, -2.4), (5.8, -3.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.1)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, SPLIT], pad=0.5, embed=1.6),
        "dorsal_2": Fin(second, [0, 5, 9, len(second) - 1], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 4, 9, 13], pad=0.5, embed=1.5),
        "caudal": Fin(caudal_rays(), [0, 2, 6, 9, 12, 16, 18], pad=0.5, embed=1.2),
        "pectoral": Fin(pectoral_rays(), [0, 3, 9], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.9, SNOUT - 3.4, z(27.0)])
PECTORAL_ALONG = unit([0.36, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 9.9, z(30.0)])
PELVIC_ALONG = unit([0.16, -0.36, 0.92])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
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
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and
# is told the sex as `male`. The game halves the light on a flank that faces east or west, so the flank is
# painted brighter than a photograph shows it, and tinted: plain silver would turn into grey.

GIRTH = [0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00]     # from the back to the belly
SKIN = {"female": [(142, 114, 124), (164, 132, 142), (206, 168, 180), (244, 204, 210), (255, 216, 212), (255, 222, 222), (240, 236, 250), (238, 250, 255)],
        "male": [(82, 60, 92), (98, 74, 112), (134, 104, 156), (180, 142, 198), (216, 166, 200), (238, 182, 196), (236, 208, 230), (230, 234, 252)]}
SHADE = {"female": (158, 116, 134), "male": (98, 64, 112)}       # a crease or the edge of a scale
LIGHT = {"female": (255, 250, 250), "male": (238, 232, 255)}     # where bone or scale catch the light
FLECK = {"female": (226, 222, 255), "male": (112, 142, 255)}     # the gleam in the middle of the scales
YELLOW = (255, 212, 22)

ROW_ZERO = SNOUT - 0.1          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 50, 81], [2.05, 1.95, 1.35])
COLUMN = 1.75                   # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def paint_skin(mask, attrs, male):
    sex = "male" if male else "female"
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[sex])
    colour *= (1 + 0.05 * (noise(d * 0.16, t * 6, 1) - 0.5))[..., None]
    # A violet and blue sheen lies along the upper flank, strongest behind the head.
    sheen = step(0.12, 0.24, t) * step(0.46, 0.32, t) * step(80, 40, d)
    colour = mix(colour, (142, 118, 244) if male else (206, 190, 250), (0.38 if male else 0.42) * sheen)
    # Scales: only the free edge is drawn, an arc that opens towards the head.
    number, column, across, cx = scale_place(d, h)
    scaled = (~head) * step(0.06, 0.14, t) * step(0.90, 0.74, t) * step(83, 79, d)
    bow = cx + 0.42 * across ** 2
    colour = mix(colour, SHADE[sex], (0.30 if male else 0.22) * step(1.0, 0.45, t) * ((bow > 0.78) & (bow < 1.14)) * scaled)
    # The gleam in the middle of the scales joins up to lines along the rows; one row shines most.
    glint = np.abs(across) * 0.8 + np.abs(cx - 0.36) * 1.5 < 0.62
    strength = 0.35 + 0.65 * step(0.25, 0.85, paintkit.cell_random(column, number + 40, 5))
    where = step(0.13, 0.22, t) * step(0.72, 0.52, t) * step(78, 66, d)
    colour = mix(colour, FLECK[sex], (0.62 if male else 0.46) * glint * strength * where * scaled)
    row = (number == -2) & (np.abs(across) < 0.55) & (cx > 0.12) & (cx < 0.66)
    colour = mix(colour, (206, 208, 255) if male else (255, 250, 255), (0.60 if male else 0.45) * row * step(24, 30, d) * step(74, 62, d) * scaled)
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.94, 0.97, 1.0, 1.02, 1.0, 0.96, 0.95, 0.98])[..., None]
    if male:    # the yellow of the tail runs out over the end of its stalk, scale by scale
        run = d + 1.6 * (paintkit.cell_random(column, number, 9) - 0.5)
        colour = mix(colour, (250, 190, 40), 0.90 * step(74.5, 81.0, run))
    # The flesh runs out into the fin in the fin's own tone.
    colour = mix(colour, (252, 206, 26) if male else (230, 202, 202), 0.90 * step(80.5, 85.0, d))
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, SHADE[sex], 0.65 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 4.6)))
    colour = mix(colour, SHADE[sex], 0.35 * step(0.045, 0.015, t) * (d > DORSAL_START) * (d < 73))
    return paint_face(colour, d, y, k, ring, t, male)


def paint_face(colour, d, y, k, ring, t, male):
    """Snout, cheek, the edges of the gill cover, lips and nostril."""
    sex = "male" if male else "female"
    shade, light = SHADE[sex], LIGHT[sex]
    head, sides = ring <= GILL_RING, step(0.95, 0.80, t)
    # The head shines like metal: silver on cheek and gill cover, blue on a male's snout and forehead.
    plate = head * step(0.30, 0.42, t) * sides
    colour = mix(colour, (218, 218, 246) if male else (248, 234, 238), 0.70 * plate)
    colour = mix(colour, (92, 104, 232) if male else (196, 170, 196), (0.60 if male else 0.35) * head * step(20, 9, d) * step(0.42, 0.26, t))
    # Rosy gill cover, as the blood shines through, with a blue gleam above it.
    rose = np.hypot((d - 21.0) / 3.6, (y + 2.4) / 3.6)
    colour = mix(colour, (232, 158, 168) if not male else (196, 146, 206), 0.42 * head * step(1.0, 0.4, rose))
    gleam = np.hypot((d - 20.0) / 5.0, (y - 2.2) / 2.8)
    colour = mix(colour, (116, 146, 255) if male else (214, 208, 255), 0.55 * head * step(1.0, 0.2, gleam))
    # The bone between cheek and gill cover.
    edge = [(16.8, 2.4), (17.4, -0.4), (17.2, -3.2), (16.0, -5.4), (13.6, -6.6), (10.6, -6.4)]
    line, _ = polyline_distance(d, y, edge)
    colour = mix(colour, shade, 0.38 * head * sides * step(0.60, 0.25, line))
    colour = mix(colour, light, 0.45 * head * sides * step(2.6, 0.8, np.hypot(d - 11.0, (y + 3.9) * 1.2)))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, np.arange(6.0), GILLS) - d
    colour = mix(colour, light, 0.65 * (head & (rim < 1.35) & (rim > 0.42) & (k > 1.7) & (k < 4.9)))
    colour = mix(colour, shade, 0.80 * (head & (rim <= 0.42) & (k > 1.5) & (k < 4.9)))
    # Lips: thin, the upper one dusky.
    cleft = mouth(d) - SNOUT
    upper = head & (y >= cleft - 0.25) & (d < 4.9)
    lip = upper & (y < cleft + np.interp(d, [1.0, 4.4], [1.0, 0.6]))
    colour = mix(colour, (150, 140, 206) if male else (206, 164, 170), 0.60 * lip)
    colour = mix(colour, (62, 44, 66), 0.80 * (head & (np.abs(y - cleft) < 0.24) & (d < 4.9)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, shade, 0.50 * head * step(1.45, 1.12, socket))
    return mix(colour, (70, 48, 74), 0.75 * (head & (np.hypot(d - 5.6, y - 2.4) < 0.36)))


def paint_jaw(mask, attrs, male):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(190, 178, 226), (216, 214, 240), (228, 228, 244), (236, 238, 246)] if male else [(228, 190, 192), (246, 226, 226), (246, 238, 238), (252, 252, 250)])
    colour = mix(colour, SHADE["male" if male else "female"], 0.40 * (np.abs(k - 0.62) < 0.15) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (62, 44, 66), 0.6 * (k < 0.08))


def paint_eye(mask, attrs, male):
    """Large black pupil in a fine ring of gold, a silvery iris with a blue-green tinge, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(216, 232, 236), (166, 196, 206), (96, 116, 142)])
    colour = np.where((radius > 1.0)[..., None], (116, 86, 122) if male else (150, 122, 136), colour)
    colour = np.where((radius < 0.64)[..., None], (250, 232, 160), colour)
    colour = np.where((radius < 0.51)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.27)[..., None], (240, 244, 250), colour)


THIN = 0.20                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.6, 1.0, m.gap) * step(0.03, 0.15, m.along))


# What of the length of the sheet the female's fins fill, from the first ray to the last.
FEMALE_REACH = {"dorsal": ([0.0, 0.10, 0.45, 0.75, 1.0], [0.88, 0.72, 0.58, 0.60, 0.70]), "anal": ([0.0, 0.2, 0.6, 1.0], [0.90, 0.66, 0.62, 0.74]),
                "pelvic": ([0.0, 0.2, 0.6, 1.0], [0.80, 0.62, 0.72, 0.90])}


def paint_high(m, p, q, name, rays, spines, male):
    """Dorsal and anal fin. The male's are blue-black with slanting light blue streaks and a hem that is notched behind
    the tips of the spines; the female's are clear, here a pale rose, with a yellow edge."""
    reach = 1.0 if male else np.interp(m.position, *FEMALE_REACH[name])
    share = m.along / reach
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), [np.hypot(*np.subtract(*ray)) for ray in rays]) * reach
    below = (1 - share) * length        # distance from the edge
    between = np.clip(m.across, 0, 1)
    limit = np.where(m.cell < spines - 1, 1 - (0.70 / np.maximum(length, 1)) * between ** 0.8, 1 - 0.02 * np.sin(np.pi * between))
    if male:
        dorsal = name == "dorsal"
        colour = ramp(share, [0.0, 0.4, 1.0], [(46, 36, 76), (32, 32, 78), (24, 26, 64)] if dorsal else [(56, 84, 150), (40, 76, 160), (24, 34, 92)])
        colour = lined(colour, m, (20, 18, 44), 0.50)
        streak = (np.abs(between - 0.5) < 0.30) * step(0.16, 0.30, share) * step(0.90, 0.76, share)
        streak = streak * step(0.18, 0.50, noise(p * 0.42 + q * 0.30, q * 0.55, 7 if dorsal else 8))
        colour = mix(colour, (142, 186, 255) if dorsal else (84, 168, 240), 0.80 * streak)
        colour = np.where((below < 0.62 + length * (1 - limit))[..., None], (176, 212, 255), colour)
    else:
        colour = ramp(share, [0.0, 0.3, 0.75, 1.0], [(206, 174, 184), (228, 206, 210), (240, 224, 204), (244, 224, 150)])
        colour = lined(colour, m, (178, 146, 154), 0.55)
        colour = np.where((below < 0.60 + length * (1 - limit))[..., None], (236, 206, 84) if name == "anal" else (206, 170, 84), colour)
    return colour, (share <= limit) | (m.ray < THIN) & (share <= 1)


def paint_dorsal(m, mask, p, q, male, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays = dorsal_rays()
    colour, shown = paint_high(m, p, q, "dorsal", rays, SPINES, male)
    ahead = p < DORSAL_START + 0.5 * (q - top(DORSAL_START))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > DORSAL_START + 0.2) & (p < rays[-1][0][0])
    colour = np.where((root & (m.cell < 0))[..., None], SKIN["male" if male else "female"][0], colour)
    return colour, root | (m.cell >= first) & (m.cell <= last) & shown & ~ahead


def paint_anal(m, mask, p, q, male):
    colour, shown = paint_high(m, p, q, "anal", anal_rays(), ANAL_SPINES, male)
    return colour, m.inside & shown


def paint_caudal(m, mask, p, q, male):
    """Bright yellow with a narrow pale blue hem in the male; clear with whitish rays in the female."""
    outer = step(1.3, 0.6, np.minimum(m.position, 1 - m.position) * 18)       # the first and last rays are the strongest
    if male:
        colour = ramp(p, [80, 86, 93, 100], [(250, 192, 34), YELLOW, (255, 214, 28), (255, 220, 50)])
        colour = lined(colour, m, (232, 164, 16), 0.50)
        colour = np.where(((m.along > 0.945) & (p > 88))[..., None], (206, 214, 232), colour)
    else:
        colour = ramp(p, [80, 86, 93, 100], [(226, 188, 190), (232, 210, 206), (238, 224, 218), (242, 234, 232)])
        colour = lined(colour, m, (190, 160, 160), 0.55)
        colour = mix(colour, (242, 218, 150), 0.40 * step(0.5, 0.2, np.abs(m.across - 0.5)) * step(0.2, 0.5, m.along) * step(1.0, 0.75, m.along))
        colour = mix(colour, (202, 170, 172), 0.55 * outer * (p > 83))
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q, male):
    """Clear in life: here close to the tone of the flank behind it, with darker rays."""
    tones = [(150, 108, 160), (196, 152, 200), (214, 176, 214), (222, 192, 224)] if male else [(214, 170, 178), (238, 206, 206), (246, 222, 220), (248, 232, 230)]
    colour = lined(ramp(m.along, [0.0, 0.15, 0.6, 1.0], tones), m, (120, 86, 136) if male else (188, 148, 158), 0.60)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q, male):
    """Dark blue with a light front edge and yellow tips in the male, clear and shorter in the female."""
    share = m.along / (1.0 if male else np.interp(m.position, *FEMALE_REACH["pelvic"]))
    if male:
        colour = lined(ramp(share, [0.0, 0.25, 0.62, 0.74, 0.90], [(120, 104, 170), (44, 46, 98), (44, 52, 106), (120, 112, 84), (232, 196, 66)]), m, (34, 34, 70), 0.45)
        colour = mix(colour, (168, 200, 250), 0.80 * (segment_distance(p, q, *pelvic_rays()[0])[0] < 0.42) * step(0.75, 0.55, share))
    else:
        colour = lined(ramp(share, [0.0, 0.4, 1.0], [(196, 172, 180), (206, 188, 194), (218, 204, 184)]), m, (170, 142, 152), 0.50)
    return colour, m.inside & (share <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts, sex):
    faces, male = model.faces(), sex == "male"
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, male)[mask], True
    for name, plain in (("mouth", (206, 166, 166)), ("gills", (112, 72, 100))):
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
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL_START))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in open water, picking plankton: the pectoral fins scull by turns, the slender tail trails after.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 22 * sine(phase, 5, l)), s * 13 * sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising in the shoal: two even beats a second, most of the bend behind the middle.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 10.0, 105), ("caudal_fin", 14.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 9 * sine(phase, 1, l)), s * 5 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 4))
    fold_dorsal(swim, 1.0, 1.4)
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, sign * 6))
    fold_dorsal(dart, 3.0, 4.4)
    dart.hold("anal_fin", "position", (0, 2.6 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 6.0 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
