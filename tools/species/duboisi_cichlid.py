"""Duboisi, the white-spotted cichlid of Lake Tanganyika (Tropheus duboisi): model, textures of old and young, animations.

    python tools/species/duboisi_cichlid.py            writes the four asset files
    python tools/species/duboisi_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 11 cm total length at real size: 16 units to the block, so 1.76 units from the snout to
the points of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the snout, `y` the height above the entity's origin, and the middle of the blunt
snout lies at SNOUT. Proportions are measured from photographs from the side: the body is a third of the length
deep, the forehead almost upright at first and then strongly curved, the mouth low, wide and overhung by the
snout, the scales end at 82 %, and the low dorsal fin runs from 27 to 76 %.

One model carries two textures: the grown fish, blue-headed and black-brown with one pale band, both sexes alike, and
the young one, black all over with pale blue dots.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "duboisi_cichlid"
TEXTURES = {"adult": NAME, "young": f"{NAME}_young"}
WIDTH, HEIGHT = 256, 256
LENGTH = 1.76
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.6           # texels per percent
EYE_DENSITY = 3.2
SNOUT = 26.0            # height of the snout, which puts the belly at 0.21 units and the tips of the long pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.6, -5.6, 4.6),
    (1.2, 5.6, -6.0, 5.3),
    (3.0, 9.0, -6.8, 6.0),
    (5.0, 11.7, -7.8, 6.6),
    (7.4, 14.1, -8.8, 7.0),
    (10.0, 15.9, -9.7, 7.3),
    (13.0, 17.4, -10.6, 7.6),
    (18.0, 18.9, -11.7, 7.9),
    (23.0, 19.6, -12.8, 8.1),
    (28.0, 19.8, -13.6, 8.2),
    (34.0, 19.6, -14.1, 8.1),
    (42.0, 18.5, -14.2, 7.6),
    (50.0, 16.4, -13.8, 6.8),
    (57.0, 13.6, -12.8, 5.8),
    (63.0, 10.7, -11.0, 4.8),
    (70.0, 7.3, -8.4, 3.6),
    (76.0, 4.6, -6.5, 2.7),
    (82.0, 3.3, -5.7, 2.0),
    (87.0, 3.3, -5.7, 0.0),
])
MOUTH_CORNER = 7.4
JOINTS = (50.0, 76.0, 82.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 1.2               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.52, 0.045), (0.91, 0.215), (1.00, 0.52), (0.70, 0.920)]
REAR_SHAPE = [(0.52, 0.050), (0.90, 0.225), (1.00, 0.51), (0.71, 0.905)]
TAIL_SHAPE = [(0.58, 0.065), (0.92, 0.240), (1.00, 0.50), (0.76, 0.840)]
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
    """Height of the line where the jaws meet: low on the head and almost level."""
    return SNOUT - 4.0 - np.asarray(d) * 0.8 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=2.2):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 5.0], [sweep, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 19.5
GILLS = [25.0, 26.0, 28.0, 28.4, 25.0, 21.0]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.54, 0.04), (0.86, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17.5, 15.5], [(0.54, 0.040), (0.86, 0.130), (1.0, 0.57), (0.73, 0.915)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.54, 0.040), (0.86, 0.13), (1.0, 0.56), (0.74, 0.905)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.50, 0.040), (0.90, 0.200), (1.0, 0.50), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.4, -1.0, 0.0, 0.4, -0.8, -2.4)
    front = [snout(0.0, [(0.55, 0.06), (0.90, 0.36)]), snout(1.2, [(0.54, 0.06), (0.89, 0.34)]), snout(3.0, [(0.53, 0.05), (0.88, 0.28)]), snout(5.0, [(0.53, 0.045), (0.87, 0.23)])]
    for ring, back in zip(front, (2.4, 1.8, 0.9, 0.2)):     # the lips stand back under the overhanging snout
        ring[WIDEST:, 2] += back
    return [
        *front,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 10, 12, 13
EYE = dict(d=13.2, y=SNOUT + 7.4, radius=3.2)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (1, 130), "pectoral": (60, 212), "eye": (232, 2), "jaw": (166, 214), "mouth": (240, 40), "gills": (247, 40),
          "pelvic": (152, 180), "dorsal_1": (59, 122), "dorsal_2": (136, 108), "anal": (62, 165)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 19, 10           # rays of the dorsal fin
SPLIT = 12                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A long row of low spines that lean back, then soft rays that run out into a point over the tail."""
    spines = spread([(28.2, 21.6), (30.8, 24.2), (35.5, 25.9), (42.0, 26.0), (49.0, 24.6), (57.0, 21.9), (65.4, 18.5)], SPINES)
    upper = spread([(67.4, 17.9), (74.0, 16.0), (82.0, 13.3), (89.4, 10.2)], 6)
    lower = spread([(89.4, 10.2), (85.0, 8.4), (81.4, 6.8), (79.0, 5.2)], 5)[1:]
    bases = np.concatenate([27.0 + 23.0 / SPLIT * np.arange(SPINES), np.linspace(63.2, 76.0, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 5


def anal_rays():
    """Five spines and seven soft rays, drawn out to a point like the dorsal fin above."""
    tips = [(60.4, -14.6), (62.8, -15.9), (65.6, -16.7), (68.6, -17.1), (71.8, -17.2), (75.4, -17.2), (79.6, -16.9), (84.0, -16.2), (87.0, -15.3), (83.6, -13.0), (80.6, -10.2), (78.2, -8.0)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(58.6, 75.6, len(tips)), tips)]


def caudal_rays():
    """Clearly hollow behind, with pointed corners."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        reach = np.interp(abs(t), [0, 0.25, 0.5, 0.75, 1], [92.4, 93.2, 95.2, 97.8, 100.0])
        rays.append(((82.0, AXIS + 4.3 * t), (reach, AXIS + 14.4 * np.sign(t) * abs(t) ** 0.98)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [9.5, 14.0, 20.5, 25.0, 22.5]), np.radians(17 * t - 2)
        base = np.array([0.0, 2.3 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out to a point."""
    tips = [(14.0, 3.2), (25.0, 2.4), (19.4, -0.4), (14.6, -2.4), (10.8, -3.6), (7.8, -4.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 7, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 8, 13, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 8, 11], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 8, 13, 16], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.6, SNOUT - 4.6, z(30.4)])
PECTORAL_ALONG = unit([0.36, 0.02, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.1, SNOUT - 12.2, z(33.5)])
PELVIC_ALONG = unit([0.16, -0.46, 0.88])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(27)), z(27)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(58.6)), z(58.6)))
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
                         [flat[k] - (1.0 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (1.0 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. The snout reaches out a little over it.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d, 5.0)
    foremost = jaw_ring(2.9, 0.86)
    chin = Loft([foremost, jaw_ring(5.6, 0.97), jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 5.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    for near, back in zip(chin.rings, chin.rings[1:]):
        jaw.add([near[0], near[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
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
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and on
# its age. The game halves the light on a flank that faces east or west, so the skin is painted
# brighter than it looks on a living fish.

GIRTH = [0.00, 0.10, 0.25, 0.45, 0.65, 0.82, 0.93, 1.00]      # from the back to the belly
SKIN = {"adult": [(70, 62, 66), (80, 70, 70), (96, 82, 80), (108, 91, 86), (106, 88, 82), (98, 82, 78), (88, 75, 74), (82, 71, 72)],
        "young": [(38, 39, 50), (41, 42, 53), (46, 47, 59), (50, 50, 62), (48, 49, 61), (45, 46, 58), (42, 43, 55), (41, 42, 53)]}
DOT, DOT_RIM = np.array((214, 234, 252), float), np.array((120, 142, 172), float)
MESH = 8                        # size of a scale in texels, whose rows meet like the diamonds of a net


def scale_cells(ys, xs):
    """Where the middle of the scale that each texel belongs to lies, seen from the texel, in percent (back, down),
    and the place inside the scale from 0 in the middle to 1 on its edge."""
    u, v = (xs + ys) // MESH, (xs - ys) // MESH
    dx, dy = (u + v + 1) * MESH / 2 - xs, (u - v) * MESH / 2 - ys
    return dx / DENSITY, dy / DENSITY, (np.abs(dx) + np.abs(dy)) / (MESH / 2)


def band(d, t):
    """How far inside the pale band a place is, in percent; negative outside."""
    middle = np.interp(t, [0.0, 0.15, 0.45, 0.75, 1.0], [36.6, 37.2, 39.0, 41.2, 42.8])
    half = np.interp(t, [0.0, 0.10, 0.30, 0.60, 0.85, 1.0], [3.4, 3.7, 4.1, 3.7, 3.0, 2.7])
    return half - np.abs(d - middle)


def dots(d, h):
    """Distance to the nearest pale dot of the young one, in dot radii. They stand in loose upright rows."""
    best = np.full(np.shape(d), np.inf)
    for i in range(17):
        for j in range(-8, 10):
            across, up, size = (paintkit.cell_random(i, j, seed) for seed in (3, 4, 5))
            at, height = 4.6 + 5.2 * i + 1.6 * (across - 0.5), 5.0 * (j + 0.5 * (i % 2)) + 2.0 * (up - 0.5)
            if i or height < 3:     # on the steep front of the snout they would be drawn out into streaks
                best = np.minimum(best, np.hypot(d - at, h - height) / (0.70 + 0.34 * size))
    return best


def dotted(colour, distance, allowed=1.0):
    colour = mix(colour, DOT_RIM, 0.60 * (distance < 1.40) * allowed)
    return mix(colour, DOT, (distance < 1.0) * allowed)


def paint_skin(mask, attrs, form):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[form])
    colour *= (1 + 0.12 * (noise(d * 0.18, t * 6, 1) - 0.5) + 0.05 * (noise(d * 0.7, t * 20, 2) - 0.5))[..., None]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    back, _, within = scale_cells(ys, xs)
    scaly = ~head * step(0.98, 0.88, t) * step(0.02, 0.08, t) * step(87.0, 85.0, d)
    if form == "adult":
        # the stern is darker than the flank
        colour *= (1 - 0.14 * step(52, 80, d))[..., None]
        # The band ends on whole scales: each is in or out by the place of its middle.
        inside = step(-0.35, 0.35, 0.65 * band(d + back, t) + 0.35 * band(d, t)) * ~head
        pale = ramp(t, [0.0, 0.10, 0.30, 0.48, 0.70, 1.0], [(236, 208, 96), (252, 226, 104), (255, 230, 126), (255, 241, 188), (250, 251, 246), (238, 242, 246)])
        colour = mix(colour, (52, 45, 48), 0.55 * step(-2.4, -0.4, band(d, t)) * ~head)
        shade = 1 - 0.30 * step(0.62, 1.0, within) * scaly * (1 - 0.72 * inside) + 0.13 * step(0.5, 0.1, within) * scaly * (1 - inside)
        colour = mix(colour, pale, inside) * shade[..., None]
        # lateral line: a row of pale dashes, the front part high on the flank
        line = np.where(d < 60, np.interp(d, [28, 38, 60], [11.8, 12.6, 7.4]), -99)
        colour = mix(colour, (170, 158, 146), 0.40 * (np.abs(y - line) < 0.24) * (np.floor(d * 0.75) % 2 == 0) * ~head * (1 - inside))
    else:
        colour *= (1 - 0.13 * step(0.62, 1.0, within) * scaly)[..., None]
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.90, 0.95, 0.99, 1.04, 1.02, 0.97, 0.94, 0.97])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.26 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.14 * step(0.045, 0.015, t) * (d > 27) * (d < 76) - 0.12 * step(0.955, 0.985, t) * (d > 58) * (d < 76))[..., None]
    colour = mix(colour, CAUDAL[form][0], 0.85 * step(84.0, 87.0, d))
    colour = np.where(head[..., None], paint_head(colour, d, y, h - SNOUT, k, ring, t, form), colour)
    if form == "young":
        clear = (np.hypot(d - EYE["d"], y - EYE["y"] + SNOUT) > EYE["radius"] * 1.75) & (d > 1.5) & ((np.abs(y - mouth(d) + SNOUT) > 2.6) | (d > 9.5))
        colour = dotted(colour, dots(d, h - SNOUT), clear & (d < 84))
    return colour


def ovals(d, y):
    """1 inside the dark middles of the scales on the head, some of which are missing and some joined."""
    result = np.zeros(np.shape(d))
    for i in range(14):
        for j in range(-6, 10):
            across, up, there = (paintkit.cell_random(i, j, seed) for seed in (13, 14, 15))
            if there > 0.24:
                at, height = 2.0 * i + 0.9 * (across - 0.5), 2.3 * (j + 0.5 * (i % 2)) + 0.8 * (up - 0.5)
                result = np.maximum(result, step(1.15, 0.85, np.hypot((d - at) / 0.84, (y - height) / (0.72 + 0.5 * there))))
    return result


def paint_head(colour, d, y, h, k, ring, t, form):
    sides = step(0.96, 0.84, t)
    ex, ey = EYE["d"], EYE["y"] - SNOUT
    if form == "adult":
        # Powder blue on cheek and gill cover, slaty on the snout and the forehead.
        blue = ramp(t, [0.0, 0.25, 0.50, 0.75, 1.0], [(104, 128, 168), (122, 156, 206), (146, 194, 250), (150, 200, 255), (138, 180, 228)])
        colour = mix(blue, (118, 136, 170), 0.70 * step(13.0, 3.5, d) * step(0.72, 0.40, t))
        colour *= (1 + 0.16 * (noise(d * 0.45, y * 0.45, 9) - 0.5))[..., None]
        # Mottling: many scales of the nape, the cheek and the gill cover have a dark oval middle.
        oval = ovals(d, h)      # by the way round the girth, so that they stay round on the crown
        nape = step(8.0, 11.5, d) * step(9.5, 12.0, y)
        cheek = step(5.6, 4.4, np.hypot(d - 14.6, (y + 0.6) * 0.95)) * step(ey - 3.4, ey - 4.4, y)
        cover = step(19.6, 20.2, d) * step(-9.5, -7.0, y)
        colour = mix(colour, (66, 68, 92), 0.70 * oval * np.maximum(np.maximum(nape, cheek), 0.85 * cover))
        # the nape goes over into the brown of the back
        colour = mix(colour, SKIN[form][1], 0.75 * step(19.0, 25.0, d) * step(8.0, 13.0, y))
        crease, light, lips, cleft_tone = (56, 68, 104), (176, 212, 250), (146, 164, 194), (44, 44, 60)
    else:
        colour = colour * 1.0
        crease, light, lips, cleft_tone = (24, 25, 34), (68, 70, 86), (62, 64, 78), (16, 16, 24)
    # Cheek and gill cover: relief from soft light and shade on either side of the bone between them.
    line, _ = polyline_distance(d, y, [(18.2, 6.6), (19.0, 2.0), (18.6, -4.0), (16.4, -8.2), (11.6, -8.6)])
    behind = d > np.interp(y, [-8.6, -8.2, -4.0, 2.0, 6.6], [11.6, 16.4, 18.6, 19.0, 18.2])
    colour = mix(colour, crease, 0.62 * sides * step(0.70, 0.25, line))
    colour = mix(colour, light, 0.42 * sides * behind * step(0.50, 0.80, line) * step(1.8, 0.9, line))
    colour = mix(colour, light, 0.24 * step(3.6, 0.8, np.hypot(d - 12.0, y + 3.0)))
    # the soft rim of the gill cover, paler before its dark edge, and the fold of the throat below it
    colour = mix(colour, light, 0.40 * ((ring > GILL_RING - 0.24) & (ring < GILL_RING - 0.09) & (k > 2.0) & (k < 4.6)))
    colour = mix(colour, crease, 0.70 * ((ring > GILL_RING - 0.085) & (k > 1.5) & (k < 4.9)))
    fold, _ = polyline_distance(d, y, [(23.5, -11.2), (19.5, -10.8), (13.5, -9.4)])
    colour = mix(colour, crease, 0.35 * sides * step(0.70, 0.25, fold))
    # Lips: thick, paler than the snout behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [2.0, 4.5, 8.2], [2.2, 2.0, 0.8])
    upper = (y >= cleft - 0.25) & (d < 8.3)
    lip = upper & (y < cleft + height)
    colour = mix(colour, lips, 0.80 * lip)
    colour = mix(colour, crease, 0.60 * (upper & ~lip & (y < cleft + height + 0.55)))
    colour = mix(colour, cleft_tone, 0.80 * ((np.abs(y - cleft) < 0.33) & (d < 8.5)))
    socket = np.hypot(d - ex, y - ey) / EYE["radius"]
    colour = mix(colour, crease, 0.60 * step(1.42, 1.12, socket))
    return mix(colour, cleft_tone, 0.75 * (np.maximum(np.abs(d - 6.8), np.abs(y - 4.6)) < 0.42))      # nostril


def paint_jaw(mask, attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(150, 166, 194), (134, 152, 184), (134, 164, 208), (134, 170, 216)] if form == "adult" else [(62, 64, 78), (52, 53, 66), (46, 47, 59), (42, 43, 54)]
    crease = (60, 72, 106) if form == "adult" else (24, 25, 34)
    colour = ramp(k, [0.0, 0.5, 0.9, 2.0], tones)
    colour = mix(colour, crease, 0.50 * (np.abs(k - 0.74) < 0.13) * step(3.0, 4.0, d) * step(7.0, 5.4, d))      # fold under the lower lip
    return mix(colour, crease, 0.7 * (k < 0.10))


def paint_eye(mask, attrs, form):
    """Black pupil in a thin golden ring; the iris round it is dark."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer, rim = ((74, 68, 74), (36, 38, 54)) if form == "adult" else ((44, 44, 56), (22, 22, 30))
    gold = [(214, 158, 88), (240, 200, 134)] if form == "adult" else [(150, 126, 96), (186, 164, 132)]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [np.array(outer) * 1.2, outer])
    colour = np.where((radius > 0.95)[..., None], rim, colour)
    colour = np.where((radius < 0.62)[..., None], ramp(b / EYE["radius"], [-0.6, 0.6], gold), colour)
    colour = np.where((radius < 0.47)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.34)[..., None], (232, 238, 246), colour)


THIN = 0.28                     # half a ray
# From the base to the tips.
CAUDAL = {"adult": [(76, 67, 70), (62, 58, 68), (56, 56, 70), (62, 68, 88)], "young": [(42, 43, 55), (40, 41, 53), (38, 39, 50), (44, 47, 60)]}
DORSAL = {"adult": [(74, 72, 86), (70, 76, 100), (66, 72, 94), (64, 66, 84)], "young": [(42, 43, 55), (40, 41, 53), (38, 39, 50), (42, 44, 56)]}
ANAL = {"adult": [(74, 74, 90), (72, 86, 120), (68, 80, 112), (62, 68, 90)], "young": [(42, 43, 55), (40, 41, 53), (38, 39, 50), (42, 44, 56)]}
RAYS = {"adult": np.array((116, 146, 198), float), "young": np.array((62, 66, 84), float)}
EDGE = {"adult": np.array((128, 164, 216), float), "young": np.array((80, 90, 114), float)}


def paint_fin(m, tones, form, seed, spines=0, shine=0.5, thin=THIN, dense=(0.75, 1.35)):
    """Dark membrane; the rays glint blue."""
    colour = ramp(m.along, [0.0, 0.3, 0.65, 1.0], tones)
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, thin + 0.05, thin)
    return mix(colour, RAYS[form], shine * lines * step(*dense, m.gap) * step(0.03, 0.18, m.along))


def fin_dots(colour, p, q, places):
    for at, up in places:
        colour = dotted(colour, np.hypot(p - at, q - SNOUT - up) / 0.85)
    return colour


def paint_dorsal(m, p, q, first, last, form):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour = paint_fin(m, DORSAL[form], form, 7, spines=SPINES - 1)
    edge, _ = polyline_distance(p, q, [tip for _, tip in dorsal_rays()])
    colour = mix(colour, EDGE[form], 0.60 * step(0.9, 0.4, edge) * (p < 88))
    if form == "young":
        colour = fin_dots(colour, p, q, [(d, float(top(d)) - SNOUT + 2.1 + 1.6 * (i % 2)) for i, d in enumerate(np.arange(32.0, 77, 5.4))])
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 27 + 0.40 * (q - top(27))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > 27.2) & (p < 76.0)
    colour = np.where((root & (m.cell < 0))[..., None], DORSAL[form][0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, p, q, form):
    colour = paint_fin(m, ANAL[form], form, 11, spines=ANAL_SPINES - 1, shine=0.65)
    edge, _ = polyline_distance(p, q, [tip for _, tip in anal_rays()])
    colour = mix(colour, EDGE[form], 0.55 * step(0.9, 0.4, edge) * (p < 86))
    if form == "young":
        colour = fin_dots(colour, p, q, [(64.5, -13.6), (69.6, -12.0), (74.6, -10.2)])
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, p, q, form):
    colour = paint_fin(m, CAUDAL[form], form, 13, shine=0.30, thin=0.36, dense=(0.95, 1.7))
    colour = mix(colour, EDGE[form], 0.45 * (np.minimum(m.position, 1 - m.position) < 0.035))
    if form == "young":
        colour = fin_dots(colour, p, q, [(86.6, 3.4), (87.4, -1.2), (86.6, -5.8)])
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, p, q, form):
    """Clear between dark rays in life: here in the tones of the flank behind it, blue at the base."""
    tones = [(104, 120, 152), (92, 88, 100), (84, 76, 82), (90, 82, 86)] if form == "adult" else [(48, 50, 63), (52, 53, 66), (56, 57, 70), (60, 62, 76)]
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], tones)
    lines = (m.ray < THIN) * step(0.75, 1.35, m.gap) * step(0.05, 0.2, m.along)
    colour = mix(colour, (44, 42, 52) if form == "adult" else (34, 35, 46), 0.62 * lines)
    return colour, m.inside & (m.along >= -0.02) & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, p, q, form):
    """Black with a bluish leading edge."""
    tones = [(64, 60, 68), (54, 52, 62), (48, 48, 60), (50, 52, 66)] if form == "adult" else CAUDAL[form]
    colour = paint_fin(m, tones, form, 12, shine=0.28)
    colour = mix(colour, EDGE[form], 0.70 * (m.inside & (m.cell == 0) & (m.across < 0.4)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


PLAIN = {"adult": (("mouth", (160, 104, 96)), ("gills", (50, 50, 66))), "young": (("mouth", (120, 84, 86)), ("gills", (26, 26, 36)))}


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, form)[mask], True
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at[:3], 0, SHARED, form), "dorsal_2": lambda *at: paint_dorsal(*at[:3], SHARED, len(whole), form),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q, form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha

# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 27))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering close to its rock: the pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 24 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second: two beats a second, one of them a little stronger, while the pectoral fins go on sculling.
    swim = animkit.Clip(1.0, 40)
    for bone, degrees, lag in (("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 11.0, 105), ("caudal_fin", 17.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.92 + 0.12 * sine(phase, 1, l / 2)) * sine(phase, 2, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 15 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.4, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 5.0, 4.2)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 8.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, texture in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{texture}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    check_layout(fish)
