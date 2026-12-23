"""Zebra mbuna (Maylandia zebra) of Lake Malawi: model, textures of both sexes and animations.

    python tools/species/zebra_mbuna.py            writes the four asset files
    python tools/species/zebra_mbuna.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs from the side: the body is 30 % of the length
deep, the forehead steep and round, the scales end at 81 %, and the dorsal fin runs from 26 to 73 %.

One model carries two textures: the territorial male in pale blue with black bars, a dark face and egg spots,
and the common barred female, grey with faint broad bars and plain fins. It is a small fish of large groups and
gets few faces: they are spent on the round cross-section, the head and the outline of the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "zebra_mbuna"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 128
LENGTH = 1.92
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.2           # texels per percent
EYE_DENSITY = 2.8
SNOUT = 19.6            # height of the snout, which puts the belly at 0.12 units and the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.6, -2.9, 3.3),
    (1.0, 3.9, -3.7, 4.1),
    (2.4, 5.8, -4.7, 4.8),
    (4.2, 7.9, -5.8, 5.3),
    (6.0, 9.6, -6.7, 5.7),
    (9.0, 11.9, -8.1, 6.3),
    (12.0, 13.7, -9.3, 6.8),
    (18.0, 15.8, -11.1, 7.3),
    (25.0, 16.9, -12.4, 7.6),
    (31.0, 17.2, -13.1, 7.7),
    (38.0, 17.0, -13.4, 7.5),
    (44.0, 16.4, -13.2, 7.1),
    (50.0, 15.3, -12.5, 6.5),
    (56.0, 13.7, -11.2, 5.6),
    (62.0, 11.8, -9.4, 4.6),
    (68.0, 9.7, -7.3, 3.7),
    (73.0, 8.3, -5.8, 3.0),
    (77.0, 7.6, -5.0, 2.5),
    (81.0, 7.4, -4.7, 1.9),
    (86.0, 7.4, -4.7, 0.0),
])
MOUTH_CORNER = 6.0
JOINTS = (50.0, 73.0, 81.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.35               # height of the middle of the tail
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
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
    return SNOUT + 0.2 - np.asarray(d) * 1.8 / MOUTH_CORNER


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
GILLS = [23.5, 24.6, 26.8, 27.4, 24.0, 20.5]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.86, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16.5, 15.0], [(0.46, 0.028), (0.86, 0.130), (1.0, 0.57), (0.73, 0.915)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.028), (0.86, 0.13), (1.0, 0.56), (0.74, 0.905)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.50, 0.040), (0.90, 0.200), (1.0, 0.50), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(86.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.4, -1.0, 0.0, 0.4, -0.8, -2.4)
    tip = snout(0.5, [(0.52, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.7, 0.45, 0.15)     # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.4, [(0.48, 0.06), (0.87, 0.34)]),
        snout(4.2, [(0.47, 0.045), (0.87, 0.26)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=11.6, y=SNOUT + 5.6, radius=2.8)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (207, 1), "pectoral": (208, 60), "eye": (186, 2), "jaw": (191.5, 61), "mouth": (240, 94), "gills": (247, 94),
          "pelvic": (136, 71), "dorsal_1": (1, 93), "dorsal_2": (68, 91), "anal": (157, 95)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 18, 10           # rays of the dorsal fin
SPLIT = 12                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Many spines of nearly even height that lean back, then soft rays that run out into a point over the tail."""
    spines = spread([(27.6, 19.6), (29.8, 21.7), (34.0, 23.0), (41.0, 23.4), (49.0, 22.9), (57.0, 21.8), (64.4, 20.8)], SPINES)
    upper = spread([(66.6, 20.9), (73.0, 20.9), (79.0, 20.1), (84.0, 18.6)], 6)
    lower = spread([(84.0, 18.6), (81.0, 14.9), (78.4, 12.2), (76.2, 10.0)], 5)[1:]
    bases = np.concatenate([26.0 + 24.0 / SPLIT * np.arange(SPINES), np.linspace(61.6, 73.0, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 3


def anal_rays():
    """Three spines and eight soft rays, drawn out to a point like the dorsal fin above."""
    tips = [(59.4, -13.6), (62.2, -15.4), (65.4, -16.2), (69.0, -16.5), (73.4, -16.2), (77.6, -15.3), (81.6, -13.9), (82.4, -13.0), (79.8, -10.2), (77.6, -8.2), (76.0, -6.9)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(57.4, 72.8, len(tips)), tips)]


def caudal_rays():
    """A broad fan with blunt corners, very slightly hollow behind."""
    rays = []
    for t in np.linspace(-1, 1, 15):
        reach = np.interp(abs(t), [0, 0.3, 0.6, 0.86, 1], [97.0, 97.4, 98.8, 100.0, 97.8])
        rays.append(((81.0, AXIS + 5.7 * t), (reach, AXIS + 11.9 * np.sign(t) * abs(t) ** 0.92)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [9.5, 12.8, 16.8, 18.6, 16.6]), np.radians(20 * t - 4)
        base = np.array([0.0, 2.3 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out to a point."""
    tips = [(11.0, 3.0), (20.0, 2.2), (15.4, -0.2), (12.0, -2.0), (9.2, -3.1), (6.8, -3.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 7, 12, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 7, 10], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 2, 7, 12, 14], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.7, SNOUT - 4.4, z(28.4)])
PECTORAL_ALONG = unit([0.38, -0.12, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, SNOUT - 11.0, z(34.0)])
PELVIC_ALONG = unit([0.14, -0.27, 0.95])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(26)), z(26)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(57.4)), z(57.4)))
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

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    chin = Loft([foremost, jaw_ring(2.4, 1.01), jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.027)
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
# the sex. The game halves the light on a flank that faces east or west, so the skin is painted much
# brighter than it looks on a living fish.

GIRTH = [0.00, 0.10, 0.22, 0.42, 0.62, 0.80, 0.92, 1.00]      # from the back to the belly
SKIN = {"male": [(116, 172, 198), (132, 192, 216), (148, 216, 246), (156, 226, 255), (146, 214, 255), (132, 184, 238), (122, 150, 198), (112, 130, 176)],
        "female": [(120, 113, 102), (134, 127, 115), (160, 156, 150), (184, 186, 190), (198, 199, 204), (214, 210, 206), (224, 217, 205), (226, 218, 205)]}
BAR = {"male": np.array((30, 31, 44), float), "female": np.array((98, 88, 88), float)}
# The bars: place on the back, on the middle of the flank and at the lower end; half width; how far down they reach; strength.
BARS = {
    "male": [(25.6, 29.9, 32.0, 1.75, 0.86, 1.0), (32.8, 35.4, 36.6, 1.80, 0.86, 1.0), (41.2, 42.6, 43.0, 1.75, 0.84, 1.0), (49.4, 49.8, 49.8, 1.65, 0.82, 1.0),
             (57.2, 57.0, 56.8, 1.45, 0.78, 0.95), (64.6, 64.2, 64.0, 1.20, 0.72, 0.72), (71.6, 71.4, 71.2, 0.95, 0.66, 0.38)],
    "female": [(25.0, 28.8, 30.6, 2.2, 0.74, 0.62), (33.8, 36.2, 37.2, 2.5, 0.76, 0.72), (43.0, 44.2, 44.6, 2.5, 0.76, 0.72), (52.4, 52.8, 53.0, 2.4, 0.74, 0.70),
               (61.6, 61.6, 61.6, 2.2, 0.72, 0.66), (70.4, 70.2, 70.0, 2.0, 0.72, 0.58), (78.4, 78.4, 78.4, 1.7, 0.80, 0.46)]}
MESH = 6                        # size of a scale in texels, whose rows meet like the diamonds of a net


def bars(colour, d, t, form, seam):
    """`seam` keeps them off the head."""
    for index, (back, middle, low, half, reach, strength) in enumerate(BARS[form]):
        at = np.interp(t, [0.0, 0.42, 0.90], [back, middle, low]) + (0.8 if form == "male" else 0.5) * (noise(t * 13, d * 0.1, 30 + index) - 0.5)
        width = half * np.interp(t, [0.0, 0.08, 0.45, reach - 0.06, reach + 0.05], [0.72, 1.0, 1.0, 0.75, 0.30])
        soft = 0.30 if form == "male" else 0.75
        share = strength * step(width + soft, width - soft, np.abs(d - at)) * step(reach + 0.05, reach - 0.10, t)
        colour = mix(colour, BAR[form], share * seam)
    return colour


def paint_skin(mask, attrs, form):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[form])
    colour *= (1 + 0.10 * (noise(d * 0.18, t * 6, 1) - 0.5) + 0.05 * (noise(d * 0.7, t * 20, 2) - 0.5))[..., None]
    # The stern goes over into the tail, in the male a deeper blue.
    colour = mix(colour, (116, 178, 228) if form == "male" else (176, 168, 164), 0.55 * step(56, 80, d) * step(0.08, 0.22, t))
    # Scales: a paler middle and darker edges.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    net = ((xs + ys) % MESH == 0) | ((xs - ys) % MESH == 0)
    middle = ((xs + ys) % MESH == MESH // 2) & ((xs - ys) % MESH == MESH // 2)
    scaly = ~head * step(0.93, 0.80, t) * step(0.03, 0.12, t) * step(85.2, 82.4, d)
    colour *= (1 + ((0.05 if form == "male" else 0.035) * middle - (0.13 if form == "male" else 0.085) * net) * scaly)[..., None]
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.88, 0.94, 0.98, 1.03, 1.02, 0.98, 0.95, 0.98])[..., None]
    if form == "male":      # the breast is dusky
        colour = mix(colour, (84, 96, 138), 0.60 * step(0.78, 0.94, t) * step(56, 34, d))
    colour = bars(colour, d, t, form, 1.0 * ~head)
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.26 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.14 * step(0.045, 0.015, t) * (d > 26) * (d < 73) - 0.12 * step(0.955, 0.985, t) * (d > 57) * (d < 73))[..., None]
    colour = mix(colour, CAUDAL[form][0], 0.85 * step(82.6, 85.4, d))
    return np.where(head[..., None], paint_head(colour, d, y, k, ring, t, form), colour)


def stripe(d, y, points, widths):
    """1 inside a band along `points` whose half width changes along it."""
    line, way = polyline_distance(d, y, points)
    return step(0.28, -0.28, line - np.interp(way, np.linspace(0, 1, len(widths)), widths))


def paint_head(colour, d, y, k, ring, t, form):
    sides = step(0.94, 0.80, t)
    ex, ey = EYE["d"], EYE["y"] - SNOUT
    if form == "male":
        # Snout, cheek and throat are dark violet; the forehead and the nape above them carry the pale blue of the flank.
        dark = ramp(t, [0.0, 0.30, 0.55, 0.80, 1.0], [(84, 92, 128), (80, 84, 126), (92, 92, 144), (98, 100, 150), (92, 98, 138)])
        dark *= (1 + 0.12 * (noise(d * 0.4, y * 0.4, 9) - 0.5))[..., None]
        edge = np.interp(d, [0, 5.0, 9.5, 14.5, 18.0, 28.0], [4.0, 5.0, 5.8, 4.6, -1.6, -5.4])
        colour = mix(colour, dark, step(edge + 0.35, edge - 0.35, y))
        # the gilded turquoise of the gill cover
        shine = step(1.15, 0.55, np.hypot((d - 21.6) / 4.6, (y + 0.4) / 5.6)) * step(16.6, 17.8, d)
        colour = mix(colour, (112, 214, 222), 0.80 * shine)
        colour = mix(colour, (214, 226, 128), 0.60 * shine * step(0.55, 0.75, noise(d * 0.75, y * 0.75, 21)))
        # Bands of the forehead, both sides meeting on the midline: through the eyes, and two broken ones on the nape.
        colour = mix(colour, BAR[form], stripe(d, y, [(12.0, 5.8), (9.0, 8.2), (7.6, 10.4)], [1.5, 1.25, 1.15]))
        colour = mix(colour, BAR[form], stripe(d, y, [(15.6, 8.4), (13.2, 11.0), (12.4, 13.8)], [1.05, 1.0, 0.9]))
        colour = mix(colour, BAR[form], stripe(d, y, [(19.6, 6.2), (18.4, 9.4), (18.4, 12.6)], [0.9, 1.2, 0.9]))
        crease, light, lips, cleft_tone = (44, 46, 76), (138, 146, 200), (128, 142, 178), (28, 28, 44)
    else:
        colour = mix(colour, (142, 130, 126), 0.55 * step(17, 5, d) * step(0.80, 0.40, t))
        # the bars go on over the nape and through the eye, hardly darker than the skin
        colour = mix(colour, BAR[form], 0.42 * stripe(d, y, [(12.0, 5.6), (9.4, 8.2), (8.2, 10.8)], [1.4, 1.2, 1.1]))
        colour = mix(colour, BAR[form], 0.42 * stripe(d, y, [(19.6, 4.0), (18.0, 9.4), (17.2, 14.4)], [1.5, 1.7, 1.5]))
        shine = step(1.1, 0.5, np.hypot((d - 21.4) / 4.0, (y - 0.2) / 4.6)) * step(16.6, 17.8, d)
        colour = mix(colour, (150, 176, 190), 0.55 * shine)
        crease, light, lips, cleft_tone = (106, 94, 90), (226, 220, 216), (196, 182, 170), (70, 58, 56)
    # Cheek and gill cover: relief from soft light and shade on either side of the bone between them.
    line, _ = polyline_distance(d, y, [(16.4, 5.4), (17.3, 1.4), (17.0, -3.0), (15.0, -6.4), (11.0, -6.9)])
    behind = d > np.interp(y, [-6.9, -6.4, -3.0, 1.4, 5.4], [11.0, 15.0, 17.0, 17.3, 16.4])
    colour = mix(colour, crease, 0.60 * sides * step(0.75, 0.25, line))
    colour = mix(colour, light, 0.38 * sides * behind * step(0.55, 0.85, line) * step(1.9, 0.9, line))
    colour = mix(colour, light, 0.26 * step(3.4, 0.8, np.hypot(d - 12.6, y + 1.6)))
    # the soft rim of the gill cover, and the fold of the throat below it
    colour = mix(colour, crease, 0.62 * ((ring > GILL_RING - 0.085) & (k > 1.5) & (k < 4.9)))
    fold, _ = polyline_distance(d, y, [(23.0, -9.0), (19.0, -9.3), (13.5, -7.4)])
    colour = mix(colour, crease, 0.40 * sides * step(0.75, 0.25, fold))
    # Lips: thick, paler than the snout behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.8, 6.4], [2.1, 1.8, 0.7])
    upper = (y >= cleft - 0.25) & (d < 6.6)
    lip = upper & (y < cleft + height)
    colour = mix(colour, lips, 0.85 * lip)
    colour = mix(colour, crease, 0.55 * (upper & ~lip & (y < cleft + height + 0.6)))
    colour = mix(colour, cleft_tone, 0.80 * ((np.abs(y - cleft) < 0.33) & (d < 6.8)))
    socket = np.hypot(d - ex, y - ey) / EYE["radius"]
    colour = mix(colour, crease, (0.75 if form == "male" else 0.50) * step(1.50, 1.15, socket))
    return mix(colour, cleft_tone, 0.75 * (np.maximum(np.abs(d - 5.6), np.abs(y - 5.6)) < 0.44))      # nostril


def paint_jaw(mask, attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(136, 150, 186), (118, 130, 168), (96, 102, 144), (92, 98, 138)] if form == "male" else [(204, 190, 178), (196, 184, 174), (212, 204, 194), (224, 216, 204)]
    crease = (44, 46, 76) if form == "male" else (112, 98, 92)
    colour = ramp(k, [0.0, 0.5, 0.9, 2.0], tones)
    colour = mix(colour, crease, 0.55 * (np.abs(k - 0.72) < 0.14) * step(0.8, 1.8, d) * step(5.2, 3.6, d))      # fold under the lower lip
    # behind, below the lip, over into the skin of the throat
    colour = mix(colour, (94, 98, 144) if form == "male" else (206, 198, 192), step(2.6, 5.2, d) * step(0.35, 0.75, k))
    return mix(colour, crease, 0.7 * (k < 0.10))


def paint_eye(mask, attrs, form):
    """Black pupil in a thin golden ring; the iris round it is dark, as the band through the eye."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer, rim = ((34, 36, 52), (24, 25, 38)) if form == "male" else ((112, 104, 100), (74, 66, 66))
    gold = [(236, 176, 84), (246, 206, 130)] if form == "male" else [(236, 200, 122), (250, 226, 164)]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [np.array(outer) * 1.15, outer])
    colour = np.where((radius > 0.97)[..., None], rim, colour)
    colour = np.where((radius < 0.72)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], gold), colour)
    colour = np.where((radius < 0.55)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.36)[..., None], (236, 242, 246), colour)


THIN = 0.32                     # half a ray
# From the base to the tips.
CAUDAL = {"male": [(126, 188, 230), (124, 190, 234), (142, 208, 242), (174, 226, 244)], "female": [(168, 160, 156), (166, 158, 152), (174, 166, 156), (182, 174, 162)]}
DORSAL = {"male": [(142, 208, 246), (154, 220, 252), (164, 226, 254), (180, 234, 255)], "female": [(148, 140, 134), (160, 152, 144), (170, 162, 152), (176, 168, 158)]}
ANAL = {"male": [(130, 168, 214), (140, 188, 226), (150, 204, 236), (168, 218, 240)], "female": [(196, 186, 174), (190, 180, 168), (184, 174, 160), (186, 176, 162)]}
RAY = {"male": (0.72, 0.80, 0.87), "female": (0.82, 0.81, 0.80)}
EGG, EGG_RIM = (255, 206, 52), (226, 150, 40)


def paint_fin(m, tones, form, seed, spines=0):
    """Membrane with darker rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.65, 1.0], tones)
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, THIN + 0.05, THIN)
    return mix(colour, colour * RAY[form], lines * step(0.75, 1.35, m.gap) * step(0.03, 0.15, m.along))


def egg_spots(colour, p, q, spots, strength=1.0):
    for at, up, radius in spots:
        far = np.hypot(p - at, q - SNOUT - up)
        colour = mix(colour, EGG_RIM, strength * 0.75 * (far < radius + 0.45))
        colour = mix(colour, EGG, strength * (far < radius))
    return colour


def paint_dorsal(m, p, q, first, last, form):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour = paint_fin(m, DORSAL[form], form, 7, spines=SPINES - 1)
    edge, _ = polyline_distance(p, q, [tip for _, tip in dorsal_rays()])
    if form == "male":
        colour = mix(colour, (222, 246, 250), 0.70 * step(1.0, 0.5, edge) * (p < 78))
        colour = egg_spots(colour, p, q, [(80.6, 16.6, 0.42), (79.0, 14.2, 0.42)])
    else:
        # the bars reach a little way into the fin
        for back, *_ in BARS[form][1:6]:
            colour = mix(colour, BAR[form], 0.45 * step(2.6, 1.6, np.abs(p - back - 0.35 * (q - top(p)))) * step(0.40, 0.18, m.along))
        colour = mix(colour, (206, 200, 192), 0.55 * step(0.9, 0.4, edge) * (p < 78))
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 26 + 0.40 * (q - top(26))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > 26.2) & (p < 73.0)
    colour = np.where((root & (m.cell < 0))[..., None], DORSAL[form][0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, p, q, form):
    colour = paint_fin(m, ANAL[form], form, 11, spines=ANAL_SPINES - 1)
    edge, _ = polyline_distance(p, q, [tip for _, tip in anal_rays()])
    if form == "male":
        colour = mix(colour, (44, 50, 84), 0.65 * step(1.3, 0.6, edge) * (p > 60))
        colour = egg_spots(colour, p, q, [(79.0, -13.3, 0.95), (75.6, -12.1, 0.95), (71.8, -12.6, 0.85), (77.6, -9.7, 0.70)])
    else:
        colour = egg_spots(colour, p, q, [(77.2, -12.4, 0.60)], 0.45)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, p, q, form):
    colour = paint_fin(m, CAUDAL[form], form, 13)
    if form == "male":
        colour = mix(colour, (218, 244, 250), 0.45 * (np.abs(m.across - 0.5) < 0.22) * step(0.30, 0.55, m.along) * step(1.2, 1.7, m.gap))
        colour = mix(colour, (84, 122, 170), 0.45 * (np.minimum(m.position, 1 - m.position) < 0.045))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, p, q, form):
    """Clear in life: here in the tone of the flank behind it, dusky in the male."""
    tones = [(104, 126, 160), (118, 150, 184), (128, 168, 200), (142, 184, 212)] if form == "male" else [(196, 186, 172), (196, 186, 172), (200, 190, 174), (204, 194, 178)]
    colour = paint_fin(m, tones, form, 14)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, p, q, form):
    """Black with a pale blue leading edge in the male, clear and yellowish in the female."""
    tones = [(72, 82, 118), (58, 66, 98), (50, 56, 86), (54, 62, 92)] if form == "male" else [(166, 156, 134), (162, 152, 128), (158, 148, 124), (158, 149, 128)]
    colour = paint_fin(m, tones, form, 12)
    front = m.inside & (m.cell == 0) & (m.across < 0.5)
    colour = mix(colour, (160, 200, 224) if form == "male" else (182, 174, 156), 0.80 * front)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


PLAIN = {"male": (("mouth", (150, 104, 112)), ("gills", (54, 56, 84))), "female": (("mouth", (176, 122, 112)), ("gills", (128, 108, 104)))}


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
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 26))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering before its rocks: the pectoral fins scull by turns, the tail only trails after.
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

    # Cruising: two beats a second, one of them a little stronger, while the pectoral fins go on sculling.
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
    fold_dorsal(dart, 4.0, 3.4)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 7.9 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    for sex, texture in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{texture}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, sex)))
    check_layout(fish)
