"""Electric yellow cichlid (Labidochromis caeruleus) of Lake Malawi: model, texture and animations.

    python tools/species/electric_yellow_cichlid.py            writes the three asset files
    python tools/species/electric_yellow_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 29 % of
the length deep, the scales end at 81 %, and the single dorsal fin runs from 28 to 73 %.

So small a fish gets few faces. They are spent on the round cross-section, the head with the step behind
its gill cover and the outline of the fins; lips, cheek, scales and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "electric_yellow_cichlid"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.3           # texels per percent
EYE_DENSITY = 3.6
SNOUT = 17.4            # height of the snout, which puts the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.6, -1.3, 1.7),
    (1.0, 2.5, -2.0, 2.2),
    (2.6, 4.0, -3.2, 2.9),
    (4.8, 6.0, -4.7, 3.7),
    (7.5, 8.2, -6.4, 4.5),
    (10.5, 10.3, -8.0, 5.1),
    (14.0, 12.2, -9.4, 5.6),
    (19.0, 13.8, -10.8, 6.1),
    (24.0, 15.2, -11.8, 6.5),
    (30.0, 16.3, -12.6, 6.7),
    (37.0, 16.5, -12.8, 6.6),
    (44.0, 16.0, -12.7, 6.2),
    (50.0, 15.0, -12.3, 5.7),
    (55.0, 13.6, -11.7, 5.1),
    (60.0, 11.9, -10.7, 4.5),
    (66.0, 9.6, -8.9, 3.7),
    (71.0, 7.6, -7.2, 3.1),
    (76.0, 5.9, -5.9, 2.5),
    (81.0, 5.1, -5.3, 1.8),
    (86.0, 5.2, -5.5, 0.0),
])
MOUTH_CORNER = 4.8
JOINTS = (50.0, 71.0, 81.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.46, 0.038), (0.81, 0.225), (1.00, 0.53), (0.72, 0.905)]
REAR_SHAPE = [(0.48, 0.045), (0.82, 0.230), (1.00, 0.53), (0.72, 0.895)]
TAIL_SHAPE = [(0.56, 0.065), (0.86, 0.245), (1.00, 0.52), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.80, 0.65, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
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


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


FOREHEAD_AT, CHEEK_AT = 11.0, 19.0
GILLS = [23.0, 24.2, 27.0, 27.6, 24.4, 20.5]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.82, 0.10), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17.5, 16.0], [(0.42, 0.025), (0.79, 0.155), (1.0, 0.57), (0.72, 0.88)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.45, 0.036), (0.82, 0.215), (1.0, 0.53), (0.73, 0.905)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(86.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.2, -1.0, 0.0, 0.4, -0.8, -2.2)
    end[:, 0] = (0, 0.28, 0.32, 0.32, 0.28, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.7, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.4, 0.25, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=13.0, y=SNOUT + 5.7, radius=2.85)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (204, 64), "dorsal_1": (90, 84), "dorsal_2": (1, 79), "anal": (156, 1), "pectoral": (210, 34), "pelvic": (177, 67),
          "eye": (231, 7), "jaw": (200, 113), "mouth": (249, 1), "gills": (224, 121)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 17, 9            # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines that lean back and rise quickly to an even height, then soft rays that run out into a point over the tail."""
    spines = spread([(29.6, 18.4), (32.6, 20.6), (37.0, 22.2), (43.0, 22.8), (50.0, 22.3), (57.0, 20.9), (63.0, 19.2), (67.6, 17.7)], SPINES)
    upper = spread([(70.0, 17.1), (76.0, 16.4), (81.6, 15.9), (84.8, 14.9)], 5)
    lower = spread([(84.8, 14.9), (81.0, 11.9), (77.8, 9.8), (75.2, 8.4)], 5)[1:]
    bases = np.concatenate([28.0 + 22.0 / SPLIT * np.arange(SPINES), np.linspace(64.6, 72.6, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 3


def anal_rays():
    """Three spines and eight soft rays, running out behind like the dorsal fin above, but rounder."""
    tips = [(58.6, -13.0), (61.0, -14.6), (63.8, -15.5), (67.0, -16.1), (71.0, -16.3), (75.0, -16.0), (78.8, -15.0), (81.2, -13.2), (80.6, -10.8), (77.8, -8.8), (75.2, -7.7)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(57.2, 72.2, len(tips)), tips)]


def caudal_rays():
    """A broad fan with an almost straight edge and softly rounded corners."""
    tips = spread([(94.6, 12.2), (96.8, 12.6), (98.3, 11.4), (99.4, 7.0), (100.0, 0.0), (99.4, -7.0), (98.3, -11.4), (96.8, -12.6), (94.6, -12.2)], 17)
    return [((81.0, AXIS + 4.8 * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, 17), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [9.0, 12.2, 15.6, 16.6, 14.8]), np.radians(21 * t - 4)
        base = np.array([0.0, 2.1 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out: a slender, pointed fin."""
    tips = [(12.6, 2.9), (19.6, 2.8), (15.4, 0.3), (12.0, -1.6), (9.2, -2.9), (6.8, -3.6)]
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
PECTORAL_ORIGIN = np.array([5.9, SNOUT - 4.6, z(28.8)])
PECTORAL_ALONG = unit([0.38, -0.08, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, SNOUT - 11.6, z(32.0)])
PELVIC_ALONG = unit([0.15, -0.20, 0.96])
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.028)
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
# The game halves the light on a flank that faces east or west, where a pure lemon yellow turns olive. So
# the yellow leans a little towards gold on the flank and is as bright as it can be; the back, which
# always lies in the light, carries the deeper tone of the living fish.

BLACK = (20, 18, 24)
SKIN = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00],
        [(230, 174, 22), (240, 186, 24), (252, 204, 28), (255, 215, 36), (255, 220, 42), (255, 221, 50), (255, 223, 68), (255, 230, 108)])
SHADE = (206, 138, 16)          # the yellow in a crease: deeper and warmer, never grey
LIGHT = (255, 246, 158)         # and where bone or scale catch the light
PALE = (232, 242, 226)          # the pale, faintly bluish hem of the black fins

ROW_ZERO = SNOUT + 0.2          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 50, 81], [2.75, 2.65, 1.90])
COLUMN = 2.27                   # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, *SKIN)
    # Large, soft clouds, and the warmer tone of the tail stalk.
    colour *= (1 + 0.05 * (noise(d * 0.16, t * 6, 1) - 0.5))[..., None]
    colour = mix(colour, (250, 192, 40), 0.40 * step(56, 74, d) * step(0.95, 0.70, t))
    # The bars that a dominant fish shows on its flank, hardly more than a breath.
    bars = np.maximum(0, np.cos(2 * np.pi * (d - 33.0) / 7.6)) * step(29, 32, d) * step(66, 58, d) * step(0.12, 0.25, t) * step(0.80, 0.55, t)
    colour = mix(colour, (214, 160, 26), 0.20 * bars)
    # Scales: each a little deeper along its free, rounded edge, and some with a glint in the middle.
    number, column, across, cx = scale_place(d, h)
    scaled = (~head) * step(0.06, 0.14, t) * step(0.93, 0.80, t) * step(82, 79, d)
    # Only the free edge is drawn, an arc that opens towards the head; a whole outline would look like brickwork.
    bow = cx + 0.42 * across ** 2
    colour = mix(colour, SHADE, 0.19 * ((bow > 0.80) & (bow < 1.12)) * scaled)
    colour = mix(colour, LIGHT, 0.10 * ((bow > 0.45) & (bow < 0.75)) * scaled)
    glint = (np.abs(across) < 0.45) & (np.abs(cx - 0.42) < 0.22)
    strength = step(0.35, 0.9, paintkit.cell_random(column, number + 40, 5)) * step(0.30, 0.42, t) * step(0.80, 0.68, t)
    colour = mix(colour, (255, 250, 206), 0.50 * glint * strength * scaled)
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.92, 0.96, 0.99, 1.02, 1.0, 0.95, 0.93, 0.97])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, (168, 104, 14), 0.62 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.085) & (k > 1.4) & (k < 4.6)))
    colour = mix(colour, SHADE, 0.45 * step(0.045, 0.015, t) * (d > 27) * (d < 73) + 0.35 * step(0.955, 0.985, t) * (d > 57) * (d < 73))
    return paint_face(colour, d, y, k, ring, t)


def paint_face(colour, d, y, k, ring, t):
    """Lips, cheek, the edges of the gill cover and the nostril, from the same yellow."""
    head, sides = ring <= GILL_RING, step(0.95, 0.80, t)
    # Cheek and gill cover: a cool, faintly green tinge, with relief from soft light and shade on either side of the bone between them.
    colour = mix(colour, (226, 206, 58), 0.45 * head * sides * step(5.5, 2.0, np.hypot(d - 21.5, (y + 1.0) * 0.8)))
    edge = [(17.6, 5.0), (18.8, 1.6), (18.7, -2.2), (17.6, -5.0), (15.4, -7.0), (12.6, -7.6)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-7.6, -7.0, -5.0, -2.2, 1.6, 5.0], [12.6, 15.4, 17.6, 18.7, 18.8, 17.6])
    colour = mix(colour, SHADE, 0.45 * head * sides * step(0.70, 0.25, line) * step(12.0, 16.0, d))
    colour = mix(colour, LIGHT, 0.40 * head * sides * behind * step(0.5, 0.8, line) * step(2.0, 0.9, line))
    colour = mix(colour, LIGHT, 0.45 * head * sides * step(3.0, 0.8, np.hypot(d - 11.6, (y + 1.0) * 1.1)))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, [1.0, 2.0, 3.0, 4.0, 5.0], [24.2, 27.0, 27.6, 24.4, 20.5]) - d
    colour = mix(colour, LIGHT, 0.70 * (head & (rim < 1.5) & (rim > 0.45) & (k > 1.7) & (k < 4.9)))
    colour = mix(colour, (170, 104, 14), 0.80 * (head & (rim <= 0.45) & (k > 1.5) & (k < 4.9)))
    # Throat: the fold below the gill cover.
    fold, _ = polyline_distance(d, y, [(23.0, -9.0), (19.0, -9.2), (13.5, -7.7)])
    colour = mix(colour, SHADE, 0.42 * head * sides * step(0.6, 0.2, fold))
    # Lips: thick, a little paler than the snout behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.6, 4.8], [1.45, 1.30, 0.8])
    upper = head & (y >= cleft - 0.25) & (d < 5.3)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (255, 234, 132), 0.70 * lip)
    colour = mix(colour, SHADE, 0.60 * (upper & ~lip & (y < cleft + height + 0.5)))
    colour = mix(colour, (96, 58, 18), 0.80 * (head & (np.abs(y - cleft) < 0.30) & (d < 5.4)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (190, 134, 24), 0.55 * head * step(1.55, 1.15, socket))
    return mix(colour, (112, 74, 20), 0.75 * (head & (np.hypot(d - 6.4, y - 4.9) < 0.42)))


def paint_jaw(mask, attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(255, 234, 132), (255, 226, 96), (255, 226, 84), (252, 234, 124)])
    colour = mix(colour, SHADE, 0.55 * (np.abs(k - 0.62) < 0.15) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (96, 58, 18), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """Large black pupil in a ring of bright yellow, a dark iris round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(120, 88, 26), (70, 52, 26)])
    colour = np.where((radius > 1.0)[..., None], (170, 122, 26), colour)
    colour = np.where((radius < 0.76)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(255, 236, 132), (250, 206, 62)]), colour)
    colour = np.where((radius < 0.55)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.56), np.abs(b - 0.56)) < 0.28)[..., None], (238, 242, 246), colour)


THIN = 0.27                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.7, 1.2, m.gap) * step(0.03, 0.15, m.along))


def paint_dorsal(m, mask, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: yellow at the foot, then the broad
    black band, and a narrow pale hem that is notched behind the tip of each spine."""
    rays = dorsal_rays()
    base = np.array([ray[0] for ray in rays])
    outline = np.array([ray[1] for ray in rays])
    front = outline[:SPINES + 5]
    edge, _ = polyline_distance(p, q, front)
    foot = q - top(p)
    colour = ramp(foot, [0.0, 1.5, 4.0, 9.0], [(214, 156, 22), (238, 190, 40), (246, 214, 74), (240, 216, 92)])
    colour = lined(colour, m, (204, 148, 30), 0.45)
    # Pale blue dashes on the membranes of the soft part.
    dash = (p > 70) & (np.abs(m.across - 0.5) < 0.30) & (np.abs((m.along * 6) % 1 - 0.5) < 0.28) & (m.along > 0.3)
    colour = mix(colour, (222, 238, 222), 0.60 * dash)
    # The band reaches down to the back in front and runs out in the first soft rays.
    lower = np.interp(p, [30, 36, 44, 56, 66, 74, 81], [9.0, 6.0, 5.0, 4.9, 4.6, 3.3, 0.9]) + 0.35 * ((m.ray < THIN) - 0.5)
    hem = np.interp(p, [28, 33, 70, 84], [0.9, 1.35, 1.35, 0.8])
    band = (edge < lower) & (edge >= hem)
    colour = np.where(band[..., None], mix(np.broadcast_to(np.array(BLACK, float), colour.shape), (58, 50, 40), 0.55 * (m.ray < THIN)), colour)
    colour = np.where(((edge < hem) & (p < 84))[..., None], ramp(p, [30, 60, 82], [(255, 244, 160), (255, 246, 164), (255, 232, 118)]), colour)
    limit = np.where(m.cell < SPINES - 1, 1 - 0.17 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 28 + 0.40 * (q - top(28))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > 28.2) & (p < base[-1, 0])
    colour = np.where((root & (m.cell < 0))[..., None], (222, 166, 22), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q):
    """Black with a pale hem, yellow only at its foot, and a round egg spot near the hind edge."""
    rays = anal_rays()
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays[:9]])
    foot = bot(p) - q
    colour = np.broadcast_to(np.array(BLACK, float), (*p.shape, 3)).copy()
    colour = lined(colour, m, (62, 62, 74), 0.65)
    yellow = step(2.6, 1.0, foot + 0.6 * (noise(p * 0.8, q * 0.8, 3) - 0.5) - 1.4 * step(66, 74, p))
    colour = mix(colour, (240, 200, 60), yellow)
    # Pale blue streaks between the hind rays, as the light catches them.
    streak = (np.abs(m.across - 0.5) < 0.26) * step(0.25, 0.40, m.along) * step(0.80, 0.66, m.along) * step(64, 70, p)
    colour = mix(colour, (150, 178, 206), 0.42 * streak)
    colour = np.where((edge < 0.75)[..., None], PALE, colour)
    spot = np.hypot(p - 76.6, q - SNOUT + 11.0)
    colour = mix(colour, (252, 206, 64), 1.0 * (spot < 1.05))
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.14 * np.clip(m.across, 0, 1), 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q):
    """Yellow like the body, paler towards its edge, with rays and faint pale dashes between them."""
    colour = ramp(p, [80, 85, 92, 100], [(246, 188, 38), (250, 204, 46), (250, 216, 72), (244, 218, 96)])
    colour = lined(colour, m, (210, 156, 32), 0.44)
    dash = (np.abs(m.across - 0.5) < 0.32) & (np.abs((p / 2.6 + 0.5 * (m.cell % 2)) % 1 - 0.5) < 0.30) & (p > 87) & (p < 97) & (np.abs(q - AXIS) < 9)
    colour = mix(colour, (255, 248, 196), 0.28 * dash)
    colour = mix(colour, (186, 142, 36), 0.45 * step(0.9, 0.5, np.minimum(m.position, 1 - m.position) * 16) * (p > 83))       # the first and last ray are the strongest
    return colour, m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q):
    """Clear and yellowish in life: here close to the tone of the flank behind it, with darker rays."""
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(222, 164, 26), (246, 200, 48), (252, 216, 78), (252, 226, 112)])
    colour = lined(colour, m, (204, 148, 32), 0.60)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q):
    """Black behind a white leading edge, yellow at the foot."""
    colour = np.broadcast_to(np.array(BLACK, float), (*p.shape, 3)).copy()
    colour = lined(colour, m, (74, 68, 60), 0.70)
    colour = mix(colour, (190, 142, 32), step(0.34, 0.16, m.along))     # it looks up into the light, unlike the flank
    (foot, spine), (_, tip) = pelvic_rays()[:2]
    front, _ = polyline_distance(p, q, [foot, spine, tip])
    colour = np.where((front < 0.52)[..., None], ramp(m.along, [0.0, 0.3, 1.0], [(214, 172, 62), (226, 226, 196), PALE]), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (226, 176, 120)), ("gills", (176, 108, 20))):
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

    # Cruising along the rocks: two beats a second that swell and ebb, two lively ones and two weaker
    # ones, while the pectoral fins go on sculling.
    swim = animkit.Clip(2.0, 64)
    for bone, degrees, lag in (("body", -1.5, 0), ("rear", 4.6, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.78 + 0.30 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 17 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.6, 1.2)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 7.1 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
