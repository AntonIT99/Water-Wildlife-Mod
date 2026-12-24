"""White-spotted cichlid (Tropheus duboisi) of Lake Tanganyika, adult and young: model, textures and animations.

    python tools/species/white_spotted_cichlid.py            writes the asset files, with a second texture for the young
    python tools/species/white_spotted_cichlid.py --layout   writes textures that show the layout instead

An adult of 11 cm total length at real size: 16 units to the block, so 1.76 units from the snout to the end of the
tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance behind the
snout, `y` the height above the entity's origin, and the snout lies at SNOUT. Proportions are measured from photographs
from the side: body 31 % of the length deep and 17 % wide, forehead steep and round, a wide mouth low on the
head behind an overhanging upper lip, as in all that graze on rocks, and a hollow tail with pointed corners.

One model carries two textures: the adult, black with a blue-grey head and one pale band behind the pectoral fin,
and the young, blue-black all over with round white spots. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "white_spotted_cichlid"
TEXTURES = {"adult": NAME, "young": f"{NAME}_young"}
WIDTH, HEIGHT = 256, 256
LENGTH = 1.76
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.6           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 19.0            # height of the snout, which puts the belly at 0.10 units and the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.5, -3.0, 3.7),
    (1.0, 4.1, -3.6, 4.6),
    (2.4, 6.3, -4.4, 5.3),
    (4.2, 8.7, -5.3, 5.9),
    (7.2, 11.6, -6.6, 6.7),
    (10.0, 13.6, -7.7, 7.2),
    (15.0, 16.1, -9.6, 7.9),
    (20.0, 17.4, -11.2, 8.3),
    (25.0, 17.8, -12.4, 8.5),
    (31.0, 17.6, -13.2, 8.5),
    (38.0, 16.7, -13.4, 8.1),
    (44.0, 15.4, -13.0, 7.5),
    (50.0, 13.7, -12.0, 6.7),
    (56.0, 11.5, -10.6, 5.7),
    (62.0, 9.0, -8.7, 4.6),
    (68.0, 6.7, -6.5, 3.6),
    (72.0, 5.5, -5.2, 2.9),
    (76.0, 4.9, -4.5, 2.4),
    (80.0, 4.9, -4.4, 1.8),
    (85.0, 4.9, -4.4, 0.0),
])
MOUTH_CORNER = 7.2
JOINTS = (50.0, 72.0, 80.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.25               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.48, 0.040), (0.79, 0.125), (0.955, 0.290), (1.00, 0.53), (0.71, 0.915)]
REAR_SHAPE = [(0.48, 0.045), (0.78, 0.140), (0.945, 0.300), (1.00, 0.52), (0.72, 0.900)]
TAIL_SHAPE = [(0.54, 0.060), (0.80, 0.150), (0.950, 0.310), (1.00, 0.51), (0.76, 0.840)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.25, 0.60, 0.85, 0.75, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the snout, sloping down towards its corner."""
    return SNOUT - 1.9 - np.asarray(d) * 2.4 / MOUTH_CORNER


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


CHEEK_AT = 15.6
GILLS = [20.6, 21.0, 21.8, 22.8, 23.0, 20.6, 17.4]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.73, 0.100), (0.93, 0.250), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 14.6, 13.4], [(0.44, 0.030), (0.75, 0.105), (0.94, 0.250), (1.0, 0.57), (0.73, 0.915)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.43, 0.028), (0.74, 0.100), (0.94, 0.25), (1.0, 0.56), (0.74, 0.905)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.47, 0.038), (0.78, 0.120), (0.95, 0.280), (1.0, 0.52), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(85.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.4, -1.2, -0.4, 0.1, 0.4, -0.8, -2.4)
    tip = snout(0.0, [(0.46, 0.08), (0.75, 0.25), (0.92, 0.55)])
    tip[:3, 2] += (0.6, 0.45, 0.25)     # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(1.9, [(0.44, 0.05), (0.75, 0.17), (0.92, 0.42)]),
        snout(4.2, [(0.43, 0.035), (0.74, 0.130), (0.92, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(36.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=10.6, y=SNOUT + 4.4, radius=2.75)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (1, 108), "dorsal_1": (62, 108), "dorsal_2": (149, 108), "anal": (62, 160), "pectoral": (142, 172), "pelvic": (142, 214),
          "jaw": (62, 200), "eye": (228, 2), "mouth": (230, 30), "gills": (230, 40)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 18, 8           # rays of the dorsal fin
DORSAL_FROM = 25.0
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
    spines = spread([(26.8, 19.8), (28.8, 22.4), (33.0, 23.9), (41.0, 23.2), (49.0, 21.2), (57.0, 18.3), (64.0, 15.4)], SPINES)
    upper = spread([(66.4, 15.0), (72.0, 14.6), (77.5, 13.5), (83.0, 11.6)], 5)
    lower = spread([(83.0, 11.6), (79.4, 9.3), (77.0, 7.6), (75.0, 6.6)], 4)[1:]
    bases = np.concatenate([DORSAL_FROM + (JOINTS[0] - DORSAL_FROM) / SPLIT * np.arange(SPINES), np.linspace(62.4, 71.5, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 5


def anal_rays():
    """Five spines, more than most cichlids have, then soft rays drawn out to a point like the dorsal fin above."""
    tips = [(57.0, -13.0), (59.6, -14.4), (62.4, -15.2), (65.4, -15.5), (68.6, -15.4), (72.6, -15.0), (76.6, -13.9), (80.4, -12.2), (78.6, -9.6), (76.6, -7.6), (75.0, -6.2)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(55.0, 71.0, len(tips)), tips)]


def caudal_rays():
    """Hollow behind, with pointed corners."""
    rays = []
    for t in np.linspace(-1, 1, 15):
        reach = np.interp(abs(t), [0, 0.3, 0.6, 0.86, 1], [94.2, 94.8, 96.6, 99.0, 100.0])
        rays.append(((80.0, AXIS + 4.2 * t), (reach, AXIS + 12.6 * np.sign(t) * abs(t) ** 0.95)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [9.0, 12.5, 17.5, 21.5, 18.0]), np.radians(14 * t - 5)
        base = np.array([0.0, 1.9 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out to a point."""
    tips = [(12.0, 3.0), (21.0, 2.0), (15.8, -0.2), (12.0, -2.0), (9.2, -3.1), (6.8, -3.6)]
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
        "caudal": Fin(caudal_rays(), [0, 7, 14], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.4, SNOUT - 5.0, z(24.4)])
PECTORAL_ALONG = unit([0.36, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, SNOUT - 11.4, z(31.0)])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_FROM)), z(DORSAL_FROM)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(55.0)), z(55.0)))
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
        for js in ((0, 1, 2, 3), (0, 3, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[WIDEST], tip[WIDEST] * flip, lip[WIDEST] * flip, lip[WIDEST]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[WIDEST], lip[WIDEST] * flip, hinge[WIDEST] * flip, hinge[WIDEST]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[WIDEST], hinge[WIDEST] * flip, hinge[WIDEST + 1] * flip, hinge[WIDEST + 1]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (1.0 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (1.0 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. The upper lip hangs over it.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(1.3)
    chin = Loft([foremost, jaw_ring(3.4, 1.01), jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))])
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
# the age. The game halves the light on a flank that faces east or west, and a flat black would lose all form there.
# So black is painted as a dark tone with a cool sheen on the back and warm or blue scales on the flank.

GIRTH = [0.00, 0.10, 0.22, 0.42, 0.62, 0.80, 0.92, 1.00]      # from the back to the belly
SKIN = {"adult": [(42, 45, 62), (48, 50, 68), (66, 62, 74), (78, 70, 77), (74, 65, 71), (66, 57, 64), (58, 50, 58), (52, 46, 54)],
        "young": [(31, 35, 50), (36, 40, 58), (46, 52, 74), (53, 60, 84), (47, 53, 77), (39, 44, 65), (33, 37, 55), (30, 33, 49)]}
EDGE = {"adult": (30, 27, 37), "young": (21, 23, 37)}       # of the scales
SHEEN = {"adult": (120, 106, 110), "young": (72, 82, 113)}  # in their middle
CREASE = {"adult": (40, 46, 70), "young": (22, 25, 42)}
SCALE = 8                       # distance of the scales of a row in texels; the rows between stand half of it further on


def scales(size=SCALE):
    """Overlapping scales, each a disc that lies over the one behind it: how far a texel is from the rear edge of its
    scale, 0 on that edge to 1 in the middle, and how far behind the middle of its scale it lies, in texels."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    radius, half = 0.70 * size, size // 2
    inner, behind = np.zeros(xs.shape), np.zeros(xs.shape)
    # Centres stand on every other crossing of a grid of half the size; scales further ahead are laid on last.
    for step_x in (1, 0, -1, -2, -3):
        for step_y in (-1, 0, 1, 2):
            column, row = xs // half + step_x, ys // half + step_y
            dx, dy = xs - column * half, ys - row * half
            far = np.hypot(dx, dy) / radius
            own = ((column + row) % 2 == 0) & (far < 1)
            inner, behind = np.where(own, 1 - far, inner), np.where(own, dx, behind)
    return inner, behind


def band(colour, d, t, seam):
    """The pale band behind the pectoral fin: yellow above, white below, with an edge that follows the scales."""
    inner, behind = scales()
    d = d - 0.6 * behind / DENSITY       # whole scales are pale or dark, rather than parts of them
    middle = np.interp(t, [0.0, 0.45, 1.0], [32.0, 34.2, 36.2])
    half = np.interp(t, [0.05, 0.16, 0.45, 0.80, 0.93], [2.3, 3.0, 3.5, 3.1, 2.4])
    pale = ramp(t, [0.06, 0.18, 0.33, 0.48, 0.9], [(190, 158, 66), (238, 206, 96), (255, 242, 156), (255, 252, 226), (240, 246, 252)])
    pale *= (0.82 + 0.20 * step(0.05, 0.40, inner))[..., None]
    share = step(half + 0.35, half - 0.35, np.abs(d - middle)) * step(0.035, 0.07, t) * step(0.96, 0.92, t) * seam
    # dark skin is darkest right beside it
    colour = mix(colour, EDGE["adult"], 0.45 * step(half + 3.4, half + 0.4, np.abs(d - middle)) * seam)
    return mix(colour, pale, share)


def paint_skin(mask, attrs, age):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[age])
    colour *= (1 + 0.12 * (noise(d * 0.18, t * 6, 1) - 0.5) + 0.05 * (noise(d * 0.7, t * 20, 2) - 0.5))[..., None]
    # Scales: a sheen in the middle and dark edges.
    scale, _ = scales()
    scaly = ~head * step(0.97, 0.84, t) * step(0.02, 0.10, t) * step(84.0, 80.0, d) * (1.0 if age == "adult" else 0.7)
    colour = mix(colour, EDGE[age], 0.62 * step(0.30, 0.10, scale) * scaly)
    colour = mix(colour, SHEEN[age], 0.45 * step(0.25, 0.60, scale) * scaly * np.interp(t, [0.05, 0.4, 0.9], [0.5, 1.0, 0.6]))
    # Form: the middle of the flank catches the light, back and belly turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.92, 0.95, 1.0, 1.06, 1.03, 0.96, 0.92, 0.94])[..., None]
    if age == "adult":
        colour = band(colour, d, t, ~head)
    # Shadow behind the gill cover and where the fins stand on the body.
    colour *= (1 - 0.35 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 5.6)))[..., None]
    colour *= (1 - 0.14 * step(0.045, 0.015, t) * (d > DORSAL_FROM) * (d < 72))[..., None]
    colour = mix(colour, CAUDAL[age][0], 0.85 * step(80.6, 84.0, d))
    colour = np.where(head[..., None], paint_head(colour, d, y, k, ring, t, age), colour)
    if age == "young":
        colour = spots(colour, mask, [(d, 1.0), (t, 30.0)], SKIN_SPOTS)
    return colour


def paint_head(colour, d, y, k, ring, t, age):
    sides = step(0.94, 0.80, t)
    adult = age == "adult"
    if adult:
        # Blue-grey, darker and duller on the snout, brightest on cheek, gill cover and throat.
        colour = ramp(t, [0.0, 0.18, 0.45, 0.70, 0.90, 1.0], [(76, 86, 118), (88, 102, 142), (102, 122, 168), (112, 140, 190), (116, 142, 186), (112, 134, 172)])
        colour = mix(colour, (88, 98, 128), 0.75 * step(9.0, 2.0, d))
        colour *= (1 + 0.16 * (noise(d * 0.45, y * 0.45, 9) - 0.5))[..., None]
        light, lips, cleft_tone = (150, 184, 226), (126, 142, 172), (32, 34, 48)
        # Small dark scales in a pale blue net: on the nape down to behind the eye, and on the gill cover.
        dot = step(0.22, 0.45, scales(6)[0]) * step(0.10, 0.35, noise(d * 0.6, y * 0.6, 17))
        nape = step(-0.5, 1.5, y - np.interp(d, [5, 9, 13, 16, 21], [12.0, 9.8, 8.6, 5.4, 4.0]))
        cover = step(1.10, 0.90, np.hypot((d - 18.9) / 2.4, (y + 0.4) / 5.0))
        colour = mix(colour, (70, 66, 82), 0.62 * dot * np.maximum(nape, cover))
        # towards the back the blue of the nape goes over into the black of the shoulder
        colour = mix(colour, SKIN[age][1], step(11.5, 19.5, d) * step(4.0, 11.0, y))
        # the dark brown patch on the cheek below the eye, and the bright blue bones round it
        patch = np.hypot((d - 11.8 - 0.25 * (y + 1.6)) / 2.0, (y + 1.6) / 2.5)
        colour = mix(colour, (72, 72, 96), 0.60 * step(1.25, 0.60, patch + 0.7 * (noise(d * 0.9, y * 0.9, 23) - 0.5)))
        colour = mix(colour, light, 0.42 * step(0.4, 0.8, patch - 0.9) * step(2.0, 1.3, patch) * (y < 1.5))
    else:
        light, lips, cleft_tone = (82, 94, 134), (74, 84, 120), (14, 16, 28)
        colour = colour * (1 + 0.10 * (noise(d * 0.4, y * 0.4, 9) - 0.5))[..., None]
    crease = CREASE[age]
    # Cheek and gill cover: relief from soft light and shade on either side of the bone between them.
    line, _ = polyline_distance(d, y, [(15.0, 3.4), (15.8, 0.4), (15.6, -3.6), (13.8, -6.4), (11.0, -6.8)])
    behind = d > np.interp(y, [-6.8, -6.4, -3.6, 0.4, 3.4], [11.0, 13.8, 15.6, 15.8, 15.0])
    colour = mix(colour, crease, 0.62 * sides * step(0.75, 0.25, line))
    colour = mix(colour, light, 0.50 * sides * behind * step(0.50, 0.80, line) * step(1.6, 0.9, line))
    # the rim of the gill cover: a bright edge, then the dark gap
    rim = (k > 1.5) & (k < 5.9)
    colour = mix(colour, light, 0.55 * ((ring > GILL_RING - 0.20) & (ring <= GILL_RING - 0.075) & rim))
    colour = mix(colour, crease, 0.75 * ((ring > GILL_RING - 0.075) & rim))
    # Lips: thick, the upper one hanging over the mouth.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0.0, 3.0, 7.6], [2.0, 1.8, 0.7])
    upper = (y >= cleft - 0.25) & (d < 7.8)
    lip = upper & (y < cleft + height)
    colour = mix(colour, lips, 0.85 * lip)
    colour = mix(colour, crease, 0.50 * (upper & ~lip & (y < cleft + height + 0.55)))
    colour = mix(colour, cleft_tone, 0.80 * ((np.abs(y - cleft) < 0.30) & (d < 8.0)))
    socket = np.hypot(d - EYE["d"], y - EYE["y"] + SNOUT) / EYE["radius"]
    colour = mix(colour, crease, 0.65 * step(1.50, 1.12, socket))
    return mix(colour, cleft_tone, 0.70 * (np.maximum(np.abs(d - 4.9), np.abs(y - 3.6)) < 0.40))      # nostril


def paint_jaw(mask, attrs, age):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(130, 144, 172), (112, 130, 164), (108, 130, 172), (114, 138, 178)] if age == "adult" else [(74, 84, 120), (52, 60, 92), (44, 50, 80), (36, 41, 64)]
    colour = ramp(k, [0.0, 0.5, 0.9, 2.0], tones)
    colour = mix(colour, CREASE[age], 0.50 * (np.abs(k - 0.72) < 0.14) * step(1.8, 2.8, d) * step(6.6, 5.0, d))      # fold under the lower lip
    return mix(colour, CREASE[age], 0.7 * (k < 0.10))


def paint_eye(mask, attrs, age):
    """Black pupil in a thin golden ring; the iris round it is dark blue-grey."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer = np.array((88, 100, 124) if age == "adult" else (56, 64, 90), float)
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [outer * 1.15, outer * 0.9])
    colour = np.where((radius > 0.95)[..., None], outer * 0.55, colour)
    colour = np.where((radius < 0.63)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(232, 160, 84), (248, 200, 132)]), colour)
    colour = np.where((radius < 0.47)[..., None], (9, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.55)) < 0.34)[..., None], (232, 240, 246), colour)


# The young: round spots in loose vertical rows, each at a distance behind the snout and a share of the girth
# from the back to the belly. They are discs of whole texels, so that all of them come out round.
SPOT, SPOT_RIM = np.array((226, 240, 255), float), np.array((132, 156, 196), float)
SKIN_SPOTS = [(3.7, 0.42), (5.8, 0.18), (6.6, 0.46), (10.4, 0.13), (15.0, 0.30), (10.6, 0.70), (14.4, 0.60), (16.8, 0.13), (19.4, 0.45), (18.0, 0.72),
              (25.8, 0.13), (27.0, 0.31), (26.6, 0.50), (25.6, 0.72), (31.4, 0.21), (32.4, 0.40), (32.0, 0.60), (30.8, 0.82),
              (37.4, 0.12), (38.4, 0.30), (38.2, 0.50), (37.2, 0.71), (43.4, 0.21), (44.2, 0.41), (43.8, 0.61), (42.8, 0.82),
              (48.8, 0.12), (49.8, 0.31), (49.8, 0.52), (48.8, 0.73), (55.0, 0.21), (55.6, 0.42), (55.2, 0.64), (54.2, 0.85),
              (60.4, 0.14), (61.2, 0.36), (61.0, 0.60), (66.4, 0.22), (67.0, 0.49), (66.2, 0.77), (72.8, 0.32), (72.8, 0.66), (78.4, 0.18), (78.8, 0.50), (78.4, 0.82)]


def spots(colour, mask, axes, centres):
    """Paints a disc round the texel nearest to each centre; `axes` holds maps of the place and their weights."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    for centre in centres:
        far = np.where(mask, sum((weight * (at - c)) ** 2 for (at, weight), c in zip(axes, centre)), np.inf)
        row, column = np.unravel_index(np.argmin(far), far.shape)
        radius = np.hypot(xs - column, ys - row)
        colour = mix(colour, SPOT_RIM, radius < 2.6)
        colour = mix(colour, SPOT, radius < 2.1)
    return colour


THIN = 0.30                     # half a ray
# From the base to the tips.
CAUDAL = {"adult": [(66, 60, 70), (54, 52, 66), (50, 50, 66), (58, 60, 80)], "young": [(38, 44, 64), (33, 38, 56), (30, 35, 52), (35, 40, 59)]}
DORSAL = {"adult": [(56, 62, 92), (60, 70, 108), (52, 58, 86), (44, 47, 66)], "young": [(37, 43, 64), (35, 41, 62), (32, 37, 56), (30, 34, 51)]}
PAIRED = {"adult": [(58, 60, 80), (52, 52, 68), (48, 47, 62), (52, 51, 66)], "young": [(38, 43, 63), (33, 38, 56), (31, 36, 53), (35, 40, 58)]}
RAY = {"adult": (112, 132, 184), "young": (74, 88, 132)}


def paint_fin(m, tones, age, seed, bright=0.45):
    """Dark membrane with paler rays, brightest near the base."""
    colour = ramp(m.along, [0.0, 0.3, 0.65, 1.0], tones[age])
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 4, seed) - 0.5))[..., None]
    lines = (m.ray < THIN) * step(0.75, 1.35, m.gap) * step(0.03, 0.15, m.along) * np.interp(m.along, [0.1, 0.5, 1.0], [1.0, 0.85, 0.45])
    return mix(colour, RAY[age], bright * lines)


def paint_dorsal(m, p, q, first, last, age):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour = paint_fin(m, DORSAL, age, 7)
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < DORSAL_FROM + 0.40 * (q - top(DORSAL_FROM))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > DORSAL_FROM + 0.2) & (p < 71.5)
    colour = np.where((root & (m.cell < 0))[..., None], DORSAL[age][0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, p, q, age):
    colour = paint_fin(m, DORSAL, age, 11, 0.55)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.20 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, p, q, age):
    colour = paint_fin(m, CAUDAL, age, 13, 0.38)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, p, q, age):
    """Dark rays from a fleshy base, which is pale blue in the adult."""
    colour = paint_fin(m, PAIRED, age, 14, 0.40)
    if age == "adult":
        colour = mix(colour, (124, 146, 190), 0.80 * step(4.6, 0.4, p))
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, p, q, age):
    """Black, a little paler along the spine."""
    colour = paint_fin(m, PAIRED, age, 12, 0.30)
    colour = mix(colour, RAY[age], 0.40 * (m.inside & (m.cell == 0) & (m.across < 0.5)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


FIN_SPOTS = {"dorsal": [(37.2, 19.0), (45.0, 17.6), (52.8, 15.2), (60.4, 12.6), (68.2, 9.4)], "anal": [(60.4, -12.2), (66.4, -10.6), (72.2, -8.6)], "caudal": [(86.2, 3.6), (86.2, -3.2)]}
PLAIN = {"adult": (("mouth", (150, 92, 84)), ("gills", (36, 32, 44))), "young": (("mouth", (120, 84, 92)), ("gills", (20, 22, 38)))}


def paint(model, parts, age):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, age)[mask], True
    for name, plain in PLAIN[age]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at[:3], 0, SHARED, age), "dorsal_2": lambda *at: paint_dorsal(*at[:3], SHARED, len(whole), age),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q, age)
        if age == "young":
            # each part of the dorsal fin shows the spots on its own side of the joint
            own = [(at, SNOUT + up) for at, up in FIN_SPOTS.get(name.split("_")[0], []) if not name.startswith("dorsal") or (at > JOINTS[0]) == (name == "dorsal_2")]
            fin_colour = spots(fin_colour, mask, [(p, 1.0), (q, 1.0)], own)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL_FROM))), 0, 0))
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 8.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    for age, texture in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{texture}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, age)))
    check_layout(fish)
