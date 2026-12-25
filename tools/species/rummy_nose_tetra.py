"""Rummy-nose tetra (Petitella bleheri): model, texture and animations.

    python tools/species/rummy_nose_tetra.py            writes the three asset files
    python tools/species/rummy_nose_tetra.py --layout   writes a texture that shows the layout instead

An adult of 4.5 cm total length at real size: 16 units to the block, so 0.72 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are the middle of five photographs of living fish from the side.

Its marks: a blood-red head whose colour runs out on the shoulder in a wedge, a red eye, and a tail fin with
five black marks on white: a bar on the middle rays, a blotch on each lobe and a fleck at each edge of its root.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "rummy_nose_tetra"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.72
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.0           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 21.2            # height of the snout, which puts the tips of the fins at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.6, 1.9),
    (1.5, 2.4, -2.7, 3.0),
    (3.0, 3.6, -3.8, 3.7),
    (5.0, 4.9, -5.0, 4.4),
    (8.0, 6.3, -6.4, 5.0),
    (12.0, 7.7, -7.9, 5.4),
    (17.0, 8.9, -9.2, 5.8),
    (22.0, 9.9, -10.2, 6.0),
    (28.0, 10.8, -11.0, 6.1),
    (34.0, 11.4, -11.3, 6.0),
    (39.0, 11.6, -11.1, 5.8),
    (45.0, 11.2, -10.5, 5.4),
    (51.0, 10.3, -9.5, 4.9),
    (56.0, 9.1, -8.4, 4.4),
    (62.0, 7.4, -6.4, 3.6),
    (68.0, 5.9, -4.6, 2.8),
    (73.0, 4.8, -3.7, 2.1),
    (77.0, 4.3, -3.8, 1.5),
    (82.0, 4.4, -4.2, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (52.0, 67.0, 76.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.20               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.38, 0.040), (0.66, 0.165), (1.00, 0.58), (0.70, 0.890)]
REAR_SHAPE = [(0.40, 0.040), (0.68, 0.155), (1.00, 0.57), (0.70, 0.880)]
TAIL_SHAPE = [(0.60, 0.070), (0.90, 0.240), (1.00, 0.52), (0.76, 0.830)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, turned up a little."""
    return SNOUT - 0.4 - np.asarray(d) * 1.2 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.84, 0.15), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16.5, 15.5], [(0.42, 0.030), (0.76, 0.130), (1.0, 0.62), (0.70, 0.90)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.025), (0.86, 0.10), (1.0, 0.64), (0.70, 0.90)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(82.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    end[1:-1, 0] = 0.18         # just clear of the fin, or the two would flicker through each other
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([28, 28, 28, 28, 27, 26], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=7.4, y=SNOUT + 0.70, radius=3.75)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (186, 2), "eye": (228, 74), "jaw": (228, 102), "mouth": (240, 102), "adipose": (228, 114),
          "dorsal": (2, 76), "anal": (54, 76), "pectoral": (106, 76), "pelvic": (146, 76)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


# The rays are fewer than in life, or there would be no room for the clear membrane between them.

def dorsal_rays():
    """A high, pointed triangle at the middle of the back, leaning back, with a slightly hollow edge."""
    tips = spread([(57.2, 21.4), (59.2, 19.8), (58.8, 16.2), (57.2, 13.0), (54.4, 10.8)], 5)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(38.6, 49.6, 5), tips)]


def anal_rays():
    """A pointed front lobe, then a hollow edge up to the tail stalk."""
    tips = spread([(64.4, -17.6), (66.4, -16.8), (67.0, -13.0), (69.0, -9.0), (71.4, -6.8), (74.4, -5.2)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(55.6, 70.6, 7), tips)]


# Outline of a lobe of the tail: share of the way from the middle ray to the outermost one, length, height.
FORK = ([0, 0.18, 0.40, 0.66, 0.86, 1.0], [86.8, 89.4, 94.0, 98.4, 100.0, 97.8], [0, 2.7, 6.2, 10.2, 13.2, 14.4])


def caudal_rays():
    """Deeply forked, with two equal, pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        far, high = np.interp(abs(t), FORK[0], FORK[1]), np.interp(abs(t), FORK[0], FORK[2]) * np.sign(t)
        rays.append(((77.0, AXIS + 3.7 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Narrow."""
    tips = [(12.6, 2.4), (12.0, -0.8), (9.2, -3.5)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 3), tips)]


def pelvic_rays():
    tips = [(11.8, 3.2), (11.4, -0.2), (8.4, -3.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.6, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 4], pad=0.6, embed=1.8),
        "anal": Fin(anal_rays(), [0, 3, 6], pad=0.6, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], pad=0.6, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.7, SNOUT - 6.6, z(18.6)])
PECTORAL_ALONG = unit([0.36, -0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.0, SNOUT - 10.1, z(40.5)])
PELVIC_ALONG = unit([0.22, -0.55, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))
ADIPOSE = [(69.4, -0.6), (71.6, 2.1), (74.0, 2.0), (73.0, -0.5)]    # places (d, height above the back)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 1, 0))
    body = model.bone("body", "root", (0, SNOUT + 1, z(35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(38.6)), z(38.6)))
    model.bone("anal_fin", "rear", (0, float(bot(55.6)), z(55.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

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
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 2, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.4, 0), flat[k], flat[k + 1], flat[k + 1] - (4.4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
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
    tail.add([(0, float(top(d)) + h, z(d)) for d, h in ADIPOSE], [(x + (d - ADIPOSE[0][0]) * DENSITY, y + (ADIPOSE[1][1] - h) * DENSITY) for d, h in ADIPOSE],
             outward=(-1, 0, 0), island="adipose", attrs=ADIPOSE)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.016)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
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
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The body is translucent in life. Its glassy look comes from pale, slightly green colours that change little from back to belly.

# From the middle of the back to the middle of the belly.
SKIN = ([0.00, 0.14, 0.34, 0.50, 0.68, 0.84, 1.00],
        [(120, 126, 92), (144, 150, 110), (204, 210, 172), (230, 236, 212), (234, 246, 238), (250, 254, 252), (255, 255, 255)])
RED = (250, 20, 34)
DEEP_RED = (176, 8, 26)
BLACK = (14, 14, 22)
WHITE = (250, 252, 250)

# The red of head and shoulder, heights above the snout: its upper and lower edge run together in a wedge on the lateral line.
RED_TOP = ([0, 9.5, 11.5, 14, 18, 23, 28, 32], [20, 20, 7.0, 6.6, 6.0, 4.7, 3.2, 1.8])
RED_LOW = ([0, 3.0, 6.0, 9.0, 11.5, 13.5, 16.5, 17.6, 19.0, 23.0, 28.0, 32.0], [-9, -5.0, -5.4, -4.0, -3.0, -5.2, -6.4, -4.4, -1.2, -0.2, 0.7, 1.4])
LATERAL = [(28.0, 1.4), (40.0, 0.7), (55.0, 0.2), (76.0, 0.2)]      # thin dark line from the wedge to the tail


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def tail_marks(colour, d, y):
    """The marks of the tail, on the stalk and on the fin alike, so that they run on from one to the other:
    on white a black bar along the middle rays, a blotch on each lobe and a fleck at each edge of the root."""
    up = np.abs(y - (AXIS - SNOUT))
    colour = mix(colour, WHITE, step(76.4, 78.0, d + 0.35 * up))
    bar = np.interp(d, [74.4, 75.4, 78.0, 82.0, 87.0], [0.0, 1.2, 1.85, 1.55, 1.05])
    along, across = (d - 86.4) * 0.90 + (up - 5.7) * 0.44, (up - 5.7) * 0.90 - (d - 86.4) * 0.44
    frayed = 3.3 + 0.7 * (np.floor(across / 0.55) % 2)      # single rays carry the black a little further
    blotch = (np.abs(along) / frayed) ** 2.4 + (np.abs(across) / 2.05) ** 2.4 < 1
    fleck = (np.abs(d - 77.8) < 1.5) & (up > 3.3 + 0.35 * np.maximum(d - 77, 0))
    return np.where((((up < bar) & (d > 74.4)) | blotch | fleck)[..., None], BLACK, colour)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    colour = ramp(t, *SKIN)
    edge = scales() & (d > 15) & (d < 76)
    colour *= (1 - 0.11 * (edge & (t < 0.80)) * step(0.80, 0.45, t))[..., None]
    # A pearly, greenish blue sheen over the belly, and a warmer flank above the anal fin.
    sheen = noise(d * 0.22, y * 0.40, 7) * step(17, 24, d) * step(56, 44, d) * step(0.0, -2.5, y) * step(-10.5, -7.5, y)
    colour = mix(colour, (176, 224, 222), 0.60 * sheen)
    colour = mix(colour, (238, 228, 200), 0.40 * step(46, 58, d) * step(0.30, 0.45, t) * step(0.95, 0.75, t))
    line, _ = polyline_distance(d, y, LATERAL)
    colour = mix(colour, (120, 92, 72), 0.55 * step(0.65, 0.25, line) * step(27, 33, d) * step(77, 74, d))
    colour = mix(colour, (188, 188, 116), 0.40 * step(10, 12.5, d) * step(24, 15, d) * step(0.34, 0.18, t))      # golden nape
    colour = paint_face(colour, d, y, t)
    # The upper side of the stalk lies in full light, where pure white would shine out of the fin behind it.
    return tail_marks(colour, d, y) * mix(1.0, 0.84, step(0.42, 0.25, t) * step(75, 77, d))[..., None]


def paint_face(colour, d, y, t):
    """The red of the head, and on it lips, cheek and gill cover."""
    throat = step(4.0, 9.0, d) * step(22, 17, d) * step(-3.0, -5.0, y)
    colour = mix(colour, (250, 226, 232), 0.55 * throat)
    ragged = 1.5 * (noise(d * 0.75, y * 0.60, 5) - 0.5) * step(9, 18, d)
    high, low = np.interp(d, *RED_TOP) + ragged, np.interp(d, *RED_LOW) + ragged
    red = (y < high) & (y > low) & (d < 32)
    tone = ramp(t, [0.0, 0.25, 0.5, 0.8, 1.0], [(184, 14, 30), (206, 14, 30), RED, (255, 36, 50), (255, 66, 78)])
    tone = mix(tone, (255, 84, 48), 0.55 * step(20, 28, d))         # thins out to orange on the shoulder
    tone = mix(tone, DEEP_RED, 0.35 * step(0.52, 0.80, noise(d * 0.5, y * 0.5, 9)) * step(20, 14, d))
    fringe = step(0.0, 0.9, np.minimum(high - y, y - low)) * step(34, 25, d)
    share = np.where(d < 9, 1.0, 0.45 + 0.55 * fringe)
    colour = np.where(red[..., None], mix(colour, tone, share), colour)
    # The cheek below and behind the eye shines silvery violet; the hind part of the gill cover is red again.
    cheek = np.hypot((d - 11.6) / 2.7, (y + 4.6) / 1.9)
    colour = mix(colour, (246, 204, 220), 0.75 * step(1.15, 0.7, cheek))
    crease, _ = polyline_distance(d, y, [(16.6, 2.2), (17.8, 0.0), (18.0, -3.2), (16.8, -6.2), (14.2, -7.8)])
    colour = mix(colour, (112, 8, 30), 0.50 * step(0.75, 0.30, crease) * step(-8.6, -5.6, y))
    plate, _ = polyline_distance(d, y, [(12.6, -0.6), (13.2, -3.6), (11.6, -6.6)])
    colour = mix(colour, (150, 10, 36), 0.35 * step(0.6, 0.25, plate))
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (252, 92, 92), 0.45 * (d < 2.2) * (y > cleft) * (y < cleft + 1.3))
    return mix(colour, (88, 4, 18), 0.8 * ((np.abs(y - cleft) < 0.30) & (d < 3.4)))


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(232, 40, 50), (224, 26, 40), (236, 70, 78)])
    return mix(colour, (88, 4, 18), 0.7 * (k < 0.14))


def paint_eye(attrs):
    """Large black pupil in a bright red iris, brightest around the pupil, with a dark rim that sets it off from the red head."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.8], [(255, 92, 60), (255, 48, 40), (232, 24, 30)])
    iris = mix(iris, (255, 122, 74), 0.75 * (radius < 0.62))
    colour = np.where((radius < 0.86)[..., None], iris, plain((132, 6, 26), radius))
    colour = np.where((radius < 0.48)[..., None], (8, 8, 12), colour)
    return np.where((np.maximum(np.abs(a + 0.75), np.abs(b - 0.80)) < 0.34)[..., None], (255, 246, 244), colour)


GLASS = ([0.0, 0.3, 1.0], [(196, 206, 188), (214, 226, 222), (234, 246, 250)])
PAIRED = ([0.0, 0.3, 1.0], [(176, 178, 170), (166, 176, 178), (180, 192, 198)])     # they lie flat in the light from above
RAY = 0.70                      # half the breadth of a painted ray
LEAD = 1.0                      # breadth of the ray at the edge of a fin
CLEAR = 0.6                     # least breadth of a gap: a narrower one would fall apart into single texels


def paint_fin(m, colours=GLASS, last=0.9):
    """Pale rays with nothing between them, as the membrane is as clear as glass. Where there is no room
    for a clean gap it stays closed, a shade darker than the rays. `last` is the breadth of the hindmost ray."""
    colour = ramp(m.along, *colours)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, colour * (0.80, 0.86, 0.90), near >= RAY)
    front, back = m.cell == 0, m.cell == m.count - 2
    edge = (front & (m.across * m.gap < LEAD)) | (back & ((1 - m.across) * m.gap < last))
    colour = np.where((edge & (front | (last >= LEAD)) & (m.along > 0.3))[..., None], mix(colour, (240, 248, 255), 0.45), colour)
    room = m.gap - np.where(front, LEAD + RAY, np.where(back, last + RAY, 2 * RAY))
    return colour, m.inside & (m.along <= 1) & ((near < RAY) | (room < CLEAR) | (m.along < 0.2) | edge)


def paint_paired(m):
    """Too narrow for gaps: whole small fans, rays pale on a slightly darker membrane."""
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(ramp(m.along, *PAIRED), (120, 136, 140), 0.40 * (near >= RAY))
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, d, y):
    """The marks stand on white; behind the second white band the tips of the lobes are clear."""
    near = np.minimum(m.across, 1 - m.across) * m.gap
    glass = mix(plain((178, 198, 202), d), (224, 238, 240), near < 0.35)
    marked = tail_marks(plain(WHITE, d), d, y)
    up = np.abs(y - (AXIS - SNOUT))
    clear = step(92.2, 94.0, d + 0.45 * (up - 7.5))
    return mix(marked, glass, clear), m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    mask, attrs = paintkit.bake(faces, "adipose", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = mix(plain((176, 184, 150), mask), (232, 240, 236), step(0.0, 1.6, attrs[..., 1]))[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 40, 52), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        if name == "caudal":
            fin_colour, fin_alpha = paint_caudal(place, p, q - SNOUT)
        else:
            fin_colour, fin_alpha = paint_fin(place) if name in ("dorsal", "anal") else paint_paired(place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins flutter, the tip of the tail trembles.
    idle = animkit.Clip(2.0, 96)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.0, 40), ("tail", 4.0, 90), ("caudal_fin", 7.0, 140)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 7, l)), s * 12 * sine(phase, 7, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second: short, quick beats, a little over three a second, in the rear half.
    swim = animkit.Clip(0.6, 32)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 5.0, 50), ("tail", 8.0, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: eight beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.25, 16)
    animkit.yaw_wave(dart, [("body", 4.5, 0), ("rear", 11.0, 50), ("tail", 15.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (26, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 1) + 7.8 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 10), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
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
