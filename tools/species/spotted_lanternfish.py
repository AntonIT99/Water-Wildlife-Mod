"""Spotted lanternfish (Myctophum punctatum): model, texture and animations.

    python tools/species/spotted_lanternfish.py            writes the three asset files
    python tools/species/spotted_lanternfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `h` the height above a line through the body, which lies at
AXIS above the entity's origin. Proportions are measured from a photograph of a fresh fish with spread fins, the
places of the light organs from a drawing that shows every one of them.

It is a few pixels large, so it gets few faces: for the round body, the huge eye and the outline of the
fins. The light organs are painted on the skin, and once more on strips just outside it that shine in the dark.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "spotted_lanternfish"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.4           # texels per percent
EYE_DENSITY = 3.0
AXIS = 15.0             # puts the lowest point of the belly 0.04 units above the origin


def z(d):
    return d - 50.0


# Outline of head and trunk: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, -0.9, -5.3, 2.2),
    (1.0, 1.4, -6.0, 2.9),
    (2.2, 2.8, -6.8, 3.4),
    (5.0, 4.6, -8.4, 4.2),
    (7.6, 5.6, -9.6, 4.7),
    (10.0, 6.3, -10.4, 5.0),
    (13.8, 7.1, -11.2, 5.3),
    (18.0, 7.7, -11.7, 5.45),
    (23.0, 7.9, -11.9, 5.45),
    (32.0, 7.2, -11.6, 5.15),
    (42.0, 6.1, -11.0, 4.55),
    (48.0, 5.2, -10.8, 4.1),
    (54.0, 4.3, -10.5, 3.6),
    (62.0, 3.6, -9.3, 2.9),
    (68.0, 3.1, -8.0, 2.35),
    (72.0, 2.4, -7.0, 2.0),
    (78.0, 1.6, -5.6, 1.6),
    (81.0, 1.5, -5.3, 1.45),
    (84.5, 1.8, -5.5, 1.2),
    (88.0, 2.4, -6.1, 0.0),
])
MOUTH_CORNER = 13.8               # the mouth reaches well behind the eye
JOINTS = (54.0, 72.0, 84.5)       # body | rear | tail | caudal fin
TAIL_AXIS = -1.9                  # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.46, 0.050), (0.80, 0.215), (1.00, 0.53), (0.68, 0.865)]
REAR_SHAPE = [(0.48, 0.050), (0.80, 0.200), (1.00, 0.53), (0.68, 0.870)]
TAIL_SHAPE = [(0.60, 0.070), (0.90, 0.240), (1.00, 0.52), (0.74, 0.840)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return AXIS + OUTLINE("top", d)


def bot(d):
    return AXIS + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: just below the eye, falling towards its corner."""
    return AXIS - 4.6 - np.asarray(d) * 0.33


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(0.96 * w, m, z(d)), (0.64 * w, b + 0.30 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.6):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (0.96 * w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.04), (0.84, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    lip = snout(2.2, [(0.46, 0.07), (0.84, 0.26)])
    # The ring through the eye bends the forehead only; between the points 2 and 3 the side of the head
    # stays flat, so that the eye can sit on it.
    eye = snout(EYE["d"], [(0.48, 0.05), (0.84, 0.16)])
    for k in (2, 3):
        share = (z(EYE["d"]) - lip[k, 2]) / (corner[k, 2] - lip[k, 2])
        eye[k] = lip[k] + (corner[k] - lip[k]) * share
    end = section(88.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.4, -0.4, -1.2, -1.6, -0.6, 0.4)
    tip = snout(0.0, [(0.50, 0.12), (0.88, 0.45)])
    tip[:3, 2] += (0.5, 0.3, 0.1)       # the lips are the foremost part of the fish
    return [
        tip, lip, eye, corner,
        section([23, 23, 23, 23, 22.5, 22], [(0.46, 0.050), (0.81, 0.205), (1.00, 0.58), (0.68, 0.885)]),
        section(32.0, BODY_SHAPE),
        section(42.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


LIP_RING, CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 7, 9, 10
EYE = dict(d=7.7, h=-1.55, radius=4.75)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (215, 2),
          "dorsal": (2, 70), "anal": (50, 70), "eye": (107, 70), "body_glow": (142, 72),
          "pectoral": (2, 111), "pelvic": (52, 107), "rear_glow": (111, 104), "adipose": (86, 107), "mouth": (188, 108), "jaw": (198, 107), "far_glow": (72, 124)}
PATCH = 6  # side of the plain patch for the inside of the mouth

# The light organs of one side, (d, h). Two rows along the belly, which become one behind the vent.
BELLY_ORGANS = [(16.8, -10.0), (19.6, -11.0), (23.5, -11.2), (28.2, -11.1), (33.2, -10.9), (37.4, -9.8),        # breast
                (40.2, -10.2), (42.6, -10.2), (45.8, -10.0), (48.8, -9.9)]                                      # belly
FLANK_ORGANS = [(24.3, -0.6), (23.4, -7.6), (26.6, -5.6), (39.4, -5.3), (49.4, -8.3), (51.0, -6.0), (52.5, -3.6)]
ANAL_ORGANS = [(52.6, -9.4), (54.9, -9.0), (57.1, -8.7), (59.2, -8.3), (61.2, -7.9), (63.1, -7.3), (65.0, -6.8),    # above the anal fin
               (68.4, -5.8), (70.6, -5.3), (73.3, -4.9), (75.2, -4.6), (77.0, -4.3), (78.8, -4.1), (80.6, -4.0)]    # tail stalk
OTHER_ORGANS = [(65.7, -3.7), (83.4, -4.3), (85.8, -3.4)]
JAW_ORGANS = [(2.6, -6.2), (6.4, -8.2), (11.4, -10.0)]
ORGANS = BELLY_ORGANS + FLANK_ORGANS + ANAL_ORGANS + OTHER_ORGANS


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


# The rays are fewer than in life, or there would be no room for the clear membrane between them.

def dorsal_rays():
    """A tall triangle at mid length, leaning back."""
    tips = spread([(51.8, 18.4), (53.0, 17.2), (53.6, 13.6), (55.2, 9.4), (57.4, 5.6)], 7)
    return [((d, float(top(d))), (tip[0], AXIS + tip[1])) for d, tip in zip(np.linspace(40.4, 53.2, 7), tips)]


def anal_rays():
    """A high front lobe, then a long hollow edge up to the tail stalk."""
    tips = spread([(61.4, -18.8), (63.2, -18.6), (65.4, -15.4), (68.2, -12.2), (71.4, -10.2), (75.0, -8.9)], 9)
    return [((d, float(bot(d))), (tip[0], AXIS + tip[1])) for d, tip in zip(np.linspace(53.6, 71.0, 9), tips)]


def caudal_rays():
    """Deeply forked, with two equal pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 11):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.9, 1.0], [91.4, 92.4, 94.8, 97.6, 99.8, 99.6])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.9, 1.0], [0, 2.0, 5.0, 8.2, 10.8, 11.6]) * np.sign(t)
        rays.append(((86.4, AXIS + TAIL_AXIS + 3.8 * t), (far, AXIS + TAIL_AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Long and narrow."""
    tips = [(15.6, 0.9), (14.2, -1.2), (10.6, -2.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 3), tips)]


def pelvic_rays():
    tips = [(9.4, 1.6), (9.2, -0.4), (7.2, -2.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.2)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 6], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 4, 8], pad=0.5, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 2, 5, 8, 10], pad=0.5, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 2], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.9, AXIS - 5.4, z(25.5)])
PECTORAL_ALONG = unit([0.26, -0.16, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8, AXIS - 10.7, z(38.0)])
PELVIC_ALONG = unit([0.20, -0.62, 0.76])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))
ADIPOSE = [(67.6, -0.5), (71.4, 1.9), (74.0, 1.6), (70.8, -0.5)]    # places (d, height above the back)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS - 2, 0))
    body = model.bone("body", "root", (0, AXIS - 2, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(40.4)), z(40.4)))
    adipose = model.bone("dorsal_fin_2", "rear", (0, float(top(67.6)), z(67.6)))
    model.bone("anal_fin", "rear", (0, float(bot(53.6)), z(53.6)))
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
            continue                        # the open mouth, closed below by the palate
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[LIP_RING], loft.rings[CORNER_RING]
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
    for index, mesh, chosen in ((FIRST_REAR, rear, [0, 2, 3, 4, 5]), (FIRST_TAIL, tail, [0, 2, 4, 5]), (FIRST_CAUDAL, caudal, [0, 3, 5])):
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5.2, 0), flat[k], flat[k + 1], flat[k + 1] - (5.2, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a flat wedge of its own, from the chin to behind the eye.
    def jaw_ring(d, scale=1.0):
        ring = rounded(chin_points(d, scale), d)
        ring[0, 1] += 0.12      # reaches a hair into the upper jaw, so that no light falls through between them
        return ring
    # rings where the upper jaw has its own: both edges of the mouth then follow the same line
    chin = Loft([jaw_ring(0.0, 0.99), jaw_ring(2.2, 0.99), jaw_ring(EYE["d"], 0.99), jaw_ring(MOUTH_CORNER + 0.2, 1.0)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        d = np.mean([p[2] for p in points]) + 50
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(d), z(d)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings[0], chin.rings[-1]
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
    adipose.add([(0, float(top(d)) + h, z(d)) for d, h in ADIPOSE], [(x + (d - ADIPOSE[0][0]) * DENSITY, y + (1.9 - h) * DENSITY) for d, h in ADIPOSE],
                outward=(-1, 0, 0), island="adipose", attrs=ADIPOSE)

    glow_corners = add_glow(model, loft, corner)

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
    return to_size(model), parts, dots(loft, corner, glow_corners)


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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((LIP_RING, 2), (CORNER_RING, 2), (CORNER_RING, 3), (LIP_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, AXIS + EYE["h"], z(EYE["d"])])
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

    foot, dome = circle(EYE_RIM, -0.45), circle(0.80, 0.85)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Light organs that shine in the dark.

LIFT = 0.35             # how far the strips lie outside the skin
# Which segments of the skin the strips of each bone cover, and in each of them which sectors. They follow
# the bends of the body, so that a strip nowhere dips into it.
STRIPS = {"body": ({i: (3, 4) for i in range(CORNER_RING, FIRST_REAR)}, "body_glow"), "rear": ({FIRST_REAR: (3, 4), FIRST_REAR + 1: (3,)}, "rear_glow"),
          "tail": ({FIRST_TAIL: (3,)}, "rear_glow")}
FAR_DOTS = 5            # texels from one dot to the next on the strip seen from afar


def add_glow(model, loft, corner):
    """Strips over the light organs. They show the same layout of texels as the skin below them, so an
    organ and its light cover each other. They face inwards and up, where the light comes from: a face that looks
    down is drawn at less than half its brightness even if it glows. Returns how far each strip is moved on the texture."""
    lifted = []
    for ring in loft.rings:
        ring = ring.copy()
        # away from the middle of the body, sideways and down
        away = np.stack([ring[:, 0], (ring[:, 1] - ring[WIDEST, 1]) * 0.6, np.zeros(POINTS)], axis=1)
        lifted.append(ring + LIFT * away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6))
    moves = {}
    for island in ("body_glow", "rear_glow"):
        uvs = np.array([loft.flat[i + a][k + b] + corner for strips, name in STRIPS.values() if name == island
                        for i, sectors in strips.items() for k in sectors for a in (0, 1) for b in (0, 1)])
        moves[island] = np.array(LAYOUT[island]) - np.floor(uvs.min(axis=0))    # whole texels, so that the dots stay crisp
    x, y = LAYOUT["far_glow"]
    for bone, (strips, island) in STRIPS.items():
        glow = model.bone(f"{bone}_glow", bone, model.bones[bone].pivot)
        far = model.far[f"{bone}_glow"] = Mesh()
        for i, sectors in strips.items():
            for k in sectors:
                corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                for side in (1, -1):
                    glow.add([lifted[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] + corner + moves[island] for a, b in corners],
                             outward=(-side, 0.5, 0), island=island, attrs=[(0.0,)] * 4, mirrored=side < 0)
        # From afar one quad a side with a few larger dots, which keep their distance in texels whatever its length.
        first, last = min(strips), max(strips) + 1
        ends = []
        for i in (first, last):
            low, high = lifted[i][4], lifted[i][3]
            ends.append([low + (high - low) * share + np.array((0.5, 0, 0)) for share in ((0.24, -0.04) if bone == "body" else (0.50, 0.18))])
        length = ends[1][0][2] - ends[0][0][2]
        columns = FAR_DOTS * max(1, round(length / 6.5))
        for side in (1, -1):
            far.add([p * (side, 1, 1) for p in (ends[0][0], ends[1][0], ends[1][1], ends[0][1])],
                    [(x, y), (x + columns, y), (x + columns, y + 3), (x, y + 3)], outward=(-side, 0.3, 0), island="far_glow", mirrored=True)
    return moves


def dots(loft, corner, moves):
    """The texel at the middle of each light organ, on the skin and on the strips that glow."""
    places = {"skin": [], "body_glow": [], "rear_glow": []}
    for d, h in ORGANS:
        for i in range(CORNER_RING, len(loft.rings) - 1):
            a, b = loft.rings[i], loft.rings[i + 1]
            share = (z(d) - a[3, 2]) / (b[3, 2] - a[3, 2])
            if 0 <= share <= 1 or i == len(loft.rings) - 2:
                share = min(share, 1.0)
                break
        ring, flat = a + (b - a) * share, loft.flat[i] + (loft.flat[i + 1] - loft.flat[i]) * share
        # down the ring, from the back to the belly, to the height of the organ
        k = np.interp(-(h + AXIS), -ring[:, 1], np.arange(POINTS))
        u = (z(d) * DENSITY, np.interp(k, np.arange(POINTS), flat[:, 1]))
        texel = np.floor(np.array(u) + corner).astype(int)
        places["skin"].append(tuple(texel))
        for strips, island in STRIPS.values():
            if int(k) in strips.get(i, ()):
                places[island].append(tuple(texel + moves[island].astype(int)))
    return places


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so its silver is painted light.

BACK = ([0.00, 0.10, 0.20, 0.30], [(24, 27, 42), (30, 37, 60), (38, 50, 84), (46, 66, 116)])
FLANK = ([0.30, 0.38, 0.52, 0.66, 0.80, 0.90, 1.00],
         [(98, 138, 212), (146, 184, 234), (164, 202, 248), (174, 210, 252), (182, 216, 255), (194, 222, 255), (202, 226, 255)])
STALK = ([0.00, 0.25, 0.45, 0.70, 1.00], [(24, 27, 42), (40, 50, 82), (84, 102, 146), (92, 104, 142), (124, 134, 164)])
INK = (18, 20, 32)
GLINT = (92, 150, 255)
ORGAN = (206, 244, 250)
GLOW = (184, 248, 248)
SCALE = (5, 4)          # texels: one scale is about two percent of the fish long


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """Texel by texel: whether it lies on the round free edge of a scale, on the middle of one, and a random
    number of its own for every scale."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = ys // SCALE[1]
    along = xs + (row % 2) * 2
    cx, cy = along % SCALE[0], ys % SCALE[1]
    edge = (cx == 4) & (cy > 0) & (cy < 3) | (cx == 3) & ((cy == 0) | (cy == 3))
    return edge, (cx < 3) & (cy > 0) & (cy < 3), cell_random(along // SCALE[0], row, 11)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - AXIS
    edge, inner, chance = scales()
    colour = np.where((t < 0.315)[..., None], ramp(t, *BACK), ramp(t, *FLANK))
    # towards the tail the fish gets darker all round
    colour = mix(colour, ramp(t, *STALK), 0.88 * step(40, 82, d))
    scaly = d > 23
    above = t < 0.315
    # The scales: dark free edges, some of them turned so that they flash.
    colour = mix(colour, INK, (np.where(above, 0.30, 0.24) * (edge & scaly)))
    flash = step(0.62, 1.0, chance) * inner * scaly * ~above * step(0.88, 0.80, t) * step(80, 60, d)
    colour = mix(colour, (222, 240, 255), 0.55 * flash)
    dull = step(0.32, 0.0, chance) * scaly * ~above * step(0.9, 0.8, t)
    colour = mix(colour, (92, 104, 142), 0.45 * dull)
    # Steel-blue lights on the lowest rows of the back, where the dark ends, all the way to the tail.
    blue = inner & scaly & (t > 0.17) & (t < 0.34) & (d < 85)
    colour = mix(colour, GLINT, 0.80 * blue * step(0.12, 0.30, t) * step(0.10, 0.85, chance))
    # dusky skin along the row of organs above the anal fin and at the root of the pectoral
    colour = mix(colour, (44, 50, 78), 0.62 * step(46, 56, d) * step(0.70, 0.80, t) * step(1.0, 0.9, t))
    root = np.hypot((d - 25.4) / 2.6, (h + 3.6) / 4.2)
    colour = mix(colour, (48, 56, 88), 0.7 * step(1.1, 0.5, root))
    colour = mix(colour, (30, 32, 48), 0.75 * step(84.4, 86.6, d))
    return paint_head(colour, d, h, t)


def paint_head(colour, d, h, t):
    """Snout, cheek and gill cover."""
    head = d < 22.6 + 0.8 * np.sin(np.clip((h + 9) / 13, 0, 1) * np.pi)
    crown = step(-0.6, 0.6, h - np.interp(d, [0, 8, 14, 23], [2.4, 3.3, 3.0, 2.5]))
    silver = ramp(h, [-10.5, -7.0, -3.0, 1.0, 3.5], [(196, 214, 236), (178, 202, 238), (150, 178, 230), (120, 142, 214), (84, 100, 168)])
    shine = noise(d * 0.32, h * 0.32, 5) - 0.5
    silver = np.where((shine > 0)[..., None], mix(silver, (198, 246, 244), 1.1 * shine), mix(silver, (108, 104, 188), -1.1 * shine))
    skull = mix(ramp(d, [0, 2.4, 6, 12], [(96, 108, 140), (74, 86, 118), (46, 56, 88), (36, 46, 76)]), ramp(t, *BACK), step(6, 15, d))
    face = mix(silver, skull, crown)
    face = np.where(((d < 3.6) & (crown < 0.5))[..., None], mix(plain((104, 120, 158), d), (70, 82, 118), step(3.6, 0.5, d)), face)
    colour = np.where(head[..., None], face, colour)
    # the socket round the eye, dark above and behind
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    colour = mix(colour, (30, 36, 62), 0.75 * step(1.32, 1.05, socket) * step(-6.5, -4, h))
    # the long upper jaw under the eye, light above a dark cleft
    lip = mouth(d) - AXIS
    bone = (h > lip) & (h < lip + 1.0) & (d < MOUTH_CORNER + 0.4)
    colour = np.where(bone[..., None], mix(plain((178, 200, 232), d), (120, 140, 184), step(3, 0.5, d)), colour)
    colour = mix(colour, INK, 0.75 * ((h > lip - 0.1) & (h < lip + 0.42) & (d < MOUTH_CORNER - 1.0)))
    # bend of the cheek bone, and the crease behind the gill cover
    plate, _ = polyline_distance(d, h, [(14.6, 3.0), (15.2, -3.0), (16.4, -8.6)])
    colour = mix(colour, (70, 80, 130), 0.55 * step(0.62, 0.25, plate))
    crease, _ = polyline_distance(d, h, [(20.4, 3.6), (22.8, 1.2), (23.3, -4.0), (22.6, -8.0), (19.6, -10.6)])
    colour = mix(colour, (34, 42, 74), 0.72 * step(0.70, 0.30, crease))
    rim, _ = polyline_distance(d - 0.0, h, [(21.6, 0.8), (22.1, -4.0), (21.4, -7.6)])
    return mix(colour, (214, 232, 250), 0.55 * step(0.6, 0.3, rim))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - AXIS, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(120, 146, 208), (156, 180, 224), (186, 204, 230)])
    colour = mix(colour, (74, 88, 128), 0.7 * step(4.0, 0.5, d))
    return mix(colour, INK, 0.80 * ((k < 0.22) & (d < MOUTH_CORNER - 0.4)))


def paint_eye(attrs):
    """Large black pupil in a silver-blue ring, with a dark rim round all of it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.85, -0.35, 0.10, 0.50, 0.85], [(178, 214, 255), (164, 206, 255), (146, 190, 255), (114, 156, 248), (86, 116, 210)])
    iris = mix(iris, (216, 238, 255), 0.45 * step(0.12, 0.04, np.abs(radius - 0.58)))
    colour = np.where((radius < 0.93)[..., None], iris, ramp(height, [-0.8, 0.2], [(70, 88, 136), (26, 32, 58)]))
    colour = np.where((radius < 0.47)[..., None], (7, 9, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.85), np.abs(b - 0.95)) < 0.55)[..., None], (236, 246, 255), colour)


GLASS = ([0.0, 0.25, 1.0], [(96, 108, 138), (164, 180, 206), (206, 222, 240)])
PAIRED = ([0.0, 0.3, 1.0], [(120, 136, 168), (156, 174, 200), (180, 198, 220)])     # they lie flat in the light from above
RAY = 0.42                      # half the breadth of a painted ray
LEAD = 0.75                     # breadth of the ray at the edge of a fin
CLEAR = 0.42                    # least breadth of a gap: a narrower one would fall apart into single texels


def paint_fin(m, colours=GLASS, last=0.6, closed=0.22, lobes=0):
    """Pale rays with nothing between them, as the membrane is as clear as glass. Where there is no room
    for a clean gap it stays closed, a shade darker than the rays. `last` is the breadth of the hindmost ray, `closed`
    the share of the fin next to the body without gaps, `lobes` the number of closed gaps at both ends."""
    colour = ramp(m.along, *colours)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, colour * (0.76, 0.82, 0.88), near >= RAY)
    front, back = m.cell == 0, m.cell == m.count - 2
    edge = (front & (m.across * m.gap < LEAD)) | (back & ((1 - m.across) * m.gap < last))
    colour = np.where((edge & (front | (last >= LEAD)) & (m.along > 0.3))[..., None], mix(colour, (232, 242, 255), 0.45), colour)
    room = m.gap - np.where(front, LEAD + RAY, np.where(back, last + RAY, 2 * RAY))
    return colour, m.inside & (m.along <= 1) & ((near < RAY) | (room < CLEAR) | (m.along < closed) | edge
                                               | (m.cell < lobes) | (m.cell > m.count - 2 - lobes))


def paint_caudal(m):
    """The dark of the stalk runs out into the roots of the rays."""
    return paint_fin(m, ([0.0, 0.16, 0.40, 1.0], [(34, 38, 56), (62, 70, 98), (150, 166, 194), (206, 222, 240)]), last=LEAD, closed=0.42, lobes=2)


def paint(model, parts, organs):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
        if name == "skin":
            skin = mask
        if name == "jaw":       # the organs on the throat, too small a place for lights of their own
            for d, h in JAW_ORGANS:
                far = np.hypot(attrs[..., 2] + 50 - d, attrs[..., 1] - AXIS - h)
                far[~mask] = np.inf
                row, column = np.unravel_index(np.argmin(far), far.shape)
                colour[row, column] = ORGAN
    # Each organ is a light bead in a dark ring.
    for u, v in organs["skin"]:
        for dv in range(-1, 3):
            for du in range(-1, 3):
                if (du in (-1, 2)) and (dv in (-1, 2)):
                    continue
                if 0 <= v + dv < HEIGHT and skin[v + dv, u + du]:
                    bead = du in (0, 1) and dv in (0, 1)
                    colour[v + dv, u + du] = ORGAN if bead else mix(colour[v + dv, u + du], (24, 30, 54), 0.7)
    mask, attrs = paintkit.bake(faces, "adipose", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = mix(plain((70, 80, 112), mask), (168, 184, 208), step(0.0, 1.6, attrs[..., 1]))[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (62, 58, 78), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = paint_caudal(place) if name == "caudal" else paint_fin(place, GLASS if name in ("dorsal", "anal") else PAIRED)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    # The strips: nothing but the lights.
    for name in ("body_glow", "rear_glow"):
        mask, _ = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = GLOW, False
        for u, v in organs[name]:
            colour[v:v + 2, u:u + 2], alpha[v:v + 2, u:u + 2] = GLOW, True
    x, y = LAYOUT["far_glow"]
    for u in range(x, x + 35, FAR_DOTS):
        colour[y:y + 3, u + 1:u + 3], alpha[y:y + 3, u + 1:u + 3] = mix(np.array(GLOW, float), (90, 130, 170), 0.35), True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, as it does by day in the dark: the long pectoral fins scull, the tail hardly moves.
    idle = animkit.Clip(2.4, 72)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.6, 40), ("tail", 3.2, 90), ("caudal_fin", 6.5, 140)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 18 * sine(phase, 6, l)), s * 12 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second: three quick, short beats a second from the rear half; the front stays stiff.
    swim = animkit.Clip(0.6667, 32)
    animkit.yaw_wave(swim, [("body", 1.3, 0), ("rear", 5.0, 50), ("tail", 8.5, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: almost seven beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3, 20)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.5, 50), ("tail", 15.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (30, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(AXIS - 2) + 6.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 6 * max(0.0, curl(phase))), 0))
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
    fish, fin_parts, organ_texels = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, organ_texels)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
