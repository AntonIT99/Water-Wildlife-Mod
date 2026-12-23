"""Eastern rainbowfish (Melanotaenia splendida splendida): model, textures and animations.

    python tools/species/eastern_rainbowfish.py            writes the model, the animations and both textures
    python tools/species/eastern_rainbowfish.py --layout   writes textures that show the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are measured from photographs of living fish from the side: females and
young males are 26 to 29 % deep, grown males 31 to 40 %, so the one body they share is 33 % deep.

It differs from the Murray River rainbowfish, its relative from cooler rivers: the body is a rhomb, deepest
just before its middle, behind a small pointed head with a straight, slightly hollow nape; the second dorsal
fin and the anal fin are higher and trail as far as the middle of the tail fin.

One model carries two textures. Females are silvery olive with nearly colourless, rounded fins; males gleam
from violet through blue and turquoise to yellow-green, with orange lines between the rows of scales, and have
yellow fins that turn red outwards. The sheets of the fins are as long as the male's pointed ones; the
female's texture leaves their ends clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, polyline_distance, ramp, step

NAME = "eastern_rainbowfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.6
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 30.2            # height of the snout, which puts the belly 0.2 units above the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.1, 1.5),
    (1.5, 1.9, -2.2, 2.2),
    (3.0, 2.8, -3.4, 2.7),
    (5.5, 3.9, -5.1, 3.4),
    (9.0, 5.0, -7.2, 4.05),
    (12.0, 6.1, -9.0, 4.5),
    (17.0, 8.5, -11.9, 5.0),
    (21.0, 10.6, -14.1, 5.25),
    (26.0, 13.0, -16.2, 5.4),
    (31.0, 14.6, -17.3, 5.4),
    (37.0, 15.6, -17.7, 5.3),
    (43.0, 15.9, -17.4, 5.0),
    (48.0, 15.4, -16.6, 4.6),
    (54.0, 13.8, -14.9, 4.0),
    (61.0, 10.8, -12.0, 3.2),
    (69.0, 7.3, -8.5, 2.4),
    (75.0, 5.3, -6.2, 1.85),
    (82.5, 4.4, -4.9, 1.2),
    (87.0, 4.7, -5.1, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (46.0, 73.0, 82.5)       # body | rear | tail | caudal fin; the first lies early, as the long fins stand on the rear
AXIS = SNOUT - 0.25               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above and looks grey.
BODY_SHAPE = [(0.38, 0.030), (0.74, 0.150), (0.94, 0.370), (1.00, 0.63), (0.70, 0.890)]
REAR_SHAPE = [(0.40, 0.035), (0.76, 0.160), (0.95, 0.370), (1.00, 0.61), (0.68, 0.880)]
TAIL_SHAPE = [(0.55, 0.060), (0.86, 0.200), (0.98, 0.380), (1.00, 0.58), (0.76, 0.850)]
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
    return SNOUT + 0.1 - np.asarray(d) * 1.6 / MOUTH_CORNER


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


CHEEK_AT = 17.0


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.02), (0.82, 0.12), (0.95, 0.28), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT] * 5 + [16, 15], [(0.44, 0.030), (0.84, 0.165), (0.92, 0.38), (1.0, 0.60), (0.70, 0.89)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 4 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.020), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.0, -0.8, -1.4, -1.6, -1.6, -1.0, 0.0)
    tip = snout(0.0, [(0.45, 0.08), (0.80, 0.30), (0.95, 0.62)])
    tip[:4, 2] += (0.5, 0.35, 0.2, 0.1)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.05), (0.80, 0.24), (0.95, 0.55)]),
        corner,
        eye,
        cheek,
        section([25, 25, 25, 25, 25, 24, 23], BODY_SHAPE),
        section(34.0, BODY_SHAPE),
        # slants forward below, so that the belly under the front of the anal fin bends with that fin
        section([48, 48, 47.5, 46.5, 45, 43, 41], BODY_SHAPE),
        section([59, 59, 59, 58.5, 58, 57, 56], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=9.5, y=SNOUT + 0.5, radius=2.95)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (284, 2), "eye": (360, 2), "jaw": (360, 34), "mouth": (384, 34),
          "first": (2, 130), "dorsal": (70, 130), "anal": (206, 130), "pectoral": (376, 130), "pelvic": (426, 130)}
PATCH = 6  # side of the plain patch for the inside of the mouth
FIRST_START, FIRST_END = 36.0, 45.5
DORSAL_START, DORSAL_END = 51.0, 75.0
ANAL_START, ANAL_END = 39.5, 76.0


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def first_rays():
    """The small dorsal fin in front: low and triangular, leaning back over the gap to the second."""
    tips = spread([(43.0, 19.3), (46.5, 20.6), (49.8, 19.4), (51.6, 17.0)], 5)
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(FIRST_START, FIRST_END, 5), tips)]


def dorsal_rays():
    """Long and low; the last rays are the male's long ones."""
    tips = spread([(56.0, 19.8), (60.0, 21.5), (66.0, 20.4), (73.0, 17.4), (81.0, 14.2), (90.5, 11.0)], 11)
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(DORSAL_START, DORSAL_END, 11), tips)]


def anal_rays():
    """Mirrors the second dorsal fin, but begins further forward."""
    tips = spread([(42.4, -20.6), (47.5, -23.0), (55.0, -23.2), (63.0, -21.0), (72.0, -17.4), (80.0, -14.4), (91.0, -11.8)], 17)
    return [((d, float(bot(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(ANAL_START, ANAL_END, 17), tips)]


def caudal_rays():
    """Shallowly forked, with two equal, slightly rounded lobes."""
    rays = []
    for t in np.linspace(-1, 1, 15):
        s = abs(t)
        far = np.interp(s, [0, 0.25, 0.5, 0.75, 0.9, 1.0], [94.3, 94.8, 96.4, 98.6, 100.0, 99.0])
        high = np.interp(s, [0, 0.25, 0.5, 0.75, 0.9, 1.0], [0, 3.0, 6.3, 9.8, 12.0, 13.4]) * np.sign(t)
        rays.append(((83.0, AXIS + 3.9 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.0, 2.4), (12.0, 0.2), (10.4, -1.8), (7.6, -3.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 4), tips)]


def pelvic_rays():
    tips = [(9.6, 2.4), (9.2, 0.6), (8.0, -1.2), (6.0, -2.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 4), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "first": Fin(first_rays(), [0, 2, 4], pad=0.5, embed=1.8),
        "dorsal": Fin(dorsal_rays(), [0, 2, 6, 10], pad=0.5, embed=1.8),
        "anal": Fin(anal_rays(), [0, 2, 7, 12, 16], pad=0.5, embed=2.2),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 3], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.95, SNOUT - 3.2, z(22.5)])
PECTORAL_ALONG = unit([0.36, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.0, SNOUT - 16.4, z(30.0)])
PELVIC_ALONG = unit([0.20, -0.42, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, z(34)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(FIRST_START)), z(FIRST_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, WIDEST, POINTS - 1]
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
    for name, bone in (("first", "dorsal_fin_1"), ("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0112)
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
# clear. The gloss of the scales is given as whole rows of colour with lines between them: single
# glittering texels would only turn to grey at the size at which the fish is seen.

ROW_AXIS = ([14, 25, 40, 60, 75, 87], [0.6, 0.0, -0.4, -0.5, -0.4, -0.2])      # height of the middle row of scales
ROW = ([16, 36, 55, 70, 82], [2.75, 3.10, 2.70, 2.10, 1.90])                    # distance of the rows
COLUMN = 6                                                                      # texels from scale to scale
ROWS = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]                                   # numbers of the rows, 0 in the middle, up the back

# For each row the skin, the gleam of its scales and the line above it: in front, and towards the tail.
SKIN = {
    "male": ([(255, 224, 170), (246, 218, 176), (234, 212, 186), (222, 208, 180), (208, 204, 150), (190, 194, 130), (172, 172, 122), (158, 146, 104), (142, 122, 80), (124, 102, 62), (104, 86, 54)],
             [(255, 214, 140), (250, 206, 130), (236, 202, 146), (214, 200, 140), (190, 196, 110), (160, 180, 110), (146, 158, 112), (152, 134, 92), (140, 112, 68), (118, 92, 54), (100, 80, 50)]),
    "female": ([(255, 246, 206), (250, 242, 208), (242, 240, 208), (232, 234, 200), (218, 222, 184), (202, 206, 166), (182, 184, 142), (162, 160, 116), (140, 136, 96), (120, 116, 80), (104, 100, 70)],
               [(255, 246, 200), (250, 244, 198), (240, 238, 194), (226, 230, 184), (208, 216, 170), (188, 198, 154), (172, 178, 134), (154, 154, 110), (134, 130, 90), (116, 110, 74), (102, 96, 66)]),
}
GLEAM = {
    "male": ([(255, 226, 196), (242, 208, 244), (222, 198, 255), (212, 224, 246), (236, 252, 118), (156, 250, 190), (130, 206, 255), (152, 160, 246), (152, 128, 206), (140, 116, 126), (112, 94, 66)],
             [(255, 220, 160), (246, 202, 226), (214, 186, 255), (160, 206, 255), (156, 252, 160), (70, 240, 232), (66, 176, 255), (120, 130, 250), (150, 112, 210), (136, 104, 120), (108, 86, 62)]),
    "female": ([(255, 250, 220), (250, 244, 232), (240, 240, 240), (230, 240, 238), (226, 240, 214), (206, 228, 218), (184, 204, 212), (168, 176, 180), (148, 148, 124), (126, 122, 90), (106, 102, 74)],
               [(255, 248, 212), (248, 242, 224), (232, 236, 240), (208, 232, 240), (196, 236, 220), (170, 222, 220), (158, 194, 218), (154, 164, 180), (140, 138, 120), (122, 116, 84), (104, 98, 70)]),
}
LINE = {
    "male": ([(255, 206, 140), (250, 196, 120), (246, 186, 96), (240, 176, 74), (226, 158, 60), (206, 138, 54), (178, 116, 52), (148, 94, 50), (120, 78, 46), (100, 70, 44), (88, 68, 44)],
             [(255, 190, 80), (255, 170, 56), (255, 152, 40), (255, 138, 32), (248, 122, 30), (232, 106, 32), (204, 92, 38), (166, 80, 40), (126, 72, 42), (102, 66, 42), (86, 64, 42)]),
    "female": ([(250, 236, 186), (246, 230, 176), (238, 222, 162), (224, 210, 146), (202, 192, 130), (178, 170, 114), (150, 144, 96), (128, 122, 82), (110, 104, 70), (98, 92, 62), (90, 84, 58)],
               [(252, 232, 160), (248, 224, 146), (240, 212, 126), (226, 198, 110), (204, 178, 96), (178, 154, 86), (152, 132, 76), (128, 114, 70), (110, 98, 62), (96, 88, 58), (88, 80, 54)]),
}


def by_row(table, number, behind):
    index = np.clip(number, ROWS[0], ROWS[-1]).astype(int) - ROWS[0]
    front, back = (np.asarray(part, float)[index] for part in table)
    return mix(front, back, behind)


def paint_trunk(form, d, height, t):
    """Rows of scales, each a dash of gleam on the ground colour of the skin, with a line between the rows.
    `height` runs on round the back and belly, so that the rows stay equally broad."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    pitch = np.interp(d, *ROW)
    row = (height - np.interp(d, *ROW_AXIS)) / pitch + 0.5
    number = np.floor(row)
    above = (row - number) * pitch * DENSITY       # texels above the lower edge of the row
    left = pitch * DENSITY - above
    v = (above + 0.1) / np.maximum(left + above - 1.5, 3.0) * 2 - 1
    # The rear edge of a scale is round: above and below its middle it lies one texel further forward.
    column = (xs + (COLUMN // 2) * (number.astype(int) % 2) + (np.abs(v) > 0.62)) % COLUMN
    male = form == "male"
    behind = step(24, 62, d)
    skin, gleam, line = (by_row(table[form], number, behind) for table in (SKIN, GLEAM, LINE))
    # The gleam is a rounded spot on each scale, nearer to its rear edge.
    u = (column - 3.2) / 3.0
    lit = step(1.12, 0.62, (np.abs(u) ** 3 + np.abs(v) ** 3) ** (1 / 3))
    lit = np.maximum(lit, 0.42 * (np.abs(v) < 0.62))     # the scales of a row run together
    lit = lit * step(20.5, 27.0, d) * (0.95 if male else 0.75)
    colour = mix(skin * np.where(column == 0, 0.95, 1.0)[..., None], gleam, lit)
    strength = (0.50 + 0.42 * behind) if male else (0.36 + 0.16 * behind)
    colour = mix(colour, line, strength * (left <= 1.7))
    # the back stays dusky down to the tail, where rows of the flank reach it
    colour = mix(colour, (124, 100, 62) if male else (118, 112, 78), 0.75 * step(0.14, 0.04, t) * step(48, 62, d))
    # the smooth, pale lowest belly
    return mix(colour, (255, 226, 176) if male else (255, 248, 206), 0.85 * step(0.87, 0.97, t) * step(74, 60, d))


HEAD = {"male": [(102, 86, 56), (112, 96, 62), (142, 126, 84), (204, 194, 152), (244, 230, 186), (255, 232, 184), (255, 226, 176)],
        "female": [(98, 94, 66), (110, 106, 74), (140, 136, 100), (208, 206, 170), (240, 238, 196), (252, 246, 202), (255, 248, 208)]}
GILL_EDGE = ([-12.8, -10.2, -6.4, -2.4, 1.6, 5.0, 8.6, 10.6], [15.6, 18.4, 20.4, 21.0, 20.4, 18.6, 15.0, 13.0])


def paint_head(form, d, y, t):
    """Smooth, without scales: a dusky crown, silver on cheek and gill cover, a red spot behind the eye."""
    male = form == "male"
    colour = ramp(t, [0.0, 0.10, 0.22, 0.38, 0.55, 0.75, 1.0], HEAD[form])
    colour = mix(colour, (118, 104, 80) if male else (126, 124, 100), 0.60 * step(4.5, 1.0, d) * step(0.85, 0.5, t))   # dusky snout
    sides = step(0.95, 0.85, t)
    # the edge of the preopercle, and silver on the plate behind it
    plate, _ = polyline_distance(d, y, [(14.0, 1.6), (14.2, -2.6), (13.2, -5.8), (10.2, -7.6)])
    colour = mix(colour, (150, 140, 116) if male else (158, 158, 136), 0.55 * sides * step(0.62, 0.25, plate))
    gloss = step(1.1, 0.6, np.hypot((d - 17.0) / 2.9, (y + 4.2) / 3.8))
    colour = mix(colour, (196, 236, 255) if male else (238, 250, 248), 0.75 * gloss)
    # gold behind and below the eye, the tone that gleams on the plates of both sexes
    gold = step(1.1, 0.3, np.hypot((d - 17.6) / 2.6, (y + 1.4) / 1.6))
    colour = mix(colour, (250, 226, 110) if male else (250, 238, 160), (0.65 if male else 0.40) * gold)
    lilac = step(1.1, 0.3, np.hypot((d - 11.0) / 3.4, (y + 4.6) / 1.8))
    colour = mix(colour, (232, 216, 250) if male else (246, 244, 246), 0.55 * lilac * sides)
    # the free edge of the gill cover: pale skin, then the shadow of the crease
    edge = np.interp(y, *GILL_EDGE)
    reach = step(5.4, 4.2, y) * step(-13.0, -11.0, y)
    colour = mix(colour, (255, 250, 232), 0.42 * reach * (d > edge - 0.9) * (d <= edge))
    # red spot on the gill cover, set in a little gold
    spot = np.hypot((d - 17.0) / 1.5, (y - 0.6) / 1.2)
    colour = mix(colour, (246, 196, 84), (0.70 if male else 0.55) * step(1.6, 1.0, spot))
    colour = np.where((spot < (0.80 if male else 0.55))[..., None], (232, 84, 44) if male else (236, 158, 70), colour)
    # lips and nostril
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (70, 58, 46), 0.75 * ((np.abs(y - cleft) < 0.24) & (d < 3.3)))
    return mix(colour, (58, 52, 40), 0.65 * ((np.abs(d - 4.4) < 0.34) & (np.abs(y - 2.2) < 0.30)))


def paint_skin(form, attrs, height):
    y, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    edge = np.interp(y, *GILL_EDGE)
    trunk = paint_trunk(form, d, height, t)
    trunk = mix(trunk, (120, 104, 78) if form == "male" else (120, 122, 98), 0.55 * step(1.3, 0.3, d - edge) * step(-13.0, -10.5, y) * step(5.4, 3.8, y))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, y, t), trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.92, 0.97, 1.0, 1.0, 0.99, 0.96])[..., None]
    on_fin = (d > FIRST_START) & (d < DORSAL_END) & (t < 0.02) | (d > ANAL_START) & (d < ANAL_END) & (t > 0.98)
    return colour * (1 - 0.16 * on_fin)[..., None]


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(196, 178, 134), (236, 222, 184), (255, 236, 188)] if form == "male" else [(192, 190, 150), (232, 230, 192), (255, 248, 200)])
    colour = mix(colour, (130, 114, 88), 0.4 * step(2.0, 0.4, d))
    return mix(colour, (70, 58, 46), 0.6 * (k < 0.14))


def paint_eye(form, attrs):
    """A large black pupil in a thin golden ring; the iris silver below, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.9, -0.2, 0.4, 0.9], [(240, 226, 206), (222, 200, 160), (188, 160, 104), (132, 110, 66)] if form == "male" else [(246, 244, 230), (226, 222, 194), (190, 184, 140), (134, 128, 90)])
    colour = np.where((radius < 0.58)[..., None], (255, 222, 96), colour)
    colour = np.where((radius < 0.45)[..., None], (14, 12, 16), colour)
    rim = ramp(height, [-1.0, 0.0, 0.8], [(150, 140, 116), (112, 102, 76), (80, 70, 48)])
    colour = np.where((radius > 0.96)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.60)) < 0.27)[..., None], (250, 250, 244), colour)


THIN = 0.20     # half the breadth of a painted ray


def cut(m, reach=1.0):
    """Outline of a fin, slightly scalloped between the rays. `reach` shortens it."""
    return m.inside & (m.along <= reach * (1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1))))


# What of the length of the sheet the female's fins fill, from the first ray to the last: hers end rounded.
FEMALE_REACH = {"first": ([0.0, 0.5, 1.0], [0.62, 0.66, 0.70]),
                "dorsal": ([0.0, 0.3, 0.7, 1.0], [0.72, 0.76, 0.66, 0.42]),
                "anal": ([0.0, 0.3, 0.7, 1.0], [0.70, 0.76, 0.66, 0.42])}
FIN = {"male": [(222, 206, 84), (246, 206, 70), (246, 150, 48), (222, 76, 38)],
       "female": [(222, 214, 144), (242, 232, 152), (248, 240, 170), (240, 230, 168)]}
RAYS = {"male": (176, 112, 40), "female": (194, 182, 112)}
FLECK = (200, 44, 32)
DARK_EDGE = (84, 34, 40)


def paint_long(form, m, name):
    """First and second dorsal fin and anal fin. The male's turn from yellow to red outwards, with rows of red
    flecks and a dark edge; the female's are clear, which here means as pale as the water allows."""
    reach = np.interp(m.position, *FEMALE_REACH[name]) if form == "female" else 1.0
    along = m.along / reach
    colour = ramp(along, [0.0, 0.3, 0.8, 1.0], FIN[form])
    colour = mix(colour, RAYS[form], 0.55 * (m.ray < THIN))
    if form == "male":
        fleck = (m.across > 0.12) & (m.across < 0.45) & ((along * 3 + 0.5 * (m.cell % 2)) % 1 < 0.45)
        colour = mix(colour, FLECK, 0.60 * fleck * step(0.10, 0.20, along))
        colour = mix(colour, DARK_EDGE, 0.80 * step(0.85, 0.92, along))
    else:
        colour = mix(colour, (150, 146, 104), 0.45 * step(0.88, 0.96, along))
    return colour, cut(m, reach)


def paint_caudal(form, m):
    outer = np.abs(m.position * 2 - 1)
    if form == "female":
        colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(208, 214, 154), (234, 226, 140), (242, 234, 158), (228, 220, 158)])
        colour = mix(colour, RAYS[form], 0.50 * (m.ray < THIN))
        return mix(colour, (156, 150, 104), 0.35 * step(0.86, 0.97, outer)), cut(m)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(200, 206, 110), (240, 190, 70), (238, 122, 46), (216, 74, 40)])
    colour = mix(colour, RAYS[form], 0.45 * (m.ray < THIN))
    fleck = (m.across > 0.2) & (m.across < 0.75) & ((m.along * 4 + 0.5 * (m.cell % 2)) % 1 < 0.45)
    colour = mix(colour, FLECK, 0.58 * fleck * step(0.12, 0.25, m.along) * step(0.95, 0.85, m.along))
    return mix(colour, DARK_EDGE, 0.65 * np.maximum(step(0.90, 0.96, m.along), step(0.90, 0.96, outer))), cut(m)


def paint_paired(form, m, name):
    """Small, clear fins: a sheet hardly darker than its rays, in nearly the tone of the flank behind it.
    Gaps between the rays would fall apart into single texels here."""
    tones = [(176, 176, 134), (178, 184, 150), (176, 190, 166)] if form == "male" else [(190, 190, 152), (200, 200, 160), (208, 206, 164)]
    if name == "pelvic":
        tones = [(206, 176, 100), (208, 140, 70), (190, 90, 50)] if form == "male" else [(190, 184, 136), (196, 190, 138), (200, 192, 140)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], tones)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, colour * 0.88, near >= 0.34), cut(m)


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    # The widest point of each ring sits on the texture at its true height: that gives the height of every texel.
    height = -(np.mgrid[0:HEIGHT, 0:WIDTH][0] + 0.5 - model.skin_corner[1]) / DENSITY - SNOUT
    colour[mask], alpha[mask] = paint_skin(form, attrs, height)[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 104, 88), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("first", "dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = paint_caudal(form, place) if name == "caudal" else (paint_long if name in FEMALE_REACH else paint_paired)(form, place, name)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull in turn, the tail hardly stirs.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 5.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 17 * sine(phase, 6, l)), s * 10 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.5 lengths a second: three beats a second, a wave in the rear half.
    swim = animkit.Clip(1.0, 48)
    animkit.yaw_wave(swim, [("body", 1.4, 0), ("rear", 4.5, 50), ("tail", 8.0, 100), ("caudal_fin", 11.5, 150)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 10 * sine(phase, 3, l)), s * 6 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8 + 3 * sine(phase, 3, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 9.0, 50), ("tail", 14.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-16, 0, 0))
    # The long fins sink a little into the body: turned about its front, so long a fin would vanish in the stalk.
    dart.hold("dorsal_fin_2", "position", (0, -1.6 * UNIT, 0))
    dart.hold("anal_fin", "position", (0, 1.6 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 6.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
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
