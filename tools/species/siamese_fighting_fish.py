"""Siamese fighting fish (Betta splendens), the wild form: model, textures and animations.

    python tools/species/siamese_fighting_fish.py            writes the model, the animations and both textures
    python tools/species/siamese_fighting_fish.py --layout   writes textures that show the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the
hind edge of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `h` the height above it, `y` the height above the
entity's origin, where the snout lies at SNOUT. Outlines are averaged from photographs of three living
males, taken from the side with their fins spread; the marks of the female from others.

One model carries two textures. The male is dark brown-red with rows of blue-green dots and has large
red and turquoise fins; the female is brownish yellow with a dark stripe, and her small, clear fins are cut
out of the same sheets.

It is a few pixels large in the game, so it gets few faces: for the rounded cross-section, the eye and
the outline of the fins. Gill cover, lips, scales and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, polyline_distance, ramp, step

NAME = "siamese_fighting_fish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 35.0            # height of the snout, with which the tips of pelvic and anal fins just clear the ground


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. A pointed head with an almost
# straight forehead, a long trunk nearly as deep behind as in front, and a deep tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -0.8, 1.55),
    (1.7, 2.1, -2.7, 2.30),
    (3.6, 3.2, -4.7, 3.15),
    (8.4, 5.6, -8.2, 4.90),
    (14.0, 8.0, -10.4, 6.05),
    (20.0, 9.8, -11.4, 6.60),
    (28.0, 10.8, -11.9, 6.70),
    (36.0, 10.9, -12.0, 6.30),
    (46.0, 10.2, -11.7, 5.40),
    (56.0, 8.4, -11.1, 4.40),
    (64.0, 6.8, -10.3, 3.40),
    (70.0, 5.8, -9.1, 2.60),
    (77.0, 5.1, -7.8, 1.60),
    (82.0, 4.4, -7.0, 0.0),
])
MOUTH_CORNER = 3.6
JOINTS = (44.0, 70.0, 77.0)       # body | rear | tail | caudal fin; dorsal and anal fin stand on the rear, so it is long
AXIS = SNOUT - 1.3                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above and looks grey.
BODY_SHAPE = [(0.46, 0.040), (0.83, 0.200), (1.00, 0.60), (0.68, 0.890)]
REAR_SHAPE = [(0.46, 0.045), (0.82, 0.200), (1.00, 0.60), (0.70, 0.890)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.250), (1.00, 0.58), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and turned up, so that it drops steeply from the tip."""
    return SNOUT + 0.3 - np.asarray(d) * 3.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 17.5


def rings():
    corner = section(MOUTH_CORNER, [(0.54, 0.03), (0.90, 0.18), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17, 16], [(0.50, 0.035), (0.87, 0.180), (1.0, 0.60), (0.70, 0.89)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.56, 0.025), (0.88, 0.14), (1.0, 0.66), (0.72, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(82.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-3.6, -2.0, 0.0, 0.6, -1.4, -3.6)
    tip = snout(0.0, [(0.50, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.7, [(0.50, 0.06), (0.88, 0.30)]),
        corner,
        eye,
        cheek,
        section([26, 26, 26, 25, 24, 23], BODY_SHAPE),
        section([36, 36, 35, 33, 30, 27.5], BODY_SHAPE),
        # slants forward below, so that the belly under the front of the anal fin bends with that fin
        section([46, 45, 43, 40, 36, 32], BODY_SHAPE),
        section([58, 58, 57, 55, 54, 53], REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=8.6, y=SNOUT - 0.6, radius=2.75)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (262, 2), "eye": (350, 2), "jaw": (380, 2), "mouth": (400, 2),
          "dorsal": (350, 40), "anal": (2, 130), "pectoral": (190, 130), "pelvic": (190, 170)}
PATCH = 6  # side of the plain patch for the inside of the mouth
DORSAL_START, DORSAL_END = 48.0, 71.0
ANAL_START, ANAL_END = 32.5, 73.0


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Short-based and far back; the male's is a high, round sail."""
    tips = spread([(48.6, 14.8), (50.6, 18.6), (55.0, 22.2), (60.5, 24.4), (66.0, 24.8), (71.0, 23.2), (74.6, 19.6), (75.6, 15.4)], 10)
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(DORSAL_START, DORSAL_END, 10), tips)]


def anal_rays():
    """From behind the throat to the tail stalk, ever deeper, with a point behind and a hollow hind edge."""
    tips = [*spread([(33.2, -15.4), (35.4, -19.4), (40.0, -21.8), (50.0, -24.6), (60.0, -26.8), (69.0, -29.0), (75.6, -30.8)], 16),
            (81.5, -32.8), (77.6, -24.0), (75.8, -17.0)]
    return [((d, float(bot(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(ANAL_START, ANAL_END, 19), tips)]


def caudal_rays():
    """A round fan: the outermost rays stand almost upright on the stalk."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        angle, reach = np.radians(74 * t), np.interp(abs(t), [0, 0.5, 0.8, 1.0], [23.2, 22.0, 19.6, 14.0])
        rays.append(((78.6 - 2.2 * t * t, AXIS + 5.6 * t), (76.8 + reach * np.cos(angle), AXIS + reach * np.sin(angle) * 1.02)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(11.4, 2.6), (12.0, 0.2), (10.6, -2.2), (7.6, -3.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 4), tips)]


PELVIC_LENGTH = 25.5


def pelvic_rays():
    """A blade that ends in one long ray, its leading edge."""
    return [((0.0, 1.3), (PELVIC_LENGTH, 0.9)), ((0.0, -1.6), (PELVIC_LENGTH - 3, -3.0))]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 1, 3, 6, 8, 9], pad=0.4, embed=2.0),
        "anal": Fin(anal_rays(), [0, 2, 8, 15, 16, 17, 18], pad=0.4, embed=2.2),
        "caudal": Fin(caudal_rays(), [0, 2, 4, 6, 8, 10, 12], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 1, 3], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.2, SNOUT - 4.2, z(23.5)])
PECTORAL_ALONG = unit([0.40, -0.26, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.7, SNOUT - 10.9, z(23.5)])
PELVIC_ALONG = unit([0.16, -0.88, 0.40])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.25, 0, -1]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, z(30)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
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
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_TAIL else [0, 2, 3, 5] if index < FIRST_CAUDAL else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), 0])
        # the broad trunk opens furthest, and there a steep sleeve would show as a dark notch
        narrow, reach = (0.90, 2.6) if index == FIRST_REAR else (0.70, 2.2)
        inner = (ring - centre) * (narrow, 0.96, 1) + centre - (0, 0, reach)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.4, 0), flat[k], flat[k + 1], flat[k + 1] - (4.4, 0)], inside=(0, centre[1], ring[k, 2]), island="skin", mirrored=True)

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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.9, z(2.8)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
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

    foot, dome = circle(EYE_RIM, -0.6), circle(0.78, 0.6)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.06, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the colours are painted lighter than in
# the photographs: the dark male would otherwise be a black shape without scales or marks.

ROW_AXIS = ([20, 77], [-0.9, -1.3])             # height of the middle row of scales
ROW = ([20, 45, 77], [2.55, 2.45, 1.9])         # distance of the rows
COLUMN = 6                                      # texels from scale to scale
GILL_EDGE = ([-11.0, -8.5, -5.0, -1.0, 2.5, 5.0], [18.6, 21.0, 22.6, 22.8, 21.4, 19.4])     # h, d


def scales(d, height):
    """The rows of scales: number of the row, 0 in the middle and up the back, texels above its lower edge, and the
    texel of the scale from its front (0) to its hind edge."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    pitch = np.interp(d, *ROW)
    row = (height - np.interp(d, *ROW_AXIS)) / pitch + 0.5
    number = np.floor(row)
    column = (xs + (COLUMN // 2) * (number.astype(int) % 2)) % COLUMN
    return number, (row - number) * pitch * DENSITY, pitch * DENSITY, column


def trunk_male(d, height, t):
    """Brown-red, darker on the back. Every scale has a dark hind edge, those of the back a blue-green dot."""
    number, within, pitch, column = scales(d, height)
    front = ramp(t, [0.0, 0.18, 0.40, 0.65, 1.0], [(80, 64, 68), (90, 68, 70), (116, 76, 70), (138, 84, 70), (132, 78, 64)])
    behind = ramp(t, [0.0, 0.18, 0.40, 0.65, 1.0], [(104, 72, 70), (126, 78, 68), (160, 88, 66), (172, 90, 64), (156, 74, 54)])
    colour = mix(front, behind, step(26, 60, d))
    colour = colour * np.array([0.94, 1.0, 1.04, 1.06, 1.03, 1.0])[column][..., None]
    centre = np.abs(within - pitch / 2)
    colour = mix(colour, colour * 0.66, ((column == 5) & (centre < pitch * 0.30)) | ((column == 4) & (centre < pitch * 0.14)))
    colour = mix(colour, colour * 0.88, 0.8 * (centre > pitch / 2 - 0.6))
    # The dots: brightest in the rows above the middle, only a shimmer on the lower flank.
    strength = np.interp(number, [-4, -3, -1, 0, 1, 2, 3, 4], [0, 0, 0.06, 0.32, 1.0, 1.0, 0.75, 0.15])
    strength = strength * step(22, 34, d) + 0.55 * step(69, 74, d) * (np.abs(number) <= 2) * (number < 1)
    dot = (column >= 1) & (column <= 3) & (centre <= 1.1) | (column == 2) & (centre <= 2.0)
    return mix(colour, ramp(d, [24, 52], [(116, 196, 250), (146, 240, 232)]), np.clip(strength, 0, 0.95) * dot)


def trunk_female(d, height, t):
    """Brownish yellow with two rows of dark marks, one scale high; the lower runs on to the root of the tail."""
    number, within, pitch, column = scales(d, height)
    colour = ramp(t, [0.0, 0.15, 0.38, 0.60, 0.82, 1.0], [(176, 128, 76), (196, 146, 86), (226, 176, 100), (246, 202, 118), (255, 220, 140), (255, 230, 168)])
    colour = colour * np.array([0.96, 1.0, 1.02, 1.02, 1.0, 0.95])[column][..., None]
    colour = mix(colour, colour * 0.88, 0.7 * (np.abs(within - pitch / 2) > pitch / 2 - 0.6))
    dark = (78, 50, 38)
    ragged = 0.35 * (column >= 4) - 0.25 * (column <= 1)         # the hind edges of the scales reach further
    lower = np.interp(d, [22, 34, 50, 70, 78], [-0.7, -1.1, -1.5, -1.5, -1.2])
    colour = mix(colour, dark, 0.90 * (np.abs(height - lower) < np.interp(d, [22, 32, 60, 74], [1.15, 1.45, 1.35, 0.95]) + ragged) * step(80.5, 79.5, d))
    upper = np.interp(d, [30, 50, 70], [3.9, 3.7, 3.0])
    gaps = np.interp(d, [28, 32, 40, 42, 44, 46, 58, 60, 62, 70, 74], [0, 0.6, 0.6, 0.25, 0.25, 0.65, 0.6, 0.3, 0.5, 0.35, 0])
    colour = mix(colour, dark, gaps * (np.abs(height - upper) < 0.8 + ragged))
    return mix(colour, (70, 44, 36), 0.85 * (np.hypot(d - 78.4, height + 1.2) < 1.5))


def paint_head(form, d, h, t):
    """Smooth, without scales."""
    male = form == "male"
    sides = step(0.97, 0.88, t)
    if male:
        colour = ramp(t, [0.0, 0.20, 0.42, 0.62, 0.85, 1.0], [(80, 64, 68), (86, 68, 72), (100, 80, 82), (120, 104, 98), (126, 108, 98), (112, 88, 80)])
        # a brassy gleam on the lower cheek
        colour = mix(colour, (164, 154, 122), 0.55 * step(1.0, 0.45, np.hypot((d - 15.2) / 5.2, (h + 6.0) / 3.0)) * sides)
    else:
        colour = ramp(t, [0.0, 0.18, 0.40, 0.55, 0.75, 1.0], [(172, 124, 80), (190, 142, 90), (220, 170, 104), (246, 204, 134), (255, 224, 158), (255, 234, 180)])
        colour = mix(colour, (226, 158, 130), 0.50 * step(1.0, 0.4, np.hypot((d - 18.5) / 4.0, (h + 4.2) / 4.0)) * sides)
    # the edge of the preopercle
    plate, _ = polyline_distance(d, h, [(16.6, 1.8), (17.0, -3.0), (15.8, -6.6), (12.4, -8.6)])
    colour = mix(colour, colour * 0.66, 0.75 * sides * step(0.60, 0.25, plate))
    if male:    # the two red bars, the hind one larger and brighter
        far, along = polyline_distance(d, h, [(20.6, 1.0), (20.7, -2.4), (19.9, -5.0), (18.4, -7.6)])
        colour = mix(colour, (236, 56, 38), far < 0.55 + 0.60 * np.sin(np.pi * np.clip(along, 0.1, 0.9)))
        far, along = polyline_distance(d, h, [(14.6, -1.0), (14.7, -3.2), (13.9, -5.8)])
        colour = mix(colour, (214, 84, 56), 0.9 * (far < 0.40 + 0.45 * np.sin(np.pi * along)))
    else:       # the stripe through the eye
        colour = mix(colour, (78, 50, 38), 0.90 * (np.abs(h - np.interp(d, [0, 8.6, 22], [-0.3, -0.6, -0.7])) < np.interp(d, [0, 3, 12, 22], [0.7, 1.05, 0.75, 1.15])) * step(1.2, 3.4, d))
    # the free edge of the gill cover
    edge = np.interp(h, *GILL_EDGE)
    colour = mix(colour, (152, 132, 124) if male else (254, 240, 204), 0.45 * step(5.4, 4.2, h) * step(-11.2, -9.6, h) * (d > edge - 0.9))
    # lips and nostril
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (134, 116, 118) if male else (196, 150, 108), 0.7 * ((h > cleft + 0.24) & (h < cleft + 1.0) & (d < 3.4)))
    colour = mix(colour, (34, 26, 32) if male else (96, 64, 48), 0.85 * ((np.abs(h - cleft) < 0.26) & (d < 3.9)))
    return mix(colour, (36, 28, 34) if male else (104, 70, 50), 0.7 * ((np.abs(d - 4.4) < 0.34) & (np.abs(h - 1.9) < 0.32)))


def paint_skin(form, attrs, height):
    h, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    male = form == "male"
    edge = np.interp(h, *GILL_EDGE)
    trunk = trunk_male(d, height, t) if male else trunk_female(d, height, t)
    # the shadow behind the gill cover
    trunk = mix(trunk, (48, 34, 38) if male else (150, 108, 74), (0.80 if male else 0.60) * step(1.6, 0.5, d - edge) * step(-11.4, -9.0, h) * step(5.4, 4.0, h))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, h, t), trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.94, 0.98, 1.0, 1.0, 1.0, 0.97])[..., None]
    if not male:    # the egg spot, the tip of her oviduct, just before the anal fin
        colour = mix(colour, (255, 252, 240), 0.95 * (np.hypot((d - 30.4) / 1.0, (1 - t) * 30 / 1.4) < 1))
    on_fin = (d > DORSAL_START) & (d < DORSAL_END) & (t < 0.02) | (d > ANAL_START) & (d < ANAL_END) & (t > 0.98)
    return colour * (1 - 0.16 * on_fin)[..., None]


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(134, 116, 118), (108, 96, 98), (110, 100, 100), (104, 86, 84)] if form == "male" else [(200, 156, 112), (240, 212, 160), (250, 230, 184), (252, 236, 196)])
    return mix(colour, (34, 26, 32) if form == "male" else (96, 64, 48), 0.7 * (k < 0.12))


def paint_eye(form, attrs):
    """A large black pupil in a thin ring, copper in the male, with a gleam of turquoise below it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        colour = ramp(height, [-0.9, -0.1, 0.5], [(74, 74, 88), (70, 56, 62), (62, 48, 56)])
        colour = np.where(((radius > 0.5) & (radius < 0.86) & (height < -0.18))[..., None], (112, 226, 232), colour)
        ring = (206, 104, 62)
    else:
        colour = ramp(height, [-0.9, -0.2, 0.3, 0.9], [(248, 244, 224), (238, 226, 188), (206, 164, 106), (170, 120, 74)])
        stripe = (np.abs(b) < 0.75) & (radius > 0.6)
        colour = np.where(stripe[..., None], (92, 60, 44), colour)
        ring = (238, 190, 104)
    colour = np.where((radius < 0.60)[..., None], ring, colour)
    colour = np.where((radius < 0.47)[..., None], (12, 10, 14), colour)
    rim = np.array((58, 46, 52) if form == "male" else (150, 108, 72))
    colour = np.where((radius > 0.97)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.62)) < 0.27)[..., None], (246, 248, 250), colour)


def cut(m, reach=1.0, scallop=0.035):
    """Outline of a fin: the rays stand out a little beyond the skin between them. `reach` shortens it."""
    return m.inside & (m.along <= reach * (1 - scallop * np.sin(np.pi * np.clip(m.across, 0, 1))))


# What of the length of the male's rays the female's fins fill, from the first ray to the last.
FEMALE_REACH = {"dorsal": ([0.0, 0.2, 0.5, 0.8, 1.0], [0.45, 0.50, 0.58, 0.64, 0.62]),
                "anal": ([0.0, 0.12, 0.4, 0.8, 0.89, 0.945, 1.0], [0.70, 0.60, 0.46, 0.38, 0.34, 0.40, 0.44]),
                "caudal": ([0.0, 0.10, 0.25, 0.5, 0.75, 0.90, 1.0], [0.60, 0.76, 0.90, 1.0, 0.90, 0.76, 0.60])}


def paint_clear(m, name):
    """The female's fins. Clear means here: as pale as the water allows, with rays a little darker."""
    reach = np.interp(m.position, *FEMALE_REACH[name])
    along = m.along / reach
    colour = ramp(along, [0.0, 0.25, 0.8, 1.0], [(224, 184, 118), (232, 206, 150), (238, 220, 172), (230, 210, 160)])
    colour = mix(colour, (164, 122, 78), 0.62 * (m.ray < 0.21))
    if name == "dorsal":    # a trace of the male's bars
        colour = mix(colour, (150, 122, 88), 0.40 * ((along * 3.2 + 0.5 * (m.cell % 2)) % 1 < 0.35) * (along > 0.2))
    return mix(colour, (164, 128, 86), 0.40 * step(0.88, 0.97, along)), cut(m, reach)


def paint_dorsal(m):
    """Green to turquoise between dark rays, crossed by dark bars; the bars begin behind the first rays, and
    the hind upper edge is dusky."""
    glow = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(84, 200, 226), (112, 222, 214), (150, 226, 184), (158, 222, 172)])
    dark = np.array((62, 52, 58))
    length = np.interp(m.position, [0, 0.1, 0.4, 0.8, 1.0], [5, 9, 16, 16, 10])
    bar = ((m.along * length / 3.3 + 0.5 * (m.cell % 2)) % 1 < 0.36) & (m.position > 0.24)
    colour = mix(glow, dark, 0.92 * bar)
    colour = mix(colour, dark, 0.85 * (m.ray < 0.26))
    dusky = step(np.interp(m.position, [0.2, 0.5, 1.0], [1.05, 0.80, 0.66]), np.interp(m.position, [0.2, 0.5, 1.0], [1.10, 0.90, 0.78]), m.along)
    return mix(colour, (96, 78, 78), 0.92 * dusky), cut(m)


def paint_anal(m):
    """Red, brown at its base. The rays are blue towards the edge, along most of the fin; the point behind is
    plain red, and the last short rays are turquoise from end to end."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(140, 62, 48), (166, 56, 44), (200, 46, 36), (212, 44, 34)])
    colour = mix(colour, (232, 48, 34), step(0.74, 0.86, m.position) * step(0.35, 0.7, m.along))
    colour = mix(colour, colour * 0.74, 0.8 * ((m.across > 0.36) & (m.across < 0.64)) * step(0.80, 0.70, m.position))
    begin = np.interp(m.position, [0.0, 0.15, 0.5, 0.80, 0.86], [0.05, 0.15, 0.42, 0.66, 1.1])
    end = np.interp(m.position, [0.0, 0.6, 0.80], [1.0, 1.0, 0.95])
    blue = (m.ray < 0.42) & (m.along > begin) & (m.along < end) & (m.position < 0.80)
    colour = mix(colour, ramp(m.position, [0.2, 0.7], [(136, 222, 255), (164, 242, 252)]), 0.95 * blue)
    colour = mix(colour, (164, 244, 238), 0.95 * ((m.ray < 0.42) & (m.position > 0.92) & (m.along > 0.12) & (m.along < 0.92)))
    return colour, cut(m)


def paint_caudal(m):
    """A brown root, turquoise wedges along the rays and a broad red border."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 0.8, 1.0], [(158, 82, 60), (160, 72, 54), (196, 48, 36), (226, 46, 34), (214, 40, 32)])
    colour = mix(colour, colour * 0.80, 0.7 * ((m.across > 0.40) & (m.across < 0.60) & (m.along < 0.8)))
    outer = np.abs(m.position * 2 - 1)
    end = np.interp(outer, [0.0, 0.6, 1.0], [0.74, 0.78, 0.90])
    wedge = np.interp(m.along / end, [0.18, 0.30, 0.75, 1.0], [0.18, 0.56, 0.56, 0.20])
    ray = (m.ray < wedge) & (m.along > 0.17) & (m.along < end)
    colour = mix(colour, (168, 248, 238), 0.95 * ray)
    return mix(colour, (124, 34, 34), 0.75 * step(0.94, 0.97, m.along)), cut(m)


def paint_pectoral(form, m):
    """Small, clear fin: a sheet a little lighter than the flank behind it, with fine rays."""
    tones = [(134, 98, 92), (150, 112, 106), (156, 122, 118)] if form == "male" else [(226, 184, 120), (236, 206, 148), (242, 220, 170)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], tones)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, colour * 0.84, near < 0.24), cut(m)


def paint_pelvic(form, p, q):
    """A narrow blade that runs out into one long ray; painted by its place in the plane of the fin."""
    male = form == "male"
    long = PELVIC_LENGTH if male else PELVIC_LENGTH * 0.66
    share = p / long
    lead = np.interp(share, [0.0, 1.0], [1.3, 0.9 if male else 1.05])
    broad = np.interp(share, [-0.1, 0.0, 0.25, 0.55, 0.80, 1.0], [2.4, 2.8, 3.6, 3.0, 1.4, 0.7] if male else [2.4, 2.6, 2.6, 1.9, 1.2, 0.9])
    alpha = (q <= lead + 0.2) & (q >= lead - broad) & (share <= 1)
    if male:
        colour = ramp(share, [0.0, 0.15, 0.5, 1.0], [(170, 58, 44), (214, 46, 34), (238, 50, 36), (226, 46, 34)])
        colour = mix(colour, (112, 34, 34), 0.85 * (q > lead - 0.35) * (share < 0.85))
        colour = mix(colour, colour * 0.80, np.abs(q - lead + 0.55 * broad) < 0.17)
        colour = np.where((share > 0.87)[..., None], (246, 246, 240), colour)
    else:
        colour = ramp(share, [0.0, 0.5, 1.0], [(226, 184, 120), (220, 172, 114), (188, 136, 94)])
        colour = mix(colour, colour * 0.80, q > lead - 0.35)
    return colour, alpha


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
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (146, 78, 74), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    male = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal}
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        if name == "pelvic":
            fin_colour, fin_alpha = paint_pelvic(form, attrs[..., 0], attrs[..., 1])
        elif name == "pectoral":
            fin_colour, fin_alpha = paint_pectoral(form, place)
        else:
            fin_colour, fin_alpha = male[name](place) if form == "male" else paint_clear(place, name)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering on the spot: the pectoral fins scull in turn, a slow ripple runs through the soft fins.
    idle = animkit.Clip(2.6667, 96)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 45), ("tail", 3.0, 95), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 18 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (5 * sine(phase, 1, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 5 * sine(phase, 2, 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0, 4 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: rowing with the pectoral fins, with a slow, slight wave in the rear half.
    swim = animkit.Clip(1.3333, 48)
    animkit.yaw_wave(swim, [("body", 1.0, 0), ("rear", 3.2, 50), ("tail", 6.0, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 19 * sine(phase, 4, l)), s * 10 * sine(phase, 4, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (20 + 4 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.rotate("dorsal_fin_2", lambda phase: (-3, 0, 6 * sine(phase, 2, 70)))
    swim.rotate("anal_fin", lambda phase: (1, 0, 5 * sine(phase, 2, 130)))
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal and anal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", 3.5, 0), ("rear", 7.5, 40), ("tail", 14.0, 95), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (52, sign * 4, 0))
    dart.hold("dorsal_fin_2", "rotation", (-16, 0, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 7.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (30, 0, 0))
    clips["flop"] = flop

    # Taking air at the surface, or prey; played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
    clips["gape"] = gape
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
    # A unit test wants the simple bones to have fewer than half the faces of those they replace.
    replaced, simple = sum(len(fish.mesh(name).faces) for name in fish.far), sum(len(mesh.faces) for mesh in fish.far.values())
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {simple} replace {replaced}")
    assert 2 * simple < replaced, "the version seen from afar has too many faces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
