"""Zebrafish, or zebra danio (Danio rerio), wild type: model, texture and animations.

    python tools/species/zebrafish.py            writes the three asset files
    python tools/species/zebrafish.py --layout   writes a texture that shows the layout instead

An adult of 4 cm total length at real size: 16 units to the block, so 0.64 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. The outline is measured from a living fish exactly from the side, the stripes from
that one and from a fresh wild fish.

It is a few pixels large, and its stripes are all that is seen of it. So they are laid out as lines on
the whole fish, not on its parts: skin and tail fin ask the same table and meet without a step. The
light ones are as broad as on the palest fish, so that they do not vanish between two pixels.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "zebrafish"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.64
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.4           # texels per percent
EYE_DENSITY = 3.5
SNOUT = 15.7            # height of the snout, which puts the belly at y = 0.03
MIDDLE = SNOUT - 1.6    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.1, 1.5),
    (1.5, 2.1, -2.6, 2.4),
    (3.0, 2.95, -4.0, 3.0),
    (5.0, 3.7, -5.3, 3.5),
    (7.2, 4.3, -6.3, 3.95),
    (10.0, 4.9, -7.2, 4.35),
    (15.0, 5.7, -8.4, 4.80),
    (20.0, 6.4, -9.5, 5.10),
    (25.0, 7.1, -10.4, 5.25),
    (30.0, 7.6, -10.95, 5.30),
    (34.0, 7.8, -11.0, 5.25),
    (38.0, 7.85, -10.8, 5.10),
    (44.0, 7.7, -10.2, 4.75),
    (50.0, 6.5, -9.1, 4.20),
    (55.0, 5.2, -8.2, 3.65),
    (62.5, 3.7, -7.1, 2.90),
    (70.0, 2.75, -6.4, 2.15),
    (76.0, 2.3, -6.2, 1.60),
    (81.0, 2.35, -6.3, 1.10),
    (84.5, 2.5, -6.5, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (55.0, 70.0, 81.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 1.95               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The widest point is a little below the middle, so three of them catch light from above.
BODY_SHAPE = [(0.44, 0.045), (0.77, 0.190), (1.00, 0.54), (0.70, 0.870)]
REAR_SHAPE = [(0.46, 0.045), (0.78, 0.180), (1.00, 0.54), (0.70, 0.860)]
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
    """Height of the line where the jaws meet: it opens at the very tip and falls steeply, as the mouth is turned up."""
    return SNOUT + 0.1 - np.asarray(d) * 2.1 / MOUTH_CORNER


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


CHEEK_AT = 16.5


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.84, 0.15), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 15.5, 14.5], [(0.46, 0.035), (0.84, 0.150), (1.0, 0.66), (0.70, 0.90)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.030), (0.86, 0.12), (1.0, 0.66), (0.70, 0.90)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(84.5, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([25, 25, 25, 25, 24, 23], BODY_SHAPE),
        section(34.0, BODY_SHAPE),
        section(44.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 8, 10, 11
EYE = dict(d=7.2, y=SNOUT - 1.1, radius=3.0)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (218, 2), "jaw": (218, 30), "mouth": (236, 30), "caudal": (2, 60),
          "dorsal": (62, 62), "anal": (112, 62), "pectoral": (62, 102), "pelvic": (112, 102)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


ANAL_BASE = (48.5, 68.5)


def dorsal_rays():
    """One short fin with a rounded tip, far back above the front of the anal fin."""
    tips = spread([(53.6, 15.6), (56.2, 16.7), (60.0, 15.6), (63.2, 12.6), (64.6, 9.2), (64.0, 5.6)], 7)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(47.0, 58.0, 7), tips)]


def anal_rays():
    """Long at its base, deepest in front, with a gently rounded edge up to the tail stalk."""
    tips = spread([(54.2, -14.6), (57.2, -15.6), (62.0, -14.6), (67.0, -12.2), (70.8, -9.6), (72.8, -7.4)], 9)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 9), tips)]


def caudal_rays():
    """Forked, with two equal, softly pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [92.4, 93.6, 96.6, 99.4, 100.0, 98.2])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0, 2.1, 5.8, 9.2, 11.3, 12.2]) * np.sign(t)
        rays.append(((81.0, AXIS + 4.1 * t), (far, AXIS + 0.5 + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Narrow."""
    tips = [(12.6, 1.6), (12.4, -0.8), (9.6, -2.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 3), tips)]


def pelvic_rays():
    tips = [(9.0, 2.4), (9.2, -0.2), (7.0, -2.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 4, 6], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 3, 6, 8], pad=0.5, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.3, SNOUT - 6.6, z(19.5)])
PECTORAL_ALONG = unit([0.36, -0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8, SNOUT - 10.2, z(38.5)])
PELVIC_ALONG = unit([0.22, -0.55, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(47.0)), z(47.0)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), z(ANAL_BASE[0])))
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
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 3, 5]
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.2, z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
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
# The game halves the light on a flank that faces east or west. So the dark stripes are steel blue, not
# black, and the light ones nearly as light as gold can be.

BACK = (112, 98, 56)
GOLD = (255, 224, 132)
FIN_GOLD = (246, 190, 76)
SKIN = ([0.00, 0.10, 0.24, 0.72, 0.80, 0.90, 1.00],       # what lies under the stripes, from back to belly
        [(92, 80, 46), (108, 94, 54), BACK, (250, 226, 164), (240, 236, 214), (238, 242, 240), (246, 248, 248)])
BLUE = ([0.0, 0.5, 1.0], [(28, 46, 64), (48, 90, 132), (32, 54, 86)])      # across a dark stripe

# The dark stripes: distance from the snout, upper and lower edge. The light ones are what is left between.
# The last three run on over the tail fin to its end, spreading a little with its rays.
STRIPES = [
    [(15.5, 3.4, 3.0), (20, 4.3, 3.2), (30, 5.0, 3.7), (45, 5.4, 4.0), (55, 4.5, 3.7), (62, 3.5, 3.3)],
    [(16.5, 1.7, 0.7), (20, 2.1, 0.3), (30, 2.5, 0.3), (45, 2.7, 0.4), (55, 2.6, 0.3), (62, 2.4, 0.2), (70, 2.0, 0.1), (81, 1.9, 0.2), (86, 2.2, 0.8), (91, 2.9, 1.7), (96.5, 3.8, 3.0)],
    [(18.5, -1.4, -2.6), (21, -1.0, -3.3), (30, -1.2, -3.8), (45, -1.2, -4.1), (55, -1.2, -4.0), (62, -1.2, -3.8), (70, -1.2, -3.5), (81, -1.0, -3.0), (86, -1.0, -2.6), (94, -1.0, -2.1)],
    [(22, -5.0, -5.3), (26, -5.1, -6.2), (30, -5.3, -6.8), (45, -5.6, -7.4), (55, -5.4, -7.0), (62, -5.1, -6.4), (70, -4.8, -6.0), (81, -4.4, -6.1), (86, -4.6, -5.9), (91, -5.2, -6.4), (97, -6.1, -7.1)],
]


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def stripe(d, y, table):
    """How much of a texel the stripe covers, and where across the stripe it lies (0 at its upper edge).
    An edge that cuts a texel is mixed, so that the slow slope of a stripe shows no steps."""
    at, upper, lower = np.transpose(table)
    high, low = np.interp(d, at, upper), np.interp(d, at, lower)
    half = 0.5 / DENSITY
    cover = np.clip((np.minimum(high, y + half) - np.maximum(low, y - half)) * DENSITY, 0, 1)
    ends = np.clip((d - at[0]) * DENSITY + 0.5, 0, 1) * np.clip((at[-1] - d) * DENSITY + 0.5, 0, 1)
    return cover * ends, np.clip((high - y) / np.maximum(high - low, 0.01), 0, 1)


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    colour = ramp(t, *SKIN)
    # Gold wherever the stripes run, from the uppermost down to a line below the lowest one.
    upper = np.mean([np.interp(d, *np.transpose(STRIPES[0])[[0, i]]) for i in (1, 2)], axis=0)
    lower = np.interp(d, [16, 23, 30, 45, 55, 62, 70], [-4.4, -6.2, -7.8, -8.6, -8.0, -7.4, -7.0])
    between = (y < upper) * step(lower - 0.6, lower + 0.2, y)
    gold = ramp(y, [-7.0, -4.0], [(255, 236, 164), GOLD])      # lighter below, where the flank turns away from the light
    colour = mix(colour, gold, between * step(14.5, 17.5, d))
    # The uppermost light stripe is lost in the olive of the back towards the tail.
    over = np.interp(d, *np.transpose(STRIPES[1])[:2])
    colour = mix(colour, BACK, (y > over - 0.2) * step(49, 61, d))
    colour = colour * (1 - 0.07 * (scales() & (d > 17) & (y > upper)))[..., None]
    # yellow at the root of the tail fin, as the fin itself
    colour = mix(colour, FIN_GOLD, step(74, 83, d))
    for i, table in enumerate(STRIPES):
        cover, across = stripe(d, y, table)
        tone = ramp(across, *BLUE)
        if i == 0:
            tone = mix(tone, (50, 52, 48), 0.6)
        # a shimmer in long soft patches, brightest on the broad stripes of the hind body
        shimmer = (noise(d * 0.22 + 7 * i, y * 0.2, 5) - 0.35) * step(20, 34, d) * step(80, 66, d) * (i > 0)
        tone = mix(tone, (62, 116, 196), 0.55 * np.clip(shimmer, 0, 1))
        colour = mix(colour, mix(tone, INK, step(74, 83, d)), cover * 0.96)
    return paint_face(colour, d, y, t)


def paint_face(colour, d, y, t):
    """Snout, cheek and gill cover."""
    head = d < 18.6 - 0.10 * (y + 3) ** 2 * (y > -8)
    face = ramp(y, [-7.5, -4.5, -2.0, 0.6, 2.2, 4.5], [(248, 250, 250), (242, 244, 244), (222, 216, 208), (176, 160, 116), (132, 116, 70), (96, 84, 48)])
    colour = np.where((head & (y < np.maximum(3.0, 0.16 * d + 0.6)))[..., None], face, colour)
    # olive snout, a dark line where the jaws meet
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (138, 122, 82), 0.85 * (step(5.0, 3.0, d) * (y > cleft)))
    colour = mix(colour, (58, 52, 46), 0.8 * ((np.abs(y - cleft) < 0.26) & (d < 3.3)))
    # gill cover: bluish violet shine above, pearl below, a dark crease behind it
    plate = np.hypot((d - 14.4) / 3.3, (y + 4.6) / 3.6)
    colour = mix(colour, (250, 242, 246), 0.9 * step(1.05, 0.65, plate))
    shine = np.hypot((d - 13.8) / 3.2, (y + 1.1) / 2.2)
    colour = mix(colour, (164, 150, 212), 0.70 * step(1.1, 0.5, shine))
    front, _ = polyline_distance(d, y, [(11.2, 0.4), (11.4, -3.0), (10.4, -5.6), (8.4, -6.6)])
    colour = mix(colour, (166, 152, 170), 0.5 * step(0.65, 0.25, front))
    crease, _ = polyline_distance(d, y, [(16.4, 1.0), (18.0, -1.0), (18.4, -3.8), (17.4, -6.6), (15.4, -8.2)])
    return mix(colour, (112, 92, 104), 0.65 * step(0.75, 0.30, crease))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(158, 146, 116), (206, 206, 200), (236, 238, 238)])
    return mix(colour, (58, 52, 46), 0.6 * (k < 0.14))


def paint_eye(attrs):
    """Large black pupil in a silver-white iris with a yellowish ring, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(248, 250, 246), (246, 244, 226), (226, 210, 150), (150, 134, 84)])
    iris = mix(iris, (250, 224, 130), 0.55 * step(0.68, 0.50, radius))
    colour = np.where((radius < 0.94)[..., None], iris, ramp(height, [-0.6, 0.3], [(214, 212, 208), (104, 92, 60)]))
    colour = np.where((radius < 0.44)[..., None], (10, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.60)) < 0.30)[..., None], (240, 246, 250), colour)


# The fins are closed sheets: gaps between the rays would tear the stripes that cross them.
INK = (34, 50, 76)              # a dark stripe on a fin
EDGE = 1.0                      # breadth of the ray at the front of a fin


def rays(m, colour, depth=0.10):
    """Rays as lines a shade darker than the membrane, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    return colour * (1 - depth * ((near < 0.22) & (m.gap > 0.9) & (m.along > 0.15)))[..., None]


def paint_dorsal(m, d, y):
    colour = ramp(m.along, [0.0, 0.35, 0.8, 0.86, 1.0], [(140, 118, 60), (186, 156, 76), (204, 176, 92), (240, 226, 160), (246, 236, 186)])
    colour = rays(m, colour, 0.18)
    return mix(colour, (112, 94, 52), 0.7 * ((m.cell == 0) & (m.across * m.gap < EDGE * 0.6) & (m.along < 0.8)))


def paint_anal(m, d, y):
    """Three dark stripes along the fin, beside its base and not along its rays."""
    colour = rays(m, ramp(m.along, [0.0, 0.5, 1.0], [(250, 214, 122), FIN_GOLD, (250, 204, 104)]))
    base = np.interp(d, ANAL_BASE, [float(bot(b)) - SNOUT for b in ANAL_BASE])
    below = base - y
    for start, end in ((1.0, 2.3), (3.7, 5.0), (6.2, 7.2)):
        cover = np.clip((np.minimum(end, below + 0.2) - np.maximum(start, below - 0.2)) * DENSITY, 0, 1)
        colour = mix(colour, INK, 0.9 * cover)
    return colour


def paint_caudal(m, d, y):
    colour = rays(m, ramp(m.along, [0.0, 0.5, 1.0], [FIN_GOLD, (248, 196, 88), (252, 212, 120)]), 0.05)
    for table in STRIPES[1:]:
        cover, across = stripe(d, y, table)
        colour = mix(colour, INK, 0.94 * cover)
    return colour


def paint_paired(m, d, y):
    return rays(m, ramp(m.along, [0.0, 0.4, 1.0], [(226, 176, 74), (236, 192, 92), (246, 220, 150)]), 0.16)


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (120, 84, 80), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        colour[mask], alpha[mask] = painter(place, p, q - SNOUT)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, never quite still: the pectoral fins flutter, the tail trembles.
    idle = animkit.Clip(1.6, 72)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.2, 40), ("tail", 4.0, 90), ("caudal_fin", 7.0, 140)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 6, l)), s * 12 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two and a half lengths a second: three short beats a second.
    swim = animkit.Clip(0.6667, 32)
    animkit.yaw_wave(swim, [("body", 2.2, 0), ("rear", 5.5, 50), ("tail", 8.5, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", 4.5, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (26, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.4 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
