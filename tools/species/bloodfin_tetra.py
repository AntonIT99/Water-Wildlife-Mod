"""Bloodfin tetra (Aphyocharax anisitsi): model, texture and animations.

    python tools/species/bloodfin_tetra.py            writes the three asset files
    python tools/species/bloodfin_tetra.py --layout   writes a texture that shows the layout instead

An adult of 5 cm total length at real size: 16 units to the block, so 0.8 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are the mean of four photographs of living fish from the side.

It comes in shoals and is a few pixels large, so it gets few faces: for the long spindle of the body, the
edge of the gill cover, the large eye and the outline of the fins. Lips, scales and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "bloodfin_tetra"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.80
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.0           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 17.2            # height of the snout, which puts the tip of the anal fin at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.2, 2.1),
    (1.5, 2.2, -2.5, 3.1),
    (3.5, 3.4, -4.1, 3.75),
    (7.5, 5.0, -6.2, 4.35),
    (12.0, 6.4, -7.9, 4.95),
    (16.5, 7.6, -9.1, 5.45),
    (19.5, 8.3, -9.6, 5.0),
    (26.0, 9.4, -10.2, 5.6),
    (33.0, 10.1, -10.5, 5.75),
    (40.0, 10.4, -10.5, 5.6),
    (46.5, 10.2, -10.1, 5.25),
    (54.0, 9.1, -9.1, 4.65),
    (60.0, 8.0, -7.7, 4.05),
    (66.0, 7.1, -6.3, 3.35),
    (72.0, 6.0, -4.8, 2.7),
    (76.5, 5.1, -4.0, 2.2),
    (83.0, 4.4, -3.8, 1.4),
    (87.0, 4.6, -4.2, 0.0),
])
MOUTH_CORNER = 3.5
JOINTS = (54.0, 76.5, 83.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.3                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The belly is rounder than the back, as in life.
BODY_SHAPE = [(0.45, 0.040), (0.78, 0.190), (1.00, 0.64), (0.72, 0.910)]
REAR_SHAPE = [(0.46, 0.045), (0.78, 0.190), (1.00, 0.61), (0.68, 0.900)]
TAIL_SHAPE = [(0.60, 0.070), (0.88, 0.240), (1.00, 0.57), (0.74, 0.850)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, turned up."""
    return SNOUT - 0.1 - np.asarray(d) * 1.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.8):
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
    cheek = section([15.5, 16.0, CHEEK_AT, CHEEK_AT, 15.8, 14.0], [(0.46, 0.035), (0.84, 0.170), (1.0, 0.62), (0.70, 0.90)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.030), (0.86, 0.12), (1.0, 0.64), (0.70, 0.90)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.7, 0.45, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        # The gill cover ends in an edge that stands off the shoulder behind it.
        section([19.0, 19.2, 19.5, 19.5, 18.4, 16.4], [(0.48, 0.040), (0.83, 0.185), (1.0, 0.63), (0.74, 0.90)]),
        section(27.0, BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(46.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(65.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 9, 11, 12
EYE = dict(d=7.6, y=SNOUT - 0.55, radius=3.3)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (186, 2), "eye": (228, 74), "jaw": (228, 102), "mouth": (240, 102), "adipose": (228, 114),
          "dorsal": (2, 76), "anal": (50, 76), "pectoral": (106, 76), "pelvic": (146, 76)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


# The rays are fewer than in life, or there would be no room for the skin between them.

def dorsal_rays():
    """One short, high triangle just behind the middle, leaning back."""
    tips = spread([(62.6, 19.8), (63.4, 18.8), (62.6, 15.6), (61.6, 12.8), (60.6, 10.6)], 6)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(46.8, 56.0, 6), tips)]


def anal_rays():
    """A long base with a high lobe in front, then a hollow edge up to the tail stalk."""
    tips = spread([(62.8, -16.6), (64.8, -16.0), (66.0, -12.8), (68.6, -9.6), (72.2, -7.4), (77.0, -5.4)], 9)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(53.6, 74.0, 9), tips)]


def caudal_rays():
    """Deeply forked, with slender lobes; the lower one is a little larger."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [90.8, 92.6, 96.0, 98.9, 100.0, 99.2])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0, 2.0, 5.3, 9.0, 11.7, 12.8]) * (1.0 if t > 0 else -1.08)
        rays.append(((83.5, AXIS + 3.7 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Long and narrow."""
    tips = [(15.0, 1.6), (13.6, -1.2), (9.8, -3.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 3), tips)]


def pelvic_rays():
    tips = [(11.0, 2.8), (10.8, -0.4), (7.8, -3.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.6, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5], pad=0.6, embed=1.8),
        "anal": Fin(anal_rays(), [0, 3, 8], pad=0.6, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], pad=0.6, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.3, SNOUT - 6.4, z(20.0)])
PECTORAL_ALONG = unit([0.36, -0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 10.0, z(38.0)])
PELVIC_ALONG = unit([0.24, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))
ADIPOSE = [(73.0, -0.5), (76.2, 2.0), (78.2, 1.9), (76.2, -0.5)]    # places (d, height above the back)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 1, 0))
    body = model.bone("body", "root", (0, SNOUT + 1, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(46.8)), z(46.8)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(ADIPOSE[0][0])), z(ADIPOSE[0][0])))
    model.bone("anal_fin", "rear", (0, float(bot(54.0)), z(54.0)))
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
        inner = (ring - centre) * (1 - 0.62 / ring[:, 0].max(), 0.94, 1) + centre - (0, 0, 1.8)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (1.8 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (1.8 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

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
    model.mesh("dorsal_fin_2").add([(0, float(top(d)) + h, z(d)) for d, h in ADIPOSE], [(x + (d - ADIPOSE[0][0]) * DENSITY, y + (2.0 - h) * DENSITY) for d, h in ADIPOSE],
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
    foot, dome = circle(EYE_RIM, -0.7), circle(0.78, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so silver and red are as light as they can be.

BACK = ([0.0, 0.25, 0.7, 1.0], [(84, 80, 48), (100, 96, 58), (116, 114, 72), (138, 142, 100)])      # from the ridge to the gleam
SILVER = ([0.0, 0.3, 0.65, 1.0], [(206, 226, 218), (224, 238, 232), (238, 246, 244), (250, 250, 246)])  # from the gleam to the belly
RED = (255, 60, 44)
DEEP = (242, 38, 32)            # membrane between red rays
# The gleam along the side: height of its middle and half its breadth above the snout, and its colour.
GLEAM_D = [18, 26, 40, 55, 70, 83]
GLEAM_Y = [2.6, 2.9, 2.7, 1.9, 0.9, 0.4]
GLEAM_WIDE = [1.6, 2.2, 2.5, 2.4, 2.1, 1.8]
GLEAM = ([18, 34, 52, 68, 83], [(204, 230, 190), (184, 236, 214), (170, 226, 240), (142, 204, 255), (124, 186, 255)])


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """The free edges of the scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    middle, wide = np.interp(d, GLEAM_D, GLEAM_Y), np.interp(d, GLEAM_D, GLEAM_WIDE)
    high, low = middle + wide, middle - wide
    ridge, belly = top(d) - SNOUT, bot(d) - SNOUT
    colour = np.where((y > middle)[..., None], ramp(step(ridge, high, y), *BACK), ramp(step(low, belly, y), *SILVER))
    edge = scales() & (d > 20) & (d < 82)
    # scales: outlined in dark on the back, catching the light on the flank
    colour *= (1 - 0.10 * (edge & (y > high)))[..., None]
    glint = np.clip(0.55 + 1.5 * (noise(d * 0.45, y * 0.5, 11) - 0.5), 0, 1) * step(0.95, 0.80, t) * step(21, 25, d)      # not every scale shines
    lit = np.roll(edge, -1, axis=1)
    colour *= (1 - 0.17 * glint * (edge & (y <= high)))[..., None]
    # soft upright patches of greenish and rosy silver
    patches = noise(d * 0.30, y * 0.12, 5) - 0.5
    flank = step(20, 24, d) * step(80, 70, d) * (y < low) * step(0.95, 0.75, t)
    colour = np.where((patches > 0)[..., None], mix(colour, (196, 236, 216), 1.1 * patches * flank), mix(colour, (190, 206, 232), -1.1 * patches * flank))
    # the gleam, strongest at the tail
    glow = ramp(d, *GLEAM) * (1 - 0.15 * glint * edge)[..., None]
    across = np.abs(y - middle) / wide
    colour = mix(colour, glow, step(1.5, 0.3, across) * step(17.5, 24, d) * np.interp(d, [20, 45, 70], [0.80, 0.90, 1.0]))
    colour = mix(colour, (255, 255, 255), 0.65 * glint * (lit & (y <= high)))
    # red soaks into the skin along the base of the anal fin and before the tail
    flush = step(2.5, 0.9, y - belly) * step(3.0, 1.5, np.abs(x)) * step(49, 55, d) * step(79, 74, d)
    colour = mix(colour, (255, 74, 54), 0.90 * flush)
    pelvic = step(1.9, 0.9, y - belly) * step(0.8, 1.8, np.abs(x)) * step(36.5, 38, d) * step(47, 42, d)
    colour = mix(colour, (255, 110, 88), 0.75 * pelvic)
    tail = step(81.4, 83.4, d + 0.25 * np.abs(y - 0.3))
    colour = mix(colour, (244, 42, 34), tail)
    return paint_face(colour, d, y, t)


def paint_face(colour, d, y, t):
    """Snout, cheek and gill cover: olive crown, golden green behind the eye, brassy silver cover."""
    crown = mix(plain((92, 86, 52), d), (128, 122, 92), step(5.0, 0.5, d))
    line = np.interp(d, [0, 4, 9, 14, 19], [-0.3, 1.0, 2.7, 3.0, 3.2])     # lower edge of the crown
    side = ramp(step(line, bot(d) - SNOUT, y), [0.0, 0.35, 1.0], [(206, 206, 158), (232, 230, 206), (246, 244, 238)])
    head = step(20.0, 18.4, d + 0.10 * np.abs(y + 2))
    colour = mix(colour, mix(side, crown, step(line - 0.5, line + 0.5, y)), head)
    colour = mix(colour, (142, 134, 104), 0.7 * step(3.6, 0.6, d))        # lips
    green = np.hypot((d - 14.2) / 4.0, (y - 4.1) / 1.7)
    colour = mix(colour, (164, 184, 84), 0.75 * step(1.25, 0.4, green))
    gold = np.hypot((d - 15.2) / 3.4, (y + 1.2) / 5.0) + 0.5 * (noise(d * 0.6, y * 0.6, 9) - 0.5)
    colour = mix(colour, (248, 230, 150), 0.80 * step(1.2, 0.5, gold))
    # the dark slit behind the gill cover, and the fold before it
    slit, _ = polyline_distance(d, y, [(17.2, 2.0), (18.8, 0.0), (19.1, -3.2), (18.0, -6.2), (15.6, -8.2)])
    colour = mix(colour, (128, 108, 82), 0.65 * step(0.80, 0.30, slit))
    fold, _ = polyline_distance(d, y, [(12.2, -2.0), (12.0, -4.6), (9.6, -6.6)])
    colour = mix(colour, (170, 162, 138), 0.60 * step(0.6, 0.25, fold))
    cleft = mouth(d) - SNOUT
    return mix(colour, (74, 62, 50), 0.8 * ((np.abs(y - cleft) < 0.30) & (d < 3.8)))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(190, 184, 156), (226, 222, 206), (242, 240, 234)])
    return mix(colour, (74, 62, 50), 0.7 * (k < 0.14))


def paint_eye(attrs):
    """Large black pupil in a silver iris, which is yellow above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, -0.1, 0.35, 0.8], [(226, 230, 226), (246, 246, 236), (244, 230, 156), (216, 192, 98)])
    colour = np.where((radius < 0.93)[..., None], iris, ramp(height, [-0.6, 0.3], [(204, 202, 186), (96, 88, 50)]))
    colour = np.where((radius < 0.52)[..., None], (10, 10, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.75), np.abs(b - 0.80)) < 0.36)[..., None], (250, 252, 255), colour)


RAY = 0.55                      # half the breadth of a painted ray
PALE, FILM = (240, 236, 218), (212, 210, 194)       # rays of the clear parts and the skin between them


def paint_fin(m, red):
    """Opaque all over, as nothing can be half clear: `red` says how much of each texel is blood red, the
    rest is as pale as a glassy fin before water."""
    near = np.minimum(m.across, 1 - m.across) * m.gap
    ray = ((near < RAY) & (m.gap > 1.3))[..., None]
    red = np.broadcast_to(red, m.along.shape)
    colour = mix(np.where(ray, PALE, FILM).astype(float), np.where(ray, RED, DEEP).astype(float), red)
    return colour, m.inside & (m.along <= 1)


def paint_dorsal(m):
    """Red at its base and in the middle of its front, clear towards the edge."""
    return paint_fin(m, step(0.72, 0.40, m.along + 0.25 * m.position))


def paint_caudal(m):
    """The root and most of the lower lobe are red, the upper lobe and the tips clear and smoky."""
    end = np.interp(m.position, [0.0, 0.30, 0.50, 0.62, 1.0], [0.72, 0.78, 0.64, 0.46, 0.36])
    return paint_fin(m, step(end + 0.12, end - 0.12, m.along))


def paint_pectoral(m):
    colour, alpha = paint_fin(m, 0.0)
    return mix(colour, (176, 188, 180), 0.65), alpha


FIN_PAINTERS = {"dorsal": paint_dorsal, "caudal": paint_caudal, "pectoral": paint_pectoral,
                "anal": lambda m: paint_fin(m, step(1.25, 0.90, m.along)), "pelvic": lambda m: paint_fin(m, step(1.30, 0.85, m.along))}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    mask, attrs = paintkit.bake(faces, "adipose", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = mix(plain((206, 30, 24), mask), RED, step(0.0, 1.4, attrs[..., 1]))[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (120, 84, 88), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = FIN_PAINTERS[name](place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins flutter, the tip of the tail trembles.
    idle = animkit.Clip(2.0, 96)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.0, 40), ("tail", 4.0, 90), ("caudal_fin", 8.0, 140)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 8, l)), s * 12 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second: four beats a second, a wave in the rear half.
    swim = animkit.Clip(0.5, 32)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 6.0, 50), ("tail", 7.0, 95), ("caudal_fin", 11.0, 140)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 4.5, 0), ("rear", 13.0, 50), ("tail", 13.0, 95), ("caudal_fin", 17.0, 140)], cycles=2)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 1) + 7.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
