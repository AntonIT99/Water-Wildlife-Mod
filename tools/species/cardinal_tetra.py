"""Cardinal tetra (Paracheirodon axelrodi): model, texture and animations.

    python tools/species/cardinal_tetra.py            writes the three asset files
    python tools/species/cardinal_tetra.py --layout   writes a texture that shows the layout instead

An adult of 3.5 cm total length at real size: 16 units to the block, so 0.56 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are the middle of three photographs of living fish from the side, the
width is from one from the front.

What tells it from the neon tetra: the red runs from the gill cover to the roots of the tail fin, over the
whole flank; the body is deeper, and so is the stripe; the dorsal fin stands further forward.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "cardinal_tetra"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.56
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.0           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 21.4            # height of the snout, which puts the tips of the fins at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.7, 2.2),
    (1.5, 2.5, -2.9, 3.3),
    (3.0, 3.8, -4.0, 4.0),
    (5.0, 5.0, -5.3, 4.6),
    (8.0, 6.3, -6.9, 5.2),
    (12.0, 7.8, -8.5, 5.7),
    (17.0, 9.5, -9.8, 6.1),
    (20.0, 10.5, -10.5, 6.3),
    (25.0, 11.9, -11.5, 6.5),
    (30.0, 12.9, -12.0, 6.6),
    (36.0, 13.6, -12.2, 6.5),
    (41.0, 13.8, -11.9, 6.3),
    (45.0, 12.8, -11.4, 6.0),
    (50.0, 11.2, -10.6, 5.5),
    (55.0, 10.2, -9.5, 4.9),
    (60.0, 9.5, -7.7, 4.2),
    (65.0, 8.6, -5.5, 3.5),
    (70.0, 7.6, -3.4, 2.8),
    (75.0, 6.5, -2.0, 2.2),
    (80.0, 6.0, -1.7, 1.6),
    (84.0, 6.3, -2.6, 1.1),
    (88.0, 6.7, -3.2, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (53.0, 71.5, 83.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.85               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The one that carries the stripe leans back, which gives it more of the light from above.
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
    end = section(88.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([28, 28, 28, 28, 27, 26], BODY_SHAPE),
        section(41.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=7.8, y=SNOUT + 0.45, radius=4.05)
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


# The rays are fewer than in life, or there would be no room for the clear membrane between them.

def dorsal_rays():
    """A high, pointed triangle just in front of the middle, leaning back."""
    tips = spread([(57.2, 25.0), (58.0, 22.6), (57.0, 18.6), (55.6, 15.4), (54.2, 13.2)], 5)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(40.6, 50.4, 5), tips)]


def anal_rays():
    """A long, pointed front lobe, then a hollow edge up to the tail stalk."""
    tips = spread([(64.4, -20.2), (66.4, -19.4), (66.6, -15.0), (68.2, -10.6), (71.2, -7.2), (75.4, -4.6)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(53.8, 71.0, 7), tips)]


def caudal_rays():
    """Forked, with two equal, slightly rounded lobes."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [91.6, 93.0, 96.2, 99.0, 100.0, 98.6])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0, 2.4, 6.4, 10.8, 13.8, 15.0]) * np.sign(t)
        rays.append(((84.0, AXIS + 4.2 * t), (far, AXIS - 0.7 + high)))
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
PECTORAL_ORIGIN = np.array([5.4, SNOUT - 6.8, z(20.0)])
PECTORAL_ALONG = unit([0.36, -0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.4, SNOUT - 11.0, z(39.5)])
PELVIC_ALONG = unit([0.22, -0.55, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))
ADIPOSE = [(72.4, -0.5), (75.0, 2.0), (77.0, 1.9), (75.8, -0.5)]    # places (d, height above the back)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 1, 0))
    body = model.bone("body", "root", (0, SNOUT + 1, z(35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(40.6)), z(40.6)))
    model.bone("anal_fin", "rear", (0, float(bot(53.8)), z(53.8)))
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
# The game halves the light on a flank that faces east or west. So the stripe is as light as a colour
# can be without turning white, and a line of the darkest back colour above it makes it glow.

# On the belly and in front, where neither the stripe nor the red lies: from the middle of the back to the middle of the belly.
SKIN = ([0.00, 0.20, 0.50, 0.70, 0.84, 1.00],
        [(80, 72, 48), (104, 94, 66), (196, 182, 176), (232, 222, 220), (246, 242, 240), (255, 254, 250)])
BACK = ([0, 0.35, 0.75, 1.0], [(82, 74, 48), (104, 94, 62), (84, 82, 68), (46, 56, 86)])   # olive-brown, dusky blue beside the stripe
DARK = (22, 30, 74)
RED = (255, 34, 26)

# Edges of the stripe and of the red, heights above the snout.
STRIPE_D = [9.0, 12.0, 17.0, 22.0, 30.0, 37.0, 45.0, 55.0, 65.0, 71.0, 75.0]
STRIPE_TOP = [4.5, 5.0, 5.6, 6.5, 7.6, 8.4, 8.8, 8.4, 7.6, 6.7, 5.5]
STRIPE_LOW = [1.2, 1.2, 1.0, 1.1, 1.9, 2.9, 3.9, 4.6, 4.8, 5.0, 5.3]
RED_LOW = ([11, 14, 18, 22, 28, 36, 46, 51, 55], [-4.4, -6.2, -7.0, -6.7, -7.6, -8.5, -9.0, -10.4, -13.0])
STREAK = [(50.5, -7.0), (56.0, -6.7), (62.0, -4.9), (68.0, -2.4), (74.0, -0.7), (79.0, -0.3)]    # dark line above the anal fin
STRIPE = ([0.00, 0.14, 0.30, 0.50, 0.72, 0.88, 1.00],       # from its upper edge to its lower one
          [(24, 84, 255), (22, 136, 255), (30, 204, 255), (48, 232, 255), (36, 230, 255), (24, 206, 255), (28, 160, 255)])


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    colour = ramp(t, *SKIN)
    high, low = np.interp(d, STRIPE_D, STRIPE_TOP), np.interp(d, STRIPE_D, STRIPE_LOW)
    back_line = top(d) - SNOUT
    above = y > high
    colour = np.where((above & (d > 9))[..., None], ramp(step(back_line, high, y), *BACK), colour)
    edge = scales() & (d > 18)
    colour *= (1 - 0.14 * (edge & above))[..., None]
    colour = mix(colour, DARK, 0.80 * (above & (y < high + 0.75) & (d > 10) & (d < 74) & (back_line > high + 1.7)))
    # The red covers all of the flank below the stripe, from the gill cover to the roots of the tail fin.
    # On the front half its lower edge frays out into the white of the belly.
    ragged = 1.3 * (noise(d * 0.55, y * 0.30, 5) - 0.5) * step(18, 24, d) * step(54, 48, d)
    under = np.interp(d, *RED_LOW) + ragged
    red = (d > 10.4) & (y > under) & (y < np.where(d > 75, back_line - 1.0, low))
    tone = ramp(t, [0.05, 0.3, 0.55, 0.8, 1.0], [(196, 22, 20), (240, 28, 22), RED, (255, 58, 40), (255, 92, 64)])
    tone = tone * (1 - 0.07 * edge)[..., None]
    # Lighter patches in the front half, and a dusky seam below the stripe behind it.
    tone = mix(tone, (255, 96, 74), 0.45 * step(0.55, 0.8, noise(d * 0.40, y * 0.45, 9)) * step(44, 30, d))
    tone = mix(tone, (96, 16, 40), 0.60 * step(low - 1.6, low - 0.2, y) * step(26, 38, d) * step(76, 68, d))
    streak, _ = polyline_distance(d, y, STREAK)
    tone = mix(tone, (110, 16, 18), 0.60 * step(1.0, 0.25, streak) * step(50, 57, d) * step(79, 72, d))
    colour = np.where(red[..., None], tone, colour)
    pale = step(under - 1.2, under, y) * (y <= under) * (d > 20)
    colour = mix(colour, (255, 186, 172), 0.55 * pale)
    # The olive of the back runs out on the stalk, which is red all round.
    colour = np.where(((d > 74) & (y >= back_line - 1.0))[..., None], mix(plain((110, 62, 42), d), (206, 30, 24), step(76, 84, d)), colour)
    colour = paint_face(colour, d, y, t)
    # the stripe, over everything
    across = (high - y) / np.maximum(high - low, 0.01)
    inside = (across >= 0) & (across <= 1) & (d < 75) & (d > 9)
    glow = ramp(across, *STRIPE)
    glow = mix(glow, (44, 140, 255), 0.55 * step(62, 75, d))
    glint = noise(d * 0.6, y * 0.8, 13) - 0.5
    glow = mix(glow, (110, 250, 255), 0.5 * np.clip(glint * 2, 0, 1) * step(70, 56, d))
    return np.where(inside[..., None], glow, colour)


def paint_face(colour, d, y, t):
    """Snout, cheek and gill cover."""
    back_line = top(d) - SNOUT
    # crown and snout: brown-grey, translucent towards the lips
    crown = mix(plain((88, 80, 58), d), (138, 124, 112), step(6.0, 0.5, d))
    colour = np.where(((d < 9.2) & (y > np.interp(d, [0, 3, 6, 9.2], [-1.0, 0.0, 3.0, 4.4])))[..., None], crown, colour)
    colour = np.where(((d < 5) & (y <= np.interp(d, [0, 3, 6], [-1.0, 0.0, 3.0])) & (y > mouth(d) - SNOUT))[..., None], (168, 150, 146), colour)
    # a fleck of the stripe before the eye
    colour = np.where(((d > 1.7) & (d < 4.6) & (y < 0.9) & (y > -0.8))[..., None], (52, 190, 250), colour)
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (70, 52, 54), 0.75 * ((np.abs(y - cleft) < 0.30) & (d < 3.4)))
    # Behind the eye a silver-pink cheek; the gill cover itself is red, with a rosy sheen and a dark hind edge.
    cheek = np.hypot((d - 9.8) / 2.6, (y + 4.4) / 2.2)
    colour = mix(colour, (240, 222, 232), 0.8 * step(1.15, 0.75, cheek))
    cover = np.hypot((d - 15.0) / 3.4, (y + 2.7) / 3.4)
    colour = mix(colour, (244, 40, 62), 0.70 * step(1.2, 0.5, cover))
    crease, _ = polyline_distance(d, y, [(17.6, 0.8), (19.0, -1.4), (19.2, -4.4), (17.6, -7.4), (15.0, -8.6)])
    colour = mix(colour, (120, 22, 48), 0.42 * step(0.75, 0.35, crease) * step(-9.0, -6.0, y))
    plate, _ = polyline_distance(d, y, [(12.0, 0.6), (12.2, -3.4), (10.8, -6.4)])
    return mix(colour, (250, 226, 236), 0.45 * step(0.6, 0.25, plate))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(158, 142, 138), (206, 192, 188), (242, 234, 232)])
    return mix(colour, (48, 50, 58), 0.7 * (k < 0.14))


def paint_eye(attrs):
    """Large black pupil in an iris that shines as blue as the stripe above and below, silver in front and behind."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, -0.45, 0.0, 0.40, 0.8], [(44, 206, 244), (70, 230, 255), (160, 232, 244), (70, 232, 255), (30, 150, 255)])
    colour = np.where((radius < 0.93)[..., None], iris, ramp(height, [-0.6, 0.3], [(150, 132, 134), (44, 62, 92)]))
    colour = np.where((radius < 0.53)[..., None], (8, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.75), np.abs(b - 0.80)) < 0.36)[..., None], (244, 250, 255), colour)


GLASS = ([0.0, 0.3, 1.0], [(150, 164, 164), (188, 206, 212), (222, 238, 246)])
PAIRED = ([0.0, 0.3, 1.0], [(176, 132, 128), (158, 146, 146), (170, 178, 184)])     # they lie flat in the light from above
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


def paint_caudal(m):
    """Red runs out of the stalk into the roots of the rays; both lobes have a light outer edge."""
    return paint_fin(m, ([0.0, 0.24, 0.40, 0.60, 1.0], [RED, (250, 44, 32), (236, 118, 92), (206, 206, 206), (222, 238, 246)]), last=LEAD)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    mask, attrs = paintkit.bake(faces, "adipose", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = mix(plain((150, 100, 84), mask), (220, 210, 206), step(0.0, 1.6, attrs[..., 1]))[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (130, 82, 84), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        fin_colour, fin_alpha = paint_caudal(place) if name == "caudal" else paint_fin(place, GLASS if name in ("dorsal", "anal") else PAIRED)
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

    # Cruising at three lengths a second: four beats a second, a wave in the rear half.
    swim = animkit.Clip(0.5, 32)
    animkit.yaw_wave(swim, [("body", 2.2, 0), ("rear", 6.0, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: nine beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.2222, 16)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 1) + 8.2 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
