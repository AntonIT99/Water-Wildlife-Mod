"""Sawbwa barb (Sawbwa resplendens) of Inle Lake: model, texture and animations.

    python tools/species/sawbwa_barb.py            writes the four asset files
    python tools/species/sawbwa_barb.py --layout   writes a texture that shows the layout instead

An adult of 2.8 cm total length at real size: 16 units to the block, so 0.448 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. The outline is measured from a living male exactly from the side, turned so that the snout
and the middle of the tail stalk lie on one level.

It is one of the few carps without scales. So its skin is smooth, and what is drawn on it are the muscles that
shine through on the hind part and the thin line along the side. One model carries two textures: the male is
steel blue with a red snout and red tips of the tail, the female plain, with a dark spot at the vent.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "sawbwa_barb"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 192
LENGTH = 0.448
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.5           # texels per percent
EYE_DENSITY = 3.4
SNOUT = 16.4            # height of the snout, which puts the tip of the anal fin at the origin and the belly at 0.03 units
MIDDLE = SNOUT + 1.5    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.1, -0.7, 1.25),
    (1.6, 2.2, -2.2, 2.15),
    (3.8, 4.0, -3.7, 3.0),
    (6.5, 5.6, -4.9, 3.75),
    (10.0, 7.1, -5.9, 4.4),
    (15.0, 9.1, -7.2, 4.95),
    (19.0, 10.6, -8.0, 5.2),
    (24.0, 11.9, -8.8, 5.4),
    (31.0, 13.0, -9.4, 5.5),
    (38.0, 13.7, -9.5, 5.35),
    (45.0, 13.9, -9.1, 4.9),
    (50.0, 12.2, -8.3, 4.4),
    (56.0, 10.0, -7.0, 3.7),
    (62.0, 8.1, -5.7, 3.0),
    (68.0, 6.6, -5.0, 2.4),
    (74.0, 5.3, -4.6, 1.8),
    (79.0, 4.8, -4.5, 1.0),
    (83.0, 5.2, -4.9, 0.0),
])
MOUTH_CORNER = 3.8
JOINTS = (56.0, 68.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.15               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The second one leans far back: it is the band along the upper flank that shines brightest.
SECTIONS = Profile(("w1", "y1", "w2", "y2", "w3", "y3", "w4", "y4"), [
    (24.0, 0.40, 0.035, 0.80, 0.205, 1.0, 0.60, 0.68, 0.895),
    (38.0, 0.40, 0.038, 0.80, 0.215, 1.0, 0.60, 0.68, 0.895),
    (56.0, 0.44, 0.050, 0.84, 0.250, 1.0, 0.60, 0.70, 0.880),
    (68.0, 0.52, 0.065, 0.90, 0.310, 1.0, 0.62, 0.74, 0.870),
    (79.0, 0.58, 0.080, 0.96, 0.400, 1.0, 0.64, 0.78, 0.860),
])
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it opens at the very tip and falls, as the mouth is turned up a little."""
    return SNOUT + 0.3 - np.asarray(d) * 1.9 / MOUTH_CORNER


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


def trunk(d):
    return section(d, [(SECTIONS(f"w{k}", d), SECTIONS(f"y{k}", d)) for k in (1, 2, 3, 4)])


# The hind edge of the gill cover, for each point of a half ring: a bow that reaches furthest back at half height.
COVER_AT = np.array([17.5, 19.4, 22.1, 23.0, 20.4, 14.5])
COVER_OUT = np.array([0.0, 0.10, 0.45, 0.60, 0.35, 0.0])       # how far it stands out from the shoulder


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.04), (0.84, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    shape = [(0.42, 0.035), (0.82, 0.180), (1.0, 0.62), (0.68, 0.895)]
    shoulder = section(COVER_AT, shape)
    cover = shoulder + np.stack([COVER_OUT, 0 * COVER_OUT, 0 * COVER_OUT], axis=1)
    shoulder[:, 2] += (0, 0.1, 0.3, 0.4, 0.3, 0)
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.035), (0.86, 0.14), (1.0, 0.64), (0.68, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (cover[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (COVER_AT[k] - MOUTH_CORNER)
    end = trunk(83.0)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.4, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.12), (0.86, 0.45)])
    tip[:3, 2] += (0.6, 0.4, 0.15)      # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.6, [(0.44, 0.07), (0.84, 0.32)]),
        corner,
        eye,
        cover,
        shoulder,
        trunk(31.0),
        trunk(38.0),
        trunk(45.0),
        trunk(JOINTS[0]),
        trunk(JOINTS[1]),
        trunk(JOINTS[2]),
        end,
    ]


CORNER_RING, COVER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 9, 10, 11
EYE = dict(d=9.7, y=SNOUT + 1.6, radius=3.45)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (222, 2), "jaw": (222, 34), "mouth": (242, 34), "caudal": (2, 92),
          "dorsal": (66, 92), "anal": (118, 92), "pectoral": (166, 92), "pelvic": (166, 118)}
PATCH = 6  # side of the plain patch for the inside of the mouth
DORSAL_BASE = (45.0, 55.8)
ANAL_BASE = (56.4, 66.5)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Short and high, leaning back, with a stiff spine in front that ends just before the tip."""
    tips = spread([(58.6, 25.4), (60.4, 23.8), (60.6, 19.0), (59.8, 14.6), (59.8, 12.4)], 7)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 7), tips)]


def anal_rays():
    """A high front lobe, then a hollow edge up to the tail stalk."""
    tips = spread([(66.0, -16.2), (67.4, -14.8), (67.8, -11.4), (69.0, -8.4), (70.4, -6.6)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked by about half, with two equal lobes whose tips are a little rounded."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        s = abs(t)
        far = np.interp(s, [0, 0.17, 0.34, 0.5, 0.67, 0.84, 1.0], [88.6, 90.2, 93.4, 96.8, 99.2, 100.0, 97.6])
        high = np.interp(s, [0, 0.17, 0.34, 0.5, 0.67, 0.84, 1.0], [0, 2.0, 4.4, 7.0, 9.7, 12.3, 14.2]) * np.sign(t)
        rays.append(((79.6, AXIS + 4.3 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Narrow."""
    tips = [(12.6, 1.6), (12.8, 0.5), (11.8, -0.9), (10.0, -2.0), (8.0, -2.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def pelvic_rays():
    tips = [(12.6, 2.2), (12.9, 0.9), (12.2, -0.8), (10.8, -2.3), (8.6, -3.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.02, embed=1.4)     # the edges of the sheet itself are the long edges of the fin: smooth, without steps of texels
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 6], pad=0.5, embed=1.8),
        "anal": Fin(anal_rays(), [0, 2, 4, 6], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.5, SNOUT - 5.2, z(23.0)])
PECTORAL_ALONG = unit([0.36, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 8.8, z(42.0)])
PELVIC_ALONG = unit([0.22, -0.46, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(38)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), z(DORSAL_BASE[0])))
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
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.2)
        for k in range(POINTS - 1):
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(2.8)), island="jaw", attrs=attrs, mirrored=side < 0)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (COVER_RING, 2), (COVER_RING, 3), (CORNER_RING, 3))])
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
    foot, dome = circle(EYE_RIM, -0.9), circle(0.80, 0.55)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, while the back gets all of it. So the flanks are
# painted much lighter than they shall look, and the back darker.

GIRTH = [0.00, 0.07, 0.13, 0.24, 0.30, 0.45, 0.60, 0.74, 0.84, 1.00]      # from the middle of the back to that of the belly
SKIN = {"male": [(70, 98, 122), (84, 134, 168), (112, 184, 222), (132, 206, 244), (158, 226, 255), (146, 206, 250), (158, 202, 236), (194, 218, 228), (248, 244, 222), (255, 252, 236)],
        "female": [(98, 98, 76), (118, 120, 94), (146, 150, 120), (164, 170, 142), (226, 226, 190), (232, 232, 202), (238, 240, 220), (246, 248, 236), (250, 250, 238), (252, 252, 244)]}
MUSCLE = {"male": (66, 134, 196), "female": (150, 150, 116)}      # between the segments that shine through
GLEAM = {"male": (226, 250, 255), "female": (244, 248, 232)}
LINE = {"male": (206, 240, 255), "female": (246, 250, 236)}
CREASE = {"male": (76, 84, 104), "female": (112, 110, 90)}
RED = (255, 98, 44)


def paint_skin(attrs, form):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    male = form == "male"
    colour = ramp(t, GIRTH, SKIN[form])
    # The hind part is a touch paler, as the light shines through it.
    colour = mix(colour, (176, 220, 244) if male else (216, 214, 184), 0.30 * step(58, 76, d) * step(0.12, 0.3, t) * step(0.9, 0.7, t))
    # No scales: a fine uneven shimmer in larger soft patches along the upper flank.
    patches = noise(d * 0.42, y * 0.42, 3) - 0.45
    colour = mix(colour, GLEAM[form], (0.95 if male else 0.6) * np.clip(patches, 0, 1) * step(21, 26, d) * step(0.09, 0.15, t) * step(0.62, 0.40, t))
    # The segments of the muscles shine through behind the middle, leaning forwards on their way down.
    segment = np.mod(d - 0.9 * y, 2.4) / 2.4
    above, below = step(0.7, 1.3, y) * step(0.08, 0.13, t), step(-1.6, -2.4, y) * step(0.93, 0.86, t)
    seen = above * step(40, 54, d) + 0.45 * below * step(56, 64, d)
    colour = mix(colour, MUSCLE[form], (0.36 if male else 0.28) * seen * (segment < 0.42) * step(81, 77, d))
    # the silver line that parts upper and lower muscles
    height = np.interp(d, [30.0, 46.0, 60.0, 80.0], [1.0, 0.9, 0.7, 0.4])
    colour = mix(colour, LINE[form], 0.6 * (np.abs(y - height) < 0.30) * step(48, 60, d))
    if not male:
        # The body wall is so thin that the silver lining of the belly shows; behind it stands the dark spot at the vent.
        lining = np.hypot((d - 36.0) / 15.0, (y + 3.6) / 5.0)
        colour = mix(colour, (250, 252, 246), 0.55 * step(1.1, 0.6, lining))
        vent = np.hypot((d - 54.6) / 1.5, (y + 6.7) / 1.1)
        colour = mix(colour, (84, 78, 66), 0.75 * step(1.3, 0.5, vent))
    else:
        dusk = noise(d * 0.18, y * 0.30, 11) - 0.5
        colour = mix(colour, (120, 164, 206), 0.5 * np.clip(dusk, 0, 1) * step(24, 30, d) * step(0.34, 0.45, t) * step(0.8, 0.65, t))
    # the wedge at the end of the tail stalk looks more to the light than the flank before it
    colour = colour * (1 - 0.09 * step(78.8, 79.6, d) * step(0.26, 0.32, t))[..., None]
    return paint_face(colour, d, y, k, ring, form)


def paint_face(colour, d, y, k, ring, form):
    """Snout, cheek and gill cover."""
    male = form == "male"
    cleft = mouth(d) - SNOUT
    head = step(COVER_RING + 0.55, COVER_RING - 0.02, ring)
    side = np.where(y > cleft, step(1.92, 2.25, k), 1.0)
    nape = step(COVER_RING + 0.6, COVER_RING - 0.4, ring)
    if male:
        face = ramp(y, [-8.0, -5.0, -2.0, 2.0, 6.0], [(255, 250, 238), (238, 236, 224), (196, 200, 208), (166, 176, 198), (150, 156, 176)])
        crown = ramp(d, [0.0, 5.0, 10.0, 15.0, 19.0], [(196, 66, 34), (180, 74, 52), (136, 88, 88), (112, 104, 118), (96, 120, 146)])
    else:
        face = ramp(y, [-8.0, -5.0, -2.0, 2.0, 6.0], [(252, 252, 242), (246, 246, 230), (232, 232, 208), (214, 212, 182), (188, 184, 150)])
        crown = ramp(d, [0.0, 5.0, 12.0, 19.0], [(140, 126, 98), (122, 116, 88), (112, 110, 84), (110, 112, 86)])
    colour = mix(colour, crown, nape * (1 - side))
    colour = mix(colour, face, head * side)
    # Gill cover: a dusky plate with a bright spot above it, silver below.
    plate = np.hypot((d - 17.6) / 3.0, (y - 0.2) / 3.0)
    colour = mix(colour, (134, 146, 182) if male else (196, 200, 186), 0.65 * step(1.15, 0.6, plate) * head)
    shine = np.hypot((d - 18.0) / 2.6, (y + 4.0) / 2.0)
    colour = mix(colour, (250, 252, 252), 0.75 * step(1.15, 0.6, shine) * head)
    glint = np.hypot((d - 16.4) / 1.5, (y - 3.4) / 0.9)
    colour = mix(colour, (230, 246, 255) if male else (250, 250, 232), 0.7 * step(1.1, 0.7, glint) * head)
    if male:
        # The red covers snout, lips and chin as far as the eye and fades below it.
        edge = np.interp(y, [-6.0, -3.0, 0.5, 4.0, 7.0], [11.6, 11.0, 7.4, 7.0, 7.6])
        colour = mix(colour, mix(np.broadcast_to(np.array(RED, float), colour.shape), (255, 132, 84), step(2.95, 3.3, k)), 0.95 * step(edge + 1.6, edge - 1.4, d) * np.where(y > cleft, step(1.6, 2.0, k), 1.0))
        colour = mix(colour, (240, 140, 100), 0.55 * step(16.5, 11.0, d) * step(-1.2, -2.6, y) * step(edge - 1, edge + 1.6, d) * side)
    fold, _ = polyline_distance(d, y, [(14.6, 1.6), (14.4, -2.4), (12.2, -5.0)])
    colour = mix(colour, (150, 132, 140) if male else (168, 162, 134), 0.45 * step(0.65, 0.25, fold))
    # the free edge of the gill cover: a dark crease just behind it
    crease = (ring > COVER_RING - 0.02) & (ring < COVER_RING + 1.06)
    colour = mix(colour, CREASE[form], 0.40 * crease * step(1.1, 1.9, k) * step(4.95, 4.2, k))
    return mix(colour, (120, 34, 26) if male else (96, 82, 64), 0.8 * ((np.abs(y - cleft) < 0.26) & (d < 4.2)))


def paint_jaw(attrs, form):
    k = attrs[..., 3]
    if form == "male":
        colour = ramp(k, [0.0, 1.0, 2.0], [(240, 88, 44), (255, 122, 72), (255, 132, 84)])
        return mix(colour, (120, 34, 26), 0.7 * (k < 0.14))
    colour = ramp(k, [0.0, 1.0, 2.0], [(196, 186, 152), (236, 234, 212), (250, 250, 238)])
    return mix(colour, (96, 82, 64), 0.7 * (k < 0.14))


def paint_eye(attrs, form):
    """Large black pupil in a bright silver ring; the outer iris is grey, golden above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.5, 0.85], [(176, 188, 192), (138, 154, 162), (158, 156, 118), (170, 150, 92)])
    if form == "female":
        iris = mix(iris, (214, 218, 200), 0.5)
    iris = mix(iris, (255, 255, 250), 0.95 * step(0.74, 0.66, radius))
    rim = ramp(height, [-0.7, 0.0, 0.5], [(214, 206, 204), (170, 168, 176), (116, 108, 112)] if form == "male" else [(236, 234, 214), (206, 202, 174), (150, 146, 114)])
    colour = np.where((radius < 0.95)[..., None], iris, rim)
    colour = np.where((radius < 0.49)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.75), np.abs(b - 0.80)) < 0.33)[..., None], (250, 250, 250), colour)


# The fins are clear. They are closed all the same, in a pale tone of the water: at this size, gaps between
# the rays would look like tears.
CLEAR = {"male": ([0.0, 0.3, 1.0], [(150, 186, 210), (140, 172, 196), (156, 184, 204)]),
         "female": ([0.0, 0.3, 1.0], [(198, 200, 176), (186, 192, 178), (196, 202, 192)])}
RAY = {"male": (224, 242, 252), "female": (236, 238, 222)}


def lines(m, colour, ray, depth):
    """Rays as pale lines, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    return mix(colour, ray, depth * ((near < 0.24) & (m.gap > 0.9) & (m.along > 0.12)))


def paint_dorsal(m, form):
    """Clear behind the stiff spine, which is bright with dark teeth on its hind edge."""
    colour = lines(m, ramp(m.along, *CLEAR[form]), RAY[form], 0.38)
    colour = mix(colour, RAY[form], 0.9 * (m.position < 0.085) * (m.along < 0.93))
    teeth = (m.position >= 0.085) & (m.position < 0.17) & (m.along > 0.25) & (m.along < 0.85) & (np.mod(m.along * 9, 1) < 0.5)
    return mix(colour, (84, 108, 130) if form == "male" else (134, 134, 110), 0.55 * teeth)


def paint_anal(m, form):
    colour = lines(m, ramp(m.along, *CLEAR[form]), RAY[form], 0.32)
    return mix(colour, RAY[form], 0.55 * (m.position < 0.10))


def paint_caudal(m, form):
    """Clear; in the male the outer third of each lobe is red."""
    s = np.abs(2 * m.position - 1)
    root = SKIN[form][5]
    colour = lines(m, mix(ramp(m.along, *CLEAR[form]), root, 0.8 * step(0.22, 0.02, m.along)), RAY[form], 0.32)
    if form == "male":
        red = step(0.50, 0.60, m.along + 0.10 * (s - 0.7)) * step(0.36, 0.48, s)
        colour = mix(colour, lines(m, ramp(m.along, [0.5, 0.8, 1.0], [(255, 92, 34), (255, 74, 24), (255, 104, 52)]), (190, 44, 18), 0.30), red)
    return colour


def paint_paired(m, form):
    """They lie flat in the light from above and are painted darker for it."""
    return lines(m, 0.86 * ramp(m.along, *CLEAR[form]), RAY[form], 0.16)


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, form)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 104, 94), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, drawn = painter(place, form), mask & place.inside & (place.along <= 1)
        if name in ("pectoral", "pelvic"):
            fin_colour, drawn = paintkit.bleed(fin_colour, drawn, 1)
        colour[drawn], alpha[drawn] = fin_colour[drawn], True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in the shoal: the pectoral fins flutter, the tail trembles.
    idle = animkit.Clip(2.4, 84)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 2.2, 45), ("tail", 4.2, 95), ("caudal_fin", 6.5, 145)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-15 + 20 * sine(phase, 8, l)), s * 12 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.6 lengths a second: a good two beats a second, a wave that grows in the rear half.
    swim = animkit.Clip(0.9, 32)
    animkit.yaw_wave(swim, [("body", 1.8, 0), ("rear", 5.5, 50), ("tail", 8.5, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: a good seven beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.28, 16)
    animkit.yaw_wave(dart, [("body", 4.5, 0), ("rear", 11.0, 50), ("tail", 14.5, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 6, 0))
    dart.hold("dorsal_fin_1", "rotation", (-20, 0, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.8 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 10), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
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
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"the far skin has {simple} faces in place of {replaced}")
    assert simple * 2 < replaced, "the far skin must have fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, name in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{name}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, sex)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
