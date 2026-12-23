"""Harlequin rasbora (Trigonostigma heteromorpha): model, texture and animations.

    python tools/species/harlequin_rasbora.py            writes the three asset files
    python tools/species/harlequin_rasbora.py --layout   writes a texture that shows the layout instead

An adult of 4 cm total length at real size: 16 units to the block, so 0.64 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. The outline is measured from a living fish exactly from the side; it is drawn as deep
as the well fed adults of two other photographs, since that one is rather slim.

The fish is known by its dark wedge, which has to be seen when it is twenty pixels long. So the wedge is laid
out as an outline on the whole fish, not on the parts that move, and is one clean, dark shape.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "harlequin_rasbora"
WIDTH, HEIGHT = 256, 192
LENGTH = 0.64
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.5           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 20.4            # height of the snout, which puts the tips of the lower fins at the origin
MIDDLE = SNOUT + 0.5    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -0.8, 1.6),
    (1.5, 2.8, -2.6, 2.7),
    (3.0, 3.9, -4.2, 3.4),
    (5.0, 5.1, -5.9, 3.95),
    (9.0, 7.0, -8.4, 4.6),
    (13.0, 8.7, -10.2, 5.0),
    (17.0, 10.4, -11.6, 5.3),
    (21.0, 11.9, -12.7, 5.5),
    (26.0, 13.4, -13.7, 5.65),
    (32.0, 14.6, -14.5, 5.65),
    (37.0, 15.1, -14.8, 5.55),
    (40.0, 14.9, -14.6, 5.4),
    (46.0, 13.2, -13.2, 4.95),
    (52.0, 10.8, -10.6, 4.3),
    (58.0, 8.9, -7.6, 3.55),
    (62.0, 7.9, -5.9, 3.05),
    (66.0, 7.1, -4.7, 2.6),
    (72.0, 6.3, -4.1, 1.95),
    (77.0, 6.1, -4.1, 1.15),
    (82.5, 6.5, -4.5, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (52.0, 66.0, 77.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.0                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The second point runs along the upper edge of the wedge: above it the skin leans back into
# the light, which makes the orange glow there. The widest point lies low, so that little of the flank is dark.
SECTIONS = Profile(("w1", "y1", "w2", "y2", "w3", "y3", "w4", "y4"), [
    (27.0, 0.42, 0.040, 0.80, 0.190, 1.0, 0.61, 0.72, 0.880),
    (37.0, 0.42, 0.045, 0.82, 0.220, 1.0, 0.61, 0.72, 0.880),
    (45.0, 0.44, 0.050, 0.85, 0.240, 1.0, 0.61, 0.72, 0.880),
    (52.0, 0.46, 0.055, 0.88, 0.262, 1.0, 0.61, 0.72, 0.870),
    (59.0, 0.50, 0.060, 0.92, 0.305, 1.0, 0.62, 0.74, 0.860),
    (66.0, 0.56, 0.070, 0.96, 0.372, 1.0, 0.65, 0.76, 0.860),
    (77.0, 0.60, 0.080, 0.98, 0.440, 1.0, 0.68, 0.78, 0.860),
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
    """Height of the line where the jaws meet: it opens at the very tip and falls steeply, as the mouth is turned up."""
    return SNOUT + 0.5 - np.asarray(d) * 2.3 / MOUTH_CORNER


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


def trunk(d, sweep=(0, 0, 0, 0, 0, 0)):
    return section(d + np.array(sweep), [(SECTIONS(f"w{k}", d), SECTIONS(f"y{k}", d)) for k in (1, 2, 3, 4)])


CHEEK_AT = 18.0


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.84, 0.15), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17, 16], [(0.44, 0.035), (0.84, 0.150), (1.0, 0.64), (0.70, 0.89)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.030), (0.86, 0.12), (1.0, 0.64), (0.70, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = trunk(82.5)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.6, 0.4, 0.15)      # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        trunk(27.0, (0, 0, 0, 0, -1, -2)),
        trunk(37.0),
        trunk(45.0),
        trunk(JOINTS[0]),
        trunk(59.0),
        trunk(JOINTS[1]),
        trunk(JOINTS[2]),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 8, 10, 11
EYE = dict(d=9.6, y=SNOUT + 0.2, radius=4.8)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (222, 2), "jaw": (222, 42), "mouth": (242, 42), "caudal": (2, 98),
          "dorsal": (70, 98), "anal": (128, 98), "pectoral": (186, 98), "pelvic": (186, 126)}
PATCH = 6  # side of the plain patch for the inside of the mouth
DORSAL_BASE = (39.8, 51.0)
ANAL_BASE = (52.6, 64.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """One short, high triangle leaning back, with an almost upright hind edge."""
    tips = spread([(57.6, 25.2), (57.2, 21.8), (56.2, 17.4), (54.6, 12.6)], 7)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 7), tips)]


def anal_rays():
    """A high front lobe, then a hollow edge up to the tail stalk."""
    tips = spread([(62.4, -20.4), (63.6, -18.4), (64.2, -14.4), (66.0, -10.6), (69.2, -7.4)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked, with two equal, pointed lobes; between them the clear membrane reaches half as far as they do."""
    rays = []
    for t in np.linspace(-1, 1, 13):
        s = abs(t)
        far = np.interp(s, [0, 0.17, 0.34, 0.5, 0.67, 0.84, 1.0], [89.6, 90.1, 91.6, 94.0, 97.0, 99.6, 100.0])
        high = np.interp(s, [0, 0.17, 0.34, 0.5, 0.67, 0.84, 1.0], [0, 1.9, 4.5, 7.6, 11.2, 14.4, 16.4]) * np.sign(t)
        rays.append(((77.8, AXIS + 4.5 * t), (far, AXIS - 0.4 + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Narrow."""
    tips = [(12.8, 1.7), (13.0, 0.6), (12.2, -0.8), (10.8, -1.9), (9.0, -2.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 5), tips)]


def pelvic_rays():
    tips = [(12.0, 2.4), (12.0, 1.2), (11.0, -0.4), (9.6, -1.7), (7.8, -2.7)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.4, -1.4, 5), tips)]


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
PECTORAL_ORIGIN = np.array([4.6, SNOUT - 8.6, z(21.0)])
PECTORAL_ALONG = unit([0.36, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 14.0, z(38.0)])
PELVIC_ALONG = unit([0.22, -0.50, 0.84])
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
# The game halves the light on a flank that faces east or west. So the pink of the flank is nearly white and
# the orange as light as it can be, while the wedge keeps enough blue not to be a black hole.

FRONT = ([0.00, 0.12, 0.26, 0.40, 0.54, 0.70, 0.84, 1.00],      # from back to belly, in front of the wedge
         [(164, 88, 54), (200, 110, 68), (244, 152, 108), (255, 192, 168), (255, 214, 206), (255, 230, 228), (250, 244, 244), (250, 250, 248)])
HIND = ([0.00, 0.12, 0.28, 0.60, 0.80, 1.00],                   # and behind its front edge
        [(172, 84, 44), (214, 102, 46), (255, 130, 52), (255, 132, 62), (255, 158, 110), (252, 196, 164)])
STALK = (255, 112, 34)
GLOW = (255, 150, 44)           # the line above the wedge
WEDGE = (24, 29, 58)
WEDGE_SHINE = (56, 65, 126)

# The wedge, heights above the snout: its front edge as d at each height, then its upper and lower edge.
WEDGE_FRONT = ([-11.0, -8.0, 0.0, 8.0], [39.0, 39.5, 40.2, 40.8])
WEDGE_TOP = ([39.0, 44.0, 50.0, 56.0, 62.0, 68.0, 77.0], [8.3, 7.1, 5.6, 4.3, 3.2, 2.4, 1.5])
WEDGE_LOW = ([39.0, 41.5, 45.0, 49.0, 53.0, 57.0, 62.0, 68.0, 77.0], [-10.9, -10.3, -8.0, -4.9, -2.3, -0.8, 0.0, 0.4, 0.9])
WEDGE_END = 77.4


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """The free edges of the scales, texel by texel: five long, four high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, up = ys // 4, ys % 4
    at = (xs + 2 * (row % 2)) % 5
    return ((at == 4) & (up > 0)) | ((at == 3) & (up == 0))


def wedge(d, y):
    """How much of a texel the wedge covers. A texel on its edge is mixed, so that the slow slopes show no steps."""
    half = 0.5 / DENSITY
    high, low = np.interp(d, *WEDGE_TOP), np.interp(d, *WEDGE_LOW)
    cover = np.clip((np.minimum(high, y + half) - np.maximum(low, y - half)) * DENSITY, 0, 1)
    return cover * np.clip((d - np.interp(y, *WEDGE_FRONT)) * DENSITY + 0.5, 0, 1) * np.clip((WEDGE_END - d) * DENSITY + 0.5, 0, 1)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    high, low = np.interp(d, *WEDGE_TOP), np.interp(d, *WEDGE_LOW)
    # The orange of the tail runs forward along the back; below, the pale belly reaches back to the anal fin.
    hind = step(36, 54, d + 8 * step(0.6, 0.2, t))
    colour = mix(ramp(t, *FRONT), ramp(t, *HIND), hind)
    colour = mix(colour, STALK, 0.75 * step(60, 74, d) * step(0.04, 0.2, t))
    # The skin below the second point stands upright and gets far less light than that above it: lighter paint evens that out.
    upright = step(2.0, 2.12, k) * step(3.3, 2.0, k)
    colour = mix(colour, (255, 214, 198), 0.55 * upright * (1 - hind))
    edge = scales() & (d > 19.5)
    upper = step(0.62, 0.30, t)
    colour = colour * (1 - edge * (0.04 + 0.08 * upper) * step(80, 70, d))[..., None]
    # soft patches of rose and of brighter silver on the front flank
    patches = noise(d * 0.30, y * 0.16, 3) - 0.5
    silver = step(19, 23, d) * step(42, 36, d) * step(0.22, 0.4, t) * step(1.0, 0.85, t)
    colour = np.where((patches > 0)[..., None], mix(colour, (255, 246, 244), 0.9 * patches * silver), mix(colour, (246, 164, 176), -1.0 * patches * silver))
    colour = paint_face(colour, d, y, k)
    # the glowing line on top of the wedge
    line = step(high + 2.0, high + 1.0, y) * (y > high - 0.5) * step(40.5, 45, d) * step(79, 72, d)
    colour = mix(colour, GLOW, 0.85 * line)
    # the wedge, over everything, with a blue shine on the scales of its front half
    shine = (0.30 + 0.5 * noise(d * 0.35, y * 0.3, 7)) * step(58, 44, d) * step(-11, -6, y)
    tone = mix(plain(WEDGE, d), WEDGE_SHINE, np.where(edge, 0.05, shine * 0.75))
    colour = mix(colour, tone, wedge(d, y) * step(79, 72, d) ** 0.5)
    # a dusky dot where the tail fin begins
    dot = np.hypot((d - 79.4) / 1.0, (y - 1.1) / 1.0)
    colour = mix(colour, (112, 44, 34), 0.6 * step(1.1, 0.6, dot))
    return colour


def paint_face(colour, d, y, k):
    """Snout, cheek and gill cover."""
    cleft = mouth(d) - SNOUT
    head = step(0.6, -0.6, d - 19.6 + 0.05 * (y + 1.5) ** 2)
    nape = step(23.0, 14.0, d)      # the brown cap fades into the back
    face = ramp(y, [-9.0, -5.5, -2.5, 1.0, 4.5, 8.0], [(250, 247, 244), (252, 240, 236), (255, 228, 216), (255, 212, 182), (250, 192, 150), (240, 172, 128)])
    crown = ramp(d, [0.0, 3.0, 8.0, 14.0, 19.0], [(214, 142, 104), (196, 124, 86), (168, 98, 64), (158, 90, 56), (172, 96, 60)])
    side = np.where(y > cleft, step(2.0, 2.12, k), 1.0)
    colour = mix(colour, crown, nape * (1 - side))
    colour = mix(colour, face, head * side)
    colour = mix(colour, (84, 48, 40), 0.8 * ((np.abs(y - cleft) < 0.28) & (d < 3.3)))
    # gill cover: pearl with a violet shine, a red crease behind it that is dark above
    plate = np.hypot((d - 15.8) / 2.6, (y + 4.4) / 3.6)
    colour = mix(colour, (255, 246, 246), 0.9 * step(1.1, 0.65, plate))
    shine = np.hypot((d - 16.2) / 2.2, (y + 1.2) / 2.0)
    colour = mix(colour, (240, 186, 214), 0.40 * step(1.1, 0.5, shine))
    front, _ = polyline_distance(d, y, [(14.2, -3.0), (13.6, -5.6), (11.4, -7.8)])
    colour = mix(colour, (206, 160, 158), 0.6 * step(0.65, 0.25, front))
    crease, way = polyline_distance(d, y, [(18.4, 2.8), (19.8, 0.4), (20.0, -2.6), (19.0, -5.8), (16.8, -8.8)])
    return mix(colour, ramp(way, [0.0, 0.35, 0.6, 1.0], [(140, 60, 48), (92, 44, 62), (208, 66, 66), (214, 150, 148)]), 0.65 * step(0.80, 0.35, crease))


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(214, 150, 120), (244, 214, 204), (248, 240, 238)])
    return mix(colour, (84, 48, 40), 0.7 * (k < 0.14))


def paint_eye(attrs):
    """Large black pupil in a broad golden iris with a silver rim that is orange above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, -0.2, 0.4, 0.85], [(255, 250, 240), (255, 246, 214), (255, 230, 160), (244, 172, 96)])
    iris = mix(iris, (255, 204, 70), 0.85 * step(0.84, 0.66, radius))
    colour = np.where((radius < 0.93)[..., None], iris, ramp(height, [-0.7, -0.2, 0.4], [(250, 238, 234), (240, 200, 180), (222, 160, 122)]))
    colour = np.where((radius < 0.43)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.80), np.abs(b - 0.85)) < 0.36)[..., None], (250, 250, 250), colour)


# The clear parts of the fins are closed too, in a pale tone with a hint of orange: at this size, gaps between
# the rays would look like tears.
CLEAR = ([0.0, 0.3, 1.0], [(255, 176, 128), (246, 200, 172), (240, 214, 198)])


def lines(m, colour, depth):
    """Rays as lines a shade darker than the membrane between them, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    return colour * (1 - depth * ((near < 0.24) & (m.gap > 0.9) & (m.along > 0.15)))[..., None]


def paint_dorsal(m):
    """Orange-red, with pale front rays and a pale root."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 0.85, 1.0], [(244, 160, 112), (252, 148, 86), (255, 104, 38), (255, 84, 32), (240, 104, 62)])
    colour = lines(m, colour, 0.14)
    colour = mix(colour, (250, 196, 150), 0.7 * step(0.20, 0.10, m.position) * step(1.0, 0.75, m.along))
    return colour


def paint_anal(m):
    """Orange in front, behind that clear."""
    red = step(0.62, 0.22, m.position)
    orange = ramp(m.along, [0.0, 0.5, 1.0], [(255, 168, 116), (250, 122, 52), (244, 150, 92)])
    return lines(m, mix(ramp(m.along, *CLEAR), orange, red), 0.09)


def paint_caudal(m):
    """Two orange-red lobes that pale towards their tips, and a clear middle."""
    s = np.abs(2 * m.position - 1)
    lobe = step(0.28, 0.60, s + 0.9 * step(0.35, 0.0, m.along))
    red = ramp(m.along, [0.0, 0.25, 0.6, 0.86, 1.0], [STALK, (255, 118, 42), (255, 118, 46), (255, 142, 78), (248, 194, 158)])
    middle = mix(ramp(m.along, *CLEAR), STALK, 0.8 * step(0.45, 0.10, m.along))
    return lines(m, mix(middle, red, lobe), 0.09)


def paint_paired(m):
    """They lie flat in the light from above and are painted darker for it."""
    return lines(m, ramp(m.along, [0.0, 0.3, 1.0], [(222, 166, 144), (206, 174, 164), (212, 192, 186)]), 0.10)


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (128, 76, 72), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, drawn = painter(place), mask & place.inside & (place.along <= 1)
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
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.0, 40), ("tail", 4.0, 90), ("caudal_fin", 7.0, 140)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 7, l)), s * 12 * sine(phase, 7, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second: two and a half beats a second, a wave in the rear half.
    swim = animkit.Clip(0.8, 32)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 5.5, 50), ("tail", 8.5, 100), ("caudal_fin", 11.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 5 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: eight beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.25, 16)
    animkit.yaw_wave(dart, [("body", 4.5, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 6, 0))
    dart.hold("dorsal_fin_1", "rotation", (-22, 0, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.0 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"the far skin has {simple} faces in place of {replaced}")
    assert simple * 2 < replaced, "the far skin must have fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
