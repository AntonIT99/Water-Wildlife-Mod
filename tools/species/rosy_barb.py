"""Rosy barb, wild form (Pethia conchonius): model, both textures and animations.

    python tools/species/rosy_barb.py            writes the four asset files
    python tools/species/rosy_barb.py --layout   writes textures that show the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Outline, fins and spot are measured on three living fish held exactly from the side.

One model carries two textures. The female is olive and silver with clear fins. The breeding male is green
above and claret below, with black tips on dorsal, anal and pelvic fins. Both have the black spot above the
end of the anal fin. The shine of the fish comes from its large scales: each is a plate with a dark rear
edge and a short upright glint, laid out in whole texels so that the rows stay calm from a distance.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "rosy_barb"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent
EYE_DENSITY = 5.0
SNOUT = 23.4            # height of the snout, which puts the tips of the lower fins at the ground
MIDDLE = SNOUT + 0.6    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -1.5, 1.6),
    (3.4, 5.0, -3.7, 3.1),
    (7.0, 7.7, -6.1, 4.1),
    (10.9, 10.0, -7.9, 5.0),
    (16.0, 12.5, -9.8, 6.0),
    (22.5, 14.8, -12.0, 6.9),
    (31.0, 16.9, -14.7, 7.6),
    (42.0, 17.9, -15.8, 7.5),
    (51.0, 15.2, -14.3, 6.6),
    (58.0, 11.7, -11.9, 5.4),
    (63.0, 9.4, -8.9, 4.4),
    (69.0, 7.5, -6.2, 3.3),
    (79.0, 5.8, -5.4, 1.6),
    (84.2, 5.7, -5.3, 0.15),      # not quite closed, or it would lie in one plane with the fin
])
MOUTH_CORNER = 3.4
JOINTS = (58.0, 69.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.2                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side: a barb is an oval seen from
# the front, with a rounded back and a full belly.
BODY_SHAPE = [(0.38, 0.040), (0.74, 0.165), (0.95, 0.375), (1.00, 0.640), (0.70, 0.900)]
REAR_SHAPE = [(0.42, 0.040), (0.76, 0.170), (0.95, 0.370), (1.00, 0.620), (0.68, 0.880)]
TAIL_SHAPE = [(0.50, 0.050), (0.84, 0.190), (0.98, 0.380), (1.00, 0.600), (0.72, 0.860)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it opens at the very tip and falls a little."""
    return SNOUT + 0.0 - np.asarray(d) * 1.3 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.5], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.03), (0.72, 0.13), (0.92, 0.36), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    # The rear edge of the gill cover: the ring sweeps back at half height.
    cheek = section([21.8, 22.2, 22.6, 23.0, 22.9, 21.6, 19.6], [(0.39, 0.040), (0.75, 0.155), (0.95, 0.375), (1.0, 0.660), (0.71, 0.905)])
    # Between the points 2 and 4 the side of the head stays nearly flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.42, 0.030), (0.74, 0.13), (0.95, 0.36), (1.0, 0.66), (0.70, 0.90)])
    share = (EYE["d"] - MOUTH_CORNER) / (22.8 - MOUTH_CORNER)
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * share + (0.35, 0, 0)
        eye[k, 2] = z(EYE["d"])
    end = section(84.2, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.4, -0.4, -1.0, -1.7, -1.8, -0.8, 0.4)
    # The upper lip ends at the mouth, and its last points are the palate.
    w, m, t = half_width(0.0), mouth(0.0), top(0.0)
    tip = rounded([(0, t, z(0)), *((fx * w, t - fy * (t - m), z(0)) for fx, fy in ((0.42, 0.08), (0.72, 0.28), (0.92, 0.60), (1.0, 1.0), (0.5, 1.0), (0.0, 1.0)))], 0.0)
    tip[:4, 2] += (0.8, 0.7, 0.45, 0.2)       # the lips are the foremost part of the fish
    return [
        tip,
        corner,
        eye,
        cheek,
        section([31, 31, 31, 31, 31, 30.4, 30], BODY_SHAPE),
        section(42.0, BODY_SHAPE),
        section(51.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(63.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 7, 9, 10
EYE = dict(d=11.0, y=SNOUT + 2.6, radius=3.9)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (344, 2), "eye": (460, 2), "jaw": (460, 50), "mouth": (488, 50),
          "dorsal": (2, 172), "anal": (92, 172), "pectoral": (172, 172), "pelvic": (250, 172)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE = (43.0, 58.4)
ANAL_BASE = (55.6, 66.8)


def dorsal_rays():
    """A triangle with a blunt tip: high at the front, the rear edge falling steeply to the end of the base."""
    tips = [(50.4, 25.6), *spread([(53.6, 27.6), (56.8, 26.6), (58.8, 22.4), (60.2, 17.4), (61.0, 13.4)], 8)]
    bases = [DORSAL_BASE[0], *np.linspace(DORSAL_BASE[0] + 1.0, DORSAL_BASE[1], 8)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def anal_rays():
    """Short, its front edge nearly upright, the lower edge rising steeply backwards."""
    tips = [(58.8, -21.8), *spread([(60.8, -23.2), (63.6, -21.8), (66.4, -17.8), (68.8, -13.6), (69.8, -10.4)], 6)]
    bases = [ANAL_BASE[0], *np.linspace(ANAL_BASE[0] + 0.9, ANAL_BASE[1], 6)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def caudal_rays():
    """Forked to half its length, with two equal, bluntly pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 19):
        s = abs(t)
        far = np.interp(s, [0, 0.12, 0.35, 0.62, 0.84, 0.95, 1.0], [90.0, 90.6, 93.9, 97.9, 100.3, 99.8, 97.4])
        high = np.interp(s, [0, 0.12, 0.35, 0.62, 0.84, 0.95, 1.0], [0, 1.9, 6.2, 12.0, 16.2, 17.7, 17.9]) * np.sign(t)
        rays.append(((79.4, AXIS + 5.4 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(13.6, 2.4), (14.2, 0.6), (12.8, -1.8), (10.2, -3.4), (7.2, -4.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.4, -1.4, 5), tips)]


def pelvic_rays():
    """A broad fan with a rounded edge."""
    tips = [(12.4, 3.4), (13.4, 1.2), (12.8, -1.6), (10.8, -4.2), (7.8, -5.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.7, -1.7, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 8], pad=0.4, embed=1.8),
        "anal": Fin(anal_rays(), [0, 2, 6], pad=0.4, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 15, 18], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.0, SNOUT - 7.4, z(23.0)])
PECTORAL_ALONG = unit([0.40, -0.24, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6, SNOUT - 14.6, z(40.5)])
PELVIC_ALONG = unit([0.26, -0.52, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.85, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(40))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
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
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, chosen in ((FIRST_REAR, rear, [0, 2, 3, 4, 5, 6]), (FIRST_TAIL, tail, [0, 2, 4, 6]), (FIRST_CAUDAL, caudal, [0, 2, 4, 6])):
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.8, z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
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
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][WIDEST + 1] + corner + (1, 0)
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
    # the plane lies on the two facets above and below the eye's middle, between snout and gill cover
    points = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 4), (CORNER_RING, 4))]
    _, normal, _, _ = frame_of(points)
    if normal[0] < 0:
        normal = -normal
    centre = loft.rings[EYE_RING][3]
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

    foot, dome = circle(EYE_RIM, -0.75), circle(0.80, 0.20)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.40, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west. So silver and rose are painted light, and
# the net between the scales only as dark as it has to be.

GIRTH = [0.00, 0.08, 0.17, 0.26, 0.35, 0.47, 0.62, 0.80, 0.92, 1.00]
BACK_TO_BELLY = {
    "female": [(104, 98, 44), (120, 114, 50), (148, 142, 64), (176, 166, 90), (208, 198, 142), (228, 222, 190), (238, 232, 210), (246, 240, 222), (253, 248, 232), (255, 251, 240)],
    "male": [(70, 86, 40), (88, 106, 44), (118, 132, 52), (172, 152, 62), (232, 118, 70), (238, 82, 72), (242, 74, 76), (250, 76, 78), (254, 88, 86), (255, 104, 96)],
}
NET = {
    "female": [(56, 52, 24), (66, 62, 28), (86, 80, 38), (104, 96, 50), (130, 122, 78), (158, 150, 120), (186, 178, 152), (208, 200, 178), (224, 217, 198), (234, 228, 212)],
    "male": [(34, 48, 24), (42, 58, 26), (58, 72, 30), (112, 78, 40), (166, 58, 46), (178, 46, 54), (184, 46, 60), (196, 58, 70), (206, 76, 82), (212, 92, 94)],
}
GLINT = {
    "female": [(168, 160, 84), (196, 186, 92), (236, 226, 122), (252, 244, 170), (255, 252, 214), (255, 255, 246), (255, 255, 252), (255, 255, 252), (255, 255, 250), (255, 255, 250)],
    "male": [(134, 164, 78), (170, 188, 84), (214, 216, 100), (255, 226, 112), (255, 208, 134), (255, 196, 160), (255, 186, 168), (255, 168, 156), (255, 156, 146), (255, 150, 140)],
}
SPOT = dict(d=64.0, y=0.9, long=2.4, high=3.0)
BLACK = (20, 20, 24)

FIRST_SCALE = 23.0
COLUMNS = ((13, 10), (6, 9), (6, 7))        # scales along the body and their length in texels
ROW = ([23, 40, 58, 69, 80], [3.1, 3.3, 3.0, 2.4, 2.1])     # distance of the rows


def scales(xs, d, ring, t):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes out from
    under its neighbours to that edge, `v` its distance from the middle of the row. Few and large."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        level = SNOUT + np.interp(points[:, 2] + 50, [20, 45, 80], [2.0, 0.6, 0.2])
        at_line.append(np.interp(0.0, points[:, 1][::-1] - level[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    row = (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.55 * np.abs(v / 0.8) ** 1.8
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, i, j = best
    return rim, np.clip(1 - rim / size, 0, 1), v, paintkit.cell_random(i, j + 40, 5)


GILL = [(19.6, 9.0), (21.8, 6.6), (23.2, 3.0), (23.6, -1.0), (22.9, -4.6), (21.0, -7.8), (18.6, -10.2), (16.6, -12.0)]


def paint_skin(form, attrs):
    male = form == "male"
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    rim, u, v, chance = scales(xs, d, ring, t)
    colour = ramp(t, GIRTH, BACK_TO_BELLY[form])
    dark, glint = ramp(t, GIRTH, NET[form]), ramp(t, GIRTH, GLINT[form])
    flank = step(0.22, 0.34, t)
    if male:    # the claret is deepest along the middle of the hind body and lighter towards the throat
        colour = mix(colour, (226, 54, 66), 0.50 * flank * step(34, 56, d) * step(1.0, 0.7, t))
        colour = mix(colour, (252, 150, 104), 0.45 * flank * step(34, 24, d))
        colour = mix(colour, (248, 178, 84), 0.40 * step(0.18, 0.28, t) * step(0.50, 0.34, t))
    else:       # a golden breath over back and hind body, rosy silver behind the head
        colour = mix(colour, (250, 222, 142), flank * np.interp(d, [45, 62, 80], [0.10, 0.42, 0.62]) * np.interp(t, [0.3, 0.5, 0.8], [1.0, 0.8, 0.55]))
        colour = mix(colour, (250, 218, 208), 0.55 * flank * step(0.75, 0.5, t) * step(20, 26, d) * step(52, 40, d))
    # Each scale is a bright plate: darker where it comes out from under its neighbour, an upright glint, a dark edge.
    colour = colour * (1 + 0.07 * (chance - 0.5))[..., None]
    colour = mix(colour, dark, np.interp(t, [0.05, 0.35, 0.7, 1.0], [0.52, 0.50, 0.34, 0.12]) * step(0.42, 0.08, u) * step(0.60, 0.20, v))
    shine = step(0.40, 0.56, u) * step(0.96, 0.80, u) * step(0.46, 0.26, v)
    colour = mix(colour, glint, shine * np.interp(t, [0.0, 0.15, 0.5, 0.85, 1.0], [0.50, 0.85, 0.95, 0.80, 0.40]) * (0.72 + 0.5 * chance).clip(0, 1))
    colour = mix(colour, dark, np.interp(t, [0.05, 0.30, 0.60, 0.9], [0.72, 0.66, 0.52, 0.34]) * (rim <= 1.15))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.80, 0.93, 1.0], [0.92, 0.98, 1.03, 1.02, 0.97, 0.95, 0.97])[..., None]
    # The black spot, with a thin golden rim that shows most behind it.
    away = np.hypot((d - SPOT["d"]) / SPOT["long"], (y - SPOT["y"]) / SPOT["high"]) + 0.42 * (noise(d * 0.9, y * 0.8, 8) - 0.5)
    colour = mix(colour, (255, 206, 84), np.where(d > SPOT["d"], 0.75, 0.55) * step(1.75, 1.15, away) * step(-4.5, -2.5, y - SPOT["y"]))
    colour = mix(colour, np.array(BLACK) * 1.0 + 14 * shine[..., None], step(1.08, 0.94, away))
    behind = d - np.interp(y, *np.transpose(GILL[::-1])[::-1])
    colour = colour * (1 - 0.24 * step(3.0, 0.6, behind) * step(-11, -8, y) * step(9, 6, y))[..., None]     # shadow behind the gill cover
    colour = paint_face(form, colour, d, y, t)
    # Behind the last scales the skin is already the tail fin's.
    lobe = np.clip(np.abs(y - 0.2) / 5.4, 0, 1) * 0.6
    fin = tail_colours(form, 0.0 * d, lobe) * (1 - 0.10 * (np.abs((y - 0.2) * 1.45 % 1 - 0.5) < 0.2))[..., None]     # its rays begin here
    return mix(colour, fin, step(79.4, 83.6, d + 0.15 * np.abs(y))) * (1 - 0.07 * step(78.6, 79.2, d))[..., None]


CROWN = {"female": [(106, 98, 44), (122, 114, 52), (160, 150, 78)], "male": [(74, 86, 42), (92, 108, 48), (142, 148, 70)]}
FACE = {    # from the throat to the crown, at the heights below
    "female": [(255, 250, 240), (254, 248, 236), (253, 246, 228), (248, 238, 204), (222, 208, 142), (172, 160, 84), (128, 120, 56)],
    "male": [(252, 206, 184), (254, 210, 188), (255, 216, 184), (252, 200, 144), (222, 184, 100), (156, 154, 74), (104, 116, 52)],
}


def paint_face(form, colour, d, y, t):
    """Smooth head without scales: dark crown, silvery cheek, a bright gill cover with a crease."""
    male = form == "male"
    back = np.interp(y, *np.transpose(GILL[::-1])[::-1])
    front = np.interp(y, [-10, -6, 0, 6, 9], [13.4, 15.0, 16.2, 16.6, 16.2])
    head = (d < back) * step(9.6, 6.6, y)
    crown = ramp(t, [0.0, 0.10, 0.24], CROWN[form])
    colour = mix(colour, crown, step(0.3, -0.3, d - 17.0 - 14 * t - 0.5 * np.abs(np.sin(y * 1.3))) * (t < 0.4))
    colour = np.where(((d < back) & (t > 0.6))[..., None], FACE[form][0], colour)
    colour = mix(colour, ramp(y, [-12, -8, -4, 0, 4, 7, 9.5], FACE[form]), head)
    sides = step(0.97, 0.90, t)
    fleck = noise(d * 0.55, y * 0.45, 4)
    plate = head * (d > front)
    # gill cover: brass above, pearl or orange red below, melting into each other
    colour = mix(colour, (250, 226, 122) if not male else (255, 190, 84), 0.60 * plate * step(0.35, 0.70, fleck) * step(-4, 1, y) * step(9, 4, y))
    if male:
        colour = mix(colour, (248, 112, 74), (0.45 + 0.4 * fleck) * plate * step(6.5, 2, y) * step(-9.5, -5, y) * sides)
    colour = mix(colour, (255, 255, 250) if not male else (255, 214, 186), 0.40 * plate * step(0.60, 0.20, fleck) * step(3, -2, y) * sides)
    crease, _ = polyline_distance(d, y, [(15.8, 7.4), (16.4, 3.0), (16.0, -2.0), (14.6, -5.8), (12.0, -8.2)])
    colour = mix(colour, (150, 134, 84) if not male else (170, 92, 56), 0.52 * step(0.42, 0.18, crease) * sides)
    colour = mix(colour, (255, 253, 236) if not male else (255, 236, 206), 0.26 * step(0.9, 0.5, np.abs(crease - 0.75)) * (d > front - 0.2) * head * sides)
    seam, _ = polyline_distance(d, y, GILL)
    colour = mix(colour, (112, 100, 60) if not male else (138, 50, 44), 0.66 * step(0.50, 0.22, seam))
    # a dusky snout, two nostrils, and a dark line where the jaws meet
    colour = mix(colour, CROWN[form][2], 0.70 * step(6.5, 2.0, d) * step(-1.0, 1.0, y))
    for at, high in ((5.0, 3.2), (5.9, 3.9)):
        colour = mix(colour, (52, 48, 26), 0.55 * (np.hypot(d - at, y - high) < 0.33))
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (238, 214, 172) if not male else (240, 190, 150), 0.55 * ((y > cleft) & (y < cleft + 0.9) & (d < 3.6)))
    return mix(colour, (92, 66, 44), 0.80 * ((np.abs(y - cleft) < 0.26) & (d < 3.8)))


def paint_jaw(form, attrs):
    k = attrs[..., 3]
    colours = [(236, 216, 180), (252, 242, 220), (255, 249, 236)] if form == "female" else [(240, 192, 152), (252, 208, 178), (252, 208, 186)]
    return mix(ramp(k, [0.0, 1.0, 2.0], colours), (92, 66, 44), 0.55 * (k < 0.12))


def paint_eye(form, attrs):
    """Large black pupil in a golden iris, darker above; the male's is warmer."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colours = {"female": [(246, 236, 190), (244, 232, 168), (224, 204, 112), (150, 134, 62)],
               "male": [(255, 222, 130), (255, 208, 96), (244, 172, 58), (156, 118, 46)]}[form]
    iris = ramp(b, [-0.8, -0.2, 0.4, 0.8], colours)
    iris = mix(iris, (255, 244, 190), 0.75 * ((radius > 0.47) & (radius < 0.57)))
    colour = np.where((radius < 0.90)[..., None], iris, (168, 156, 96) if form == "female" else (196, 150, 70))
    colour = np.where((radius < 0.47)[..., None], (10, 10, 13), colour)
    return np.where((np.maximum(np.abs(a + 0.15), np.abs(b - 0.17)) < 0.08)[..., None], (246, 248, 250), colour)


def rays(m, colour, tone, strength, thickness=0.15, branch=0.5):
    """Draws the rays over a membrane; soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 1.3)
    return mix(colour, tone, strength * (lines | twig))


def tail_colours(form, along, lobe):
    """The tail fin: golden where it leaves the scales, then clear in the female and red in the male."""
    if form == "female":
        colour = ramp(along, [0.0, 0.22, 0.6, 1.0], [(248, 222, 146), (250, 232, 176), (250, 238, 204), (250, 242, 220)])
        return mix(colour, (246, 206, 134), 0.30 * step(0.45, 0.95, lobe))
    colour = ramp(along, [0.0, 0.25, 0.7, 1.0], [(244, 128, 78), (242, 106, 80), (244, 124, 96), (246, 150, 122)])
    return mix(colour, (232, 78, 68), 0.45 * step(0.45, 0.95, lobe))


def paint_caudal(form, m, d, y):
    lobe = np.abs(2 * m.position - 1)
    colour = tail_colours(form, np.clip(m.along, 0, 1), lobe)
    return rays(m, colour, (222, 202, 150) if form == "female" else (206, 66, 60), 0.42, branch=0.42)


def tipped(colour, m, start, softness=0.05):
    """Black from `start` of the way outwards, running a little further down along the rays."""
    near = 0.10 * (0.25 - np.minimum(m.across, 1 - m.across))
    return mix(colour, (30, 24, 26), 0.96 * step(start - softness, start + softness, m.along + near))


def paint_dorsal(form, m, d, y):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(222, 206, 130), (246, 234, 178), (252, 242, 206)])
        colour = rays(m, colour, (208, 188, 126), 0.42)
        colour = mix(colour, (150, 136, 92), 0.42 * step(0.72, 0.95, m.along) * step(0.75, 0.35, m.position))   # a dusky breath at the tip
        return mix(colour, (138, 122, 70), 0.7 * (m.cell + m.across < 0.30))
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(206, 146, 70), (244, 116, 72), (246, 104, 78)])
    colour = rays(m, colour, (188, 66, 52), 0.42)
    # The front rays are black nearly to their foot, the last ones only at their tips.
    colour = tipped(colour, m, np.interp(m.position, [0.0, 0.14, 0.45, 0.8, 1.0], [0.30, 0.48, 0.58, 0.68, 0.72]))
    return mix(colour, (44, 34, 30), 0.85 * (m.cell + m.across < 0.30))


def paint_anal(form, m, d, y):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(252, 230, 172), (252, 234, 188), (252, 242, 216)])
        return rays(m, colour, (216, 188, 130), 0.42)
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 124, 100), (246, 106, 84), (240, 92, 76)])
    colour = rays(m, colour, (198, 66, 60), 0.42)
    return tipped(colour, m, np.interp(m.position, [0.0, 0.3, 0.8, 1.0], [0.62, 0.66, 0.74, 0.76]))


def paint_pelvic(form, m, d, y):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(250, 218, 156), (246, 222, 172), (244, 230, 200)])
        return 0.74 * rays(m, colour, (226, 196, 142), 0.42)
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 128, 104), (244, 102, 82), (236, 88, 74)])
    colour = rays(m, colour, (198, 66, 60), 0.42)
    return 0.74 * tipped(colour, m, np.interp(m.position, [0.0, 0.5, 1.0], [0.58, 0.64, 0.74]))


def paint_pectoral(form, m, d, y):
    colours, ray = ([(238, 220, 164), (242, 228, 184), (246, 236, 208)], (208, 186, 128)) if form == "female" else ([(238, 130, 88), (240, 146, 104), (246, 176, 136)], (204, 88, 62))
    colour = rays(m, ramp(m.along, [0.0, 0.4, 1.0], colours), ray, 0.45)
    return 0.80 * mix(colour, ray, 0.6 * (m.cell + m.across < 0.18))        # the sheet gets more light than the flank


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 84, 70), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The plain eye that is seen from afar shows the corners around the dome: they stay empty.
    x, y = LAYOUT["eye"]
    rows, columns = np.mgrid[0:EYE_SIZE, 0:EYE_SIZE] + 0.5 - EYE_SIZE / 2
    alpha[y:y + EYE_SIZE, x:x + EYE_SIZE] &= np.hypot(rows, columns) < EYE["radius"] * EYE_RIM * EYE_DENSITY + 0.8
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        notch = 0.04 * np.sin(np.pi * np.clip(place.across, 0, 1))      # the edge is scalloped between the rays
        colour[mask], alpha[mask] = painter(form, place, p, q - SNOUT)[mask], (place.inside & (place.along <= 1 - notch))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in the shoal, never quite still: the pectoral fins flutter, the tail sways, the fish nods a little.
    idle = animkit.Clip(2.4, 96)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.4, 95), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 17 * sine(phase, 6, l)), s * 10 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second, three and a half beats: the deep body stays steady, the wave
    # runs through stalk and tail.
    swim = animkit.Clip(0.5714, 32)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.2, 45), ("tail", 8.0, 100), ("caudal_fin", 10.5, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (7 + 7 * sine(phase, 1, 40)), s * 4 * sine(phase, 1, 120)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 1, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-4, 0, 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 45), ("tail", 14.5, 100), ("caudal_fin", 17.5, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 8, 0))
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
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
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
    # A test asks that the simple skin has less than half the faces of what it replaces.
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the far bones hold {simple} faces in place of {replaced}")
    assert 2 * simple < replaced, "the far version is not simple enough"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
