"""Tiger barb (Puntigrus tetrazona): model, texture and animations.

    python tools/species/tiger_barb.py            writes the three asset files
    python tools/species/tiger_barb.py --layout   writes a texture that shows the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Outline, fins and bars are measured on two wild fish exactly from the side.

The four black bars are all that is seen of it from a distance. They are laid out as lines on the whole
fish, not on its parts: skin, anal fin and dorsal fin ask the same table, so that a bar runs over the back,
across the joints of the bones and on to the fin without a step.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "tiger_barb"
WIDTH, HEIGHT = 512, 256
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.6           # texels per percent
EYE_DENSITY = 5.0
SNOUT = 26.2            # height of the snout, which puts the tips of the lower fins at the ground
MIDDLE = SNOUT + 0.6    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -1.6, 1.5),
    (1.5, 2.5, -3.3, 2.4),
    (3.2, 3.8, -4.6, 3.1),
    (10.3, 7.9, -8.6, 5.1),
    (17.0, 12.0, -11.6, 6.2),
    (23.0, 15.6, -14.0, 6.9),
    (30.0, 18.0, -16.1, 7.3),
    (37.0, 19.3, -17.7, 7.4),
    (45.0, 20.0, -18.2, 7.1),
    (52.0, 16.7, -17.4, 6.4),
    (58.0, 12.5, -15.4, 5.4),
    (63.0, 9.4, -11.4, 4.3),
    (69.0, 6.8, -7.4, 3.2),
    (80.0, 6.0, -6.2, 1.7),
    (84.0, 5.9, -6.1, 0.3),      # not quite closed, or it would lie in one plane with the fin
])
MOUTH_CORNER = 3.2
JOINTS = (58.0, 69.0, 80.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. A deep and narrow fish: the back runs up into a blunt keel, the belly is rounder.
BODY_SHAPE = [(0.42, 0.055), (0.82, 0.230), (1.00, 0.67), (0.75, 0.905)]
REAR_SHAPE = [(0.46, 0.055), (0.82, 0.220), (1.00, 0.64), (0.71, 0.890)]
TAIL_SHAPE = [(0.60, 0.070), (0.90, 0.240), (1.00, 0.56), (0.74, 0.850)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it opens at the very tip and falls a little."""
    return SNOUT + 0.2 - np.asarray(d) * 1.9 / MOUTH_CORNER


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


CHEEK_AT = 23.0


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.84, 0.15), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    # The rear edge of the gill cover: the ring sweeps back at half height.
    cheek = section([22.5, 23.0, CHEEK_AT, CHEEK_AT, 22.0, 20.0], [(0.44, 0.045), (0.84, 0.190), (1.0, 0.70), (0.72, 0.910)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.035), (0.86, 0.12), (1.0, 0.66), (0.70, 0.90)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(84.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.4, -0.6, -1.4, -1.8, -0.8, 0.4)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.7, 0.5, 0.2)       # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.5, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([30, 30, 30, 30, 29.5, 29], BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(45.0, BODY_SHAPE),
        section(52.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(63.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 9, 11, 12
EYE = dict(d=10.4, y=SNOUT + 2.0, radius=3.7)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (320, 2), "eye": (420, 2), "jaw": (420, 50), "mouth": (450, 50),
          "dorsal": (2, 168), "anal": (92, 168), "pectoral": (170, 168), "pelvic": (240, 168)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE = (44.6, 59.6)
ANAL_BASE = (57.6, 68.6)


def dorsal_rays():
    """Short at its base and high: a pointed triangle with a nearly straight rear edge."""
    tips = [(51.0, 26.6), *spread([(57.4, 30.4), (60.6, 27.6), (62.4, 22.4), (63.2, 17.0), (63.8, 12.2)], 9)]
    bases = [DORSAL_BASE[0], *np.linspace(DORSAL_BASE[0] + 1.0, DORSAL_BASE[1], 9)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def anal_rays():
    tips = [(61.8, -21.4), *spread([(65.6, -24.0), (68.6, -21.6), (70.6, -17.0), (71.8, -12.4), (72.2, -9.2)], 6)]
    bases = [ANAL_BASE[0], *np.linspace(ANAL_BASE[0] + 0.9, ANAL_BASE[1], 6)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def caudal_rays():
    """Deeply forked, with two equal, pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 0.95, 1.0], [88.2, 89.0, 92.4, 96.4, 99.4, 100.0, 98.6])
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 0.95, 1.0], [0, 1.7, 5.6, 10.4, 14.6, 16.4, 17.0]) * np.sign(t)
        rays.append(((80.4, AXIS + 5.7 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.6, 2.6), (13.2, 0.8), (12.0, -1.6), (9.6, -3.4), (6.8, -4.2)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.4, -1.4, 5), tips)]


def pelvic_rays():
    """A broad fan with a rounded edge."""
    tips = [(11.6, 3.6), (12.6, 1.4), (12.0, -1.4), (10.2, -3.8), (7.4, -5.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 4, 9], pad=0.4, embed=1.8),
        "anal": Fin(anal_rays(), [0, 3, 6], pad=0.4, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.9, SNOUT - 7.6, z(23.8)])
PECTORAL_ALONG = unit([0.40, -0.26, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.4, SNOUT - 17.0, z(40.5)])
PELVIC_ALONG = unit([0.26, -0.50, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.85, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(40)))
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
        chosen = {FIRST_REAR: [0, 1, 2, 3, 4, 5], FIRST_TAIL: [0, 1, 3, 5], FIRST_CAUDAL: [0, 1, 2, 3, 4, 5]}[index]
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.4, z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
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
    # The jaw that is seen from afar borrows the skin behind the mouth, but not as far back as the first bar.
    hinge_u = loft.flat[CORNER_RING][WIDEST][0] + corner[0]
    for face in model.far["body"].faces:
        if max(p[2] for p in face.points) <= z(MOUTH_CORNER) + 0.01:
            face.uvs = [(hinge_u + 3.5 + 0.3 * (u - hinge_u), v) for u, v in face.uvs]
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
# The game halves the light on a flank that faces east or west. So the gold is painted nearly as light as
# gold can be, and warm: any grey in it would turn dull there.

BLACK, SHEEN = (17, 21, 20), (30, 74, 58)
RED = (246, 52, 26)
BACK_TO_BELLY = ([0.00, 0.06, 0.16, 0.27, 0.40, 0.56, 0.74, 0.88, 1.00],
                 [(120, 80, 38), (148, 100, 46), (196, 142, 64), (238, 188, 92), (255, 216, 118), (255, 224, 136), (255, 228, 148), (255, 232, 162), (255, 236, 184)])
NET = ([0.00, 0.16, 0.30, 0.50, 0.75, 1.00],
       [(66, 44, 24), (92, 62, 30), (150, 106, 48), (200, 156, 74), (236, 200, 112), (248, 226, 164)])

# The black bars: height, front and rear edge. Beyond the first and last height an edge runs straight on, so that a
# bar closes over the back; `None` or a height at the end tells where it stops below.
BARS = [
    ([(14.0, 14.2, 20.8), (11.0, 13.2, 18.4), (7.0, 10.6, 15.0), (4.0, 8.4, 13.6), (-1.0, 8.2, 12.8), (-4.0, 8.6, 12.2), (-6.0, 9.3, 11.6), (-7.4, 10.4, 10.6)], -7.4),
    ([(19.0, 30.4, 39.0), (12.0, 31.4, 39.4), (3.0, 33.0, 39.6), (-6.0, 34.4, 39.4), (-12.0, 35.2, 38.9), (-15.8, 35.9, 38.2)], -15.8),
    ([(12.0, 59.4, 67.0), (6.0, 60.2, 67.4), (0.0, 60.6, 67.0), (-6.0, 60.0, 66.0), (-11.0, 58.6, 64.2), (-15.0, 57.4, 62.6), (-20.5, 58.4, 61.6)], -20.5),
    ([(7.0, 75.2, 80.4), (2.0, 75.6, 80.8), (-3.0, 75.6, 80.8), (-7.0, 75.0, 80.2)], None),
]


def bars(d, y):
    """How much of a texel the black bars cover. An edge that cuts a texel is mixed, so that it is crisp without
    steps; the edges waver a little, as they follow the scales."""
    cover = np.zeros(np.shape(d))
    for i, (table, end) in enumerate(BARS):
        at, front, rear = np.transpose(table[::-1])
        # The front end of the third bar on the fin sweeps back: a straight run between the heights does it.
        waver = 0.55 * (noise(y * 0.55, d * 0 + 3 * i, 17) - 0.5) + 0.5 * (noise(y * 1.3, d * 0 + 5 * i, 18) - 0.5)
        edge = np.minimum(d - np.interp(y, at, front) - waver, np.interp(y, at, rear) + 0.7 * waver - d)
        if end is not None:
            edge = np.minimum(edge, y - end)
        cover = np.maximum(cover, np.clip(edge * DENSITY + 0.5, 0, 1))
    return cover


def black(d, y):
    """The black of the bars, with a greenish shine in soft patches."""
    shine = step(0.42, 0.85, noise(d * 0.55, y * 0.30, 5))
    return mix(np.broadcast_to(np.array(BLACK, float), (*np.shape(d), 3)), SHEEN, 0.75 * shine * step(14, 8, y) * step(-13, -8, y))


FIRST_SCALE = 23.0
COLUMNS = ((11, 11), (6, 10), (6, 8))       # scales along the body and their length in texels
ROW = ([23, 40, 58, 69, 80], [3.7, 3.7, 3.2, 2.6, 2.3])     # distance of the rows


def scales(xs, d, ring, t):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes out from
    under its neighbours to that edge, `v` its distance from the middle of the row. Few and large."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        level = SNOUT + np.interp(points[:, 2] + 50, [20, 45, 80], [1.5, -0.6, -0.1])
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
        reach = 1 - 0.60 * np.abs(v / 0.8) ** 1.8
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, i, j = best
    return rim, np.clip(1 - rim / size, 0, 1), v, paintkit.cell_random(i, j + 40, 5)


def tail_colours(lobe):
    """The tail fin from its clear middle (0) to the outer edges of the lobes (1)."""
    return ramp(lobe, [0.0, 0.30, 0.58, 0.82, 1.0], [(255, 214, 134), (255, 198, 108), (255, 156, 66), (255, 104, 42), (244, 66, 30)])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    rim, u, v, chance = scales(xs, d, ring, t)
    colour = ramp(t, *BACK_TO_BELLY)
    # orange gold over the hind body, a silver shine on the belly
    colour = mix(colour, (255, 178, 84), step(50, 78, d) * np.interp(t, [0, 0.2, 0.6, 1.0], [0.25, 0.50, 0.50, 0.40]))
    colour = mix(colour, (255, 206, 92), 0.40 * step(0.16, 0.30, t) * step(0.75, 0.5, t) * noise(d * 0.13, t * 4, 9))
    # Each scale is a bright plate with a dark rear edge, strongest on the back.
    dark = ramp(t, *NET)
    colour = colour * (1 + 0.06 * (chance - 0.5))[..., None]
    colour = mix(colour, (255, 248, 206), 0.45 * step(0.35, 0.62, u) * step(0.46, 0.18, v) * step(0.10, 0.26, t) * step(1.0, 0.8, t))
    colour = mix(colour, dark, 0.55 * step(0.34, 0.05, u) * step(0.55, 0.15, v) * step(0.85, 0.45, t))
    colour = mix(colour, dark, np.interp(t, [0.05, 0.30, 0.60, 0.9], [0.70, 0.60, 0.46, 0.30]) * (rim <= 1.15))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.80, 0.93, 1.0], [0.90, 0.98, 1.03, 1.02, 0.96, 0.95, 0.98])[..., None]
    behind = d - np.interp(y, *np.transpose(GILL[::-1])[::-1])
    colour = colour * (1 - 0.26 * step(3.0, 0.6, behind) * step(-11, -8, y) * step(9, 6, y))[..., None]     # shadow behind the gill cover
    colour = paint_face(colour, d, y, t)
    # Behind the last bar the skin is already the tail fin's.
    colour = np.where((d > 80.3)[..., None], tail_colours(np.clip(np.abs(y + 0.1) / 6.0, 0, 1) * 0.78), colour)
    # The bars lie over everything; the scales shimmer through them.
    ink = black(d, y) * (1 + 0.55 * (step(0.40, 0.7, u) * step(0.5, 0.2, v) - 0.3) * (d > 24))[..., None]
    colour = mix(colour, ink, bars(d, y))
    # Black runs along the foot of the dorsal fin from its middle to the third bar.
    foot = np.clip((np.interp(d, [47.0, 52.0, 58.0, 61.0], [0.0, 1.5, 2.6, 2.6]) - (top(d) - SNOUT - y)) * DENSITY, 0, 1) * (d > 47) * (d < 61)
    return mix(colour, BLACK, 0.92 * foot)


GILL = [(20.0, 8.4), (22.4, 6.0), (23.8, 2.6), (24.2, -1.0), (23.6, -4.6), (21.8, -7.8), (18.6, -10.4)]


def paint_face(colour, d, y, t):
    """Reddish snout, golden cheek and gill cover."""
    back, front = np.interp(y, *np.transpose(GILL[::-1])[::-1]), np.interp(y, [-10, -6, 0, 6, 9], [13.6, 15.4, 16.6, 16.8, 16.2])
    head = (d < back) & (y < 9.6)
    face = ramp(y, [-12, -8, -4, 0, 4, 7, 10], [(255, 236, 180), (255, 232, 166), (255, 228, 150), (255, 214, 122), (232, 182, 92), (196, 142, 66), (158, 108, 50)])
    crown = ramp(t, [0.0, 0.10, 0.24], [(126, 80, 38), (154, 100, 46), (210, 156, 74)])
    colour = np.where(((d < 20.5) & (t < 0.4))[..., None], crown, colour)
    colour = np.where(((d < 19.5) & (t > 0.6))[..., None], (255, 236, 184), colour)
    colour = np.where(head[..., None], face, colour)
    sides = step(0.97, 0.90, t)
    # gill cover: brass above, pearl below, melting into each other
    fleck = noise(d * 0.62, y * 0.50, 4)
    plate = head & (d > front)
    colour = mix(colour, (255, 206, 70), 0.62 * plate * step(0.40, 0.70, fleck) * step(-7, -3, y) * step(8, 4, y))
    colour = mix(colour, (255, 252, 226), 0.62 * plate * step(0.52, 0.24, fleck) * step(7, 4, y) * sides)
    colour = mix(colour, (218, 226, 128), 0.45 * plate * step(3.0, 1.0, np.hypot(d - 20.4, y - 3.4)))
    crease, _ = polyline_distance(d, y, [(16.2, 7.0), (16.8, 3.0), (16.4, -2.0), (15.2, -6.0), (12.8, -8.6)])
    colour = mix(colour, (156, 104, 50), 0.55 * step(0.42, 0.18, crease) * sides)
    colour = mix(colour, (255, 250, 214), 0.55 * step(0.9, 0.5, np.abs(crease - 0.75)) * (d > front - 0.2) * head * sides)
    seam, _ = polyline_distance(d, y, GILL)
    colour = mix(colour, (122, 74, 38), 0.72 * step(0.52, 0.22, seam))
    # The snout, redder in males: a moderate red for both.
    red = step(9.2, 4.2, d - 0.10 * y) * step(-9.0, -4.0, y)
    colour = mix(colour, ramp(y, [-4, 0, 4, 8], [(255, 150, 92), (246, 112, 56), (226, 92, 44), (188, 82, 40)]), 0.88 * red)
    # two nostrils, a dark line where the jaws meet
    for at, high in ((4.9, 3.0), (5.9, 3.7)):
        colour = mix(colour, (92, 36, 22), 0.55 * (np.hypot(d - at, y - high) < 0.33))
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (255, 142, 92), 0.55 * ((y > cleft) & (y < cleft + 1.1) & (d < 3.6)))
    return mix(colour, (112, 34, 22), 0.85 * ((np.abs(y - cleft) < 0.28) & (d < 3.7)))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(250, 128, 78), (255, 172, 116), (255, 208, 160)])
    return mix(colour, (112, 34, 22), 0.6 * (k < 0.12))


def paint_eye(attrs):
    """Large black pupil in a pale golden iris, which the first bar darkens above and below."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    iris = ramp(b, [-0.8, -0.2, 0.4, 0.8], [(255, 236, 170), (255, 240, 190), (255, 218, 120), (222, 160, 62)])
    iris = mix(iris, (70, 58, 32), 0.85 * step(0.50, 0.24, np.abs(a - 0.12 * b)) * step(0.62, 0.72, radius))
    iris = mix(iris, (255, 250, 214), 0.7 * ((radius > 0.52) & (radius < 0.62)))
    colour = np.where((radius < 0.93)[..., None], iris, (142, 102, 50))
    colour = np.where((radius < 0.53)[..., None], (9, 9, 12), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.095)[..., None], (246, 248, 250), colour)


def rays(m, colour, tone, strength, thickness=0.16, branch=0.5):
    """Draws the rays over a membrane; soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 1.3)
    return mix(colour, tone, strength * (lines | twig))


def paint_dorsal(m, d, y):
    """Black, with a broad red upper edge into which the black runs along the rays."""
    ray = np.minimum(m.across, 1 - m.across)                    # 0 on a ray, 0.5 between two
    edge = np.interp(m.position, [0, 0.12, 0.35, 1.0], [0.78, 0.66, 0.62, 0.62]) + 0.10 * (0.25 - ray)
    red = ramp(m.along, [0.55, 0.85, 1.0], [(226, 40, 22), RED, (255, 96, 48)])
    red = rays(m, red, (255, 122, 66), 0.35)
    ink = rays(m, np.broadcast_to(np.array((22, 21, 24), float), red.shape), (56, 42, 40), 0.55)
    colour = mix(ink, red, step(edge - 0.02, edge + 0.03, m.along))
    # the front edge is a red line, and at its foot the skin of the back runs up a little
    colour = mix(colour, (232, 74, 34), 0.9 * (m.cell + m.across < 0.42))
    return mix(colour, (190, 112, 50), 0.85 * step(0.16, 0.06, m.along) * step(50.0, 47.0, d))


def paint_anal(m, d, y):
    """Its front carries the end of the third bar; the rest is reddish, clearer at the base."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(255, 206, 120), (255, 176, 88), (255, 116, 56), (250, 92, 46)])
    colour = rays(m, colour, (255, 214, 140), 0.35)
    end = 0.60 - 0.55 * m.position + 0.10 * (np.minimum(m.across, 1 - m.across) < 0.25)
    cover = np.clip((2.35 - (m.cell + m.across)) / 0.12, 0, 1) * step(end + 0.02, end - 0.03, m.along)
    colour = mix(colour, BLACK, np.maximum(cover, bars(d, y) * (m.along < 0.5)))
    return colour


def paint_caudal(m, d, y):
    """Orange to red along both lobes, clear in the middle."""
    lobe = np.abs(2 * m.position - 1)
    colour = tail_colours(lobe)
    colour = mix(colour, (255, 214, 150), 0.30 * step(0.86, 1.0, m.along))
    colour = rays(m, colour, ramp(lobe, [0.0, 0.5, 1.0], [(226, 160, 78), (236, 112, 48), (255, 140, 70)]), 0.42, branch=0.42)
    return mix(colour, black(d, y), bars(d, y))


def paint_pelvic(m, d, y):
    colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(255, 128, 62), (248, 66, 30), RED, (255, 112, 58)])
    colour = rays(m, colour, (255, 128, 62), 0.40)
    return 0.94 * mix(colour, (255, 142, 78), 0.7 * (m.cell + m.across < 0.18))


def paint_pectoral(m, d, y):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(250, 180, 92), (250, 196, 104), (252, 214, 142)])
    colour = rays(m, colour, (214, 140, 62), 0.45)
    return 0.92 * mix(colour, (206, 122, 50), 0.7 * (m.cell + m.across < 0.18))     # the sheet gets more light than the flank


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 74, 62), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The plain eye that is seen from afar shows the corners around the dome: they stay empty.
    x, y = LAYOUT["eye"]
    rows, columns = np.mgrid[0:EYE_SIZE, 0:EYE_SIZE] + 0.5 - EYE_SIZE / 2
    alpha[y:y + EYE_SIZE, x:x + EYE_SIZE] &= np.hypot(rows, columns) < EYE["radius"] * EYE_RIM * EYE_DENSITY + 0.8
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        notch = 0.05 * np.sin(np.pi * np.clip(place.across, 0, 1))      # the edge is scalloped between the rays
        colour[mask], alpha[mask] = painter(place, p, q - SNOUT)[mask], (place.inside & (place.along <= 1 - notch))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, but never still: the pectoral fins flutter, the tail sways, the fish nods a little.
    idle = animkit.Clip(2.0, 80)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.0, 45), ("tail", 3.8, 95), ("caudal_fin", 6.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 18 * sine(phase, 6, l)), s * 11 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second, two and a half beats: the deep body stays steady, the wave runs through stalk and tail.
    swim = animkit.Clip(0.8, 40)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 45), ("tail", 9.5, 100), ("caudal_fin", 12.5, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 7 * sine(phase, 2, 40)), s * 4 * sine(phase, 2, 120)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 45), ("tail", 15.0, 100), ("caudal_fin", 18.0, 155)], cycles=2)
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
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.2 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    # A test asks that the simple skin has less than half the faces of what it replaces.
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"the far bones have {simple} faces in place of {replaced}")
    assert 2 * simple < replaced, "the far version is not simple enough"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
