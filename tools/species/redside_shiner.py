"""Redside shiner (Richardsonius balteatus): model, both textures and animations.

    python tools/species/redside_shiner.py            writes the four asset files
    python tools/species/redside_shiner.py --layout   writes textures that show the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the snout, `h` the height above it. The outline is measured from four
living fish exactly from the side. The body is 21 % deep, but only half as wide and flat on its sides.
The dorsal fin begins at 48 %, clearly behind the pelvic fins, and the anal fin is long.

One model carries two textures. The female is silvery, with a grey band and a trace of orange behind the
pectoral fin; the male in his colours is brassy above the black band and bright red below it.

It swims in large shoals, so it gets few faces: ten round the body, the edge of the gill cover, the eye
and the outline of the fins. Scales, cheek and lips are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "redside_shiner"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 128
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.36          # texels per percent, so a texel is less than half a millimetre of fish
EYE_DENSITY = 3.8
SNOUT = 23.9            # height of the snout, which puts the belly at y = 0.2
MIDDLE = SNOUT + 0.9    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.75, -1.2, 1.60),
    (3.6, 4.0, -3.5, 3.05),
    (8.0, 6.2, -5.5, 4.25),
    (13.0, 7.9, -6.9, 4.80),
    (20.0, 9.7, -8.3, 5.30),
    (26.0, 10.9, -9.2, 5.55),
    (32.0, 11.7, -9.8, 5.60),
    (40.0, 12.0, -10.0, 5.45),
    (46.5, 11.8, -9.8, 5.10),
    (52.0, 10.7, -9.2, 4.60),
    (58.0, 9.0, -7.9, 3.90),
    (65.0, 6.6, -5.4, 2.95),
    (71.0, 5.0, -3.4, 2.20),
    (77.0, 4.2, -2.8, 1.65),
    (82.5, 4.3, -3.2, 1.15),
    (85.5, 4.0, -3.0, 0.20),
])
MOUTH_CORNER = 3.6
JOINTS = (46.5, 71.0, 82.5)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = SNOUT + 0.6                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above, and there the
# silver of the female and the red of the male would turn dull.
BODY_SHAPE = [(0.42, 0.045), (0.77, 0.200), (1.00, 0.730), (0.67, 0.920)]
REAR_SHAPE = [(0.43, 0.045), (0.76, 0.190), (1.00, 0.690), (0.64, 0.905)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.250), (1.00, 0.58), (0.74, 0.850)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.75, 0.60, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, opening at the very tip and turned up."""
    return SNOUT + 0.15 - np.asarray(d) * 2.05 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge
    of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.24 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.95):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.03), (0.80, 0.16), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill_at = np.array([17.8, 18.2, 19.4, 20.6, 18.4, 14.8])
    gill = section(gill_at, [(0.43, 0.040), (0.79, 0.175), (1.0, 0.68), (0.68, 0.900)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section([8.0, 8.0, 8.0, 8.0, 7.6, 7.2], [(0.48, 0.030), (0.86, 0.12), (1.0, 0.66), (0.72, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (8.0 - MOUTH_CORNER) / (gill_at[k] - MOUTH_CORNER)
    end = section(85.5, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (0.8, 0.2, -0.6, -1.0, -0.2, 0.8)
    return [
        snout(0.0, [(0.46, 0.10), (0.82, 0.42)]),
        corner,
        eye,
        gill,
        shoulder,
        section([32, 32, 32, 32, 31, 30], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 6, 8, 9
EYE = dict(d=8.2, h=0.45, radius=3.2)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (208, 2), "dorsal": (2, 74), "anal": (48, 74), "eye": (104, 74), "jaw": (104, 106), "mouth": (124, 106),
          "gills": (134, 106), "pectoral": (146, 74), "pelvic": (146, 98)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE, ANAL_BASE = (48.0, 59.0), (54.5, 71.5)


def dorsal_rays():
    """High and pointed, its rear edge falling almost upright from the tip."""
    tips = spread([(59.0, 21.6), (60.4, 21.9), (61.0, 20.0), (61.6, 16.6), (62.4, 13.4), (63.6, 10.6)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    """Long at its base, deepest in front, with a hollow edge."""
    tips = spread([(63.2, -14.4), (65.4, -15.0), (66.6, -13.4), (68.2, -10.6), (70.4, -8.2), (74.2, -5.4)], 11)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 11), tips)]


def caudal_rays():
    """Deeply forked, both lobes pointed, the lower one a little longer."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [90.2, 92.0, 95.4, 98.0, 99.75, 99.5])
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [0, 1.4, 4.7, 8.0, 10.4, 11.6]) * (np.sign(t) if t > 0 else -1.08)
        rays.append(((83.0 + 0.9 * (1 - s), AXIS + 3.5 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.6, 1.5), (13.0, 0.6), (12.0, -0.9), (9.8, -2.2), (7.0, -2.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def pelvic_rays():
    tips = [(9.6, 2.2), (10.2, 1.0), (9.8, -0.6), (8.4, -2.0), (6.0, -2.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 8], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 2, 5, 10], pad=0.5, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.15, SNOUT - 5.3, z(20.6)])
PECTORAL_ALONG = unit([0.36, -0.16, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 9.2, z(40.2)])
PELVIC_ALONG = unit([0.26, -0.44, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, -0.86, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = [0, 1, 2, 3, 5] if index < FIRST_CAUDAL else [0, 2, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.4, 0), flat[k], flat[k + 1], flat[k + 1] - (4.4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[:, 2] -= 0.25      # the lower lip closes a hair before the upper one
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, float(z(2.6))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (GILL_RING, 2), (GILL_RING, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], float(z(EYE["d"]))])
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

    # The foot goes deep enough to meet the head where it turns away to forehead and throat.
    foot, dome = circle(EYE_RIM, -0.30), circle(0.80, 0.56)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.22, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west. So silver is painted nearly white, brass
# and red as light as they can be, and the dark band a good deal lighter than it shall look.

# What lies under the marks, from the middle of the back (0) to the middle of the belly (1).
BACK = {"female": ([0.00, 0.10, 0.22, 0.34, 0.44], [(76, 78, 48), (88, 90, 56), (122, 124, 80), (164, 164, 118), (196, 194, 152)]),
        "male": ([0.00, 0.10, 0.22, 0.34, 0.44], [(56, 62, 38), (68, 74, 44), (100, 104, 56), (136, 134, 66), (166, 156, 74)])}
FLANK = {"female": ([0.50, 0.66, 0.80, 1.00], [(226, 226, 212), (252, 252, 244), (255, 255, 252), (255, 255, 252)]),
         "male": ([0.50, 0.66, 0.80, 1.00], [(222, 206, 138), (252, 236, 172), (255, 250, 224), (255, 255, 248)])}
BRASS = {"female": (255, 224, 142), "male": (255, 218, 66)}
BAND = {"female": (78, 82, 84), "male": (50, 52, 54)}
RED = (255, 74, 38)

# Heights along the fish: the middle of the light line, the edges of the dark band, the lower edge of the red.
LIGHT = ([15.0, 20.0, 30.0, 40.0, 48.0, 58.0, 68.0, 78.0, 86.0], [2.3, 2.9, 3.9, 4.7, 4.8, 4.2, 3.2, 2.7, 2.9])
UPPER = ([18.0, 20.0, 30.0, 40.0, 48.0, 58.0, 68.0, 78.0, 86.0], [1.5, 2.1, 3.1, 3.9, 4.0, 3.4, 2.5, 2.1, 2.1])
LOWER = {"female": ([18.0, 22.0, 30.0, 40.0, 48.0, 58.0, 68.0, 78.0, 86.0], [0.4, -0.2, -0.6, -0.4, 0.1, 0.4, 0.2, -0.5, -0.9]),
         "male": ([18.0, 22.0, 30.0, 40.0, 48.0, 58.0, 68.0, 78.0, 86.0], [-0.9, -1.3, -1.7, -1.5, -1.0, -0.3, -0.2, -0.7, -1.1])}
RED_END = ([19.0, 21.0, 27.0, 36.0, 44.0, 48.0, 50.0], [-5.0, -5.6, -5.9, -5.9, -5.4, -4.2, -2.0])
LATERAL_LINE = [(20.5, -0.6), (26, -2.3), (33, -3.4), (42, -3.6), (52, -2.6), (62, -1.0), (72, 0.3), (82, 0.6)]


def texels():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    xs, ys = texels()
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def ragged(amount, seed):
    """An offset that changes from scale to scale: marks end scale by scale, not along a ruler."""
    xs, ys = texels()
    return amount * (cell_random((xs + 2 * (ys // 3 % 2)) // 4, ys // 3, seed) - 0.5)


def paint_skin(attrs, form):
    male = form == "male"
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    above = h > np.interp(d, *LIGHT)
    colour = np.where(above[..., None], ramp(t, *BACK[form]), ramp(t, *FLANK[form]))
    chance = ragged(1.0, 5)
    colour = colour * (1 + 0.10 * chance * step(1.0, 0.75, t))[..., None]
    colour = colour * (1 - np.where(above, 0.14, 0.05) * (scales() & (d > 19) & (d < 83)))[..., None]
    colour = np.where(above[..., None], colour * np.interp(d, [18, 34], [0.82, 1.0])[..., None], colour)
    # silver flashing up in long soft patches on the upper flank
    colour = mix(colour, (214, 220, 206) if not male else (186, 184, 104), 0.32 * step(0.45, 0.75, noise(d * 0.16, h * 0.5, 8)) * above * step(0.12, 0.22, t) * step(20, 34, d))

    # The dark band: broken into scales along its lower edge, solid on the stalk of the tail.
    low = np.interp(d, *LOWER[form]) + ragged(1.2, 11) * np.interp(d, [20, 60, 74], [1, 1, 0.3])
    high = np.interp(d, *UPPER)
    cover = step(high + 0.35, high - 0.15, h) * step(low - 0.35, low + 0.35, h) * step(18, 20, d)
    strength = np.interp(d, [19, 32, 50, 66, 84], [0.92, 0.94, 0.96, 0.97, 0.97] if male else [0.50, 0.66, 0.78, 0.88, 0.92])
    tone = mix(np.zeros_like(colour) + BAND[form], (104, 98, 60) if male else (150, 152, 142), 0.30 * step(0.05, 0.45, chance) * step(74, 62, d))
    colour = mix(colour, tone, cover * strength)
    # dusky dots strewn below it
    xs, ys = texels()
    dots = (cell_random(xs // 2, ys, 21) > 0.86) & (h < low) & (h > low - 3.4) & (d > 21) & (d < 82)
    colour = mix(colour, BAND[form], 0.26 * dots)

    # The red side of the male, below it a brassy hem; the female has a trace of orange by the fin.
    if male:
        end = np.interp(d, *RED_END) + ragged(1.3, 17)
        red = step(low + 0.3, low - 0.3, h) * step(end - 0.4, end + 0.4, h) * step(19.2, 20.2, d) * step(50, 47, d)
        hem = step(end + 0.4, end - 0.2, h) * step(end - 2.4, end - 0.9, h) * step(19, 21, d) * step(66, 50, d)
        colour = mix(colour, (255, 214, 84), 0.75 * hem)
        glow = mix(np.zeros_like(colour) + RED, (255, 122, 40), 0.55 * step(0.0, 0.5, chance))
        colour = mix(colour, glow, 0.96 * red)
    else:
        root = np.hypot((d - 22.0) / 2.6, (h + 4.4) / 1.9)
        colour = mix(colour, (255, 180, 104), 0.80 * step(1.15, 0.45, root))

    # lateral line: a thin pale thread that sags below the band
    line, where = polyline_distance(d, h, LATERAL_LINE)
    if not male:
        colour = mix(colour, (226, 222, 196), 0.42 * (line < 0.24) * step(21, 24, d) * step(62, 54, d))

    # The light line over the band, brightest behind the gill cover.
    middle = np.interp(d, *LIGHT)
    half = np.interp(d, [16, 24, 50, 66, 80], [0.75, 0.85, 0.80, 0.55, 0.40]) * (1.25 if male else 1.0)
    light = step(half + 0.35, half - 0.15, np.abs(h - middle)) * np.interp(d, [16, 19, 52, 70, 82], [0.0, 1.0, 1.0, 0.75, 0.2])
    colour = mix(colour, BRASS[form], 0.95 * light)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.04, 0.14, 0.30, 1.0], [0.86, 0.94, 1.0, 1.0, 1.0])[..., None]
    # shadow behind the gill cover, and the dusky root of the tail fin
    colour = colour * (1 - 0.30 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 4.8))[..., None]
    colour = mix(colour, (120, 108, 70) if male else (150, 140, 104), 0.75 * step(80.6, 83.4, d) * (np.abs(h - 0.6) > 1.5))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, form), colour)


HEAD = {"female": [(72, 74, 48), (82, 84, 54), (112, 112, 74), (176, 172, 126), (232, 228, 200), (250, 250, 240), (255, 255, 252)],
        "male": [(52, 56, 38), (60, 64, 42), (88, 88, 48), (150, 138, 66), (236, 210, 104), (255, 236, 150), (255, 246, 206)]}


def paint_head(h, d, k, ring, t, form):
    """Smooth and without scales: a dark crown, a bright cheek, the gill cover with its creases."""
    male = form == "male"
    crown = np.interp(d, [0, 4, 10, 20], [0.6, 2.6, 4.0, 4.8])      # height at which the dark top of the head ends
    colour = ramp(h - crown, [-7.0, -4.6, -2.8, -1.2, 0.2, 1.6, 4.5], HEAD[form][::-1])
    nape = ramp(t, *BACK[form]) * 0.82
    colour = mix(colour, nape, step(8, 17, d) * step(crown - 1.6, crown + 0.4, h))
    # front edge of the gill cover, a soft crease; a pearly plate behind it
    sides = step(0.93, 0.84, t)
    plate = np.hypot((d - 16.4) / 3.0, (h + 3.2) / 2.9)
    colour = mix(colour, (255, 238, 150) if male else (240, 248, 252), 0.70 * step(1.1, 0.55, plate) * sides)
    crease, _ = polyline_distance(d, h, [(13.2, 2.8), (13.4, -1.6), (12.6, -4.4), (10.2, -5.6)])
    colour = mix(colour, (150, 126, 60) if male else (166, 164, 140), 0.55 * step(0.60, 0.20, crease) * sides)
    seam, _ = polyline_distance(d, h, [(13.0, -4.5), (16.0, -5.4), (19.0, -5.2)])
    colour = mix(colour, (168, 140, 66) if male else (184, 180, 158), 0.45 * step(0.50, 0.20, seam) * sides)
    # the dark band runs on over the gill cover to the eye
    band = np.hypot(np.maximum(np.abs(d - 16.4) - 2.4, 0) / 2.4, (h - 0.7) / np.interp(d, [11, 16, 20], [1.2, 2.2, 1.9]))
    colour = mix(colour, BAND[form], (0.86 if male else 0.42) * step(1.15, 0.45, band) )
    # brassy flecks above the cheek, the pale skin along the free edge
    fleck = step(0.62, 0.74, noise(d * 0.8, h * 1.1, 4)) * (h > 1.8) * (h < crown + 0.6) * (d > 11.5)
    colour = mix(colour, BRASS[form], 0.75 * fleck)
    colour = mix(colour, (255, 224, 110) if male else (255, 246, 214), 0.60 * (ring > GILL_RING - 0.09) * (k < 4.7) * step(0.0, -1.4, h))
    # Lips around the small mouth, dusky tip of the snout, a nostril before the eye.
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (72, 70, 48) if male else (112, 110, 80), 0.80 * step(5.0, 1.5, d) * (h > cleft))
    colour = mix(colour, (52, 46, 38), 0.80 * ((np.abs(h - cleft) < 0.30) & (d < 3.5)))
    return mix(colour, (44, 42, 32), 0.50 * ((np.abs(d - 3.7) < 0.42) & (np.abs(h - 2.5) < 0.22)))


def paint_jaw(attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    stops = [(150, 130, 70), (226, 200, 104), (255, 240, 180)] if form == "male" else [(176, 172, 146), (226, 224, 208), (250, 250, 244)]
    colour = mix(ramp(k, [0.0, 1.0, 2.0], stops), (120, 114, 88), 0.40 * step(2.2, 0.2, d))
    return mix(colour, (52, 46, 38), 0.6 * (k < 0.16))


def paint_eye(attrs, form):
    """Large round pupil with a thin golden ring in a pale brassy iris, dusky above."""
    male = form == "male"
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.8, -0.1, 0.45, 0.85], [(255, 236, 150), (246, 214, 110), (176, 148, 72), (96, 84, 48)] if male else
                  [(250, 248, 232), (236, 226, 184), (190, 176, 124), (118, 110, 74)])
    colour = np.where((radius < 0.60)[..., None], (255, 226, 112) if male else (255, 236, 170), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 13, 16), colour)
    rim = ramp(height, [-0.7, 0.0, 0.5], [(252, 232, 150), (138, 124, 66), (58, 60, 40)] if male else [(240, 238, 224), (150, 146, 120), (72, 72, 50)])
    colour = np.where((radius > 0.95)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.60), np.abs(b - 0.65)) < 0.32)[..., None], (246, 248, 246), colour)


# Clear fins cannot be drawn see-through, so they are pale, with an amber breath as on the living fish.
FIN = {"female": dict(base=(232, 206, 154), clear=(250, 238, 204), ray=(212, 192, 146), front=(172, 156, 114)),
       "male": dict(base=(216, 186, 108), clear=(242, 222, 160), ray=(194, 166, 100), front=(140, 122, 74))}


def rays(m, colour, ray, strength):
    """Rays as lines a shade darker than the membrane, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    twig = (np.abs(m.across - 0.5) * m.gap < 0.20) & (m.along > 0.55) & (m.gap > 1.5)
    return mix(colour, ray, strength * (((near < 0.24) & (m.gap > 0.85)) | twig) * (m.along > 0.05))


def front_edge(m, colour, form, cell=0):
    side = m.across if cell == 0 else 1 - m.across
    return mix(colour, FIN[form]["front"], 0.75 * ((m.cell == cell) & (side * m.gap < 0.55)))


def paint_midline(m, form):
    tone = FIN[form]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [tone["base"], tone["clear"], tone["clear"]])
    return front_edge(m, rays(m, colour, tone["ray"], 0.60), form)


def paint_caudal(m, form):
    tone = FIN[form]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [tone["base"], tone["clear"], tone["clear"]])
    colour = mix(colour, tone["ray"], 0.35 * step(0.82, 1.0, m.along))
    colour = rays(m, colour, tone["ray"], 0.55)
    return front_edge(m, front_edge(m, colour, form), form, m.count - 2)


def paint_paired(m, form):
    """They face upwards and get more light than the flank."""
    tone = FIN[form]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [np.array(tone["base"]) * 0.80, np.array(tone["clear"]) * 0.76, np.array(tone["clear"]) * 0.78])
    return front_edge(m, rays(m, colour, np.array(tone["ray"]) * 0.80, 0.60), form)


def paint_pectoral(m, form):
    colour = paint_paired(m, form)
    return mix(colour, (240, 120, 40) if form == "male" else (236, 158, 70), 0.75 * step(0.32, 0.05, m.along))


PAINTERS = {"dorsal": paint_midline, "anal": paint_midline, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_paired}
PLAIN = {"female": {"mouth": (150, 104, 92), "gills": (134, 120, 100)}, "male": {"mouth": (140, 92, 76), "gills": (110, 74, 40)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, form)[mask], True
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(place, form)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, never quite still: the pectoral fins flutter in turn, the tail trembles.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * sine(phase, 6, l)), s * 9 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at a little over one length a second: two easy beats a second with the rear half.
    swim = animkit.Clip(0.5, 24)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.2, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * sine(phase, 1, l)), s * 3 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (10 + 2 * sine(phase, 1, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the same wave wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 9, 0))
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.9 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (9, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 5.8 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    xs, ys = texels()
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
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
