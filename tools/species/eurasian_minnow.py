"""Eurasian minnow (Phoxinus phoxinus): model, both textures and animations.

    python tools/species/eurasian_minnow.py            writes the four asset files
    python tools/species/eurasian_minnow.py --layout   writes textures that show the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the snout, `h` the height above it. The outline is measured from three fish
exactly from the side. The body is a round spindle, 19 % deep and 13 % wide, with a blunt snout. The
dorsal fin begins at 46 %, clearly behind the pelvic fins at 39 %.

One model carries two textures. The female, like every fish outside the spawning season, is olive brown
with a golden line over a row of dark blotches and a white belly. The spawning male has green flanks
between black bars, a black throat, scarlet lips and belly and a white mark at the top of the gill cover.

It swims in large shoals, so it gets few faces: ten round the body, the edge of the gill cover, the eye
and the outline of the fins. The scales are too small to be seen; they are left out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "eurasian_minnow"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 128
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.36          # texels per percent, so a texel is less than half a millimetre of fish
EYE_DENSITY = 3.8
SNOUT = 25.1            # height of the snout, which puts the belly at y = 0.2
MIDDLE = SNOUT - 0.2    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.35, -2.2, 2.35),
    (3.8, 4.25, -4.4, 3.75),
    (8.5, 5.8, -6.2, 4.75),
    (13.0, 6.9, -7.4, 5.35),
    (20.0, 8.0, -8.5, 5.95),
    (26.0, 8.7, -9.2, 6.40),
    (32.0, 9.1, -9.5, 6.60),
    (39.0, 9.2, -9.4, 6.50),
    (45.0, 8.9, -8.9, 6.10),
    (52.0, 7.9, -8.0, 5.30),
    (59.0, 6.5, -6.3, 4.40),
    (66.0, 5.2, -4.5, 3.50),
    (72.0, 4.5, -3.5, 2.80),
    (79.0, 4.0, -3.0, 2.05),
    (84.0, 4.1, -3.1, 1.45),
    (87.0, 3.9, -2.9, 0.20),
])
MOUTH_CORNER = 3.8
JOINTS = (45.0, 72.0, 84.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = SNOUT + 0.5                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, close to an ellipse. The widest point lies a little low, so that the flank leans back and
# catches light from above.
BODY_SHAPE = [(0.46, 0.055), (0.80, 0.215), (1.00, 0.640), (0.70, 0.895)]
REAR_SHAPE = [(0.47, 0.055), (0.80, 0.215), (1.00, 0.620), (0.69, 0.885)]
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
    """Height of the line where the jaws meet: small, just below the blunt tip of the snout, nearly level."""
    return SNOUT - 0.55 - np.asarray(d) * 1.25 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.48, 0.035), (0.84, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill_at = np.array([18.6, 19.0, 20.3, 21.6, 19.4, 15.8])
    gill = section(gill_at, [(0.45, 0.048), (0.79, 0.190), (1.0, 0.65), (0.70, 0.895)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section([8.6, 8.6, 8.6, 8.6, 8.2, 7.8], [(0.47, 0.040), (0.83, 0.15), (1.0, 0.66), (0.72, 0.89)])
    for k in (2, 3):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (8.6 - MOUTH_CORNER) / (gill_at[k] - MOUTH_CORNER)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (0.8, 0.2, -0.6, -1.0, -0.2, 0.8)
    return [
        snout(0.0, [(0.46, 0.10), (0.82, 0.42)]),
        corner,
        eye,
        gill,
        shoulder,
        section([32, 32, 32, 32, 31, 30], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 6, 8, 9
EYE = dict(d=9.3, h=0.9, radius=2.95)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (200, 66), "dorsal": (2, 74), "anal": (48, 74), "eye": (104, 74), "jaw": (104, 106), "mouth": (124, 106),
          "gills": (134, 106), "pectoral": (146, 74), "pelvic": (146, 98)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE, ANAL_BASE = (45.6, 55.6), (56.0, 66.0)


def dorsal_rays():
    """Short, with a rounded corner; its rear edge is straight."""
    tips = spread([(52.6, 18.9), (54.2, 19.9), (56.2, 19.6), (58.4, 17.4), (60.4, 14.0), (61.8, 10.6)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    """Like the dorsal fin, a little smaller."""
    tips = spread([(62.4, -15.2), (64.0, -16.2), (66.0, -15.8), (68.4, -13.4), (70.4, -10.2), (71.8, -7.0)], 9)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 9), tips)]


def caudal_rays():
    """Moderately forked, the lobes alike and blunt at their tips."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [93.0, 94.0, 97.0, 99.3, 100.0, 97.6])
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [0, 1.4, 4.3, 7.2, 9.4, 10.6]) * np.sign(t)
        rays.append(((84.5 + 0.9 * (1 - s), AXIS + 3.4 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.8, 2.6), (13.8, 1.0), (13.0, -1.3), (10.6, -3.4), (7.2, -4.3)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def pelvic_rays():
    tips = [(9.0, 2.4), (9.9, 1.1), (9.6, -0.7), (8.2, -2.2), (5.8, -3.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 8], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 2, 5, 8], pad=0.5, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.7, SNOUT - 5.0, z(21.4)])
PECTORAL_ALONG = unit([0.36, -0.16, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.4, SNOUT - 8.6, z(39.4)])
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, float(z(2.7))), island="jaw", attrs=attrs, mirrored=side < 0)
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
# The game halves the light on a flank that faces east or west. So white, gold, green and red are painted
# as light as they can be, and the dark blotches a good deal lighter than they shall look.

# What lies under the marks, from the middle of the back (0) to the middle of the belly (1).
BACK = {"female": ([0.00, 0.10, 0.22, 0.36], [(104, 98, 62), (116, 109, 70), (142, 133, 86), (166, 154, 100)]),
        "male": ([0.00, 0.10, 0.22, 0.36], [(74, 70, 42), (82, 78, 46), (104, 98, 54), (124, 116, 60)])}
MOTTLE = {"female": (66, 64, 44), "male": (36, 38, 28)}
GOLD = {"female": (255, 222, 120), "male": (255, 220, 84)}
BLOTCH = {"female": (62, 60, 46), "male": (26, 32, 26)}
RED = (255, 52, 30)
LIPS = (232, 40, 34)

# Heights along the fish: the golden line, the lower ends of the blotches, the upper edge of the red belly.
LINE = ([18.0, 24.0, 34.0, 45.0, 58.0, 70.0, 84.0], [3.6, 4.1, 4.4, 4.2, 3.3, 2.5, 1.8])
LOW = {"female": ([20.0, 26.0, 36.0, 46.0, 58.0, 70.0, 84.0], [-1.0, -1.4, -1.5, -1.4, -1.3, -1.1, -1.0]),
       "male": ([20.0, 26.0, 36.0, 46.0, 58.0, 70.0, 84.0], [-1.4, -1.8, -1.9, -1.9, -1.9, -1.7, -1.4])}
RED_TOP = ([20.0, 24.0, 32.0, 40.0, 46.0, 54.0, 60.0, 67.0, 70.0], [-3.6, -4.6, -5.4, -5.6, -6.3, -5.8, -4.5, -3.5, -4.6])
FIRST_BLOTCH, PITCH = 22.6, 4.15      # where the row of blotches begins, and from one to the next


def texels():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys


def ragged(amount, seed):
    """An offset that changes every two texels, so that marks do not end along a ruler."""
    xs, ys = texels()
    return amount * (cell_random(xs // 2, ys // 2, seed) - 0.5)


def blotches(d, h, form):
    """The row of dark marks on the flank, 0..1: taller than wide, joined in front, apart on the tail."""
    place = (d - FIRST_BLOTCH) / PITCH
    number = np.round(place)
    chance = cell_random(number, 3, 7)
    off = np.abs(place - number + 0.34 * (chance - 0.5)) * PITCH
    high, low = np.interp(d, *LINE) - 0.75 - 0.9 * cell_random(number, 6, 13), np.interp(d, *LOW[form]) + 1.6 * (cell_random(number, 9, 8) - 0.5)
    middle, half = (high + low) / 2, (high - low) / 2
    reach = np.abs(h - middle) / half
    wide = np.interp(d, [22, 60, 84], [1.55, 1.30, 1.15]) * (0.80 + 0.45 * cell_random(number, 5, 9)) * (1 - 0.40 * np.clip(reach, 0, 1) ** 3)
    mark = step(wide + 0.35, wide - 0.25, off + ragged(1.2, 11)) * step(1.12, 0.90, reach + ragged(0.35, 14))
    joined = step(1.05, 0.85, reach + ragged(0.45, 12)) * np.interp(d, [21, 28, 44, 58, 70, 84], [0.86, 0.80, 0.62, 0.40, 0.40, 0.60] if form == "female" else [0.70, 0.40, 0.26, 0.26, 0.34, 0.50])
    return np.maximum(mark, joined) * step(20.5, 22.5, d) * step(83.6, 82.4, d)


def paint_skin(attrs, form):
    male = form == "male"
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    line = np.interp(d, *LINE)
    above = h > line
    back = ramp(t, *BACK[form])
    # Dark clouds across the back, denser along its middle.
    cloud = noise(d * 0.36, 7 + t * 9, 21) + 0.22 * (cell_random(texels()[0] // 2, texels()[1] // 2, 22) - 0.5)
    back = mix(back, MOTTLE[form], (0.80 if male else 0.62) * step(0.50, 0.66, cloud) * step(0.02, 0.05, t))
    back = mix(back, MOTTLE[form], 0.45 * step(0.05, 0.02, t))
    if male:
        flank = ramp(h - line, [-11.0, -8.2, -6.0, -3.6, -1.0, 0.0], [(66, 150, 140), (74, 170, 138), (116, 206, 96), (176, 226, 78), (214, 220, 84), (190, 176, 78)])
    else:
        flank = ramp(h - line, [-11.0, -8.0, -6.6, -5.4, -3.0, 0.0], [(255, 255, 252), (255, 255, 250), (252, 247, 220), (238, 224, 158), (212, 194, 122), (186, 172, 112)])
    colour = np.where(above[..., None], back, flank)
    colour = colour * (1 + 0.10 * ragged(1.0, 5))[..., None]
    if male:
        # green scales glint between the bars and below them; dusky towards the red
        glint = step(0.60, 0.72, noise(d * 0.55, h * 0.8, 31)) * (h < line - 1.2)
        colour = mix(colour, (190, 244, 96), 0.45 * glint * step(66, 56, d))
    colour = mix(colour, BLOTCH[form], (0.90 if male else 0.85) * blotches(d, h, form) * ~above)
    if male:
        edge = np.interp(d, *RED_TOP) + ragged(0.9, 17)
        red = step(edge + 0.3, edge - 0.3, h) * step(70, 67, d)
        colour = mix(colour, mix(np.zeros_like(colour) + RED, (255, 112, 44), 0.40 * step(0.45, 0.70, noise(d * 0.4, t * 14, 18))), 0.97 * red)
        # the belly behind the anal fin is dusky silver
        colour = mix(colour, (206, 196, 150), 0.8 * step(67, 70, d) * step(-2.0, -3.0, h))
    else:
        colour = mix(colour, (255, 196, 120), 0.55 * step(1.15, 0.45, np.hypot((d - 23.0) / 2.4, (h + 4.8) / 1.7)))
    # the golden line above the blotches
    width = np.interp(d, [20, 40, 84], [0.85, 0.80, 0.60])
    colour = mix(colour, GOLD[form], (0.85 if male else 0.95) * step(width + 0.3, width - 0.2, np.abs(h - line)) * step(19, 22, d) * step(84, 79, d))
    # the spot at the root of the tail fin
    spot = np.hypot((d - 83.6) / 1.9, (h - 0.3) / 2.3)
    colour = mix(colour, BLOTCH[form], 0.95 * step(1.10, 0.85, spot))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.04, 0.14, 0.30, 1.0], [0.88, 0.95, 1.0, 1.0, 1.0])[..., None]
    colour = colour * (1 - 0.30 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 4.8))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, form), colour)


HEAD = {"female": [(94, 88, 56), (106, 99, 64), (142, 132, 86), (204, 192, 138), (242, 236, 206), (255, 253, 244), (255, 255, 252)],
        "male": [(66, 58, 38), (74, 66, 42), (92, 84, 48), (120, 110, 56), (112, 104, 60), (54, 54, 46), (34, 36, 38)]}


def paint_head(h, d, k, ring, t, form):
    """Smooth: a dark crown, a golden gill cover with a dark bar before it, a pale chin or a black throat."""
    male = form == "male"
    crown = np.interp(d, [0, 4, 10, 21], [0.4, 2.2, 3.2, 3.8])      # height at which the dark top of the head ends
    wavy = 0.9 * (noise(d * 0.55, h * 0.6, 24) - 0.5) + ragged(0.7, 25)
    colour = ramp(h - crown + wavy, [-9.0, -6.0, -3.2, -1.4, 0.0, 1.4, 4.0], HEAD[form][::-1])
    colour = mix(colour, MOTTLE[form], 0.45 * step(0.55, 0.70, noise(d * 0.5, t * 14, 23)) * (h > crown))
    sides = step(0.93, 0.84, t)
    # the gill cover: a golden plate, behind a dark smudge that comes down from the nape
    plate = np.hypot((d - 18.0 - 0.25 * (h + 1.8)) / 2.3, (h + 1.8) / 3.3) + 0.35 * wavy
    smudge = np.hypot((d - 14.4 + 0.2 * h) / 1.7, (h - 0.4) / 3.3) + 0.35 * wavy
    colour = mix(colour, BLOTCH[form], (0.85 if male else 0.62) * step(1.10, 0.85, smudge) * sides)
    colour = mix(colour, (255, 226, 66) if male else (255, 230, 128), 0.92 * step(1.05, 0.88, plate) * sides)
    crease, _ = polyline_distance(d, h, [(14.9, -1.5), (14.4, -4.2), (11.6, -5.4)])
    colour = mix(colour, (40, 40, 34) if male else (166, 148, 96), 0.55 * step(0.60, 0.20, crease) * sides)
    # the dark mark at the upper corner of the gill opening; on the male a white one shines above it
    corner = np.hypot((d - 19.4) / 1.8, (h - 2.4) / 1.2)
    colour = mix(colour, (246, 255, 244) if male else BLOTCH[form], (1.0 if male else 0.65) * step(1.15, 0.80, corner))
    colour = mix(colour, (255, 246, 206), (0.90 if male else 0.55) * (ring > GILL_RING - 0.10) * (k < 4.4) * step(-0.6, -1.8, h))
    if male:    # the pale cheek below the eye
        colour = mix(colour, (240, 238, 206), 0.88 * step(1.05, 0.88, np.hypot((d - 9.0) / 3.7, (h + 3.6 - 0.12 * (d - 9.0)) / 1.15) + 0.3 * wavy) * sides)
        # breeding tubercles, tiny and white, on the crown
        for at, share in ((5.6, 0.10), (7.8, 0.20), (10.0, 0.09), (12.4, 0.19), (14.8, 0.08)):
            colour = mix(colour, (206, 202, 178), 0.75 * (np.maximum(np.abs(d - at) * DENSITY, np.abs(t - share) * 38) < 0.60))
    # The snout with its small mouth, a nostril before the eye.
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (70, 62, 46) if male else (92, 86, 60), 0.75 * step(5.0, 1.5, d) * (h > cleft))
    lip = (h < cleft + 0.95) & (d < 4.4)
    colour = mix(colour, LIPS if male else (206, 176, 146), (0.95 if male else 0.60) * lip)
    colour = mix(colour, (54, 34, 28), 0.80 * ((h < cleft + 0.52) & (d < 3.7)))
    return mix(colour, (40, 38, 28), 0.55 * ((np.abs(d - 4.9) < 0.42) & (np.abs(h - 2.6) < 0.24)))


def paint_jaw(attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    if form == "male":
        return mix(ramp(k, [0.0, 1.0, 1.4, 2.0], [LIPS, LIPS, (120, 40, 34), (44, 40, 40)]), (54, 34, 28), 0.5 * (k < 0.14))
    colour = ramp(k, [0.0, 1.0, 2.0], [(222, 198, 166), (246, 238, 220), (255, 253, 246)])
    colour = mix(colour, (120, 108, 82), 0.75 * step(1.6, 0.2, d))      # dusky, or the tip would look like a tooth
    return mix(colour, (54, 42, 34), 0.55 * (k < 0.16))


def paint_eye(attrs, form):
    """Large, a round pupil in a thin golden ring, the iris brassy below and dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.8, -0.1, 0.45, 0.85], [(250, 238, 176), (232, 214, 136), (168, 150, 88), (104, 94, 58)])
    colour = np.where((radius < 0.62)[..., None], (255, 230, 134), colour)
    colour = np.where((radius < 0.49)[..., None], (12, 13, 16), colour)
    rim = ramp(height, [-0.7, 0.0, 0.5], [(120, 112, 74), (84, 76, 48), (52, 48, 34)] if form == "male" else [(222, 212, 168), (138, 128, 86), (84, 78, 52)])
    colour = np.where((radius > 0.95)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.60), np.abs(b - 0.62)) < 0.32)[..., None], (246, 248, 246), colour)


# Clear fins cannot be drawn see-through, so they are pale, with an amber breath as on the living fish.
FIN = {"female": dict(base=(244, 218, 154), clear=(255, 246, 210), ray=(218, 196, 142), front=(186, 164, 108)),
       "male": dict(base=(232, 170, 84), clear=(246, 204, 124), ray=(192, 136, 66), front=(140, 100, 54))}


def rays(m, colour, ray, strength):
    """Rays as lines a shade darker than the membrane, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    return mix(colour, ray, strength * (near < 0.24) * step(0.95, 1.25, m.gap) * (m.along > 0.05))


def front_edge(m, colour, form, cell=0):
    side = m.across if cell == 0 else 1 - m.across
    return mix(colour, FIN[form]["front"], 0.70 * ((m.cell == cell) & (side * m.gap < 0.55)))


def membrane(m, form):
    tone = FIN[form]
    return ramp(m.along, [0.0, 0.35, 1.0], [tone["base"], tone["clear"], tone["clear"]])


def paint_dorsal(m, form):
    colour = front_edge(m, rays(m, membrane(m, form), FIN[form]["ray"], 0.60), form)
    return mix(colour, BLOTCH[form], 0.45 * step(0.22, 0.06, m.along))


def red_root(m, colour, form, light=1.0):
    """The spawning male's fins below are scarlet at their root, with a white spot in front."""
    if form != "male":
        return colour
    colour = mix(colour, np.array(RED) * light, 0.95 * step(0.42, 0.24, m.along))
    return mix(colour, np.array((255, 250, 236)) * light, 0.9 * (m.along > 0.24) * (m.along < 0.52) * (m.position < 0.30))


def paint_anal(m, form):
    return red_root(m, front_edge(m, rays(m, membrane(m, form), FIN[form]["ray"], 0.60), form), form)


def paint_caudal(m, form):
    tone = FIN[form]
    colour = mix(membrane(m, form), tone["ray"], 0.35 * step(0.82, 1.0, m.along))
    colour = rays(m, colour, tone["ray"], 0.34)
    colour = front_edge(m, front_edge(m, colour, form), form, m.count - 2)
    # the dark spot of the tail stalk runs out between the middle rays
    return mix(colour, BLOTCH[form], 0.75 * step(0.24, 0.10, m.along + 0.5 * np.abs(m.position - 0.5)))


def paint_paired(m, form):
    """They face upwards and get more light than the flank."""
    return red_root(m, front_edge(m, rays(m, 0.80 * membrane(m, form), 0.80 * np.array(FIN[form]["ray"]), 0.60), form), form, 0.85)


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}
PLAIN = {"female": {"mouth": (160, 104, 92), "gills": (140, 122, 84)}, "male": {"mouth": (150, 60, 50), "gills": (60, 48, 36)}}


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

    # Cruising at one and a half lengths a second: two quick beats a second with the rear half.
    swim = animkit.Clip(0.5, 24)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.6, 50), ("tail", 10.0, 105), ("caudal_fin", 13.5, 160)])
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
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.8 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
