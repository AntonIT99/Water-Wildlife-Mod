"""Ninespine stickleback (Pungitius pungitius): model, both textures and animations.

    python tools/species/ninespine_stickleback.py            writes the four asset files
    python tools/species/ninespine_stickleback.py --layout   writes textures that show the layout instead

A fish of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline, the fins and the spines are
measured from two living fish exactly from the side.

Slimmer than the three-spined stickleback, with a long and very thin tail stalk that is broader than deep, and
without bony plates on the flank. Nine short spines stand free along the back and lean to the left and the right
in turn, all on one bone; the last stands so close to the joint of the body that its bending does not show.

One model carries two textures: females and males outside the breeding season are olive brown with dark blotches
over a golden flank, the breeding male is blackish, darkest on throat and belly, with bluish white pelvic spines.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "ninespine_stickleback"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 128
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 5.0
SNOUT = 10.9            # height of the lower lip, which puts the tip of the anal fin at y = 0
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -0.75, 1.10),
    (0.6, 1.65, -1.3, 1.35),
    (2.0, 2.8, -2.6, 1.95),
    (4.0, 4.1, -3.7, 2.60),
    (7.0, 5.4, -4.6, 3.35),
    (10.0, 6.3, -5.2, 3.90),
    (15.0, 7.4, -6.0, 4.45),
    (20.0, 8.5, -6.5, 4.80),
    (25.0, 9.2, -6.7, 5.05),
    (31.0, 9.6, -6.8, 5.20),
    (38.0, 9.7, -6.8, 5.20),
    (45.0, 9.6, -6.6, 4.90),
    (52.0, 9.1, -6.3, 4.35),
    (57.0, 8.2, -5.8, 3.75),
    (62.0, 6.7, -5.1, 3.10),
    (67.0, 4.8, -4.1, 2.45),
    (72.0, 2.9, -3.0, 1.90),
    (77.0, 1.4, -1.9, 1.55),
    (81.0, 0.8, -1.45, 1.40),
    (86.5, 0.75, -1.45, 1.30),
    (89.5, 1.2, -1.9, 0.0),
])
MOUTH_CORNER = 4.0
JOINTS = (52.0, 77.0, 86.5)       # body | rear | tail | caudal fin; soft dorsal and anal fin stand on the long rear
AXIS = SNOUT - 0.35               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.42, 0.040), (0.76, 0.160), (0.96, 0.350), (1.00, 0.620), (0.64, 0.915)]
REAR_SHAPE = [(0.42, 0.045), (0.76, 0.170), (0.97, 0.360), (1.00, 0.590), (0.60, 0.890)]
TAIL_SHAPE = [(0.70, 0.130), (0.70, 0.130), (1.00, 0.500), (1.00, 0.500), (0.70, 0.880)]    # with the small keel of the tail stalk
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.32, 0.52, 0.52, 0.36, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. The small mouth points slightly upwards."""
    return SNOUT + 0.30 - np.asarray(d) * 1.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


UPPER_LIP = 0.6     # the upper lip begins this far behind the lower one
CHEEK_AT = 16.0
EYE = dict(d=10.0, y=SNOUT + 2.0, radius=2.65)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.50, 0.05), (0.86, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.01), (0.88, 0.07), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [15.4, 14.2], [(0.46, 0.025), (0.82, 0.100), (0.95, 0.42), (1.0, 0.68), (0.66, 0.92)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.015), (0.80, 0.10), (0.95, 0.4), (1.0, 0.66), (0.66, 0.91)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([21.0, 21.2, 22.0, 23.6, 24.4, 23.0, 20.4], [(0.42, 0.036), (0.78, 0.155), (0.98, 0.350), (1.03, 0.630), (0.68, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(89.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.3, -0.3, 0.1, 0.1, -0.6, -1.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(35.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (278, 2), "eye": (330, 2), "jaw": (330, 36), "mouth": (330, 56), "gills": (340, 56),
          "dorsal": (2, 72), "anal": (84, 72), "pectoral": (166, 72), "pelvic": (214, 72), "spine": (246, 72)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (55.6, 75.5)
ANAL_BASE = (56.4, 75.5)
# The free spines: where on the back they stand and their size. The first lean to the left, the second to the right.
SPINES = [(23.5, 0.94), (27.4, 1.0), (31.0, 0.96), (34.7, 1.03), (38.4, 0.98), (42.1, 0.94), (45.8, 0.90), (49.3, 0.84), (52.7, 0.98)]
SPINE_LEAN = 17


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def rays():
    ts = np.linspace(-1, 1, 13)
    # a small fan with a nearly straight rear edge and rounded corners
    far = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [99.2, 99.7, 100.0, 98.6, 95.6])
    high = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [0.0, 2.9, 5.4, 7.0, 7.1]) * np.sign(ts)
    fan = [(11.0, 5.4), (12.2, 3.6), (12.6, 1.2), (11.9, -1.4), (10.2, -3.6), (7.8, -4.8)]
    shares = np.linspace(0, 1, 5)
    return {
        # in a plane of its own, from its foot: a spine, and behind it a small membrane with a hollow edge
        "spine": [((2.2 * share, 0.0), tip) for share, tip in zip(shares, [(2.9, 4.6), (1.75, 1.8), (1.7, 0.9), (1.9, 0.45), (2.3, 0.25)])],
        "dorsal": standing(DORSAL_BASE, top, [(59.8, 12.8), (61.6, 13.4), (64.6, 12.4), (69.8, 9.0), (75.6, 4.7), (78.4, 2.7), (78.4, 1.7)], 11),
        "anal": standing(ANAL_BASE, bot, [(60.0, -9.3), (62.6, -10.3), (65.4, -9.8), (70.4, -7.1), (75.8, -4.1), (78.4, -2.8), (78.4, -2.0)], 11),
        "caudal": [((87.6, AXIS + 1.35 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)],
        # in the fin's own plane: p runs along the fin, q across it, the leading edge at +q
        "pectoral": [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.0, -2.0, 10), spread(fan, 10))],
        "pelvic": [((0.0, 0.7), (7.4, 0.3)), ((0.0, 0.1), (5.0, -0.4)), ((0.0, -0.7), (2.4, -1.3))],
    }


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y)."""
    lines, more = rays(), dict(pad=0.4, embed=1.5)
    return {
        "spine": Fin(lines["spine"], [0, 4], pad=0.35, embed=1.7),
        "dorsal": Fin(lines["dorsal"], [0, 2, 6, 10], **more),
        "anal": Fin(lines["anal"], [0, 2, 6, 10], **more),
        "caudal": Fin(lines["caudal"], [0, 3, 6, 9, 12], pad=0.3, embed=1.6),
        "pectoral": Fin(lines["pectoral"], [0, 4, 9], pad=0.4, embed=1.0),
        "pelvic": Fin(lines["pelvic"], [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.75, SNOUT - 0.4, z(28.6)])
PECTORAL_ALONG = unit([0.42, -0.08, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.27, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.2, SNOUT - 5.6, z(36.0)])
PELVIC_ALONG = unit([0.46, -0.42, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))


def add_spines(model, part):
    """All spines show the same texels. Each stands on the slope of the back and leans to its own side."""
    for number, (d, size) in enumerate(SPINES):
        side = -1 if number % 2 == 0 else 1
        along = unit([0, float(top(d + 2.8) - top(d)), 2.8])
        lean = np.radians(SPINE_LEAN)
        up = np.cos(lean) * np.cross(along, (1, 0, 0)) + np.sin(lean) * np.array([side, 0, 0])
        part.add_to(model.mesh("dorsal_fin_1"), (0, float(top(d)), float(z(d))), along * size, up * size, DENSITY, LAYOUT["spine"], "spine", outward=(-1, 0, 0), mirrored=number > 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(SPINES[0][0])), float(z(SPINES[0][0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CHEEK_RING and k in (2, 3):   # the flat side of the head: one face from point 2 to point 4
            if k == 3:
                continue
            corners = [(i, 2), (i + 1, 2), (i + 1, 4), (i, 4)]
            points, flat = [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners]
            attrs = [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners]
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
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own that ends in front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.35       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.1, float(z(3.0))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    add_spines(model, parts["spine"])
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    close_far_snout(model, loft, corner)
    return to_size(model), parts


def close_far_snout(model, loft, corner):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], float(z(EYE["d"]))])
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

    foot, dome = circle(EYE_RIM, -0.35), circle(0.80, 0.50)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so everything is painted much brighter than
# it shall look, the silver close to white.

SKIN = {
    "female": ([0.00, 0.10, 0.20, 0.30, 0.42, 0.56, 0.72, 0.86, 1.00],
               [(140, 118, 68), (148, 126, 74), (166, 144, 84), (196, 172, 98), (236, 208, 122), (252, 226, 136), (255, 234, 150), (255, 240, 176), (252, 242, 200)]),
    "male": ([0.00, 0.12, 0.26, 0.42, 0.56, 0.72, 1.00],
             [(92, 86, 62), (100, 94, 68), (104, 98, 74), (92, 88, 72), (74, 72, 66), (58, 58, 62), (50, 50, 58)]),
}
DARK = {"female": (74, 60, 34), "male": (38, 38, 40)}
# The irregular bars: where they cross the flank, half their breadth, the share of the girth at which they end.
BARS = [(20.6, 1.3, 0.40), (26.0, 1.5, 0.46), (30.8, 1.2, 0.52), (35.4, 1.5, 0.50), (40.0, 1.2, 0.54), (43.4, 1.0, 0.46), (47.4, 1.4, 0.50), (52.0, 1.3, 0.44),
        (56.2, 1.5, 0.46), (60.8, 1.2, 0.43), (64.8, 1.3, 0.46), (69.0, 1.1, 0.42), (73.0, 1.1, 0.46), (77.4, 0.9, 0.50), (81.4, 0.9, 0.50), (85.4, 0.8, 0.50)]


def bars(d, h, t, seed):
    """Ragged dark bars, broadest below the back, whose upper ends run together into blotches."""
    ragged = 3.4 * (noise(d * 0.40, h * 0.55, seed) - 0.5) + 1.8 * (noise(d * 1.1, h * 1.1, seed + 1) - 0.5)
    found = np.zeros(d.shape)
    for number, (at, half, low) in enumerate(BARS):
        chance = paintkit.cell_random(number, 0, seed)
        wide = half * np.interp(t, [0.0, 0.10, 0.26, low], [0.6, 0.9, 1.25, 0.7])
        bar = step(wide + 0.7, wide - 0.5, np.abs(d - at + 0.10 * (h - 6) + ragged)) * step(low + 0.06, low - 0.04, t + 0.05 * ragged)
        found = np.maximum(found, bar * (0.72 + 0.40 * chance))
    return found * step(0.02, 0.10, t) * step(0.16, 0.40, noise(d * 0.5, h * 0.5, seed + 5))


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    male = form == "male"
    colour = ramp(t, *SKIN[form]) * (1 + 0.09 * (noise(d * 0.9, t * 24, 3) - 0.5))[..., None]
    behind = step(46, 56, d) * step(84, 78, d)
    # along the hind part a shining stripe between two dark dotted ones
    colour = mix(colour, (120, 112, 80) if male else (255, 244, 186), (0.35 if male else 0.85) * behind * step(0.10, 0.06, np.abs(t - 0.56)))
    dotted = 0.55 + 0.45 * step(0.35, 0.65, noise(d * 1.1, 0 * d, 12))
    for at, strength in ((0.45, 0.55), (0.675, 0.50)):
        colour = mix(colour, DARK[form], strength * dotted * behind * step(0.050, 0.020, np.abs(t - at)))
    colour = mix(colour, DARK[form], np.interp(t, [0.0, 0.20, 0.50], [0.55, 0.84, 0.74]) * bars(d, h, t, 21))
    # fine dark freckles, dense on the back and thin above the belly
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    freckle = paintkit.cell_random(xs // 2, ys // 2, 8) > 0.76
    colour = mix(colour, DARK[form], 0.24 * freckle * step(0.76, 0.46, t))
    # the thin tail stalk: dusky, with a light keel along its side
    stalk = step(76, 81, d) * step(88, 86, d)
    colour = mix(colour, DARK[form], 0.34 * stalk)
    colour = mix(colour, (124, 118, 92) if male else (240, 218, 150), 0.60 * stalk * step(0.8, 0.3, np.abs(h + 0.35)))
    # the end of the tail stalk turns backwards and catches more light than the flank before it: a dusky root of the fin
    colour = mix(colour, DARK[form], 0.45 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.2, ring))

    if male:    # black from the breast to the anal fin
        frayed = 0.08 * (noise(d * 0.45, h * 0.45, 33) - 0.5)
        colour = mix(colour, (42, 42, 50), 0.70 * step(0.52, 0.66, t + frayed) * step(70, 54, d))
    else:       # the bright shoulder girdle, in front of the pectoral fin
        colour = mix(colour, (255, 248, 206), 0.65 * spot(d, h, (27.0, -1.2), (1.5, 4.2), -8, 0.35))
    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.24 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.12 * step(0.05, 0.02, t))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


CROWN = {"female": [(124, 104, 60), (130, 110, 64), (150, 130, 78), (202, 180, 114), (246, 224, 148), (255, 238, 176), (252, 244, 206)],
         "male": [(74, 70, 52), (80, 76, 56), (88, 84, 62), (80, 78, 64), (58, 57, 56), (42, 42, 46), (36, 36, 42)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth and naked: a dark crown, a shining cheek, a gill cover of large bony plates."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.28, 0.40, 0.52, 0.74, 1.0], CROWN[form])
    head = mix(head, ramp(t, *SKIN[form]), step(15, 21, d) * step(0.42, 0.26, t))      # the crown goes over into the back
    head = head * (1 + 0.09 * (noise(d * 0.8, t * 16, 3) - 0.5))[..., None]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    head = mix(head, DARK[form], 0.22 * (paintkit.cell_random(xs // 2, ys // 2, 8) > 0.78) * step(0.60, 0.40, t))
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, DARK[form] if male else (142, 120, 72), 0.55 * step(4.6, 2.2, d) * (h > mouth(d) - SNOUT))      # the dusky snout

    # Cheek, then the gill cover behind the edge of the preopercle, which runs down and forwards.
    heights, lengths = [-5.8, -4.8, -3.0, -0.6, 1.8, 4.2], [11.8, 13.8, 15.4, 16.2, 16.2, 15.8]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    plate = spot(d, h, (20.0, -0.4), (3.3, 4.0), 0, 0.30) * (d > np.interp(h, heights, lengths))
    head = mix(head, (96, 98, 72) if male else (255, 244, 196), (0.50 if male else 0.75) * plate * sides)
    head = mix(head, (98, 92, 62) if male else (236, 204, 120), 0.50 * sides * spot(d, h, (14.4, -1.0), (1.2, 3.0), 0, 0.5))
    head = mix(head, (24, 24, 28) if male else (124, 104, 60), 0.62 * sides * step(0.50, 0.20, crease))
    # dark blotches behind the eye and on top of the gill cover
    ragged = 1.0 * (noise(d * 0.7, h * 0.7, 41) - 0.5)
    head = mix(head, DARK[form], 0.60 * spot(d, h + ragged, (16.6, 4.4), (3.8, 1.0), 6, 0.5))
    head = mix(head, DARK[form], 0.38 * spot(d, h + ragged, (20.4, 1.7), (1.8, 0.9), -20, 0.5))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (112, 106, 82) if male else (255, 246, 206), 0.55 * (ring > GILL_RING - 0.22) * (k > 2.6) * (k < 5.6))
    head = mix(head, (22, 22, 26) if male else (112, 92, 54), 0.75 * (ring > GILL_RING - 0.09) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small mouth
    head = mix(head, (30, 28, 24) if male else (58, 48, 32), 0.8 * (np.hypot((d - 5.4) / 0.45, (h - 2.9) / 0.38) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (92, 86, 68) if male else (186, 162, 106), 0.75 * (d < 4.1) * (above > 0) * (above < 0.9))
    return mix(head, (22, 20, 22) if male else (70, 50, 36), 0.80 * (d < 4.3) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(86, 80, 66), (62, 60, 56), (46, 46, 50), (38, 38, 44)] if form == "male" else [(184, 160, 106), (196, 174, 118), (230, 214, 164), (248, 240, 208)]
    colour = ramp(k, [0.0, 0.4, 1.0, 2.0], tones)
    return mix(colour, (22, 20, 22) if form == "male" else (70, 50, 36), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil with a fine bright ring in an iris of gold, darker above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        iris = ramp(height, [-0.8, 0.0, 0.5, 0.9], [(178, 162, 104), (164, 144, 86), (128, 110, 64), (84, 74, 48)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(48, 47, 48), (54, 52, 48), (58, 54, 42)])
    else:
        iris = ramp(height, [-0.8, 0.0, 0.5, 0.9], [(250, 238, 186), (240, 216, 140), (204, 172, 96), (134, 110, 62)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(212, 192, 134), (150, 130, 78), (96, 80, 46)])
    iris = mix(iris, (255, 222, 130), 0.75 * (radius < 0.62))
    colour = np.where((radius < 0.90)[..., None], iris, socket)
    colour = np.where((radius < 0.50)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.45), np.abs(b - 0.50)) < 0.22)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a tone between water and flesh.
FIN = {"female": dict(base=(202, 182, 118), clear=(218, 208, 164), ray=(158, 136, 84), front=(140, 118, 72)),
       "male": dict(base=(92, 88, 72), clear=(134, 130, 112), ray=(74, 70, 60), front=(60, 58, 52))}


def membrane(tones, m, seed):
    """Every second ray is seen from where there is room for it, the others only further out."""
    colour = ramp(m.along, [0.0, 0.30, 1.0], [tones["base"], tones["clear"], tones["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    wide = np.where((m.cell + (m.across > 0.5)) % 2 == 0, 0.50, 0.95)
    return mix(colour, tones["ray"], 0.60 * (near < 0.24) * (m.gap > wide) * (m.along > 0.05))


def spine_bone(p, q):
    """The texels of a spine itself: an unbroken line, two texels thick at the foot."""
    away, along = paintkit.segment_distance(p, q, *rays()["spine"][0])
    return away < np.interp(along, [0.0, 0.5, 1.0], [0.42, 0.30, 0.23])


def paint_spine(form, m, p, q):
    """The bony spine, pale towards its point, before the clear little membrane."""
    bone = ramp(q / 4.6, [0.0, 0.5, 1.0], [(120, 100, 60), (180, 160, 108), (240, 226, 178)] if form == "female" else [(52, 50, 46), (92, 90, 82), (176, 178, 170)])
    skin = ramp(m.along, [0.0, 1.0], [FIN[form]["ray"], FIN[form]["base"]])
    return np.where(spine_bone(p, q)[..., None], bone, skin)


def paint_unpaired(form, m, p, q):
    return mix(membrane(FIN[form], m, 7), FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = mix(membrane(FIN[form], m, 13), DARK[form], 0.45 * step(0.18, 0.0, m.along))
    return mix(colour, FIN[form]["front"], 0.45 * step(0.90, 0.99, outer))


def paint_pectoral(form, m, p, q):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(FIN[form], m, 17) * 0.88
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


def paint_pelvic(form, m, p, q):
    """One strong spine with a scrap of membrane. On the black male it shines bluish white."""
    if form == "male":
        return ramp(p, [0.0, 2.0, 7.0], [(150, 184, 208), (196, 226, 244), (232, 246, 255)])
    return ramp(p, [0.0, 3.5, 7.0], [(168, 154, 112), (186, 174, 134), (216, 208, 176)])


FIN_PAINTERS = {"spine": paint_spine, "dorsal": paint_unpaired, "anal": paint_unpaired, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": {"mouth": (124, 76, 64), "gills": (120, 82, 58)}, "male": {"mouth": (96, 58, 52), "gills": (40, 34, 34)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, rays()[name])
        shown = place.inside & (place.along <= 1)
        thin = name in ("spine", "pelvic")
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > (0 if thin else 1)    # no texel stands out alone
        if name == "spine":     # so thin at its point that the outline alone would break it into dots
            shown = shown & (q < 1.9) & (p < 2.1) | spine_bone(p, q)
        colour[mask], alpha[mask] = painter(form, place, p, q)[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: held on the spot by the fast sculling pectorals alone; the stiff body hardly stirs.
    idle = animkit.Clip(2.4, 96)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 45), ("tail", 2.6, 95), ("caudal_fin", 5.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 22 * sine(phase, 10, l)), s * 12 * sine(phase, 10, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 1, l), 0, 0))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.track("dorsal_fin_1", "position", lambda phase: (0, (-0.35 + 0.35 * sine(phase, 1, 60)) * UNIT, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * sine(phase, 4)))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.5 * sine(phase, 4, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: both pectorals row together, with a quick stroke back and a
    # slow way forwards, and each stroke gives the stiff body a jerk. The tail only follows.
    swim = animkit.Clip(1.0, 60)
    animkit.yaw_wave(swim, [("body", 0.8, 0), ("rear", 2.0, 50), ("tail", 4.2, 100), ("caudal_fin", 7.5, 150)], cycles=2)

    def stroke(phase):
        """-1 with the fins spread forwards, 1 when they lie at the body; the stroke back takes a third of the time."""
        part = (4 * phase) % 1.0
        return -np.cos(np.pi * part / 0.34) if part < 0.34 else np.cos(np.pi * (part - 0.34) / 0.66)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-12 + 26 * stroke(phase)), s * 14 * sine(phase, 4, 60)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 8, 0))
    swim.track("root", "position", lambda phase: (0, 0, -0.9 * UNIT * sine(phase, 4, 70)))
    swim.hold("dorsal_fin_1", "position", (0, -0.8 * UNIT, 0))
    clips["swim"] = swim

    # Fleeing: now the tail drives, seven beats a second; spines laid down, paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.0, 50), ("tail", 15.0, 100), ("caudal_fin", 18.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (8, sign * 18, 0))
    # a long row of spines cannot turn about one end: laid down, they sink into the back
    dart.hold("dorsal_fin_1", "position", (0, -4.0 * UNIT, 0))
    dart.hold("dorsal_fin_2", "rotation", (-9, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 5.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
    simple, full = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the far bones hold {simple} faces in place of {full}")
    assert 2 * simple < full, "the version seen from afar needs fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
