"""Topmouth gudgeon, or stone moroko (Pseudorasbora parva): model, both textures and animations.

    python tools/species/topmouth_gudgeon.py            writes the four asset files
    python tools/species/topmouth_gudgeon.py --layout   writes textures that show the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower lip, `h` the height above it. The outline is measured
from a living female exactly from the side and checked against a flat specimen and a male.

The mouth is what the fish is named for: tiny, turned up, and with a lower lip that is the foremost
point of the animal. One model carries two textures. Females and young fish are silvery beige with a
dark band from the snout to the tail; large males are blackish violet above and silvery below, with a pale gill cover, dark fins
and white tubercles on the snout, and hardly show the band.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "topmouth_gudgeon"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 128
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a quarter of a millimetre of fish
EYE_DENSITY = 4.5
SNOUT = 25.4            # height of the lower lip, which puts the belly at y = 0.2
MIDDLE = SNOUT + 1.4    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -0.8, 1.25),
    (0.8, 1.9, -1.6, 1.70),
    (2.8, 2.55, -3.3, 2.50),
    (5.0, 3.2, -4.7, 3.25),
    (8.0, 4.15, -5.8, 4.05),
    (12.5, 5.75, -7.1, 4.90),
    (17.0, 7.55, -8.1, 5.35),
    (22.0, 9.8, -9.0, 5.75),
    (24.0, 10.55, -9.25, 5.85),
    (27.0, 11.3, -9.5, 5.90),
    (33.0, 12.2, -9.8, 5.90),
    (41.0, 12.5, -9.7, 5.55),
    (47.0, 11.2, -9.0, 5.00),
    (54.0, 9.4, -7.8, 4.30),
    (61.0, 8.5, -6.7, 3.50),
    (69.0, 7.4, -4.3, 2.70),
    (75.0, 6.6, -3.7, 2.00),
    (81.0, 6.2, -4.0, 1.25),
    (85.5, 6.3, -4.4, 0.0),
])
MOUTH_CORNER = 2.8
JOINTS = (41.0, 69.0, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT + 1.1                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.40, 0.030), (0.73, 0.130), (0.93, 0.310), (1.00, 0.650), (0.70, 0.925)]
REAR_SHAPE = [(0.40, 0.030), (0.72, 0.125), (0.92, 0.300), (1.00, 0.620), (0.66, 0.905)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.540), (1.00, 0.540), (0.78, 0.900)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.35, 0.60, 0.65, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the top of the snout and falls steeply."""
    return SNOUT + 0.75 - np.asarray(d) * 2.25 / MOUTH_CORNER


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


UPPER_LIP = 0.8     # the upper lip begins this far behind the lower one
CHEEK_AT = 12.5
EYE = dict(d=7.9, y=SNOUT - 0.15, radius=2.35)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.46, 0.06), (0.84, 0.30), (0.98, 0.65))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.44, 0.03), (0.84, 0.15), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [12.0, 11.0], [(0.44, 0.030), (0.86, 0.155), (0.95, 0.42), (1.0, 0.68), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.030), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([15.6, 15.8, 16.4, 17.4, 18.0, 17.0, 14.6], [(0.42, 0.030), (0.78, 0.140), (0.97, 0.350), (1.03, 0.640), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(85.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.3, -0.3, 0.1, 0.1, -0.6, -1.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(24.0, BODY_SHAPE),
        section(33.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (264, 2), "eye": (332, 2), "jaw": (332, 34), "mouth": (332, 50), "gills": (342, 50),
          "dorsal": (2, 86), "anal": (62, 86), "pelvic": (110, 86), "pectoral": (158, 86)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (41.4, 53.4)
ANAL_BASE = (60.4, 68.4)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """High, with a rounded tip and an upright, slightly bulging rear edge."""
    tips = spread([(51.6, 20.9), (53.4, 21.9), (55.6, 21.0), (57.2, 18.6), (57.8, 15.4), (57.7, 12.2), (57.2, 9.6)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    tips = spread([(66.4, -13.4), (68.6, -13.7), (70.8, -12.2), (72.2, -9.6), (72.8, -6.9), (72.6, -4.9)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked to about half its length, with two equal, bluntly pointed lobes."""
    rays = []
    share = [0, 0.2, 0.45, 0.7, 0.88, 1.0]
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, share, [93.6, 94.4, 96.4, 98.7, 100.0, 98.8])
        high = np.interp(s, share, [0, 2.5, 6.3, 10.2, 12.9, 13.9]) * np.sign(t)
        rays.append(((81.6, AXIS + 4.7 * t), (far, AXIS - 0.7 + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(12.2, 2.0), (12.9, 0.8), (12.3, -1.2), (10.2, -3.0), (8.0, -3.8)], 5)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 5), tips)]


def pelvic_rays():
    tips = spread([(10.4, 3.4), (11.6, 2.4), (11.5, 0.2), (10.2, -2.0), (8.0, -3.4)], 5)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 8], **more),
        "anal": Fin(anal_rays(), [0, 3, 6], **more),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.7, SNOUT - 5.6, z(18.6)])
PECTORAL_ALONG = unit([0.34, -0.16, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 9.2, z(41.2)])
PELVIC_ALONG = unit([0.26, -0.50, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(34))))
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
    chin = Loft([jaw_ring(0.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.0, float(z(2.2))), island="jaw", attrs=attrs, mirrored=side < 0)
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
# The game halves the light on a flank that faces east or west. So the silver of the female is painted
# close to white, and the dark violet of the male much brighter than it shall look.

# From the back to the belly: the scales themselves, and the net of their edges.
SKIN = {
    "female": (([0.00, 0.08, 0.17, 0.30, 0.44, 0.58, 0.80, 1.00],
                [(106, 110, 76), (122, 123, 84), (174, 170, 124), (234, 227, 184), (255, 247, 208), (255, 251, 218), (255, 252, 222), (255, 252, 230)]),
               ([0.00, 0.08, 0.17, 0.30, 0.44, 0.58, 0.80, 1.00],
                [(70, 73, 50), (78, 80, 54), (106, 104, 74), (148, 142, 106), (182, 172, 134), (210, 199, 160), (232, 221, 184), (246, 240, 212)])),
    "male": (([0.00, 0.08, 0.17, 0.30, 0.44, 0.58, 0.80, 1.00],
              [(42, 42, 50), (47, 48, 58), (68, 70, 92), (96, 99, 132), (126, 128, 158), (178, 178, 198), (222, 220, 228), (226, 222, 224)]),
             ([0.00, 0.08, 0.17, 0.30, 0.44, 0.58, 0.80, 1.00],
              [(26, 26, 34), (28, 28, 36), (32, 32, 42), (40, 40, 54), (54, 53, 70), (92, 90, 108), (148, 145, 158), (184, 180, 186)])),
}
SCALE, ROW = 8, 6       # length of a scale and distance of the rows of scales, in texels
# The dark band of the flank: distance from the snout, its middle and half its breadth.
BAND = ([18.0, 22.0, 30.0, 40.0, 50.0, 60.0, 72.0, 80.0, 84.5], [0.5, 1.2, 2.0, 2.4, 2.3, 1.9, 1.3, 0.9, 0.8], [0.8, 1.05, 1.35, 1.45, 1.35, 1.2, 1.05, 1.25, 1.9])
BAND_COLOUR = (62, 60, 66)


def scales():
    """The scale each texel belongs to: the texels to its rear edge, its distance 0..1 from the middle of the
    row, and the numbers of column and row. Scales are rounded behind, and every other row is shifted by half."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = np.abs(row - j)
        shift = 0.5 * (j % 2)
        reach = 1 - 0.85 * (v / 0.8) ** 1.7
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - xs / SCALE) * SCALE, v, i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best[1:]


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    male = form == "male"
    rim, v, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    plate, net = ramp(t, *SKIN[form][0]), ramp(t, *SKIN[form][1])
    plate = plate * (1 + (0.12 if male else 0.07) * (chance - 0.5))[..., None]
    # a glint in the middle of single scales, in loose groups
    glint = step(0.42, 0.75, noise(d * 0.18, t * 4, 8) + 0.3 * (chance - 0.5)) * (v < 0.42) * (rim > 1.6) * (rim < 4.4) * step(0.10, 0.25, t) * step(0.95, 0.7, t)
    plate = mix(plate, (196, 200, 252) if male else (255, 252, 232), (0.45 if male else 0.40) * glint)
    # The edge is one texel of the net and a weaker one before it: a calm mesh, not a row of dots.
    edge = np.where(rim <= 1.0, 1.0, np.where(rim <= 2.0, 0.42, 0.0))
    colour = mix(plate, net, edge * (0.90 if male else np.interp(t, [0.5, 0.75], [0.62, 0.40])))

    middle, half = np.interp(d, *BAND[:2]), np.interp(d, BAND[0], BAND[2])
    # speckled at its edges, where single dark cells stand apart
    ragged = 0.80 * (paintkit.cell_random(np.floor(d * DENSITY / 2), np.floor(h * DENSITY), 21) - 0.5)
    band = step(1.0, 0.55, np.abs(h - middle) / half + ragged) * step(17.0, 21.0, d) * step(85.2, 84.2, d)
    band *= np.interp(d, [18, 26, 40, 84], [0.78, 0.86, 0.94, 0.97])
    colour = mix(colour, (44, 42, 66) if male else BAND_COLOUR, band * (0.34 if male else 1.0))
    # the pale line that the band leaves free above it, the lateral line below it
    if not male:
        colour = mix(colour, (252, 240, 190), 0.45 * step(1.1, 0.4, np.abs(h - middle - half - 0.9)) * step(20, 26, d))

    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.26 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.2, ring) * (k > 3.0))[..., None]
    root = np.hypot((d - 19.6) / 1.6, (h + 5.8) / 1.7)
    colour = mix(colour, (92, 88, 112) if male else (238, 206, 150), 0.6 * step(1.1, 0.6, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


CROWN = {"female": [(98, 100, 70), (108, 108, 76), (144, 140, 104), (212, 204, 166), (246, 238, 206), (255, 250, 226), (255, 251, 232)],
         "male": [(48, 46, 58), (54, 52, 66), (74, 70, 94), (118, 113, 138), (164, 158, 182), (204, 198, 212), (212, 206, 214)]}
# Spawning tubercles of the male, below the eye and on the snout.
TUBERCLES = [(2.2, 1.3), (3.3, -0.2), (3.7, 1.7), (4.4, -1.6), (5.2, -3.1), (6.9, -3.7), (8.9, -3.9), (10.6, -3.2)]


def paint_head(form, d, h, k, ring, t):
    """Smooth and without scales: a dusky crown, a pale cheek and gill cover."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-6.4, -5.4, -3.8, -1.6, 1.0, 3.0], [8.6, 10.6, 11.9, 12.4, 12.4, 12.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.4) & (h > -7.2)
    plate = np.hypot((d - 15.0) / 2.6, (h + 2.4) / 3.6)
    head = mix(head, (232, 222, 244) if male else (255, 253, 240), (0.80 if male else 0.70) * behind * sides * step(1.15, 0.65, plate))
    head = mix(head, (80, 74, 100) if male else (176, 160, 116), 0.62 * sides * step(0.50, 0.20, crease))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (204, 194, 220) if male else (255, 246, 216), 0.6 * (ring > GILL_RING - 0.24) * (k > 2.6) * (k < 5.6))
    head = mix(head, (64, 60, 84) if male else (150, 134, 96), 0.75 * (ring > GILL_RING - 0.10) * (k > 1.8) * (k < 5.5))

    # The band runs on over the head: behind the eye, and before it to the lips.
    front = step(1.0, 0.45, np.abs(h - np.interp(d, [2.0, 6.0], [0.55, 0.15])) / 0.95) * (d < 6.5) * np.interp(d, [2.4, 3.4], [0.35, 1.0])
    rear = step(1.0, 0.40, np.abs(h - np.interp(d, [10.0, 17.5], [0.3, 0.7])) / np.interp(d, [10, 14, 17.5], [0.9, 1.3, 1.0])) * (d > 9.5)
    band = np.maximum(0.80 * front, 0.70 * rear)
    head = mix(head, (46, 44, 60) if male else (62, 58, 58), band * (0.45 if male else 1.0))
    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (30, 28, 36) if male else (66, 62, 44), 0.8 * (np.hypot((d - 4.5) / 0.42, (h - 1.75) / 0.34) < 1))
    cleft = mouth(d) - SNOUT
    above = h - cleft
    head = mix(head, (104, 96, 118) if male else (214, 200, 160), 0.80 * (d < 3.0) * (above > 0) * (above < 1.15))
    head = mix(head, (30, 26, 34) if male else (74, 62, 50), 0.85 * (d < 3.1) * (np.abs(above) < 0.24))
    if male:
        for at, height in TUBERCLES:    # one texel each, wherever its middle comes to lie
            head = mix(head, (250, 250, 252), 0.92 * (np.maximum(np.abs(d - at), np.abs(h - height)) < 0.52 / DENSITY))
    return head


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    lip, chin, throat = ((96, 88, 110), (140, 132, 156), (160, 152, 172)) if form == "male" else ((210, 196, 156), (246, 236, 206), (252, 248, 234))
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [lip, lip, chin, throat])
    return mix(colour, (30, 26, 34) if form == "male" else (74, 62, 50), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil, a thin bright ring around it, a silver iris that is golden and dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    male = form == "male"
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(248, 248, 240), (236, 230, 206), (214, 186, 116), (134, 114, 70)])
    if male:
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(228, 226, 236), (206, 200, 214), (148, 136, 146), (76, 68, 84)])
    iris = mix(iris, (255, 240, 178), 0.75 * (radius < 0.60))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(170, 160, 190), (120, 112, 142), (52, 48, 62)] if male else [(236, 224, 184), (180, 166, 120), (96, 90, 56)])
    colour = np.where((radius < 0.93)[..., None], iris, socket)
    colour = np.where((radius < 0.47)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.42), np.abs(b - 0.46)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = {"female": dict(base=(204, 196, 156), clear=(226, 222, 190), ray=(158, 150, 112), front=(140, 134, 100)),
       "male": dict(base=(74, 72, 94), clear=(104, 102, 126), ray=(44, 42, 58), front=(40, 38, 52))}


def membrane(form, m, seed):
    tone = FIN[form]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [tone["base"], tone["clear"], tone["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, tone["ray"], 0.52 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    colour = mix(colour, tone["ray"], 0.26 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))
    return colour


def paint_dorsal(form, m):
    """With a faint dark bar that crosses the rays obliquely."""
    colour = membrane(form, m, 7)
    bar = step(0.17, 0.07, np.abs(m.along - np.interp(m.position, [0, 1], [0.62, 0.34])))
    colour = mix(colour, (24, 22, 34) if form == "male" else (112, 104, 78), (0.50 if form == "male" else 0.36) * bar)
    return mix(colour, FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m):
    return mix(membrane(form, m, 11), FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m):
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(form, m, 13)
    if form == "male":
        colour = mix(colour, (128, 122, 138), 0.40)     # paler than the other fins
    return mix(colour, FIN[form]["front"], 0.55 * step(0.90, 0.99, outer))


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(form, m, seed) * 0.80
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m: paint_paired(form, m, 17), "pelvic": lambda form, m: paint_paired(form, m, 19)}
PLAIN = {"female": {"mouth": (150, 104, 92), "gills": (128, 104, 80)}, "male": {"mouth": (104, 76, 86), "gills": (52, 46, 64)}}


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
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(form, place)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, never quite still: the pectoral fins scull in turn, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.4, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 5.2, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 16 * sine(phase, 6, l)), s * 9 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: two beats a second, mostly of the rear half.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.6, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 155)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 5 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (10 + 2 * sine(phase, 1, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 18.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, 0))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 8, 0))
    dart.hold("dorsal_fin_2", "rotation", (-26, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
