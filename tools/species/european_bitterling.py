"""European bitterling (Rhodeus amarus): model, both textures and animations.

    python tools/species/european_bitterling.py            writes the four asset files
    python tools/species/european_bitterling.py --layout   writes textures that show the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `h` the height above it. The outline is the mean of two
fish photographed exactly from the side, one of them alive with its fins spread: the scales end at 84 %, the
body is 29 % deep and deepest before the dorsal fin, which begins at 42 %, and the anal fin follows at 51 %.

One model carries two textures. Females, young fish and males outside the breeding season are silvery, with a
narrow blue-green stripe on the rear half of the flank. The male in breeding dress is dark violet above and rosy red
below, with red in the anal and dorsal fin and in the eye, and two white patches of tubercles on the snout.
The long ovipositor of the breeding female is left out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "european_bitterling"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a fifth of a millimetre of fish
EYE_DENSITY = 4.5
SNOUT = 24.6            # height of the snout, which puts the tip of the anal fin just above the ground
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -1.7, 1.35),
    (1.0, 2.2, -2.2, 1.95),
    (3.0, 3.7, -3.3, 2.90),
    (5.0, 5.0, -4.4, 3.55),
    (8.0, 6.3, -6.0, 4.30),
    (13.0, 8.7, -8.4, 5.05),
    (17.0, 10.8, -9.9, 5.40),
    (20.0, 12.0, -11.0, 5.60),
    (25.0, 13.5, -12.7, 5.85),
    (29.0, 14.5, -13.6, 5.95),
    (35.0, 15.3, -14.0, 5.95),
    (41.0, 15.6, -13.4, 5.70),
    (46.0, 14.6, -12.8, 5.30),
    (51.0, 13.0, -11.7, 4.75),
    (55.0, 11.2, -10.1, 4.25),
    (60.0, 9.0, -7.8, 3.60),
    (65.0, 7.2, -5.8, 2.95),
    (69.0, 6.1, -4.8, 2.50),
    (75.0, 5.2, -4.2, 1.95),
    (81.0, 5.0, -4.1, 1.35),
    (85.5, 5.1, -4.2, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (41.0, 69.0, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT + 0.45               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.40, 0.035), (0.71, 0.140), (0.91, 0.330), (1.00, 0.630), (0.72, 0.920)]
REAR_SHAPE = [(0.40, 0.035), (0.70, 0.140), (0.90, 0.320), (1.00, 0.610), (0.68, 0.905)]
TAIL_SHAPE = [(0.80, 0.150), (0.80, 0.150), (1.00, 0.520), (1.00, 0.520), (0.76, 0.880)]    # four facets are enough at the tail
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
    """Height of the line where the jaws meet. Small, a little below the tip of the snout, and falling."""
    return SNOUT - 0.55 - np.asarray(d) * 1.35 / MOUTH_CORNER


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


UPPER_LIP = 0.0     # the snout is the foremost point
LOWER_LIP = 0.7     # and the lower lip begins this far behind it
CHEEK_AT = 13.0
EYE = dict(d=8.1, y=SNOUT + 0.75, radius=3.05)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.46, 0.06), (0.84, 0.30), (0.98, 0.65))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.44, 0.03), (0.84, 0.15), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [12.4, 11.2], [(0.44, 0.035), (0.84, 0.150), (0.95, 0.42), (1.0, 0.66), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.030), (0.86, 0.10), (0.95, 0.4), (1.0, 0.68), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([16.0, 16.4, 17.4, 18.9, 19.4, 17.8, 15.0], [(0.42, 0.035), (0.76, 0.145), (0.96, 0.340), (1.03, 0.640), (0.73, 0.915)])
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
        section(29.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(51.0, REAR_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (264, 2), "eye": (334, 2), "jaw": (334, 42), "mouth": (334, 64), "gills": (344, 64),
          "dorsal": (2, 122), "anal": (98, 122), "pelvic": (176, 122), "pectoral": (226, 122)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (42.0, 59.2)
ANAL_BASE = (51.2, 66.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Long and high, highest in front, with a gently rounded edge."""
    tips = spread([(48.8, 23.4), (50.8, 24.9), (53.6, 24.0), (58.4, 20.6), (62.8, 16.1), (66.0, 11.3), (66.3, 9.4)], 11)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 11), tips)]


def anal_rays():
    """The mirror image of the dorsal fin, a little shorter and set a little further back."""
    tips = spread([(57.2, -18.7), (59.0, -20.0), (61.4, -18.2), (65.0, -14.2), (68.2, -10.2), (69.9, -7.2), (69.8, -6.2)], 10)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 10), tips)]


def caudal_rays():
    """Forked to about half its length, with two equal, bluntly pointed lobes."""
    rays = []
    share = [0, 0.2, 0.45, 0.7, 0.88, 1.0]
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, share, [91.6, 93.6, 96.8, 99.2, 100.0, 97.4])
        high = np.interp(s, share, [0, 2.6, 6.3, 9.6, 11.3, 11.7]) * np.sign(t)
        rays.append(((81.6, AXIS + 4.1 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(11.6, 1.9), (12.3, 0.7), (11.7, -1.2), (9.8, -2.9), (7.6, -3.7)], 5)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 5), tips)]


def pelvic_rays():
    tips = spread([(9.8, 3.0), (10.8, 2.1), (10.7, 0.1), (9.4, -1.9), (7.4, -3.1)], 5)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.2, -1.2, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 6, 10], **more),
        "anal": Fin(anal_rays(), [0, 4, 9], **more),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.6, SNOUT - 5.9, z(19.8)])
PECTORAL_ALONG = unit([0.34, -0.16, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.7, SNOUT - 12.6, z(39.4)])
PELVIC_ALONG = unit([0.26, -0.50, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(32))))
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
        # little slope at the broad joint, or the sleeve would catch the light and show as a bright line
        inner = (ring - centre) * (0.85 if index == FIRST_REAR else 0.72, 0.94, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own that ends just behind the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(LOWER_LIP), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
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
# close to white, and the violet and red of the male much brighter than they shall look.

# From the back to the belly: the scales themselves, and the net of their edges.
GIRTH = [0.00, 0.08, 0.17, 0.30, 0.44, 0.58, 0.80, 1.00]
SKIN = {
    "female": ([(100, 98, 76), (114, 111, 88), (150, 146, 138), (218, 212, 246), (240, 246, 255), (252, 255, 255), (255, 254, 252), (255, 250, 244)],
               [(62, 60, 44), (68, 65, 48), (80, 75, 66), (126, 118, 132), (184, 184, 194), (214, 216, 222), (228, 225, 222), (244, 236, 226)]),
    "male": ([(58, 54, 72), (70, 66, 92), (100, 96, 148), (160, 140, 220), (222, 164, 228), (255, 164, 196), (255, 138, 140), (255, 122, 108)],
             [(26, 24, 34), (30, 28, 40), (40, 36, 60), (70, 58, 104), (140, 96, 156), (208, 116, 150), (234, 104, 110), (238, 100, 92)]),
}
SCALE, ROW = 6, 7       # length of a scale and distance of the rows of scales, in texels
# The stripe of the flank: distance from the snout, its middle and half its breadth.
STRIPE = ([44.0, 50.0, 56.0, 62.0, 70.0, 78.0, 83.0], [3.7, 3.2, 2.5, 1.8, 1.2, 0.8, 0.7], [0.45, 0.65, 0.90, 1.10, 1.10, 1.00, 0.80])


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
    # On the thin tail the back takes a greater share of the girth.
    share = np.clip(t - np.interp(d, [58, 76], [0.0, 0.05]), 0, 1)
    plate, net = ramp(share, GIRTH, SKIN[form][0]), ramp(share, GIRTH, SKIN[form][1])
    if male:
        # The red is strongest on the breast; it fades below the tail and glows again at its end.
        rose = step(0.50, 0.72, t) * np.interp(d, [18, 36, 50, 62, 72, 80, 85], [0.0, 0.0, 0.35, 0.60, 0.40, 0.0, 0.0])
        plate, net = mix(plate, (250, 178, 222), rose), mix(net, (196, 122, 170), rose)
        end = step(74, 82, d) * step(0.22, 0.45, t)
        plate, net = mix(plate, (236, 104, 104), 0.7 * end), mix(net, (170, 66, 72), 0.7 * end)
    plate = plate * (1 + (0.10 if male else 0.06) * (chance - 0.5))[..., None]
    # a glint in the middle of single scales, in loose groups: blue on the male, lilac on the female
    glint = step(0.38, 0.72, noise(d * 0.16, t * 4, 8) + 0.3 * (chance - 0.5)) * (v < 0.45) * (rim > 1.6) * (rim < 4.4) * step(0.12, 0.22, t) * step(0.62, 0.40, t)
    plate = mix(plate, (128, 164, 255) if male else (208, 206, 255), (0.62 if male else 0.50) * glint)
    if not male:    # mother of pearl: loose fields of a warm and a cool gleam keep the silver from being plain grey
        pearl = noise(d * 0.11 + 3, t * 3.2, 31) * step(0.25, 0.42, t) * step(0.98, 0.85, t)
        plate = mix(plate, (255, 240, 208), 0.45 * step(0.50, 0.72, pearl))
        plate = mix(plate, (206, 232, 255), 0.55 * step(0.42, 0.22, pearl) * step(0.25, 0.42, t) * step(0.92, 0.72, t))
    # The edge is one texel of the net and a weaker one before it: a calm mesh, not a row of dots.
    edge = np.where(rim <= 1.0, 1.0, np.where(rim <= 2.0, 0.40, 0.0))
    colour = mix(plate, net, edge * np.interp(t, [0.35, 0.6], [0.80, 0.55]))
    if not male:    # the tail stalk is a little darker and warmer than the flank
        colour = mix(colour, (196, 186, 158), 0.45 * step(72, 84, d) * step(0.2, 0.4, t))

    middle, half = np.interp(d, *STRIPE[:2]), np.interp(d, STRIPE[0], STRIPE[2]) * (1.15 if male else 1.0)
    off = np.abs(h - middle) / half
    stripe = step(1.25, 0.85, off) * step(43, 54, d) * step(82.5, 78.5, d)
    # a dusky border sets it off from the silver
    colour = mix(colour, (72, 52, 112) if male else (150, 154, 160), 0.45 * step(2.0, 1.3, off) * step(48, 58, d) * step(82, 78, d))
    colour = mix(colour, (52, 236, 226) if male else (40, 226, 206), stripe)
    colour = mix(colour, (170, 255, 246), 0.40 * stripe * (rim > 1.5) * (off < 0.6))

    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.09 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.1, ring) * (k > 1.9))[..., None]
    root = np.hypot((d - 20.8) / 1.5, (h + 6.0) / 1.6)
    colour = mix(colour, (176, 78, 84) if male else (236, 214, 176), 0.6 * step(1.1, 0.6, root))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


CROWN = {"female": [(92, 87, 68), (100, 94, 76), (116, 110, 96), (206, 202, 198), (246, 244, 240), (255, 253, 248), (255, 251, 242)],
         "male": [(56, 52, 72), (62, 58, 82), (78, 72, 106), (104, 94, 134), (134, 112, 148), (200, 122, 136), (244, 118, 108)]}
# The two patches of white tubercles of the male: on the upper lip, and between nostril and eye. Middle and size.
TUBERCLES = [(1.4, 0.9, 1.05, 0.85), (4.4, 3.4, 0.85, 0.70)]


def paint_head(form, d, h, k, ring, t):
    """Smooth and without scales: a dusky crown and snout, a silver cheek and gill cover."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place
    head = mix(head, (70, 64, 88) if male else (132, 124, 104), 0.75 * step(5.0, 2.2, d) * step(-3.2, -1.2, h))

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-7.6, -6.4, -4.4, -2.0, 1.0, 3.6], [9.6, 11.6, 12.9, 13.4, 13.4, 13.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.0) & (h > -8.6)
    plate = np.hypot((d - 16.2) / 2.9, (h + 1.6) / 4.6)
    head = mix(head, (168, 142, 190) if male else (255, 255, 252), 0.75 * behind * sides * step(1.15, 0.65, plate))
    head = mix(head, (56, 48, 74) if male else (166, 160, 148), 0.62 * sides * step(0.50, 0.20, crease))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (176, 146, 184) if male else (255, 250, 236), 0.5 * (ring > GILL_RING - 0.24) * (k > 2.6) * (k < 5.6))
    head = mix(head, (44, 38, 58) if male else (142, 134, 122), 0.75 * (ring > GILL_RING - 0.10) * (k > 1.8) * (k < 5.5))

    # a nostril, and the lips around the small mouth
    head = mix(head, (26, 24, 34) if male else (62, 58, 46), 0.8 * (np.hypot((d - 3.5) / 0.42, (h - 2.2) / 0.36) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (92, 82, 108) if male else (176, 164, 142), 0.70 * (d < 3.1) * (above > 0) * (above < 0.9))
    head = mix(head, (30, 24, 34) if male else (74, 62, 54), 0.85 * (d < 3.2) * (np.abs(above) < 0.24))
    if male:
        for at, height, long, high in TUBERCLES:
            head = mix(head, (240, 238, 246), 0.92 * (np.hypot((d - at) / long, (h - height) / high) < 1))
    return head


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    lip, chin, throat = ((90, 80, 104), (128, 98, 126), (196, 104, 110)) if form == "male" else ((150, 140, 122), (224, 218, 206), (252, 248, 240))
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [lip, lip, chin, throat])
    return mix(colour, (30, 24, 34) if form == "male" else (74, 62, 54), 0.6 * (k < 0.16) * (d > LOWER_LIP + 0.3))


def paint_eye(form, attrs):
    """Large round pupil, a thin bright ring around it, a silver iris that is orange above; red on the male."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    male = form == "male"
    iris = ramp(height, [-0.8, 0.0, 0.40, 0.80], [(252, 252, 250), (244, 240, 230), (238, 188, 130), (206, 132, 84)])
    if male:
        iris = ramp(height, [-0.8, -0.2, 0.25, 0.80], [(255, 214, 190), (255, 150, 112), (255, 66, 44), (236, 40, 34)])
    iris = mix(iris, (255, 232, 170) if male else (255, 250, 226), 0.75 * (radius < 0.58))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(120, 104, 142), (88, 80, 112), (50, 46, 66)] if male else [(214, 210, 200), (166, 160, 146), (88, 84, 64)])
    colour = np.where((radius < 0.93)[..., None], iris, socket)
    colour = np.where((radius < 0.45)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.52), np.abs(b - 0.58)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = {"female": dict(base=(212, 204, 166), clear=(230, 226, 200), ray=(164, 156, 124), front=(150, 142, 112)),
       "male": dict(base=(92, 82, 104), clear=(110, 100, 122), ray=(50, 44, 62), front=(46, 40, 56))}


def membrane(form, m, seed, tone=None):
    tone = tone or FIN[form]
    colour = ramp(m.along, [0.0, 0.35, 1.0], [tone["base"], tone["clear"], tone["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, tone["ray"], 0.52 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, tone["ray"], 0.26 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))


def paint_dorsal(form, m):
    """The female's has a dark blotch on each membrane, which make an oblique band. The male's is blackish, with
    red along the front half of its edge."""
    colour = membrane(form, m, 7)
    if form == "male":
        red = step(0.62, 0.80, m.along + 0.10 * np.sin(m.position * 9)) * step(0.62, 0.40, m.position)
        colour = mix(colour, (255, 70, 58), 0.95 * red)
        return mix(colour, FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55) * (m.along < 0.8))
    blotch = step(0.24, 0.14, np.abs(m.along - np.interp(m.position, [0, 1], [0.62, 0.40]))) * (np.abs(m.across - 0.5) < 0.34)
    colour = mix(colour, (96, 92, 82), 0.70 * blotch * step(0.95, 0.75, m.position))
    return mix(colour, FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m):
    if form == "male":
        colour = membrane(form, m, 11, dict(base=(240, 84, 78), clear=(255, 70, 56), ray=(178, 34, 38)))
        return mix(colour, (40, 30, 42), 0.92 * step(0.84, 0.90, m.along))
    colour = mix(membrane(form, m, 11), (140, 134, 116), 0.45 * step(0.80, 0.92, m.along))
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m):
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(form, m, 13)
    if form == "male":
        colour = mix(colour, (168, 118, 106), 0.45)     # paler than the dorsal fin, with a reddish root
        colour = mix(colour, (232, 100, 92), 0.75 * step(0.42, 0.05, m.along))
    return mix(colour, FIN[form]["front"], 0.55 * step(0.90, 0.99, outer))


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(form, m, seed) * 0.84
    if form == "male":
        colour = mix(colour, (170, 74, 74), 0.35)
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m: paint_paired(form, m, 17), "pelvic": lambda form, m: paint_paired(form, m, 19)}
PLAIN = {"female": {"mouth": (150, 104, 96), "gills": (128, 104, 92)}, "male": {"mouth": (110, 72, 82), "gills": (62, 44, 60)}}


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
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.2 lengths a second with quick, small beats, mostly of the rear half.
    swim = animkit.Clip(0.4, 20)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 3.6, 50), ("tail", 6.6, 105), ("caudal_fin", 9.5, 155)])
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
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (16, 0, 0))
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
