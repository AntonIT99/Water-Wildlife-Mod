"""Chubbyhead barb (Enteromius anoplus): model, both textures and animations.

    python tools/species/chubbyhead_barb.py            writes the four asset files
    python tools/species/chubbyhead_barb.py --layout   writes textures that show the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `h` the height above it. Outline, eye, stripe and fins are the mean
of six fish photographed exactly from the side.

A spindle with a short, thick, blunt head, the back highest where the short dorsal fin begins, and a long tail
stalk. One model carries two textures: females, young and all fish outside the breeding season are silvery below an
olive back; the breeding male is golden yellow all over. Both have the dusky stripe that ends in a small spot at the
foot of the yellow tail fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "chubbyhead_barb"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent, so a texel is a fifth of a millimetre of fish
EYE_DENSITY = 5.0
SNOUT = 11.5            # height of the snout, which puts the belly at y = 0.03
MIDDLE = SNOUT + 0.8    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.9, -2.0, 1.90),
    (1.1, 2.55, -2.4, 2.45),
    (3.0, 3.80, -3.4, 3.35),
    (7.4, 5.80, -5.1, 4.65),
    (12.3, 7.65, -6.5, 5.50),
    (18.0, 9.25, -7.6, 5.90),
    (28.0, 10.60, -8.9, 6.15),
    (39.5, 10.75, -8.9, 5.75),
    (52.0, 7.75, -6.8, 4.45),
    (59.5, 6.25, -4.9, 3.45),
    (67.0, 5.20, -4.2, 2.65),
    (78.5, 4.75, -4.4, 1.50),
    (82.6, 4.75, -4.45, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (52.0, 67.0, 78.5)       # body | rear | tail | caudal fin; the dorsal fin stands on the body
AXIS = SNOUT + 0.15               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.42, 0.035), (0.77, 0.155), (0.97, 0.365), (1.00, 0.650), (0.80, 0.880)]
REAR_SHAPE = [(0.42, 0.035), (0.76, 0.150), (0.96, 0.350), (1.00, 0.630), (0.78, 0.875)]
TAIL_SHAPE = [(0.80, 0.130), (0.80, 0.130), (1.00, 0.500), (1.00, 0.500), (0.76, 0.890)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.35, 0.60, 0.60, 0.40, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low at the end of the snout, falling a little."""
    return SNOUT - 1.0 - np.asarray(d) * 1.1 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.8):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


CHEEK_AT = 12.3
CHIN_TIP = 0.7      # the lower jaw ends this far behind the snout
EYE = dict(d=7.5, h=0.75, radius=2.75)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(0.0), mouth(0.0), top(1.1)
    tip = rounded([(0, t, z(0)), *((fx * w, t - fy * (t - m), z(0)) for fx, fy in ((0.50, 0.05), (0.88, 0.26), (1.0, 0.62))),
                   (w, m, z(0)), (0.5 * w, m, z(0)), (0, m, z(0))], 0.0)
    tip[:4, 2] += (0.9, 0.7, 0.10, -0.1)     # blunt: the snout is upright down to the lip
    tip[4:, 2] += 0.25
    tip[:, 2] += z(0) - tip[:, 2].min()     # its foremost point is where the length begins
    corner = section(MOUTH_CORNER, [(0.48, 0.03), (0.87, 0.16), (0.96, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [11.9, 11.0], [(0.45, 0.030), (0.84, 0.160), (0.95, 0.42), (1.0, 0.66), (0.78, 0.885)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.030), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.76, 0.88)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
        eye[k, 0] += 0.25       # full cheeks
    gill = section([16.6, 17.2, 18.6, 19.9, 20.2, 18.6, 15.6], [(0.43, 0.035), (0.79, 0.155), (0.99, 0.365), (1.03, 0.650), (0.80, 0.885)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(82.6, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp, rounded edge on the fin
    end[:, 2] += (-1.7, -0.9, -0.9, 0.0, 0.0, -0.9, -1.7)
    joint = section(JOINTS[0], REAR_SHAPE)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(28.0, BODY_SHAPE),
        section(39.5, BODY_SHAPE),
        joint,
        joint,          # twice, because the skin of the hind body lies elsewhere on the texture
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, LAST_BODY, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 9, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "hind": (2, 108), "caudal": (138, 108), "eye": (222, 2), "jaw": (222, 38), "mouth": (222, 62), "gills": (232, 62),
          "barbel": (242, 62), "dorsal": (2, 190), "anal": (74, 190), "pectoral": (74, 226), "pelvic": (142, 216)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the barbels

DORSAL_BASE = (39.8, 48.6)
ANAL_BASE = (54.4, 61.6)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Short and fairly high, with a rounded tip and a rear edge that falls steeply."""
    tips = spread([(48.0, 20.3), (49.6, 21.2), (51.6, 20.1), (53.2, 17.2), (54.2, 13.6), (54.3, 10.2)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    tips = spread([(62.2, -11.0), (63.8, -11.6), (65.9, -10.5), (67.0, -8.0), (66.9, -5.6)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked to half its length, with two equal, rounded lobes."""
    rays = []
    share = [0, 0.15, 0.35, 0.55, 0.73, 0.88, 1.0]
    for t in np.linspace(-1, 1, 19):
        s = abs(t)
        far = np.interp(s, share, [90.4, 91.8, 95.9, 98.7, 100.0, 99.6, 96.6])
        high = np.interp(s, share, [0, 1.9, 4.6, 7.2, 9.5, 11.3, 11.9]) * np.sign(t)
        rays.append(((79.2, AXIS + 4.5 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(12.4, 2.6), (13.2, 1.2), (12.9, -0.8), (11.0, -2.8), (8.2, -3.6)], 7)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


def pelvic_rays():
    """A small fan, rounded all the way."""
    tips = spread([(10.0, 3.6), (11.3, 2.4), (11.6, 0.2), (10.4, -2.4), (7.8, -3.9)], 7)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.2, -1.2, 7), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.35, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 8], **more),
        "anal": Fin(anal_rays(), [0, 3, 6], **more),
        "caudal": Fin(caudal_rays(), [0, 5, 9, 13, 18], pad=0.35, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 3, 6], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.1, SNOUT - 4.7, z(20.8)])
PECTORAL_ALONG = unit([0.38, -0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 8.3, z(40.6)])
PELVIC_ALONG = unit([0.30, -0.30, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(36))))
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
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    # Front and hind body lie apart on the texture. Whole texels, so that the scales run on over the seam.
    for name, chosen in (("skin", loft.flat[:FIRST_REAR]), ("hind", loft.flat[FIRST_REAR:])):
        shift = np.round(np.array(LAYOUT[name]) - np.concatenate(chosen).min(axis=0))
        for flat in chosen:
            flat += shift
    corner = np.zeros(2)

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i == LAST_BODY:
            continue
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
            mesh.add(points, flat, inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout, down to the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")
    # One short barbel at each corner of the mouth, two millimetres long in life.
    for side in (1, -1):
        root = hinge[4] + (-0.15, 0.15, -0.35)
        body.add([p * (side, 1, 1) for p in (root, root + (0.0, -0.40, 0.75), root + (0.70, -1.80, 1.70))], patch("barbel")[:3], outward=(side, 0, 0), island="barbel")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.2)
        ahead = np.array([4.0, 0]) if index == FIRST_REAR else np.array([-4.0, 0])
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] + ahead, flat[k], flat[k + 1], flat[k + 1] + ahead], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own that ends a little behind the snout.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(CHIN_TIP, 0.94), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.2, float(z(2.4))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, LAST_BODY), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    close_far_snout(model, loft)
    return to_size(model), parts


def close_far_snout(model, loft):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + (1, 0), loft.flat[0][2] + (1, 0), lip_uv, lip_uv]),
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
    spot = np.array([0.0, SNOUT + EYE["h"], float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0] + 0.2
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

    foot, dome = circle(EYE_RIM, -0.32), circle(0.80, 0.36)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so silver and gold are painted lighter than they look.

# From the back to the belly: the scales themselves, the net of their edges, and the glint on each.
GIRTH = [0.00, 0.10, 0.20, 0.30, 0.42, 0.56, 0.72, 0.88, 1.00]
PLATE = {
    "female": [(84, 86, 56), (98, 100, 66), (130, 132, 92), (182, 182, 148), (232, 231, 212), (248, 247, 238), (254, 253, 248), (255, 254, 250), (255, 254, 250)],
    "male": [(78, 72, 28), (92, 84, 30), (126, 112, 38), (178, 152, 50), (242, 204, 66), (255, 222, 58), (255, 222, 56), (255, 222, 64), (255, 226, 90)],
}
NET = {
    "female": [(56, 56, 34), (62, 62, 36), (74, 74, 44), (96, 94, 64), (134, 132, 102), (172, 170, 144), (206, 203, 182), (234, 230, 214), (244, 240, 228)],
    "male": [(50, 46, 18), (54, 50, 18), (68, 60, 20), (104, 86, 24), (174, 138, 34), (222, 176, 42), (238, 190, 46), (246, 200, 60), (248, 208, 84)],
}
GLINT = {
    "female": [(140, 142, 92), (172, 174, 120), (216, 216, 168), (240, 238, 206), (255, 254, 236), (255, 255, 250), (255, 255, 252), (255, 255, 252), (255, 255, 252)],
    "male": [(134, 126, 50), (176, 164, 62), (228, 206, 92), (252, 228, 112), (255, 240, 136), (255, 242, 140), (255, 240, 136), (255, 240, 146), (255, 240, 160)],
}
SCALE = 7               # length of a scale in texels: some 34 lie between gill cover and tail fin
ROW = ([20, 30, 40, 52, 66, 80], [1.95, 2.10, 2.10, 1.80, 1.50, 1.45])     # distance of the rows
# The dusky stripe of the flank: its middle and half its breadth.
STRIPE = ([18.0, 24.0, 32.0, 40.0, 50.0, 60.0, 70.0, 79.0], [2.3, 2.6, 2.7, 2.5, 1.9, 1.2, 0.5, 0.1], [1.0, 1.35, 1.55, 1.55, 1.40, 1.20, 1.05, 1.0])
SPOT = dict(d=79.3, h=0.1, long=1.25, high=1.35)


def scales(d, ring, t):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `v` its distance from the middle of the
    row, and the numbers of column and row. The rows follow the stripe, so that they bend and narrow with the body."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        level = SNOUT + np.interp(points[:, 2] + 50, *STRIPE[:2])
        at_line.append(np.interp(0.0, (points[:, 1] - level)[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    row = (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)
    x = d * DENSITY / SCALE
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = np.abs(row - j)
        shift = 0.5 * (j % 2)
        reach = 1 - 0.55 * (v / 0.8) ** 1.8
        i = np.ceil(x - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - x) * SCALE, v, i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best[1:]


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    male = form == "male"
    rim, v, i, j = scales(d, ring, t)
    chance = paintkit.cell_random(i, j + 40, 5)
    plate, net, glint = (ramp(t, GIRTH, table[form]) for table in (PLATE, NET, GLINT))
    u = 1 - rim / SCALE
    flank = step(0.20, 0.32, t)
    if not male:    # a breath of gold over back and hind body
        plate = mix(plate, (246, 230, 172), flank * step(0.95, 0.55, t) * np.interp(d, [40, 60, 80], [0.05, 0.25, 0.45]))
        glint = mix(glint, (206, 214, 255), 0.6 * step(0.24, 0.34, t) * (paintkit.cell_random(i, j + 40, 9) > 0.62))      # some scales shine bluish
    colour = plate * (1 + 0.08 * (chance - 0.5))[..., None]
    # Each scale: shaded where it comes out from under its neighbours, a glint before its dark rear edge.
    colour = mix(colour, net, np.interp(t, [0.05, 0.35, 0.65, 1.0], [0.50, 0.40, 0.22, 0.06]) * step(0.45, 0.08, u) * step(0.65, 0.25, v))
    shine = step(0.38, 0.55, u) * step(0.96, 0.82, u) * step(0.50, 0.28, v)
    colour = mix(colour, glint, shine * np.interp(t, [0.0, 0.12, 0.3, 0.7, 1.0], [0.25, 0.70, 0.85, 0.65, 0.20]) * (0.55 + 0.6 * chance).clip(0, 1))
    edge = np.where(rim <= 1.15, 1.0, 0.0)
    colour = mix(colour, net, edge * np.interp(t, [0.05, 0.30, 0.60, 0.85, 1.0], [0.70, 0.66, 0.50, 0.26, 0.10]) * np.where(male & (t > 0.45), 0.8, 1.0))

    # The pale line above the stripe, and the stripe itself: dusky scales whose glint still shines through.
    middle, half = np.interp(d, *STRIPE[:2]), np.interp(d, STRIPE[0], STRIPE[2])
    colour = mix(colour, (255, 226, 96) if male else (255, 240, 200), (0.40 if male else 0.55) * step(1.2, 0.3, np.abs(h - middle - half - 0.8)) * step(19, 26, d) * step(79, 74, d) * (rim > 1.15))
    ragged = 0.55 * (paintkit.cell_random(np.floor(d * DENSITY / 2), np.floor(h * DENSITY / 2), 21) - 0.5)
    band = step(1.12, 0.62, np.abs(h - middle) / half + ragged) * step(18.5, 24.0, d) * step(80.0, 79.0, d)
    strength = np.interp(d, [20, 30, 45, 60, 79], [0.50, 0.62, 0.72, 0.84, 0.92]) if male else np.interp(d, [20, 30, 45, 60, 79], [0.34, 0.46, 0.58, 0.72, 0.84])
    colour = mix(colour, (52, 44, 24) if male else (72, 72, 74), band * strength * (1 - 0.42 * shine) * (0.88 + 0.24 * chance))

    # Form, painted softly and alike on both sides.
    colour = colour * np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.80, 0.93, 1.0], [0.94, 0.98, 1.02, 1.02, 0.98, 0.96, 0.97])[..., None]
    colour = colour * (1 - 0.24 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    root = np.hypot((d - 21.6) / 1.7, (h + 4.7) / 1.6)      # the foot of the pectoral fin
    colour = mix(colour, (240, 150, 40) if male else (240, 196, 140), 0.65 * step(1.15, 0.6, root))
    # Behind the last scales begins the yellow of the tail fin, and on their end sits the spot.
    fan = np.clip((h - 0.15) / 4.7, -1, 1)
    foot = 0.84 * tail_colours(form, 0.0 * d) * (1 - 0.12 * (np.abs(fan * 9 % 1 - 0.5) < 0.2))[..., None]     # its rounded end catches more light than the fin
    colour = mix(colour, foot, step(78.9, 80.4, d + 0.6 * np.abs(fan)))
    away = np.hypot((d - SPOT["d"]) / SPOT["long"], (h - SPOT["h"]) / SPOT["high"])
    colour = mix(colour, (30, 26, 18) if male else (40, 38, 36), 0.92 * step(1.20, 0.80, away))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


HEAD = {"female": [(88, 86, 52), (98, 96, 58), (130, 126, 82), (198, 190, 142), (240, 234, 208), (252, 248, 234), (255, 252, 244)],
        "male": [(78, 72, 30), (90, 82, 32), (124, 108, 40), (196, 164, 62), (248, 210, 82), (255, 226, 104), (255, 236, 160)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth and without scales: dusky crown and snout, a silvery cheek, a dark smudge on the bright gill cover."""
    male = form == "male"
    head = ramp(t, [0.0, 0.15, 0.27, 0.38, 0.52, 0.72, 1.0], HEAD[form])
    head = head * (1 + 0.07 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place
    # the dusky snout, down to the upper lip
    head = mix(head, HEAD[form][1], 0.62 * step(5.0, 1.6, d) * step(-1.6, 0.6, h))
    # brassy flecks between eye and nape
    fleck = noise(d * 0.75, h * 0.9, 9)
    head = mix(head, (255, 226, 96) if male else (250, 232, 164), 0.75 * step(0.48, 0.66, fleck) * step(10.0, 11.5, d) * step(5.8, 4.6, h) * step(1.2, 2.4, h))

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-6.0, -5.2, -3.6, -1.4, 1.2, 3.0], [8.4, 10.4, 12.0, 12.8, 13.0, 12.7]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.6) & (h > -7.0)
    plate = np.hypot((d - 16.4) / 3.1, (h + 2.3) / 3.6)
    head = mix(head, (255, 238, 140) if male else (255, 255, 252), 0.80 * behind * sides * step(1.15, 0.60, plate))
    smudge = np.hypot((d - 16.4) / 2.6, (h - 1.5) / 1.7) + 0.5 * (noise(d * 1.1, h * 1.1, 6) - 0.5)
    head = mix(head, (96, 80, 34) if male else (116, 112, 88), 0.62 * step(1.15, 0.60, smudge))
    head = mix(head, (166, 132, 60) if male else (168, 160, 126), 0.62 * sides * step(0.48, 0.18, crease))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (255, 232, 150) if male else (255, 250, 230), 0.65 * (ring > GILL_RING - 0.22) * (k > 2.6) * (k < 5.6))
    head = mix(head, (118, 92, 36) if male else (134, 126, 96), 0.75 * (ring > GILL_RING - 0.075) * (k > 1.8) * (k < 5.5))
    # a nostril, and the lips of the small mouth
    head = mix(head, (40, 38, 24), 0.75 * (np.hypot((d - 3.6) / 0.40, (h - 1.5) / 0.36) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (186, 158, 88) if male else (184, 174, 130), 0.75 * (d < 3.3) * (above > 0) * (above < 0.95))
    return mix(head, (70, 58, 40), 0.80 * (d < 3.4) * (np.abs(above) < 0.22))


def paint_jaw(form, attrs):
    k = attrs[..., 3]
    lip, chin, throat = ((206, 176, 104), (252, 228, 164), (255, 238, 196)) if form == "male" else ((206, 196, 156), (246, 240, 218), (254, 250, 238))
    return mix(ramp(k, [0.0, 0.4, 1.0, 2.0], [lip, lip, chin, throat]), (70, 58, 40), 0.55 * (k < 0.14))


def paint_eye(form, attrs):
    """Large round pupil, a thin golden ring around it, a pale silver to golden iris, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    male = form == "male"
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(255, 246, 206), (252, 234, 164), (232, 200, 104), (150, 124, 54)] if male
                else [(250, 250, 240), (242, 238, 214), (222, 208, 156), (144, 132, 88)])
    iris = mix(iris, (255, 222, 96) if male else (255, 238, 164), 0.85 * (radius < 0.57))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(230, 200, 116), (146, 122, 56), (84, 74, 32)] if male else [(226, 220, 196), (150, 143, 110), (92, 90, 60)])
    colour = np.where((radius < 0.91)[..., None], iris, socket)
    colour = np.where((radius < 0.45)[..., None], (12, 12, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.45), np.abs(b - 0.45)) < 0.22)[..., None], (246, 250, 252), colour)


# The fins are clear with a yellow tint, which a cut-out texture cannot show: they take a pale tone of it.
FIN = {"female": dict(base=(230, 222, 164), clear=(234, 231, 204), ray=(172, 164, 116), front=(132, 124, 84)),
       "male": dict(base=(250, 208, 74), clear=(248, 218, 112), ray=(190, 140, 34), front=(146, 108, 28))}


def tail_colours(form, along):
    """Strongest where the fin leaves the scales, paler towards the edge."""
    colours = [(250, 208, 58), (252, 214, 66), (250, 220, 98), (244, 226, 146)] if form == "male" else [(238, 212, 104), (240, 220, 124), (240, 228, 160), (236, 232, 196)]
    return ramp(np.clip(along, 0, 1), [0.0, 0.30, 0.70, 1.0], colours)


def rays(m, colour, tone, strength=0.46, thickness=0.15, branch=0.5):
    """Draws the rays over a membrane; soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 1.0)
    return mix(colour, tone, strength * (lines + 0.45 * (twig & ~lines)))


def membrane(form, m):
    tone = FIN[form]
    return rays(m, ramp(m.along, [0.0, 0.45, 1.0], [tone["base"], tone["clear"], tone["clear"]]), tone["ray"])


def fronted(form, m, colour, breadth=0.32):
    """The first ray is soft, but still the darkest line of the fin."""
    return mix(colour, FIN[form]["front"], 0.75 * ((m.cell + m.across) * m.gap < breadth))


def paint_caudal(form, m):
    colour = rays(m, tail_colours(form, m.along), FIN[form]["ray"], 0.44, branch=0.42)
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, FIN[form]["front"], 0.42 * step(0.93, 0.99, outer))
    return mix(colour, (120, 92, 30) if form == "male" else (150, 134, 78), 0.40 * step(0.16, 0.05, m.along) * step(0.9, 0.5, outer))


def paint_paired(form, m):
    """They face upwards and get more light than the flank, so they are painted darker."""
    return 0.80 * fronted(form, m, membrane(form, m))


FIN_PAINTERS = {"dorsal": lambda form, m: fronted(form, m, membrane(form, m)), "anal": lambda form, m: fronted(form, m, membrane(form, m)),
                "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}
PLAIN = {"female": {"mouth": (158, 108, 92), "gills": (142, 116, 86), "barbel": (196, 184, 138)},
         "male": {"mouth": (158, 104, 76), "gills": (132, 96, 40), "barbel": (206, 172, 92)}}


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
    # The plain eye that is seen from afar shows the corners around the dome: they stay empty.
    x, y = LAYOUT["eye"]
    rows, columns = np.mgrid[0:EYE_SIZE, 0:EYE_SIZE] + 0.5 - EYE_SIZE / 2
    alpha[y:y + EYE_SIZE, x:x + EYE_SIZE] &= np.hypot(rows, columns) < EYE["radius"] * EYE_RIM * EYE_DENSITY + 0.8
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        notch = 0.03 * np.sin(np.pi * np.clip(place.across, 0, 1))      # the edge is scalloped between the rays
        colour[mask], alpha[mask] = painter(form, place)[mask], (place.inside & (place.along <= 1 - notch))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering among the others, never quite still: the pectoral fins scull in turn, the tail sways, the small mouth breathes.
    idle = animkit.Clip(2.4, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.9, 45), ("tail", 3.2, 95), ("caudal_fin", 5.4, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 16 * sine(phase, 6, l)), s * 10 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.3 lengths a second with three beats a second; the thick head hardly swings.
    swim = animkit.Clip(0.6667, 32)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.2, 48), ("tail", 7.4, 102), ("caudal_fin", 10.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 6 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 2 * sine(phase, 1, l), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.5, 48), ("tail", 14.5, 102), ("caudal_fin", 17.5, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 10, 0))
    dart.hold("dorsal_fin_1", "rotation", (-26, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.6 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.8 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 11 * max(0.0, sine(phase, 2, 40)), 0, 0))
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
    # A test asks that the simple skin has less than half the faces of what it replaces.
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the far bones hold {simple} faces in place of {replaced}")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    assert 2 * simple < replaced, "the far version is not simple enough"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    check_layout(fish)
