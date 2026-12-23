"""Three-spined stickleback (Gasterosteus aculeatus): model, both textures and animations.

    python tools/species/three_spined_stickleback.py            writes the four asset files
    python tools/species/three_spined_stickleback.py --layout   writes textures that show the layout instead

A fish of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline, the fins and the spines are
measured from a living male exactly from the side.

One model carries two textures: females and ordinary fish are olive with dark saddles over a silver flank,
the male in breeding dress has an orange red throat and belly, a blue green back and a blue eye. There are
no scales, but a row of upright bony plates along the flank. The three spines of the back stand free, each
with a small membrane of its own; the third is tiny and stands right before the soft fin, on the same bone.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "three_spined_stickleback"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 160
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 10.9            # height of the lower lip, which puts the belly at y = 0.03
MIDDLE = SNOUT + 4.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.2, -1.5, 1.60),
    (0.6, 2.5, -1.9, 1.85),
    (2.0, 3.2, -2.9, 2.45),
    (4.5, 4.7, -4.3, 3.35),
    (7.5, 6.6, -5.3, 4.20),
    (11.5, 8.3, -6.1, 4.95),
    (17.0, 10.8, -6.8, 5.60),
    (20.0, 12.2, -7.0, 5.85),
    (23.0, 13.2, -7.1, 6.05),
    (27.0, 14.1, -7.5, 6.30),
    (32.0, 14.8, -7.7, 6.40),
    (37.0, 15.0, -7.5, 6.35),
    (43.0, 15.1, -7.0, 6.10),
    (49.0, 15.0, -6.3, 5.70),
    (54.0, 14.7, -5.5, 5.15),
    (58.5, 14.0, -4.4, 4.55),
    (62.0, 13.0, -2.7, 4.00),
    (67.0, 11.5, -1.2, 3.20),
    (74.0, 9.3, 1.1, 2.25),
    (79.0, 7.8, 2.4, 1.75),
    (82.0, 7.3, 2.7, 1.55),
    (85.0, 7.2, 2.6, 1.35),
    (88.0, 7.4, 2.4, 0.0),
])
MOUTH_CORNER = 4.5
JOINTS = (49.0, 74.0, 85.0)       # body | rear | tail | caudal fin; soft dorsal and anal fin stand on the long rear
AXIS = SNOUT + 4.9                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.40, 0.035), (0.74, 0.150), (0.95, 0.340), (1.00, 0.640), (0.64, 0.925)]
REAR_SHAPE = [(0.40, 0.035), (0.72, 0.145), (0.94, 0.330), (1.00, 0.590), (0.62, 0.890)]
TAIL_SHAPE = [(0.70, 0.130), (0.70, 0.130), (1.00, 0.500), (1.00, 0.500), (0.70, 0.880)]    # with the small keel of the tail stalk
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.40, 0.65, 0.65, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. The small mouth points slightly upwards."""
    return SNOUT + 0.35 - np.asarray(d) * 1.0 / MOUTH_CORNER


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
CHEEK_AT = 18.0
EYE = dict(d=11.5, y=SNOUT + 3.6, radius=3.0)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.50, 0.05), (0.86, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.01), (0.88, 0.07), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [17.4, 16.2], [(0.44, 0.025), (0.80, 0.090), (0.95, 0.42), (1.0, 0.68), (0.66, 0.92)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.015), (0.80, 0.10), (0.95, 0.4), (1.0, 0.66), (0.66, 0.91)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([23.0, 23.2, 24.2, 26.0, 26.9, 25.4, 22.6], [(0.40, 0.032), (0.76, 0.145), (0.97, 0.345), (1.03, 0.640), (0.68, 0.920)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(88.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.3, -0.3, 0.1, 0.1, -0.6, -1.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(34.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.5, REAR_SHAPE),
        section(66.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (274, 2), "eye": (333, 2), "jaw": (333, 40), "mouth": (333, 60), "gills": (343, 60),
          "dorsal": (2, 96), "anal": (92, 96), "pectoral": (158, 96), "pelvic": (214, 96), "spine1": (256, 96), "spine2": (282, 96), "spine3": (308, 96)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (54.2, 77.0)
ANAL_BASE = (61.2, 77.2)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def spine_rays(base, end, tip):
    """A spine, and behind it a small membrane whose edge sinks in a hollow curve to the back."""
    (d, h), foot, shares = tip, float(top(end)) - SNOUT, np.linspace(0, 1, 5)
    bases = base + (end - base) * shares
    return [((b, float(top(b))), (d + (end + 0.2 - d) * share, SNOUT + foot + 0.3 + (h - foot - 0.3) * (1 - share) ** 2.0)) for b, share in zip(bases, shares)]


def rays():
    ts = np.linspace(-1, 1, 13)
    # a small fan with a nearly straight rear edge and rounded corners
    far = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [98.9, 99.6, 100.0, 97.6, 93.6])
    high = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [0.0, 3.7, 7.0, 9.3, 9.8]) * np.sign(ts)
    fan = [(12.8, 6.6), (14.0, 4.6), (14.4, 1.6), (13.6, -1.6), (11.8, -4.2), (9.2, -5.6)]
    return {
        "spine1": spine_rays(31.8, 37.0, (33.1, 20.9)),
        "spine2": spine_rays(39.8, 45.2, (42.5, 22.1)),
        "spine3": spine_rays(51.8, 54.0, (53.0, 17.9)),
        "dorsal": standing(DORSAL_BASE, top, [(58.4, 22.8), (60.0, 23.4), (63.2, 22.7), (68.6, 19.8), (74.6, 15.2), (78.4, 11.6), (78.6, 9.8)], 12),
        "anal": standing(ANAL_BASE, bot, [(64.2, -8.9), (66.0, -9.1), (68.2, -7.8), (73.0, -4.1), (77.6, 0.0), (78.8, 1.5)], 10),
        "caudal": [((85.4, AXIS + 2.4 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)],
        # in the fin's own plane: p runs along the fin, q across it, the leading edge at +q
        "pectoral": [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.3, -2.3, 10), spread(fan, 10))],
        "pelvic": [((0.0, 0.7), (10.2, 0.3)), ((0.0, 0.1), (6.2, -0.3)), ((0.0, -0.6), (2.6, -1.2))],
    }


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y)."""
    lines, more = rays(), dict(pad=0.4, embed=1.5)
    return {
        "spine1": Fin(lines["spine1"], [0, 4], **more),
        "spine2": Fin(lines["spine2"], [0, 4], **more),
        "spine3": Fin(lines["spine3"], [0, 4], **more),
        "dorsal": Fin(lines["dorsal"], [0, 2, 7, 11], **more),
        "anal": Fin(lines["anal"], [0, 3, 9], **more),
        "caudal": Fin(lines["caudal"], [0, 3, 6, 9, 12], pad=0.3, embed=1.6),
        "pectoral": Fin(lines["pectoral"], [0, 4, 9], pad=0.4, embed=1.0),
        "pelvic": Fin(lines["pelvic"], [0, 2], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.9, SNOUT + 2.6, z(32.6)])
PECTORAL_ALONG = unit([0.42, -0.08, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.27, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.6, SNOUT - 6.2, z(40.6)])
PELVIC_ALONG = unit([0.36, -0.17, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(31.8)), float(z(31.8))))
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.3, float(z(3.4))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("spine1", "dorsal_fin_1"), ("spine2", "dorsal_fin_1"), ("spine3", "dorsal_fin_2"), ("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
               [(112, 104, 62), (124, 116, 70), (156, 146, 92), (204, 194, 142), (236, 230, 194), (246, 243, 222), (254, 252, 240), (255, 254, 246), (252, 248, 234)]),
    "male": ([0.00, 0.10, 0.18, 0.28, 0.40, 0.50, 0.62, 1.00],
             [(60, 78, 68), (72, 98, 84), (104, 160, 138), (152, 226, 200), (176, 240, 226), (196, 226, 206), (214, 210, 184), (240, 206, 172)]),
}
DARK = {"female": (84, 72, 42), "male": (46, 60, 62)}
RED, FLAME, GOLD = (255, 88, 42), (255, 134, 52), (255, 206, 104)
PLATE = 2.34            # distance of the bony plates: seven texels
# The dark saddles: where they cross the back, half their breadth, how far down the flank they reach.
SADDLES = [(21.5, 1.3, 7.8), (28.0, 1.5, 6.0), (35.0, 1.6, 4.2), (42.0, 1.7, 3.0), (49.0, 1.7, 3.2), (55.8, 1.6, 2.4), (62.2, 1.5, 3.4), (68.2, 1.4, 3.6), (73.8, 1.2, 3.8), (79.0, 1.1, 3.6), (83.6, 0.9, 3.4)]


def saddles(d, h, seed):
    """Ragged bars over the back that break up into blotches on the flank."""
    ragged = 2.6 * (noise(d * 0.42, h * 0.42, seed) - 0.5)
    found = np.zeros(d.shape)
    for number, (at, half, low) in enumerate(SADDLES):
        chance = paintkit.cell_random(number, 0, seed)
        reach = low + 5.0 * (chance - 0.35)
        bar = step(half + 0.9, half - 0.5, np.abs(d - at + 0.12 * (h - 10) + ragged)) * step(reach - 1.0, reach + 1.2, h)
        found = np.maximum(found, bar * (0.70 + 0.45 * chance))
    return found * step(0.06, 0.32, noise(d * 0.5, h * 0.5, seed + 5))


def plates(d, h):
    """The upright bony plates: which share of a plate's breadth a texel lies behind its front edge, and how
    clearly the row is seen there. They lean back a little, and only the front of the body is clad in full."""
    way = (d - 27.6 - 0.06 * np.abs(h - 4.5)) / PLATE
    low, high = np.interp(d, [27, 34, 50, 60], [-3.6, -3.4, -1.0, 2.6]), np.interp(d, [27, 50, 60], [8.6, 8.4, 7.6])
    shown = step(low - 0.5, low + 0.7, h) * step(high + 0.8, high - 1.0, h) * step(27.4, 28.4, d) * step(62, 52, d)
    return way - np.floor(way), shown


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
    colour = ramp(t, *SKIN[form]) * (1 + 0.07 * (noise(d * 0.9, t * 24, 3) - 0.5))[..., None]
    share, clad = plates(d, h)
    if male:
        colour = male_colours(colour, d, h, t)
    else:
        colour = mix(colour, (255, 240, 176), 0.45 * step(0.24, 0.34, t) * step(0.56, 0.42, t))    # the gold above the silver
        colour = mix(colour, DARK[form], np.interp(t, [0.0, 0.22, 0.34], [0.42, 0.55, 0.72]) * saddles(d, h, 21) * step(0.62, 0.48, t))
    # a plate shines along its middle and ends in a fine shadow
    colour = mix(colour, (255, 236, 196) if male else (255, 255, 250), (0.22 if male else 0.42) * clad * (share > 0.28) * (share < 0.72))
    colour = colour * (1 - (0.17 if male else 0.18) * clad * (share < 0.143))[..., None]
    # fine dark freckles on the upper half
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    freckle = paintkit.cell_random(xs // 2, ys // 2, 8) > 0.80
    colour = mix(colour, DARK[form], (0.24 if male else 0.20) * freckle * step(0.58, 0.40, t) * (1 - 0.8 * clad))
    # the keel of the tail stalk catches the light
    colour = mix(colour, (255, 248, 226), 0.35 * step(1.0, 0.4, np.abs(h - np.interp(d, [74, 85], [5.2, 4.9]))) * step(75, 78, d) * step(87, 84, d))

    # the end of the tail stalk turns backwards and catches more light than the flank before it: a dusky root of the fin
    colour = mix(colour, DARK[form], 0.42 * step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.1, ring))

    # The breast behind the gill opening, and the bright plate of the shoulder girdle below the pectoral fin.
    if not male:
        colour = mix(colour, (255, 255, 250), 0.6 * spot(d, h, (29.8, -1.0), (2.6, 4.0), -10, 0.35))
    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.24 * step(GILL_RING + 1.35, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.14 * step(0.05, 0.02, t))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


def male_colours(colour, d, h, t):
    """Orange red along breast and lower flank, fading before the tail; the rest shines blue green."""
    colour = mix(colour, (140, 220, 246), 0.55 * step(0.20, 0.30, t) * step(0.50, 0.40, t) * step(46, 62, d))
    colour = mix(colour, DARK["male"], 0.46 * saddles(d, h, 27) * step(0.52, 0.38, t))
    frayed = 1.8 * (noise(d * 0.45, h * 0.45, 33) - 0.5)
    edge = np.interp(d, [24, 32, 44, 56, 66, 76], [4.6, 5.4, 6.4, 6.6, 5.6, 4.6]) + frayed
    red = step(edge + 1.2, edge - 1.4, h) * np.interp(d, [24, 50, 60, 70, 78], [1, 1, 0.80, 0.40, 0.0])
    tone = ramp(h, [-7.5, -5.0, -1.5, 2.0, 6.0], [(255, 186, 134), (255, 150, 72), FLAME, RED, (244, 112, 66)])
    tone = mix(tone, GOLD, 0.40 * step(0.55, 0.85, noise(d * 0.35, h * 0.5, 35)) * step(2.5, 0.0, h))
    return mix(colour, tone, 0.92 * red)


CROWN = {"female": [(108, 100, 60), (120, 110, 68), (152, 140, 92), (204, 192, 146), (242, 236, 210), (254, 251, 238), (255, 253, 244)],
         "male": [(64, 78, 72), (72, 92, 84), (92, 120, 106), (176, 140, 92), (255, 140, 52), (255, 96, 40), (255, 118, 56)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth and naked: a dark crown, a shining cheek, a gill cover of large bony plates."""
    male = form == "male"
    # the colours of the cheek climb behind the eye and keep below it in front
    head = ramp(t, [0.0, 0.14, 0.28, 0.40, 0.52, 0.74, 1.0], CROWN[form])
    head = mix(head, ramp(t, *SKIN[form]), step(17, 23, d) * step(0.42, 0.26, t))      # the crown goes over into the back
    head = head * (1 + 0.08 * (noise(d * 0.8, t * 16, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, DARK[form] if male else (150, 136, 92), 0.60 * step(5.0, 2.5, d) * (h > mouth(d) - SNOUT))      # the dusky snout

    # Cheek, then the gill cover behind the edge of the preopercle, which runs down and forwards.
    heights, lengths = [-6.4, -5.2, -3.0, 0.0, 3.0, 5.6], [13.6, 16.2, 18.0, 18.8, 18.8, 18.4]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    plate = spot(d, h, (22.6, 1.0), (3.6, 4.8), 0, 0.30) * (d > np.interp(h, heights, lengths))
    head = mix(head, (236, 48, 34) if male else (255, 255, 252), (0.62 if male else 0.85) * plate * sides)
    if male:
        head = mix(head, GOLD, 0.45 * sides * spot(d, h, (15.6, -1.0), (1.5, 2.6), -20, 0.5))
    else:
        head = mix(head, (244, 214, 140), 0.55 * sides * spot(d, h, (16.6, -0.4), (1.3, 3.4), 0, 0.5))
    head = mix(head, (150, 40, 24) if male else (142, 126, 84), 0.60 * sides * step(0.52, 0.20, crease))
    # the dark patch behind the eye
    ragged = 1.0 * (noise(d * 0.7, h * 0.7, 41) - 0.5)
    head = mix(head, DARK[form], 0.55 * spot(d, h + ragged, (19.4, 6.5), (4.0, 1.0), 4, 0.5))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (255, 176, 90) if male else (255, 248, 226), 0.55 * (ring > GILL_RING - 0.22) * (k > 2.6) * (k < 5.6))
    head = mix(head, (110, 52, 36) if male else (124, 106, 72), 0.75 * (ring > GILL_RING - 0.09) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small mouth
    head = mix(head, (52, 48, 38), 0.8 * (np.hypot((d - 6.0) / 0.45, (h - 3.9) / 0.38) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (150, 118, 104) if male else (196, 180, 136), 0.75 * (d < 4.6) * (above > 0) * (above < 1.1))
    return mix(head, (70, 44, 38), 0.80 * (d < 4.8) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(190, 130, 104), (226, 112, 62), (252, 96, 36), (250, 92, 34)] if form == "male" else [(206, 190, 148), (214, 200, 160), (240, 232, 206), (252, 246, 230)]
    colour = ramp(k, [0.0, 0.4, 1.0, 2.0], tones)
    return mix(colour, (70, 44, 38), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil with a fine bright ring. The iris is silver and gold, or brilliant blue on the male."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        iris = ramp(height, [-0.8, 0.0, 0.5, 0.9], [(112, 236, 255), (74, 206, 255), (48, 164, 240), (40, 118, 186)])
        iris = mix(iris, (206, 250, 255), 0.75 * (radius < 0.62))
        socket = ramp(height, [-0.9, -0.2, 0.5], [(238, 116, 48), (120, 92, 70), (58, 76, 72)])
    else:
        iris = ramp(height, [-0.8, 0.0, 0.5, 0.9], [(252, 248, 230), (242, 226, 176), (206, 180, 112), (134, 116, 68)])
        iris = mix(iris, (255, 224, 130), 0.75 * (radius < 0.62))
        socket = ramp(height, [-0.9, -0.2, 0.5], [(226, 216, 182), (172, 158, 112), (100, 90, 56)])
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.50)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a tone between water and flesh.
FIN = {"female": dict(base=(192, 184, 138), clear=(212, 216, 196), ray=(150, 146, 112), front=(138, 128, 92)),
       "male": dict(base=(126, 150, 146), clear=(158, 186, 196), ray=(98, 122, 130), front=(84, 100, 104))}
ROWER = dict(base=(196, 150, 122), clear=(196, 184, 172), ray=(112, 100, 92), front=(92, 82, 76))      # the male's pectoral: the warm flank shines through


def membrane(tones, m, seed, wide=0.85):
    colour = ramp(m.along, [0.0, 0.30, 1.0], [tones["base"], tones["clear"], tones["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, tones["ray"], 0.60 * (near < 0.24) * (m.gap > wide) * (m.along > 0.05))


def paint_spine(form, m, p, q):
    """The bony spine, pale towards its point, before the dusky little membrane."""
    bone = ramp(m.along, [0.0, 0.5, 1.0], [(150, 140, 104), (212, 204, 170), (250, 246, 226)] if form == "female" else [(96, 104, 92), (176, 184, 172), (240, 246, 240)])
    skin = ramp(m.along, [0.0, 1.0], [FIN[form]["ray"], FIN[form]["base"]])
    return np.where(((m.cell == 0) & (m.across * m.gap < 0.62) | (m.along > 0.86))[..., None], bone, skin)


def paint_unpaired(form, m, p, q):
    return mix(membrane(FIN[form], m, 7), FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = mix(membrane(FIN[form], m, 13), DARK[form], 0.40 * step(0.16, 0.0, m.along))
    return mix(colour, FIN[form]["front"], 0.45 * step(0.90, 0.99, outer))


def paint_pectoral(form, m, p, q):
    """They face upwards and get more light than the flank, so they are painted darker."""
    tones = ROWER if form == "male" else FIN[form]
    colour = membrane(tones, m, 17) * 0.88
    return mix(colour, tones["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


def paint_pelvic(form, m, p, q):
    """One strong spine, lit from above and so painted dark: white on ordinary fish, orange red on the male."""
    if form == "male":
        return ramp(p, [0.0, 5.0, 10.0], [(178, 70, 30), (196, 104, 46), (214, 184, 150)])
    return ramp(p, [0.0, 5.0, 10.0], [(150, 146, 124), (170, 166, 144), (206, 202, 184)])


FIN_PAINTERS = {"spine1": paint_spine, "spine2": paint_spine, "spine3": paint_spine, "dorsal": paint_unpaired, "anal": paint_unpaired,
                "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"mouth": (124, 76, 64), "gills": (134, 92, 72)}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, rays()[name])
        shown = place.inside & (place.along <= 1)
        thin = name.startswith("spine") or name == "pelvic"
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > (0 if thin else 1)    # no texel stands out alone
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
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1, 60), 0, 0))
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
    swim.hold("dorsal_fin_1", "rotation", (-10, 0, 0))
    clips["swim"] = swim

    # Fleeing: now the tail drives, seven beats a second; spines laid down, paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.0, 50), ("tail", 15.0, 100), ("caudal_fin", 18.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (8, sign * 18, 0))
    dart.hold("dorsal_fin_1", "rotation", (-58, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.9 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
