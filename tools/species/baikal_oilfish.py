"""Baikal oilfish or golomyanka (Comephorus baikalensis): model, texture and animations.

    python tools/species/baikal_oilfish.py            writes the three asset files
    python tools/species/baikal_oilfish.py --layout   writes a texture that shows the layout instead

A female of 16 cm total length at real size: 16 units to the block, so 2.56 units from the tip of the lower jaw to
the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the middle of the tail
stalk, and `LIFT` is how high that lies above the entity's origin. Hardly anybody has photographed a living one, so the
proportions are measured on Korotneff's plates of 1905 and on the engraving in Cuvier's Regne animal: head 27 % of the
total length, corner of the mouth at 16 %, eye at 13 %, greatest depth 15 %, first dorsal fin from 29 to 42 %, second
from 45 to 85 %, anal fin from 53 to 85 %, pectoral fins 44 % long. It has no pelvic fins and no scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "baikal_oilfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 144       # texels per unit: a texel is about 0.43 mm of fish
EYE_DENSITY = 200
LENGTH = 2.56
LIFT = 0.375


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.70, 0.224, -0.150, 0.150),
    (0.95, 0.211, -0.146, 0.133),
    (1.15, 0.186, -0.126, 0.111),
    (1.42, 0.144, -0.092, 0.081),
    (1.72, 0.100, -0.066, 0.053),
    (2.00, 0.065, -0.050, 0.034),
    (2.21, 0.048, -0.044, 0.023),
    (2.50, 0.046, -0.044, 0.020),
])
JOINTS = (1.15, 1.72, 2.21)         # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.50, 0.045), (0.89, 0.240), (1.00, 0.480), (0.85, 0.745), (0.46, 0.945)]
TAIL_SHAPE = [(0.54, 0.060), (0.92, 0.260), (1.00, 0.500), (0.90, 0.750), (0.52, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 4         # index of the lower edge of the upper lip on the rings of the snout; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. The snout is broad and flat like a duck's bill.
# Between points 1 and 2 lies the slope that carries the eye.
HEAD = [
    [(0.030, 0.000, 0.146), (0.036, 0.026, 0.143), (0.040, 0.046, 0.126), (0.040, 0.049, 0.110), (0.040, 0.051, 0.096),
     (0.030, 0.026, 0.099), (0.024, 0.000, 0.100)],
    [(0.150, 0.000, 0.174), (0.150, 0.052, 0.175), (0.150, 0.088, 0.142), (0.150, 0.096, 0.100), (0.150, 0.100, 0.064),
     (0.150, 0.048, 0.078), (0.150, 0.000, 0.084)],
    [(0.280, 0.000, 0.190), (0.280, 0.056, 0.199), (0.280, 0.107, 0.086), (0.280, 0.117, 0.052), (0.280, 0.121, 0.020),
     (0.280, 0.060, 0.034), (0.280, 0.000, 0.040)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.425, 0.000, 0.206), (0.425, 0.060, 0.213), (0.425, 0.126, 0.090), (0.425, 0.139, 0.032), (0.420, 0.142, -0.024),
     (0.408, 0.074, -0.092), (0.400, 0.000, -0.102)],
    # edge of the preopercle
    [(0.565, 0.000, 0.219), (0.565, 0.068, 0.217), (0.570, 0.136, 0.112), (0.575, 0.155, 0.022), (0.560, 0.147, -0.066),
     (0.510, 0.080, -0.130), (0.480, 0.000, -0.140)],
    # edge of the gill cover, drawn out into a blunt lobe
    [(0.675, 0.000, 0.225), (0.675, 0.072, 0.220), (0.695, 0.142, 0.130), (0.735, 0.162, 0.032), (0.715, 0.152, -0.070),
     (0.635, 0.080, -0.142), (0.580, 0.000, -0.149)],
]
STEP = (0.0, 0.0, 0.013, 0.021, 0.021, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), LIFT + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def placed(ring):
    return np.array([(x, LIFT + y, z(d)) for d, x, y in ring])


def rings():
    head = [placed(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), 0.003 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = LIFT + (end[:, 1] - LIFT) * 0.9
    end[:, 2] += (0.030, 0.045, 0.060, 0.066, 0.060, 0.045, 0.030)
    return [
        *head,
        shoulder,
        section([0.92, 0.92, 0.93, 0.95, 0.94, 0.90, 0.88], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.42, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 8, 10, 11
EYE = dict(d=0.345, y=0.142, radius=0.050)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (2, 88), "dorsal_2": (190, 88), "anal": (190, 142), "dorsal_1": (362, 88), "caudal": (362, 114),
          "jaw": (340, 4), "eye": (422, 4), "mouth": (422, 36), "gills": (454, 36)}
PATCH = 6  # side of the plain patch for the gill slit
MOUTH_DEPTH = 24  # texels from the lips to the throat

FIRST_RAYS = 8
SECOND_RAYS = 25
ANAL_RAYS = 21
PECTORAL_RAYS = 13


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def low_fin(first, last, count, heights, lean, edge, sign):
        bases, share = np.linspace(first, last, count), np.linspace(0, 1, count)
        lengths, angles = np.interp(share, *heights), np.radians(np.interp(share, [0, 1], lean))
        return [((b, float(edge(b))), (b + l * np.sin(a), float(edge(b)) + sign * l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    dorsal_1 = low_fin(0.76, 1.07, FIRST_RAYS, ([0.0, 0.3, 0.6, 1.0], [0.072, 0.098, 0.092, 0.050]), [30, 58], top, 1)
    dorsal_2 = low_fin(1.15, 2.17, SECOND_RAYS, ([0.0, 0.10, 0.25, 0.45, 0.75, 1.0], [0.110, 0.200, 0.255, 0.245, 0.165, 0.090]), [32, 56], top, 1)
    anal = low_fin(1.36, 2.17, ANAL_RAYS, ([0.0, 0.12, 0.30, 0.55, 0.8, 1.0], [0.090, 0.180, 0.230, 0.210, 0.145, 0.085]), [38, 56], bot, -1)

    # Tail fin: a small fan with a shallow notch.
    spread = np.linspace(-1, 1, 13)
    tip_d = LENGTH - np.interp(np.abs(spread), [0, 0.35, 0.7, 0.88, 1.0], [0.052, 0.034, 0.000, 0.004, 0.036])
    caudal = [((2.235, 0.038 * s), (r, 0.182 * s)) for s, r in zip(spread, tip_d)]

    # The great pectoral lies in a plane of its own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0.0, 0.5, 1.0], [11, -15, -60]))
    reach = np.interp(share, [0.0, 0.09, 0.20, 0.35, 0.55, 0.75, 1.0], [1.10, 1.17, 1.16, 1.06, 0.84, 0.60, 0.34])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.100, -0.110, PECTORAL_RAYS), turn, reach)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 7], embed=0.03, pad=0.010),
        "dorsal_2": Fin(dorsal_2, [0, 3, 8, 13, 18, 24], embed=0.04, pad=0.010),
        "anal": Fin(anal[::-1], [0, 6, 11, 16, 20], embed=0.04, pad=0.010),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], embed=0.05, pad=0.012),
        "pectoral": Fin(pectoral, [0, 2, 4, 7, 9, 12], embed=0.03, pad=0.014),
    }


FAR_COLUMNS = {"dorsal_1": [0, 7], "dorsal_2": [0, 5, 13, 24], "anal": [0, 11, 20]}
# The rays from which on a fin on the midline stands on the tail, whose bend it has to follow.
ON_TAIL = {"dorsal_2": 13, "anal": 11}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral fin: middle of its base, direction of the base, of the fin, and across it. The fin slopes like a
# roof, its lower edge outermost.
PECTORAL_ROOT = np.array([0.128, LIFT - 0.005, z(0.775)])
PECTORAL_FOOT = unit([0.05, 1.0, -0.14])
PECTORAL_ALONG = unit([0.50, -0.02, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.62, 0.78, 0.12]), PECTORAL_ALONG))

# The lower jaw: a long flat trough that juts out a little beyond the snout.
# Points: middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.000, 0.000, 0.088), (0.022, 0.044, 0.093), (0.020, 0.048, 0.076), (0.018, 0.030, 0.056), (0.012, 0.000, 0.048)],
    [(0.150, 0.000, 0.040), (0.150, 0.092, 0.062), (0.148, 0.102, 0.036), (0.152, 0.066, 0.002), (0.160, 0.000, -0.008)],
    [(0.280, 0.000, -0.006), (0.280, 0.119, 0.018), (0.280, 0.127, -0.012), (0.280, 0.084, -0.052), (0.280, 0.000, -0.064)],
    [(0.420, 0.000, -0.060), (0.442, 0.146, -0.027), (0.440, 0.148, -0.056), (0.430, 0.086, -0.110), (0.415, 0.000, -0.122)],
]
JAW_PIVOT = np.array([0.0, LIFT - 0.030, z(0.415)])
GAPE = 34  # degrees


def pectoral_place(fin, ray, share):
    """Where a point of the right pectoral lies: `share` 0 at the sunk base of a ray, 1 at the edge beyond its tip."""
    base, inner, outer = fin.rays[ray, 0], fin.inner[ray], fin.outer[ray]
    root = PECTORAL_ROOT + base[1] * PECTORAL_FOOT
    angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
    direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
    sunk, reach = np.linalg.norm(inner - base), np.linalg.norm(outer - inner)
    return root + direction * (share * reach - sunk)


def add_pectoral(mesh, fin, left, columns=None):
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    columns = columns or fin.columns
    for a, b in zip(columns, columns[1:]):
        corners = [(a, 0), (b, 0), (b, 1), (a, 1)]
        flat = [(fin.inner, fin.outer)[share][ray] for ray, share in corners]
        mesh.add([pectoral_place(fin, ray, share) * flip for ray, share in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for pq in flat],
                 outward=np.array([0.6, 0.7, -0.3]) * flip, island="pectoral", attrs=[tuple(pq) for pq in flat], mirrored=left)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, LIFT + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, LIFT + 0.04, 0))
    body = model.bone("body", "root", (0, LIFT + 0.035, z(0.85)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # The long fins run on over the joint of the tail, so their hind part hangs on the tail, by a bone of its own that folds it.
    model.bone("dorsal_fin_1", "body", (0, LIFT + top(0.90), z(0.90)))
    model.bone("dorsal_fin_2", "rear", (0, LIFT + top(1.42), z(1.42)))
    model.bone("dorsal_fin_2_end", "tail", (0, LIFT + top(1.93), z(1.93)))
    model.bone("anal_fin", "rear", (0, LIFT + bot(1.54), z(1.54)))
    model.bone("anal_fin_end", "tail", (0, LIFT + bot(1.93), z(1.93)))
    model.bone("pectoral_left", "body", PECTORAL_ROOT * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ROOT)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def inside_mouth(points):
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.01) / 0.42, 0, 1) * (MOUTH_DEPTH - 2), y + 1 + min(abs(p[0]) / 0.15, 1) * 8) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, inside_mouth(points), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 5:
                mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.016 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():  # the flat back opens too
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([placed(ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.min([flat[1:].min(axis=0) for flat in chin.flat], axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth(points), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][1] + ring[4][1]) / 2 for ring in chin.rings[i:i + 2]])), float(np.mean([p[2] for p in points])))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: large, eight-sided and bulging, high on the head and looking a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 1), (3, 1), (3, 2), (2, 2))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, LIFT + EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    normal = unit(normal * (1, 0.55, 1))  # the eye itself looks more to the side than the slope it sits on
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    rise = np.cross(back, normal)
    rise = rise if rise[1] > 0 else -rise
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * rise
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.020) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, LIFT, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        fin, columns = parts[name], parts[name].columns
        if name in ON_TAIL:
            before, after = [c for c in columns if c <= ON_TAIL[name]], [c for c in columns if c >= ON_TAIL[name]]
            if name == "anal":  # its rays are counted from behind
                before, after = after, before
            for part, mesh in ((before, model.mesh(bone)), (after, model.mesh(f"{bone}_end"))):
                fin.columns = part
                fin.add_to(mesh, corner=LAYOUT[name], island=name, **midline)
            fin.columns = columns
        else:
            fin.add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0105)
    # Simpler sheets for the fins too, cut from the same picture.
    far = {name: Fin(parts[name].rays, columns, pad=0.010, embed=0.03) for name, columns in FAR_COLUMNS.items()}
    for name, bone, first, last in (("dorsal_1", "dorsal_fin_1", 0, 1), ("dorsal_2", "dorsal_fin_2", 0, 2), ("dorsal_2", "dorsal_fin_2_end", 2, 3),
                                    ("anal", "anal_fin", 1, 2), ("anal", "anal_fin_end", 0, 1)):
        sheet, mesh = far[name], model.far.setdefault(bone, Mesh())
        for a, b in zip(sheet.columns[first:last], sheet.columns[first + 1:last + 1]):
            quad = [sheet.inner[a], sheet.inner[b], sheet.outer[b], sheet.outer[a]]
            mesh.add([(0, LIFT + q, z(p)) for p, q in quad], [parts[name].pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=(-1, 0, 0), island=name, mirrored=True)
    for side in ("right", "left"):
        mesh = model.far[f"pectoral_{side}"] = Mesh()
        add_pectoral(mesh, parts["pectoral"], side == "left", columns=[0, 5, 12])
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# In life one sees through this fish. A texture that is cut out cannot show that, so the body is painted the way it looks
# before dark water: cool and greyish along its edges, pearly white where it is thick, with what lies inside shimmering
# through: spine, blood and the yellow oil that fills a third of it.

EDGE = (172, 184, 194)
PEARL = (242, 234, 236)
ROSE = (240, 196, 192)
BLOOD = (238, 142, 140)
OIL = (255, 226, 172)
DUSK = (104, 108, 122)


def line(d, y, points, half, soft=0.006):
    """Strength 0..1 of a line drawn on the side of the fish."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def blob(d, y, at, size):
    return step(1.0, 0.35, np.hypot((d - at[0]) / size[0], (y - at[1]) / size[1]))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + LENGTH / 2, y - LIFT
    depth = np.maximum(top(d) - bot(d), 1e-3)
    low = np.clip((top(d) - y) / depth, 0, 1)  # 0 on the back, 1 on the belly
    cloud = noise(d * 9, t * 6, 1) - 0.5

    colour = ramp(low + 0.05 * cloud, [0.0, 0.07, 0.20, 0.38, 0.62, 0.84, 0.95, 1.0],
                  [(146, 152, 164), (166, 172, 182), (204, 204, 208), PEARL, (248, 238, 240), (246, 238, 240), (228, 230, 236), (216, 222, 230)])
    # a breath of rose that comes and goes, as mother of pearl does
    colour = mix(colour, ROSE, 0.34 * step(0.45, 0.70, noise(d * 5.5 + 2, t * 4.5, 2)) * step(0.10, 0.30, low))
    colour = mix(colour, (206, 218, 230), 0.30 * step(0.56, 0.76, noise(d * 6 + 7, t * 5, 3)) * step(0.12, 0.3, low))
    # Oil: strongest in the belly, thinning out towards the tail.
    oil = step(0.36, 0.62, low) * step(1.06, 0.76, low) * np.interp(d, [0.66, 0.84, 1.15, 1.6, 2.1], [0.2, 0.62, 0.58, 0.22, 0.0])
    colour = mix(colour, OIL, oil * (0.72 + 0.5 * cloud))
    # The muscles: zigzag folds.
    fold = np.interp(low, [0.0, 0.18, 0.42, 0.66, 1.0], [0.045, 0.0, 0.040, 0.0, 0.050])
    muscle = np.abs(((d + fold) / 0.050) % 1 - 0.5)
    colour *= (1 - 0.055 * (muscle > 0.34) * step(0.76, 0.86, d) * (d < 2.22) * step(0.04, 0.10, low) * step(0.97, 0.90, low))[..., None]
    # The spine with its vertebrae, and the blood vessel below it.
    middle = 0.43
    offset = (low - middle) * depth
    fade = step(0.74, 0.90, d) * step(2.28, 2.20, d)
    colour = mix(colour, (228, 188, 192), 0.45 * step(0.026, 0.010, np.abs(offset)) * fade)
    vertebra = ((d / 0.028) % 1) < 0.75
    colour = mix(colour, (166, 132, 146), 0.62 * step(0.0095, 0.0055, np.abs(offset)) * np.where(vertebra, 1.0, 0.45) * fade)
    colour = mix(colour, (222, 122, 112), 0.40 * step(0.0065, 0.0035, np.abs(offset - 0.0165)) * fade * step(2.0, 1.5, d))
    # The lateral line high on the flank: a row of pale pores with a shadow under it.
    side_line = np.interp(d, [0.72, 1.0, 1.6, 2.2], [0.17, 0.19, 0.22, 0.33])
    away = (low - side_line) * depth
    pore = ((d * DENSITY / 5) % 1) < 0.6
    colour *= (1 - 0.12 * step(0.012, 0.005, np.abs(away - 0.006)) * (d > 0.74) * (d < 2.2))[..., None]
    colour = mix(colour, (250, 248, 244), 0.75 * pore * step(0.0056, 0.0034, np.abs(away)) * (d > 0.74) * (d < 2.2))
    # Fine dark dots on the back.
    dots = paintkit.cell_random(np.floor(d * DENSITY / 2), np.floor(t * 40), 9) > 0.86
    colour = mix(colour, DUSK, 0.30 * dots * step(0.24, 0.05, low))
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.96, 1.04, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 6.0],
                        [0.95, 0.98, 0.98, 1.0, 1.02, 1.03, 1.02, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    # where the fins stand on the body, and the end of the flesh in the tail fin
    on_back = (d > 0.74) & (d < 2.18)
    colour *= (1 - 0.22 * (x < 0.008) * (low < 0.5) * on_back - 0.16 * (x < 0.008) * (low > 0.5) * (d > 1.36) * (d < 2.18))[..., None]
    colour = mix(colour, (196, 192, 192), 0.8 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.8, ring))
    # The gills glow through at the shoulder; shadow behind the gill cover.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, ROSE, 0.55 * step(0.75, 0.0, behind) * step(0.8, 1.6, k) * step(5.8, 5.0, k))
    colour *= (1 - 0.32 * step(0.22, 0.02, behind) * step(1.1, 1.9, k) * step(5.9, 5.0, k))[..., None]
    # root of the pectoral
    colour = mix(colour, (246, 226, 214), 0.7 * blob(d, y, (0.80, -0.01), (0.075, 0.15)))

    head = paint_head(x, y, d, k, ring, t)
    return mix(colour, head, 1.0 * (ring <= GILL_RING))


def paint_head(x, y, d, k, ring, t):
    """Clear skin over fine bones: greyish on the crown and the bill, red with blood at the gills."""
    crown = np.interp(d, [0.03, 0.15, 0.28, 0.42, 0.57, 0.70], [0.145, 0.175, 0.198, 0.212, 0.219, 0.224])
    floor = np.interp(d, [0.03, 0.15, 0.28, 0.42, 0.57, 0.70], [0.096, 0.064, 0.020, -0.08, -0.135, -0.148])
    fall = np.clip((crown - y) / (crown - floor), 0, 1)
    head = ramp(fall + 0.10 * (noise(d * 11, t * 7, 11) - 0.5), [0.0, 0.10, 0.28, 0.50, 0.80, 1.0],
                [(150, 154, 166), (166, 170, 180), (212, 210, 214), (242, 232, 234), (248, 238, 240), (232, 230, 234)])
    side = step(1.0, 1.5, k)
    # The bill is thin and shows the least colour; the brain shimmers through the crown behind the eyes.
    head = mix(head, (186, 188, 196), 0.45 * step(0.26, 0.05, d) * step(3.6, 2.2, k))
    head = mix(head, (212, 160, 164), 0.42 * blob(d, x, (0.47, 0.0), (0.10, 0.055)) * step(1.6, 0.9, k))
    head *= (1 - 0.13 * step(0.016, 0.006, np.abs(x - 0.026 - 0.02 * step(0.1, 0.4, d))) * step(1.05, 0.9, k) * (d > 0.07) * (d < 0.36))[..., None]
    # Blood: on the cheek as a flush, under the gill cover as a glow that is deepest at the comb of the gills.
    head = mix(head, ROSE, 0.60 * blob(d, y, (0.47, 0.02), (0.17, 0.16)) * side)
    glow = blob(d, y, (0.625, -0.005), (0.115, 0.150))
    head = mix(head, BLOOD, 0.52 * glow * side)
    comb = np.abs((np.hypot(d - 0.44, (y - 0.02) * 0.8) / 0.030) % 1 - 0.5) > 0.27
    head = mix(head, (226, 112, 114), 0.34 * glow * comb * side)

    # Relief: socket of the eye, the bony strut across the cheek, the edge of the preopercle.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (126, 116, 128), 0.55 * step(1.52, 1.16, socket) * step(0.6, 1.1, k))
    head = mix(head, (252, 244, 238), 0.60 * line(d, y, [(0.27, 0.060), (0.36, 0.066), (0.46, 0.080), (0.555, 0.066)], 0.0055) * side)
    edge = ring - PREOPERCLE
    low = step(1.6, 2.2, k)
    head = mix(head, (252, 242, 236), 0.60 * low * step(-0.20, -0.08, edge) * (edge < 0))
    head *= (1 - 0.22 * low * (edge >= 0) * step(0.22, 0.04, edge))[..., None]
    # The large pores of the sense organs, which look like windows in the skull.
    for at, size in (((0.115, 0.120), (0.022, 0.013)), ((0.185, 0.122), (0.023, 0.015)), ((0.250, 0.098), (0.021, 0.016)), ((0.325, 0.046), (0.024, 0.013)),
                     ((0.400, 0.042), (0.025, 0.017)), ((0.470, 0.034), (0.022, 0.020)), ((0.510, -0.018), (0.018, 0.024)), ((0.480, -0.066), (0.024, 0.016))):
        head = mix(head, (150, 134, 144), 0.52 * step(1.15, 0.75, np.hypot((d - at[0]) / size[0], (y - at[1]) / size[1])) * side)
    # nostril
    head = mix(head, (70, 66, 80), 0.75 * step(0.012, 0.007, np.hypot(d - 0.215, y - 0.160)) * step(0.9, 1.1, k))
    # The gill cover ends in a thin pale hem.
    head = mix(head, (248, 236, 230), 0.75 * step(0.80, 0.88, edge) * step(1.3, 1.9, k))
    # rays of the gill membrane at the throat
    head *= (1 - 0.05 * (((t * 30) % 1) < 0.35) * step(4.2, 4.6, k) * (d > 0.42))[..., None]

    # Upper lip: a pale roll along the long mouth with a crease above it and a dark edge below.
    lips = np.interp(d, [0.03, 0.15, 0.28, 0.425], [0.096, 0.064, 0.020, -0.024])
    over = y - lips
    snout = (d < 0.445) * (k > 0.9) * (k < LIP + 0.02)
    head = mix(head, (250, 238, 228), 0.75 * snout * step(0.026, 0.020, over))
    head = mix(head, (164, 142, 146), 0.60 * snout * step(0.0065, 0.0035, np.abs(over - 0.0275)) * step(0.04, 0.10, d))
    head = mix(head, (120, 82, 88), 0.75 * snout * step(0.0075, 0.0045, over))
    return head * np.interp(k, [0.0, 0.94, 1.06, 2.0, 3.0, 4.0, 6.0], [0.97, 1.0, 1.0, 1.02, 1.02, 0.98, 0.98])[..., None]


def paint_jaw(attrs):
    """Pale and thin-boned, rimmed with rose, with a row of pores along its side."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.30, 1.9, 2.1, 3.0, 4.0], [(214, 172, 172), (250, 242, 242), (250, 242, 244), (246, 240, 246), (242, 238, 246), (228, 230, 238)])
    colour = mix(colour, ROSE, 0.25 * step(0.12, 0.40, d) * step(1.4, 2.2, k))
    colour = mix(colour, (150, 134, 144), 0.34 * step(1.1, 0.8, np.hypot((((d - 0.03) / 0.075) % 1 - 0.5) / 0.22, (k - 2.4) / 0.26)) * (d > 0.05))
    return mix(colour, (166, 162, 170), 0.45 * step(0.05, 0.0, d) * step(1.3, 1.8, k))


def paint_eye(attrs):
    """A large dark pupil in a golden ring that turns orange-red towards its edge."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.58, 0.68, 0.80, 0.90], [(250, 220, 136), (242, 190, 92), (226, 138, 72), (150, 92, 92)])
    colour = np.where((radius < 0.57)[..., None], (18, 18, 28), colour)
    colour = np.where((radius > 0.93)[..., None], (122, 108, 120), colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.12)[..., None], (250, 250, 250), colour), np.ones(a.shape, bool)


# Fins: a clear membrane cannot be drawn see-through. An upright sheet gets little light, so this cool grey comes out near
# the colour of the water, and the pale rays stand before it.
MEMBRANE = [(212, 214, 222), (168, 188, 206), (150, 176, 198), (154, 182, 204)]
RAY = [(250, 244, 248), (238, 242, 252), (226, 238, 253), (216, 233, 251)]
STOPS = [0.0, 0.18, 0.60, 1.0]


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def glassy(m, half, notch):
    """Rays over a clear membrane, which ends short of their tips by `notch` of their length."""
    colour = ramp(m.along, STOPS, MEMBRANE)
    colour = mix(colour, (206, 214, 222), 0.30 * step(0.34, 0.5, np.abs(m.across - 0.5)))
    rays = (m.ray < half) & (m.along <= 1.0)
    colour = np.where(rays[..., None], ramp(m.along, STOPS, RAY), colour)
    return colour, (m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.6)) | (rays & (m.along > 0.02))


FIN_PAINTERS = {
    "dorsal_1": lambda m: glassy(m, 0.0058, 0.20),
    "dorsal_2": lambda m: glassy(m, 0.0058, 0.12),
    "anal": lambda m: glassy(m, 0.0058, 0.12),
    "caudal": lambda m: glassy(m, 0.0056, 0.08),
    "pectoral": lambda m: glassy(m, np.interp(m.along, [0.0, 0.6, 1.0], [0.0100, 0.0085, 0.0065]), np.interp(m.position, [0.0, 0.25, 0.6, 1.0], [0.14, 0.28, 0.42, 0.46])),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["mouth"]
    depth, across = np.meshgrid(np.linspace(0, 1, MOUTH_DEPTH), np.linspace(0, 1, 10))
    lining = ramp(depth, [0.0, 0.3, 0.7, 1.0], [(240, 208, 200), (232, 176, 170), (206, 124, 122), (134, 66, 72)])
    lining = mix(lining, (246, 232, 224), 0.6 * step(0.80, 0.95, across) * step(0.95, 0.7, depth))
    colour[py:py + 10, px:px + MOUTH_DEPTH], alpha[py:py + 10, px:px + MOUTH_DEPTH] = lining, True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (206, 132, 126), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    part, solid = paint_eye(attrs)
    colour[mask], alpha[mask] = part[mask], solid[mask]
    x, y = LAYOUT["eye"]
    box = slice(y - 1, y + EYE_SIZE + 1), slice(x - 1, x + EYE_SIZE + 1)
    colour[box], alpha[box] = paintkit.bleed(colour[box], alpha[box], 1)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Hanging in the water on its great fins, spread like a parachute: it sinks slowly, and a soft stroke lifts it again.
    idle = animkit.Clip(4.0, 32)
    idle.track("root", "position", lambda phase: (0, 0.055 * sine(phase, 1, 0), 0))
    idle.rotate("body", lambda phase: (1.4 * sine(phase, 1, 70), 0, 0))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * sine(phase, 2, 0), 0, 0))
    for bone, amplitude, lag in (("rear", 0.8, 60), ("tail", 1.6, 110), ("caudal_fin", 2.4, 165)):
        idle.rotate(bone, lambda phase, a=amplitude, l=lag: (0, a * sine(phase, 1, l), 0))
    for side, sign in sides:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-24 + 3 * sine(phase, 1, 60)), s * (20 + 7 * sine(phase, 1, 100))))
    clips["idle"] = idle

    # Cruising: a slow wave of the hind body, the fans half spread.
    swim = animkit.Clip(0.8, 20)
    for bone, amplitude, lag in (("body", -1.8, 0), ("rear", 6.0, 55), ("tail", 9.0, 110), ("caudal_fin", 12.0, 165)):
        swim.rotate(bone, lambda phase, a=amplitude, l=lag: (0, a * sine(phase, 1, l), 0))
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (2 + 3 * sine(phase, 1, 30)), s * (6 + 4 * sine(phase, 1, 100))))
    clips["swim"] = swim

    # A burst: all fins laid down, the fans pressed to the body.
    dart = animkit.Clip(0.24, 12)
    for bone, amplitude, lag in (("body", -4.5, 0), ("rear", 13.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 165)):
        dart.rotate(bone, lambda phase, a=amplitude, l=lag: (0, a * sine(phase, 1, l), 0))
    for side, sign in sides:
        dart.hold(f"pectoral_{side}", "rotation", (-6, sign * 35, sign * -36))
        dart.hold(f"pectoral_{side}", "position", (sign * -0.018, 0, 0))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.80, 1))
    for bone in ("dorsal_fin_1", "dorsal_fin_2", "dorsal_fin_2_end", "anal_fin", "anal_fin_end"):
        dart.hold(bone, "scale", (1, 0.55, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: bursts in which head and tail lift and slap back, then a pause.
    flop = animkit.Clip(1.4, 34)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.26 + 0.09 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -27, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 21 - 16 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holds the wide mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
