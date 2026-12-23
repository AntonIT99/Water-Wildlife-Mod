"""Guppy, wild form (Poecilia reticulata): model, both textures and animations.

    python tools/species/guppy.py            writes the four asset files
    python tools/species/guppy.py --layout   writes textures that show the layout instead

A fish of 4 cm total length at real size: 16 units to the block, so 0.64 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline is measured from a living
female and a living male, both exactly from the side.

One model carries two textures. Females are plump and olive grey with a net of dark scale edges, clear fins
and a dark spot above the vent. Males are smaller and slimmer, with spots of orange, black and shining blue
green, a coloured tail, a longer dorsal fin and an anal fin that has become a thin rod. The body is that
of a female a little less full, and the male's paint makes it look slimmer. The sheets of the fins are
large enough for either sex, and each texture cuts its own fins out of them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "guppy"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 128
LENGTH = 0.64
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 16.2            # height of the lower lip, which puts the belly at y = 0.03
MIDDLE = SNOUT - 0.8    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -0.7, 2.15),
    (0.8, 2.0, -1.3, 2.60),
    (2.6, 3.0, -2.3, 3.45),
    (4.5, 3.8, -3.1, 4.10),
    (7.6, 4.8, -4.6, 4.85),
    (12.5, 6.0, -6.7, 5.35),
    (16.5, 7.0, -8.5, 5.70),
    (22.0, 8.2, -10.6, 6.10),
    (26.0, 8.9, -11.4, 6.25),
    (31.0, 9.4, -11.7, 6.20),
    (36.0, 9.7, -11.3, 5.90),
    (42.0, 9.8, -10.0, 5.40),
    (46.5, 9.3, -8.4, 4.85),
    (51.5, 8.2, -6.9, 4.25),
    (57.0, 6.9, -6.0, 3.60),
    (62.0, 6.0, -5.7, 3.00),
    (67.0, 5.3, -5.7, 2.40),
    (72.0, 5.0, -6.0, 1.60),
    (76.0, 5.1, -6.2, 0.0),
])
MOUTH_CORNER = 2.6
JOINTS = (42.0, 62.0, 72.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT - 0.5                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.42, 0.030), (0.74, 0.130), (0.94, 0.320), (1.00, 0.640), (0.68, 0.915)]
REAR_SHAPE = [(0.42, 0.030), (0.72, 0.125), (0.92, 0.300), (1.00, 0.600), (0.66, 0.900)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.540), (1.00, 0.540), (0.78, 0.900)]    # four facets are enough at the tail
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
    """Height of the line where the jaws meet. It opens at the top of the snout and falls steeply."""
    return SNOUT + 0.75 - np.asarray(d) * 2.0 / MOUTH_CORNER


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
EYE = dict(d=7.7, y=SNOUT + 0.35, radius=3.0)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.50, 0.05), (0.86, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.02), (0.88, 0.12), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [12.0, 11.0], [(0.48, 0.020), (0.86, 0.130), (0.95, 0.42), (1.0, 0.68), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.015), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([15.0, 15.2, 15.8, 16.8, 17.3, 16.4, 14.6], [(0.42, 0.030), (0.78, 0.140), (0.97, 0.350), (1.03, 0.640), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(76.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.3, -0.3, 0.1, 0.1, -0.6, -1.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(22.5, BODY_SHAPE),
        section(31.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(51.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (236, 2), "eye": (332, 2), "jaw": (332, 36), "mouth": (332, 56), "gills": (342, 56),
          "dorsal": (2, 86), "anal": (84, 86), "pelvic": (154, 86), "pectoral": (196, 86)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (44.0, 51.6)
ANAL_BASE = (45.2, 53.6)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def dorsal_rays(form):
    """The female's a rounded fan; the male's lower, longer and drawn out backwards to a point."""
    if form == "male":
        return standing(DORSAL_BASE, top, [(48.6, 17.4), (52.0, 18.6), (56.4, 17.0), (61.2, 14.9), (65.4, 12.4), (62.0, 10.7), (58.6, 9.4)], 8)
    return standing(DORSAL_BASE, top, [(47.4, 17.6), (49.6, 19.5), (52.8, 19.9), (56.0, 18.2), (57.9, 15.0), (57.6, 11.8), (56.2, 9.6)], 8)


def anal_rays():
    """Of the female: pointed, with a straight rear edge. The male's rod is `ROD`."""
    return standing(ANAL_BASE, bot, [(55.6, -12.0), (59.6, -12.8), (60.8, -11.9), (60.6, -9.8), (59.4, -7.6), (58.2, -6.3)], 7)


# The male's anal fin, the gonopodium: from its root in front of the vent straight backwards.
ROD = [(45.4, -8.4), (47.6, -9.5), (54.0, -9.8), (61.0, -9.9)]
ROD_HALF = ([0.0, 0.12, 0.33, 0.80, 1.0], [1.7, 1.25, 0.72, 0.62, 0.36])     # half its breadth along it


def caudal_rays(form):
    """A rounded fan. The male's is higher, and the upper rays are the longest."""
    ts = np.linspace(-1, 1, 15)
    if form == "male":
        far = np.interp(ts, [-1.0, -0.8, -0.4, 0.0, 0.5, 0.75, 0.9, 1.0], [90.0, 93.8, 97.4, 98.6, 98.8, 99.3, 100.0, 97.6])
        high = np.interp(ts, [-1.0, -0.8, -0.4, 0.0, 0.5, 0.9, 1.0], [-10.9, -9.9, -5.0, 0.0, 6.2, 9.6, 10.7])
    else:
        far = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [100.0, 99.3, 97.2, 94.0, 90.8])
        high = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [0.0, 3.6, 6.7, 8.8, 9.2]) * np.sign(ts)
    return [((72.6, AXIS + 5.1 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(11.4, 2.6), (12.4, 1.2), (12.0, -1.2), (10.0, -3.2), (7.6, -4.0)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.4, -1.4, 6), tips)]


def pelvic_rays():
    tips = spread([(8.2, 1.8), (8.8, 0.6), (8.0, -1.0), (6.0, -2.0)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.9, -0.9, 4), tips)]


def rays(form):
    return {"dorsal": dorsal_rays(form), "anal": anal_rays(), "caudal": caudal_rays(form), "pectoral": pectoral_rays(), "pelvic": pelvic_rays()}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y).
    Those of dorsal and tail fin reach round the fins of both sexes."""
    more = dict(pad=0.4, embed=1.5)
    back = [((d, float(top(d))), (p, SNOUT + q)) for d, (p, q) in zip((43.8, 47.2, 51.9), [(46.6, 18.6), (52.6, 20.6), (65.8, 12.2)])]
    back.append(((52.6, float(top(52.6))), (61.0, SNOUT + 8.4)))
    both = [(a, (max(one[0], other[0]), max(one[1], other[1], key=lambda y: abs(y - AXIS)))) for (a, one), (_, other) in zip(caudal_rays("male"), caudal_rays("female"))]
    return {
        "dorsal": Fin(back, [0, 1, 2, 3], pad=0.2, embed=1.6),
        "anal": Fin(anal_rays(), [0, 3, 6], **more),
        "caudal": Fin(both, [0, 4, 7, 10, 14], pad=0.3, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 5], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.3, SNOUT - 3.4, z(18.4)])
PECTORAL_ALONG = unit([0.42, -0.14, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.6, SNOUT - 10.7, z(36.0)])
PELVIC_ALONG = unit([0.20, -0.22, 0.95])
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
# The game halves the light on a flank that faces east or west, so everything is painted much brighter than
# it shall look, the silver close to white.

# From the back to the belly: the scales themselves, and the net of their edges.
SKIN = {
    "female": (([0.00, 0.09, 0.18, 0.32, 0.46, 0.60, 0.74, 1.00],
                [(106, 98, 64), (118, 110, 74), (156, 146, 104), (182, 174, 132), (200, 192, 150), (230, 222, 188), (252, 248, 230), (255, 252, 240)]),
               ([0.00, 0.09, 0.18, 0.32, 0.46, 0.60, 0.74, 1.00],
                [(72, 64, 38), (78, 68, 42), (92, 80, 50), (104, 90, 58), (122, 106, 72), (176, 160, 122), (234, 226, 202), (246, 242, 226)])),
    "male": (([0.00, 0.09, 0.18, 0.32, 0.46, 0.60, 0.74, 0.86, 1.00],
              [(106, 100, 62), (118, 112, 72), (158, 150, 104), (184, 176, 132), (198, 192, 154), (222, 218, 190), (244, 238, 216), (196, 186, 156), (164, 154, 126)]),
             ([0.00, 0.09, 0.18, 0.32, 0.46, 0.60, 0.74, 0.86, 1.00],
              [(74, 68, 40), (80, 72, 44), (98, 88, 56), (118, 106, 72), (138, 126, 92), (186, 178, 148), (226, 218, 192), (184, 174, 144), (154, 144, 116)])),
}
SCALE, ROW = 8, 4       # length of a scale and distance of the rows of scales, in texels
ORANGE, GLOW = np.array((255.0, 128, 22)), np.array((255.0, 164, 36))
BLACK = (22, 20, 28)
BLUE, GREEN = (92, 168, 255), (96, 246, 218)


def scales():
    """The scale each texel belongs to: the texels to its rear edge, the numbers of column and row, and how far
    away its middle lies along the texture and across it. Every other row is shifted by half a scale, and the
    rounded rear edges of neighbouring rows meet, which draws the net of diamonds."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        shift = 0.5 * (j % 2)
        reach = 1 - 0.5 * np.abs(row - j) ** 1.35
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([(i + shift + reach - xs / SCALE) * SCALE, i, j, (i + shift + 0.5) * SCALE - xs, j * ROW + 1 - ys])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a narrow soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    male = form == "male"
    rim, i, j, dx, dy = scales()
    chance = paintkit.cell_random(i, j, 5)
    plate, net = ramp(t, *SKIN[form][0]), ramp(t, *SKIN[form][1])
    plate = plate * (1 + 0.08 * (chance - 0.5))[..., None]
    edge = rim <= 1.0
    middle = d + dx / DENSITY, h - dy / DENSITY      # of the scale, for marks that go by whole scales
    if not male:    # a cold silver shine on the scales of the upper flank, fading towards belly and tail
        shine = step(0.17, 0.25, t) * step(0.60, 0.42, t) * step(16, 23, d) * step(76, 54, d) * (0.75 + 0.5 * (chance - 0.5))
        plate = mix(plate, (232, 244, 255), 0.80 * shine)
    colour = mix(plate, net, edge * (0.50 if male else 0.62))
    colour = male_colours(colour, d, h, t, middle, chance, edge) if male else female_colours(colour, d, h, middle)

    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.24 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.2, ring) * (k > 3.0))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


def female_colours(colour, d, h, middle):
    """The belly shines through pale in front of the dark spot above the vent."""
    colour = mix(colour, (255, 248, 214), 0.85 * spot(d, h, (35.4, -5.2), (3.0, 4.4), -18, 0.35))
    ragged = 0.35 * (noise(d * 0.9, h * 0.9, 31) - 0.5)
    gravid = np.maximum(spot(d, h, (42.4, -6.2), (3.7 + ragged, 2.6 + ragged), 24, 0.42), 0.8 * spot(d, h, (40.6, -4.2), (2.0, 2.6), -20, 0.5))
    colour = mix(colour, (84, 76, 88), 0.86 * gravid)
    # the root of the tail fin is a little dusky
    return mix(colour, (150, 132, 86), 0.40 * step(72.5, 75, d))


def male_colours(colour, d, h, t, middle, chance, edge):
    """Few, large patches: no two males are alike, but orange, black and a shining blue green belong to all."""
    lit = (1 - 0.18 * edge)[..., None]
    near = 0.45 * d + 0.55 * middle[0], 0.45 * h + 0.55 * middle[1]     # frayed along the scales, but round as a whole
    # the shine: green behind the gill cover, blue towards the tail, breaking up into single scales
    shine = np.maximum(spot(*near, (36.5, -3.9), (10.0, 3.7), 6, 0.35), spot(*near, (65.2, -0.7), (10.4, 4.3), 0, 0.35))
    shine = np.where(shine > 0.75, 1.0, np.where(shine + 0.7 * (chance - 0.5) > 0.4, 0.55, 0.0)) * (0.92 + 0.16 * (chance - 0.5)) * (t > 0.23) * (t < 0.84)
    colour = mix(colour, ramp(d, [27, 36, 43, 56, 70], [(120, 246, 190), GREEN, (112, 214, 255), BLUE, (104, 210, 255)]) * lit, 0.88 * shine)
    colour = mix(colour, (255, 252, 238) * lit, 0.90 * (spot(*near, (47.4, -2.4), (3.8, 1.9), 8) > 0.5))
    colour = mix(colour, (255, 246, 212), 0.85 * spot(d, h, (26.5, -8.0), (8.5, 1.7), -8, 0.3))
    # orange along the upper flank and before the tail
    for at, size, turn in (((35.4, 2.9), (7.2, 2.35), 2), ((55.2, -2.0), (4.8, 2.7), 6)):
        colour = np.where((spot(*near, at, size, turn) > 0.5)[..., None], ORANGE * lit, colour)
    colour = np.where((spot(*near, (35.4, 2.9), (4.8, 1.3), 2) > 0.5)[..., None], GLOW * lit, colour)
    # the round black spot behind the gill cover, and a smaller one at the root of the tail
    for at, size, seed in (((25.0, -0.2), (2.3, 2.25), 41), ((67.6, 0.9), (1.9, 1.85), 43)):
        ragged = 1 + 0.25 * (noise(d * 1.1, h * 1.1, seed) - 0.5)
        colour = mix(colour, BLACK, 0.96 * (np.hypot((d - at[0]) / size[0], (h - at[1]) / size[1]) < ragged))
    return colour


CROWN = {"female": [(104, 96, 62), (114, 106, 72), (146, 136, 98), (188, 178, 140), (232, 226, 200), (252, 246, 228), (255, 250, 236)],
         "male": [(104, 96, 60), (114, 106, 70), (146, 136, 94), (184, 174, 136), (228, 222, 200), (250, 244, 226), (226, 218, 194)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth: an olive crown, a silver cheek, a gill cover with a green shine."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (150, 134, 92), 0.65 * step(4.6, 3.0, d))      # the dusky snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-6.6, -5.4, -3.4, -1.0, 1.4, 3.0], [9.4, 11.0, 12.0, 12.3, 12.3, 12.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.2) & (h > -7.4)
    plate = np.hypot((d - 14.6) / 2.4, (h + 1.8) / 3.6)
    head = mix(head, (186, 246, 214) if male else (226, 240, 204), 0.80 * behind * sides * step(1.2, 0.6, plate))
    head = mix(head, (146, 128, 92), 0.60 * sides * step(0.50, 0.20, crease))
    head = mix(head, (255, 250, 236), 0.75 * sides * spot(d, h, (9.4, -3.6), (2.2, 1.1), -30, 0.3))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (250, 236, 210), 0.5 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 5.6))
    head = mix(head, (124, 102, 72), 0.75 * (ring > GILL_RING - 0.11) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (72, 62, 42), 0.8 * (np.hypot((d - 3.9) / 0.42, (h - 2.3) / 0.34) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (188, 170, 128), 0.80 * (d < 2.8) * (above > 0) * (above < 1.0))
    return mix(head, (76, 60, 44), 0.85 * (d < 2.9) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(190, 172, 130), (190, 172, 130), (226, 214, 180), (244, 236, 214)])
    return mix(colour, (76, 60, 44), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil, a thin golden ring around it, a silver iris that is dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(244, 244, 240), (226, 222, 208), (186, 170, 130), (128, 112, 76)])
    iris = mix(iris, (250, 200, 120), 0.75 * (radius < 0.62))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(222, 214, 184), (176, 164, 124), (104, 94, 62)])
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.50)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = dict(base=(196, 190, 154), clear=(220, 228, 216), ray=(168, 172, 152), front=(150, 146, 118))


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.30, 1.0], [FIN["base"], FIN["clear"], FIN["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, FIN["ray"], 0.55 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, FIN["ray"], 0.28 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))


def paint_dorsal(form, m, p, q):
    colour = membrane(m, 7)
    if form == "male":      # yellowish, with a dusky margin
        colour = mix(colour, (240, 214, 120), 0.55 * step(1.0, 0.3, m.along))
        colour = mix(colour, (92, 84, 62), 0.60 * step(0.84, 0.94, m.along))
    return mix(colour, FIN["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m, p, q):
    if form == "male":
        way, along = polyline_distance(p, q - SNOUT, ROD)
        colour = ramp(along, [0.0, 0.3, 1.0], [(214, 200, 158), (228, 218, 184), (186, 172, 134)])
        return mix(colour, (150, 136, 100), 0.55 * (q - SNOUT < -9.95) * (along > 0.34))
    return mix(membrane(m, 11), FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(m, 13)
    if form == "female":
        colour = mix(colour, (164, 148, 104), 0.45 * step(0.16, 0.0, m.along))
        return mix(colour, FIN["front"], 0.45 * step(0.90, 0.99, outer))
    up = m.position         # 0 at the lower edge, 1 at the upper one
    lines = 1 - 0.14 * (np.minimum(m.across, 1 - m.across) * m.gap < 0.24)[..., None]
    colour = mix(colour, (236, 222, 150), 0.50 * step(0.9, 0.2, m.along))
    # orange out of the root, drawn out like flames between the rays, and yellow in its heart
    flame = np.interp(up, [0.18, 0.30, 0.50, 0.70, 0.80], [0.14, 0.40, 0.56, 0.62, 0.50]) * (0.72 + 0.56 * paintkit.cell_random(m.cell, 0, 9))
    colour = np.where(((m.along < flame) & (up > 0.19) & (up < 0.80))[..., None], ORANGE * lines, colour)
    colour = np.where(((m.along < 0.55 * flame) & (m.along > 0.10) & (up > 0.36) & (up < 0.72))[..., None], GLOW * lines, colour)
    # a white streak below the dark upper edge, and a dark lower edge
    colour = mix(colour, (255, 252, 238), step(0.775, 0.80, up) * step(0.955, 0.93, up) * step(0.94, 0.88, m.along))
    return mix(colour, (52, 46, 44), 0.85 * np.maximum(step(0.93, 0.955, up), step(0.075, 0.04, up)))


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(m, seed) * 0.84
    return mix(colour, FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m, p, q: paint_paired(form, m, 17), "pelvic": lambda form, m, p, q: paint_paired(form, m, 19)}
PLAIN = {"mouth": (112, 80, 62), "gills": (128, 100, 78)}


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
        place = paintkit.FinMap(p, q, rays(form)[name])
        shown = place.inside & (place.along <= 1)
        if name == "anal" and form == "male":
            way, along = polyline_distance(p, q - SNOUT, ROD)
            shown = way < np.interp(along, *ROD_HALF)
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > 1    # no texel stands out alone
        colour[mask], alpha[mask] = painter(form, place, p, q)[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins are never still, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.0, 80)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 2.2, 45), ("tail", 3.8, 95), ("caudal_fin", 6.5, 145)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two and a half lengths a second: quick small beats of the rear half, the pectorals busy.
    swim = animkit.Clip(0.6, 36)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 5.5, 50), ("tail", 8.0, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 14 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 3 * sine(phase, 2, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: eight beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.25, 16)
    animkit.yaw_wave(dart, [("body", 4.2, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 8, 0))
    dart.hold("dorsal_fin_2", "rotation", (-18, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.6 * UNIT, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
