"""Sailfin molly, wild form (Poecilia latipinna): model, both textures and animations.

    python tools/species/sailfin_molly.py            writes the four asset files
    python tools/species/sailfin_molly.py --layout   writes textures that show the layout instead

A fish of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline is measured from three males
and two females, all exactly from the side and turned so that snout and tail lie on one level.

One model carries two textures. Females are grey olive with rows of small dark dots, a deep belly and small
plain fins. Males have an orange head, rows of black dashes between shining blue green scales, a sail on the
back that begins ahead of the pelvic fins, a broad orange and black tail and an anal fin that has become a
thin rod. The body lies between the two, a little deeper than a male's. The sheets of the fins have the size
of the male's, and each texture cuts its own fins out of them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "sailfin_molly"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 256
LENGTH = 1.12
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 17.4            # height of the lower lip, which puts the lower tip of the tail fin just above the origin
MIDDLE = SNOUT - 0.4    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -0.8, 1.9),
    (0.8, 1.8, -1.3, 2.3),
    (2.8, 3.0, -2.4, 3.2),
    (5.0, 4.3, -3.9, 4.0),
    (9.4, 6.7, -6.6, 5.0),
    (14.5, 9.2, -9.2, 5.8),
    (18.5, 10.8, -10.7, 6.2),
    (25.0, 12.7, -12.4, 6.7),
    (32.0, 13.6, -13.3, 6.8),
    (40.0, 13.5, -13.3, 6.4),
    (46.0, 12.7, -12.5, 5.8),
    (51.0, 11.6, -11.2, 5.2),
    (58.5, 9.6, -9.6, 4.2),
    (66.0, 8.0, -8.7, 3.2),
    (75.0, 7.2, -8.2, 1.9),
    (79.0, 7.3, -8.3, 0.0),
])
MOUTH_CORNER = 2.8
JOINTS = (51.0, 66.0, 75.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.5                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.40, 0.035), (0.75, 0.155), (0.95, 0.370), (1.00, 0.700), (0.68, 0.920)]
REAR_SHAPE = [(0.42, 0.035), (0.74, 0.150), (0.94, 0.350), (1.00, 0.680), (0.68, 0.915)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.600), (1.00, 0.600), (0.80, 0.910)]    # four facets are enough at the tail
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
    return SNOUT + 0.6 - np.asarray(d) * 1.9 / MOUTH_CORNER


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
CHEEK_AT = 14.5
EYE = dict(d=9.6, y=SNOUT + 0.3, radius=2.95)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.50, 0.05), (0.86, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.02), (0.88, 0.12), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [14.0, 13.0], [(0.48, 0.020), (0.86, 0.130), (0.95, 0.42), (1.0, 0.68), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.015), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([17.2, 17.5, 18.4, 19.6, 20.2, 19.0, 16.8], [(0.42, 0.030), (0.78, 0.140), (0.97, 0.350), (1.03, 0.640), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(79.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.3, -0.3, 0.1, 0.1, -0.6, -1.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(25.5, BODY_SHAPE),
        section(32.0, BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 9, 11, 12

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (250, 2), "eye": (346, 2), "jaw": (346, 38), "mouth": (346, 60), "gills": (356, 60),
          "dorsal": (2, 126), "anal": (160, 126), "pelvic": (160, 160), "pectoral": (200, 160)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SAIL_BASE = (27.0, 58.5)            # the male's dorsal fin
DORSAL_BASE = (31.0, 52.0)          # the female's
ANAL_BASE = (51.4, 58.8)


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
    """The male's sail stands higher than the body is deep at the tail; the female's fin is low and rounded."""
    if form == "male":
        return standing(SAIL_BASE, top, [(31.0, 31.0), (38.0, 33.0), (45.0, 32.8), (53.0, 30.4), (61.0, 26.8), (68.0, 22.4), (72.6, 18.0), (71.4, 14.6), (67.0, 11.6)], 14)
    return standing(DORSAL_BASE, top, [(35.0, 20.0), (39.4, 21.9), (45.0, 21.4), (51.4, 19.2), (57.0, 16.0), (59.0, 13.6), (57.4, 11.4)], 12)


def anal_rays():
    """Of the female: pointed, with a straight rear edge. The male's rod is `ROD`."""
    return standing(ANAL_BASE, bot, [(57.6, -16.2), (61.4, -16.6), (64.4, -15.0), (65.2, -12.9), (64.4, -10.7)], 8)


# The male's anal fin, the gonopodium: from its root in front of the vent straight backwards, close to the belly.
ROD = [(45.6, -11.6), (47.6, -13.5), (53.0, -13.8), (60.0, -13.2)]
ROD_HALF = ([0.0, 0.12, 0.33, 0.80, 1.0], [1.5, 1.1, 0.66, 0.56, 0.34])     # half its breadth along it


def caudal_rays(form):
    """A broad rounded fan; the male's is higher and hangs a little low."""
    ts = np.linspace(-1, 1, 17)
    if form == "male":
        far = np.interp(ts, [-1.0, -0.85, -0.6, -0.3, 0.0, 0.3, 0.6, 0.85, 1.0], [86.6, 92.0, 96.4, 99.3, 100.0, 99.6, 97.0, 92.8, 87.6])
        high = np.interp(ts, [-1.0, -0.85, -0.6, -0.3, 0.0, 0.3, 0.6, 0.85, 1.0], [-16.6, -15.2, -10.6, -5.2, -0.2, 4.6, 9.6, 13.6, 15.2])
    else:
        far = np.interp(np.abs(ts), [0.0, 0.3, 0.6, 0.85, 1.0], [98.4, 98.0, 96.4, 93.4, 89.6])
        high = np.interp(np.abs(ts), [0.0, 0.3, 0.6, 0.85, 1.0], [0.0, 3.7, 7.4, 10.2, 11.2]) * np.sign(ts)
    return [((75.6, AXIS + 7.0 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(13.0, 2.8), (14.2, 1.2), (13.6, -1.4), (11.2, -3.6), (8.2, -4.6)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.4, -1.4, 6), tips)]


def pelvic_rays():
    tips = spread([(8.2, 1.8), (8.8, 0.6), (8.0, -1.0), (6.0, -2.0)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.9, -0.9, 4), tips)]


def rays(form):
    return {"dorsal": dorsal_rays(form), "anal": anal_rays(), "caudal": caudal_rays(form), "pectoral": pectoral_rays(), "pelvic": pelvic_rays()}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y).
    Those of dorsal, tail and anal fin reach round the fins of both sexes."""
    more = dict(pad=0.4, embed=1.5)
    under = [((d, float(bot(d))), (p, SNOUT + q)) for d, (p, q) in zip((45.4, 51.2, 59.0), [(48.0, -14.6), (57.2, -16.6), (65.4, -14.4)])]
    under.append(((60.0, float(bot(60.0))), (65.0, SNOUT - 10.0)))
    return {
        "dorsal": Fin(dorsal_rays("male"), [0, 3, 7, 10, 13], pad=0.3, embed=2.2),
        "anal": Fin(under, [0, 1, 2, 3], pad=0.3, embed=1.7),
        "caudal": Fin(caudal_rays("male"), [0, 3, 8, 13, 16], pad=0.3, embed=1.8),
        "pectoral": Fin(pectoral_rays(), [0, 5], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.7, SNOUT - 4.0, z(21.2)])
PECTORAL_ALONG = unit([0.42, -0.14, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 12.4, z(34.5)])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(SAIL_BASE[0])), float(z(SAIL_BASE[0]))))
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
        inner = (ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, 2.4)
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.015)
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
    "female": ([0.00, 0.08, 0.18, 0.32, 0.46, 0.60, 0.74, 1.00],
               [(108, 104, 72), (122, 118, 82), (186, 180, 132), (224, 218, 172), (242, 238, 202), (255, 250, 220), (255, 250, 220), (255, 250, 224)]),
    "male": ([0.00, 0.08, 0.18, 0.32, 0.46, 0.60, 0.74, 0.86, 1.00],
             [(122, 110, 70), (134, 126, 84), (164, 164, 130), (176, 190, 176), (198, 206, 204), (232, 222, 214), (255, 240, 220), (255, 230, 186), (255, 212, 150)]),
}
EDGE = {"female": ([0.0, 0.2, 0.5, 0.75, 1.0], [(76, 72, 46), (124, 116, 78), (174, 164, 124), (228, 220, 196), (246, 242, 226)]),
        "male": ([0.0, 0.2, 0.5, 0.75, 1.0], [(80, 70, 42), (104, 98, 78), (146, 134, 138), (216, 194, 170), (240, 196, 140)])}
DOT = {"female": (62, 58, 48), "male": (48, 40, 44)}
SHINE = ([0.10, 0.22, 0.40, 0.62], [(160, 230, 160), (122, 250, 216), (142, 250, 250), (214, 246, 255)])
ROOT = {"female": (210, 200, 158), "male": (206, 186, 146)}      # of the tail fin
CELL = 8        # texels from scale to scale, along the rows and from row to row: a dash needs that room
ORANGE = np.array((255.0, 150, 44))
BLACK = (34, 30, 38)


def scales():
    """For each texel its place in the cell of its scale, from the front and from above, and the numbers of
    column and row. The rows run straight along the body, and every other one is shifted by half a scale."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    j = (ys + 3) // CELL
    shifted = xs + (CELL // 2) * (j % 2)
    return shifted % CELL, (ys + 3) % CELL, shifted // CELL, j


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
    across, down, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    colour = ramp(t, *SKIN[form]) * (1 + 0.07 * (chance - 0.5))[..., None]
    if male:
        # dusky bars low on the flank, and orange that runs from the throat on along the belly
        bars = step(0.35, 0.8, np.sin((d - 27) * 2 * np.pi / 6.2)) * step(26, 30, d) * step(60, 50, d) * step(0.52, 0.60, t) * step(0.84, 0.72, t)
        colour = mix(colour, (142, 140, 156), 0.34 * bars)
        colour = mix(colour, (255, 184, 92), 0.55 * step(34, 21, d) * step(0.30, 0.60, t))
        colour = mix(colour, (204, 122, 52), 0.90 * step(31, 18, d) * step(0.36, 0.14, t))
    else:
        colour = mix(colour, (244, 240, 196), 0.45 * spot(d, h, (30, -2.0), (12, 6), 0, 0.5))
        # the dark spot of the brood above the vent
        colour = mix(colour, (134, 130, 128), 0.55 * spot(d, h, (46.5, -8.6), (3.6, 2.3), 20, 0.5))

    # The rows: on each scale a dark dash in front, a gleam behind it, and between the rows the edge of the scales.
    on = step(19.5, 24.0, d) * step(0.045, 0.10, t)
    rows = on * step(0.80, 0.68, t) if male else on * step(0.74, 0.56, t)
    # The hind edge of a scale is round: above and below its middle it lies further forward.
    slope = np.abs(down - 3)
    edge = across == 7 - (slope > 1) - (slope > 2) - (slope > 3)
    colour = mix(colour, ramp(t, *EDGE[form]), (0.50 if male else 0.55) * on * step(0.96, 0.80, t) * edge)
    gleam = (across > 3 + (slope > 1)) & (across < 7 - (slope > 1) - (slope > 2)) & (slope < 4)
    if male:
        strength = step(20, 32, d) * (0.76 + 0.24 * chance) * step(0.10, 0.18, t)
        colour = mix(colour, ramp(t, *SHINE), 0.85 * rows * strength * gleam)
        dash = (across <= 3) & (down >= 2) & (down <= 3) | (across >= 1) & (across <= 2) & (down == 4)
    else:
        colour = mix(colour, (246, 252, 255), 0.62 * rows * step(0.12, 0.24, t) * gleam)
        dash = (across <= 2) & (down >= 2) & (down <= 3)
    colour = mix(colour, DOT[form], (0.84 if male else 0.74) * rows * dash)

    # Form, painted softly and alike on both sides: shade behind the gill cover and at the foot of the dorsal fin.
    colour *= (1 - 0.20 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    base = SAIL_BASE if male else DORSAL_BASE
    colour *= (1 - 0.16 * (t < 0.03) * (d > base[0]) * (d < base[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.08 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.2, ring) * (k > 1.8))[..., None]
    # the skin runs out into the rays of the tail fin
    colour = mix(colour, ROOT[form], 0.85 * step(75.0, 78.6, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


CROWN = {"female": [(110, 104, 72), (124, 118, 82), (168, 160, 118), (214, 210, 176), (242, 240, 220), (255, 250, 222), (255, 250, 224)],
         "male": [(176, 96, 40), (190, 104, 42), (226, 134, 54), (252, 170, 78), (255, 186, 100), (255, 172, 78), (255, 158, 62)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth. The male's is orange from the lips to the nape and the throat, the female's olive over silver."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (206, 110, 46) if male else (158, 146, 104), 0.55 * step(5.0, 3.0, d))

    # Cheek, then the gill cover behind the edge of the preopercle, which gleams.
    heights, lengths = [-8.6, -7.0, -4.4, -1.2, 1.8, 4.0], [10.6, 12.6, 13.9, 14.3, 14.3, 13.8]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 4.4) & (h > -9.0)
    plate = np.hypot((d - 17.0) / 2.7, (h + 2.2) / 4.8)
    head = mix(head, (246, 236, 206) if male else (240, 248, 250), 0.80 * behind * sides * step(1.2, 0.6, plate))
    head = mix(head, (255, 214, 84) if male else (250, 236, 158), 0.70 * behind * sides * spot(d, h, (16.8, 1.2), (1.7, 1.9), 0, 0.4))
    if male:
        head = mix(head, (170, 226, 236), 0.75 * behind * sides * spot(d, h, (17.4, -4.0), (1.6, 1.7), 0, 0.4))
    head = mix(head, (150, 88, 46) if male else (140, 130, 100), 0.60 * sides * step(0.50, 0.20, crease))
    head = mix(head, (255, 206, 132) if male else (255, 252, 242), 0.75 * sides * spot(d, h, (11.0, -4.6), (2.6, 1.2), -30, 0.3))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (255, 226, 178) if male else (252, 244, 222), 0.5 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 5.6))
    head = mix(head, (136, 84, 52) if male else (120, 110, 82), 0.70 * (ring > GILL_RING - 0.11) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (92, 52, 28) if male else (72, 64, 46), 0.75 * (np.hypot((d - 4.7) / 0.42, (h - 2.9) / 0.36) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (232, 140, 74) if male else (196, 182, 142), 0.80 * (d < 3.0) * (above > 0) * (above < 1.0))
    return mix(head, (92, 52, 34) if male else (78, 66, 50), 0.85 * (d < 3.1) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    male = form == "male"
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(234, 138, 70), (240, 144, 70), (255, 160, 74), (255, 160, 66)] if male else [(196, 180, 140), (200, 186, 146), (232, 222, 192), (248, 242, 222)])
    return mix(colour, (92, 52, 34) if male else (78, 66, 50), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil in a silver iris that is dusky above, with a pale ring close around the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    male = form == "male"
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(228, 238, 246), (190, 204, 218), (150, 156, 160), (104, 100, 92)])
    iris = mix(iris, (255, 244, 206), 0.85 * (radius < 0.60))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(255, 178, 94), (206, 122, 60), (140, 78, 38)] if male else [(236, 230, 206), (176, 168, 130), (102, 96, 68)])
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = dict(base=(214, 206, 164), clear=(240, 238, 210), ray=(182, 174, 134), front=(156, 148, 112))
SAIL = dict(skin=(255, 246, 218), dark=(74, 66, 86), brown=(138, 100, 66), ray=(162, 146, 124))


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.30, 1.0], [FIN["base"], FIN["clear"], FIN["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, FIN["ray"], 0.55 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, FIN["ray"], 0.28 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))


def paint_dorsal(form, m, p, q):
    if form == "female":
        colour = membrane(m, 7)
        dots = (np.abs(m.across - 0.5) < 0.3) & (np.abs(m.along - 0.34) < 0.07) & (m.cell < 9)
        colour = mix(colour, (128, 120, 88), 0.55 * dots)
        return mix(colour, FIN["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))
    # The sail: at its foot chains of short dark lines, over them a fan of dark bars, one between each two rays,
    # then brown dots and an orange edge. The foremost ray is black.
    colour = np.broadcast_to(np.array(SAIL["skin"], float), (*p.shape, 3))
    beside = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, SAIL["ray"], 0.60 * (beside < 0.22))
    middle = np.abs(m.across - 0.5) * m.gap
    bow = m.along + 0.07 * np.abs(m.across - 0.5)
    for level in (0.13, 0.26, 0.39):
        colour = mix(colour, SAIL["brown"], 0.80 * (np.abs(bow - level - 0.03 * (m.cell % 2)) < 0.019))
    bar = np.maximum(middle / np.maximum(0.33 * m.gap, 0.45), np.abs(m.along - 0.60) / np.interp(m.position, [0, 0.5, 1], [0.125, 0.115, 0.07]))
    round_bar = np.hypot(middle / np.maximum(0.40 * m.gap, 0.5), (m.along - 0.60) / np.interp(m.position, [0, 0.5, 1], [0.15, 0.135, 0.08]))
    colour = mix(colour, SAIL["dark"], 0.82 * ((round_bar < 1) & (bar < 1.05)))
    for level in (0.79, 0.88):
        colour = mix(colour, (186, 112, 40), 0.85 * (np.abs(m.along - level) < 0.022) * (np.abs(m.across - (0.30 if level < 0.8 else 0.70)) * m.gap < 0.42))
    colour = mix(colour, (255, 192, 44), 0.95 * step(0.925, 0.95, m.along))
    return mix(colour, BLACK, 0.92 * (m.cell == 0) * (m.across * m.gap < 0.62))


def paint_anal(form, m, p, q):
    if form == "male":
        way, along = polyline_distance(p, q - SNOUT, ROD)
        colour = ramp(along, [0.0, 0.3, 1.0], [(244, 208, 150), (236, 206, 156), (196, 172, 128)])
        return mix(colour, (158, 132, 92), 0.55 * (q - SNOUT < -13.9) * (along > 0.34))
    return mix(membrane(m, 11), FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    if form == "female":
        colour = membrane(m, 13)
        colour = mix(colour, ROOT[form], 0.90 * step(0.34, 0.14, m.along))
        return mix(colour, FIN["front"], 0.45 * step(0.90, 0.99, outer))
    up = m.position         # 0 at the lower edge, 1 at the upper one
    near = np.minimum(m.across, 1 - m.across) * m.gap
    # above and below a shine of blue and turquoise, broken by rows of brown dots
    colour = ramp(up, [0.0, 0.25, 0.75, 1.0], [(150, 214, 255), (206, 240, 252), (196, 248, 246), (130, 236, 236)])
    rows = np.abs((m.along - 0.02 * (m.cell % 2)) / 0.17 % 1 - 0.5) < 0.17
    colour = mix(colour, (176, 112, 52), 0.75 * rows * (m.along > 0.05) * (m.along < 0.86) * step(0.14, 0.24, up))
    # the orange middle, which widens towards the edge, with pale windows near its root
    heart = step(0.0, 0.05, np.minimum(up - np.interp(m.along, [0.2, 0.9], [0.40, 0.27]), np.interp(m.along, [0.2, 0.9], [0.62, 0.77]) - up))
    colour = mix(colour, ORANGE, heart * step(0.22, 0.46, m.along) * (0.94 - 0.24 * rows * (m.along < 0.55)))
    colour = mix(colour, (112, 78, 56), (0.45 - 0.20 * heart) * (near < 0.22) * (m.gap > 0.8))
    colour = mix(colour, ROOT[form], 0.85 * step(0.32, 0.14, m.along))
    # the black edge, broadest at the lower corner
    rim = np.interp(up, [0.0, 0.12, 0.30, 0.5, 0.8, 1.0], [0.74, 0.80, 0.92, 0.95, 0.92, 0.87])
    return mix(colour, BLACK, 0.90 * np.maximum(m.along > rim, np.maximum(step(0.968, 0.985, up), step(0.032, 0.015, up))))


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(m, seed) * 0.82
    return mix(colour, FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m, p, q: paint_paired(form, m, 17), "pelvic": lambda form, m, p, q: paint_paired(form, m, 19)}
PLAIN = {"female": {"mouth": (112, 80, 62), "gills": (128, 108, 84)}, "male": {"mouth": (128, 72, 50), "gills": (146, 92, 58)}}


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

    def lower(clip, share):
        """Folds the dorsal fin down to a share of its height. The back falls behind the fin's pivot: a fin that is
        only made lower would lift its hind end off it, so it is tilted along."""
        return clip.hold("dorsal_fin_1", "scale", (1, share, 1)).hold("dorsal_fin_1", "rotation", (round(-9.0 * (1 - share), 2), 0, 0))

    # Hovering with the sail raised: the pectoral fins are never still, the small mouth breathes.
    idle = animkit.Clip(2.4, 96)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 6.0, 145)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 20 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-1 + sine(phase, 1), 1.2 * sine(phase, 2, 90), 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.3 lengths a second: calm beats, two a second, the sail half lowered.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", 1.8, 0), ("rear", 4.8, 50), ("tail", 7.5, 100), ("caudal_fin", 11.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 14 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 3 * sine(phase, 2, l), 0, s * 3))
    lower(swim, 0.60)
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 4.2, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 8, 0))
    lower(dart, 0.30)
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    lower(flop, 0.45)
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
