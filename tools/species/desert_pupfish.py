"""Desert pupfish (Cyprinodon macularius): model, both textures and animations.

    python tools/species/desert_pupfish.py            writes the four asset files
    python tools/species/desert_pupfish.py --layout   writes textures that show the layout instead

A fish of 5 cm total length at real size: 16 units to the block, so 0.8 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline is measured from two
females held exactly from the side, the fins from swimming males.

One model carries two textures. The female is tan and olive with dark bars that run together into a band,
clear fins and a dark spot in the rear of the dorsal fin. The breeding male is an iridescent blue with a
yellow tail stalk and tail and dark edges to all fins; his dorsal and anal fins are larger. The sheets of
the fins are large enough for either sex, and each texture cuts its own fins out of them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "desert_pupfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 0.8
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.2           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 18.6            # height of the lower lip, which puts the tips of the male's anal fin at y = 0
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.2, -1.0, 2.9),
    (1.0, 3.5, -2.2, 3.7),
    (3.0, 5.6, -4.0, 5.0),
    (5.5, 7.2, -5.5, 6.1),
    (9.3, 9.1, -7.3, 7.1),
    (13.5, 10.8, -8.8, 7.9),
    (18.0, 12.2, -10.1, 8.3),
    (23.0, 13.5, -11.1, 8.5),
    (31.0, 15.0, -12.5, 8.6),
    (36.0, 15.6, -12.6, 8.3),
    (42.0, 15.6, -12.1, 7.6),
    (47.0, 14.9, -11.1, 6.8),
    (52.0, 14.0, -10.0, 6.1),
    (57.0, 12.8, -8.6, 5.4),
    (61.0, 11.6, -7.5, 4.8),
    (66.0, 10.0, -6.4, 4.1),
    (70.0, 9.0, -5.9, 3.4),
    (74.0, 8.5, -5.8, 2.6),
    (78.0, 8.2, -6.0, 1.7),
    (81.5, 8.2, -6.1, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (42.0, 61.0, 78.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT + 1.1                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way:
# the back is broad and the flanks are full, as the fish is thick for its length.
BODY_SHAPE = [(0.45, 0.026), (0.78, 0.110), (0.96, 0.275), (1.00, 0.570), (0.72, 0.880)]
REAR_SHAPE = [(0.43, 0.026), (0.75, 0.110), (0.95, 0.275), (1.00, 0.560), (0.70, 0.875)]
TAIL_SHAPE = [(0.80, 0.130), (0.80, 0.130), (1.00, 0.520), (1.00, 0.520), (0.76, 0.890)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.70, 0.75, 0.50, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the top of the snout and falls steeply."""
    return SNOUT + 1.0 - np.asarray(d) * 2.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.6):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


UPPER_LIP = 1.0     # the upper lip begins this far behind the lower one
CHEEK_AT = 13.5
EYE = dict(d=9.4, y=SNOUT + 2.6, radius=3.5)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.50, 0.05), (0.86, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.02), (0.88, 0.12), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [13.0, 12.0], [(0.48, 0.020), (0.86, 0.130), (0.95, 0.42), (1.0, 0.68), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.015), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([20.0, 20.4, 21.4, 22.8, 23.4, 22.2, 19.6], [(0.46, 0.030), (0.82, 0.125), (0.98, 0.320), (1.03, 0.600), (0.74, 0.890)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(81.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.2, -0.4, -0.4, 0.1, 0.1, -0.7, -1.2)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(31.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(52.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(69.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (276, 2), "eye": (276, 80), "jaw": (320, 80), "mouth": (320, 104), "gills": (330, 104),
          "dorsal": (2, 122), "anal": (96, 122), "pelvic": (166, 122), "pectoral": (204, 122)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (43.5, 60.5)
ANAL_BASE = (54.5, 63.0)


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
    """One rounded fan of about ten rays. The male's is higher and reaches further back."""
    if form == "male":
        return standing(DORSAL_BASE, top, [(46.4, 20.6), (50.2, 24.4), (55.4, 26.2), (60.8, 25.4), (65.2, 22.2), (67.6, 17.6), (66.8, 12.4)], 10)
    return standing(DORSAL_BASE, top, [(46.4, 20.4), (50.0, 23.4), (54.8, 24.6), (59.6, 23.6), (63.4, 20.6), (65.4, 16.2), (64.8, 11.8)], 10)


def anal_rays(form):
    """Rounded too, below the rear of the dorsal fin."""
    if form == "male":
        return standing(ANAL_BASE, bot, [(56.4, -14.0), (60.0, -17.4), (65.0, -18.4), (69.6, -17.0), (72.4, -13.4), (71.8, -8.8)], 9)
    return standing(ANAL_BASE, bot, [(56.4, -12.4), (59.6, -15.0), (64.0, -15.8), (67.8, -14.4), (69.8, -11.4), (69.2, -8.2)], 9)


def caudal_rays(form=None):
    """A broad fan with a nearly straight rear edge, slightly rounded at the corners."""
    ts = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(ts), [0.0, 0.5, 0.8, 0.93, 1.0], [100.0, 99.6, 98.6, 97.4, 95.2])
    high = np.interp(np.abs(ts), [0.0, 0.5, 0.8, 0.93, 1.0], [0.0, 5.2, 8.5, 9.7, 10.0]) * np.sign(ts)
    return [((78.6, AXIS + 6.5 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(10.6, 4.2), (12.8, 2.6), (13.4, 0.2), (12.4, -2.6), (10.0, -4.6), (7.2, -5.2)], 8)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.0, -2.0, 8), tips)]


def pelvic_rays():
    tips = spread([(6.6, 1.6), (7.4, 0.4), (6.6, -1.2), (4.8, -1.9)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.8, -0.8, 4), tips)]


def rays(form):
    return {"dorsal": dorsal_rays(form), "anal": anal_rays(form), "caudal": caudal_rays(), "pectoral": pectoral_rays(), "pelvic": pelvic_rays()}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y).
    They are those of the male, whose fins are the larger ones and cover the female's."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays("male"), [0, 2, 4, 6, 9], pad=0.4, embed=1.8),
        "anal": Fin(anal_rays("male"), [0, 3, 5, 8], pad=0.4, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 2, 12, 14], pad=0.3, embed=2.0),
        "pectoral": Fin(pectoral_rays(), [0, 3, 7], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.7, SNOUT - 4.6, z(25.4)])
PECTORAL_ALONG = unit([0.42, -0.30, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, SNOUT - 11.2, z(44.0)])
PELVIC_ALONG = unit([0.20, -0.30, 0.93])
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
    model.bone("dorsal_fin_1", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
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
        # hardly narrower than the skin, or it would look forwards and catch the light as a bright strip
        inner = (ring - centre) * (0.87, 0.93, 1) + centre - (0, 0, 3.2)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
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
    "female": (([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 1.00],
                [(124, 112, 74), (134, 122, 82), (172, 156, 108), (212, 194, 144), (234, 218, 176), (246, 234, 202), (255, 244, 220), (255, 248, 230)]),
               ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 1.00],
                [(84, 76, 48), (90, 80, 50), (112, 100, 66), (146, 132, 92), (180, 166, 126), (212, 200, 168), (244, 230, 208), (250, 240, 224)])),
    "male": (([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.78, 1.00],
              [(20, 92, 180), (22, 112, 210), (28, 164, 255), (24, 190, 255), (14, 168, 255), (20, 158, 255), (48, 168, 255), (84, 180, 255)]),
             ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.78, 1.00],
              [(12, 60, 140), (12, 70, 160), (8, 94, 212), (6, 104, 226), (4, 92, 226), (8, 92, 226), (24, 116, 236), (60, 144, 240)])),
}
SCALE, ROW = 8, 4       # length of a scale and distance of the rows of scales, in texels
YELLOW, ORANGE = (255, 230, 40), (255, 186, 24)
DARK = {"female": (74, 65, 48), "male": (18, 26, 52)}
# The female's bars: place, and how far each reaches down.
BARS = [(29.0, -1.5, 0.45), (36.0, -5.5, 0.85), (43.5, -4.0, 1.0), (50.5, -7.5, 1.0), (57.0, -5.6, 1.0), (63.0, -4.6, 1.0), (69.0, -4.6, 1.0), (75.4, -2.6, 0.9)]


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
    rim, i, j, dx, dy = scales()
    chance = paintkit.cell_random(i, j, 5)
    plate, net = ramp(t, *SKIN[form][0]), ramp(t, *SKIN[form][1])
    plate = plate * (1 + 0.09 * (chance - 0.5))[..., None]
    edge = rim <= 1.0
    middle = d + dx / DENSITY, h - dy / DENSITY      # of the scale, for marks that go by whole scales
    colours = male_colours if form == "male" else female_colours
    colour = colours(plate, net, edge, d, h, t, middle, chance, dx, dy)

    # Form, painted softly and alike on both sides: shade where the back turns over and behind the gill cover.
    colour *= (1 - 0.24 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.14 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.20 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.2, ring) * (k > 3.0))[..., None]
    head = paint_head(form, d, h, k, ring, t)
    # behind the flat cheek the upper facet of the gill cover looks upwards and would stand out as a bright patch
    head *= (1 - 0.13 * step(CHEEK_RING, CHEEK_RING + 0.7, ring) * step(2.0, 2.1, k) * step(3.1, 2.7, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def female_colours(plate, net, edge, d, h, t, middle, chance, dx, dy):
    """Dark bars, broad above and thin below, whose upper parts run together into a band along the flank."""
    # a cold silver shine on single scales of the upper flank
    shine = step(0.16, 0.24, t) * step(0.62, 0.44, t) * step(72, 50, d) * (chance > 0.45)
    colour = mix(plate, (226, 240, 240), 0.30 * shine)
    colour = mix(colour, net, edge * 0.60)
    # the yellow flush behind the head
    colour = mix(colour, (255, 224, 140), 0.40 * spot(d, h, (31.0, -5.0), (6.5, 3.6), -10, 0.5))
    near = 0.6 * d + 0.4 * middle[0], 0.6 * h + 0.4 * middle[1]     # frayed along the scales
    centre = np.interp(near[0], [24, 40, 60, 80], [3.6, 3.2, 2.2, 1.3])      # of the band
    ragged = noise(d * 0.75, h * 0.75, 31) - 0.5
    band = step(3.0, 1.6, np.abs(near[1] - centre) + 1.8 * ragged) * step(25, 33, d) * step(80, 76, d)
    colour = mix(colour, (118, 104, 74), 0.50 * band)
    # saddles on the back above the bars, hardly darker than the back itself
    for place, down, strength in BARS:
        above, below = near[1] - centre, centre - near[1]
        half = np.interp(near[1], [down, centre.mean() - 3.0, centre.mean() - 0.6, centre.mean() + 3.4], [0.5, 0.75, 1.75, 1.9])
        reach = step(down - 0.6, down + 0.4, near[1] + 1.2 * ragged) * step(3.6, 2.4, above)
        broken = 1 - 0.75 * (np.abs(below - 4.0 - 1.5 * paintkit.cell_random(int(place), 3)) < 0.55)
        bar = step(1.12, 0.88, np.abs(near[0] - place + 0.10 * above) / half + 0.5 * ragged) * reach * broken
        colour = mix(colour, DARK["female"], 0.80 * strength * bar)
        colour = mix(colour, (84, 74, 46), 0.28 * strength * step(2.6, 1.6, np.abs(near[0] - place)) * step(3.0, 4.2, above) * (t > 0.05))
    # the dotted line at the root of the tail fin
    return mix(colour, (92, 78, 50), 0.55 * step(1.1, 0.5, np.abs(d - 79.4)) * (0.25 + 0.75 * (noise(d, h * 1.1, 8) > 0.45)))


def male_colours(plate, net, edge, d, h, t, middle, chance, dx, dy):
    """Iridescent: every scale has a bright heart and a deep blue edge, brightest from the nape to below the dorsal fin."""
    near = 0.6 * d + 0.4 * middle[0], 0.6 * h + 0.4 * middle[1]
    gleam = step(0.13, 0.22, t) * step(0.52, 0.34, t) * step(66, 46, d) * (0.45 + 0.55 * (chance > 0.35))
    colour = mix(plate, (44, 226, 255), 0.75 * gleam)
    colour = mix(colour, net, edge * 0.60)
    heart = step(1.0, 0.35, np.hypot(dx / 3.4, dy / 3.4)) * (0.4 + 0.6 * chance) * step(0.12, 0.24, t)
    colour = mix(colour, (120, 240, 255), 0.50 * heart * step(72, 58, d))
    # a few pale bars on the lower flank
    for place in (38.0, 44.5, 51.0, 57.0):
        bar = step(1.2, 0.6, np.abs(near[0] - place + 0.12 * near[1])) * step(1.0, -2.0, near[1]) * step(-10.5, -8.0, near[1])
        colour = mix(colour, (170, 220, 255), 0.42 * bar)
    # the yellow tail stalk, beginning scale by scale
    glow = ramp(d, [64, 74, 81], [YELLOW, YELLOW, ORANGE]) * ramp(t, [0.0, 0.2, 0.5, 1.0], [(0.74,) * 3, (0.90,) * 3, (1.0,) * 3, (1.0,) * 3])
    glow = mix(glow, (196, 128, 24), 0.45 * edge)
    reached = near[0] + 5.0 * (chance - 0.5) - 0.10 * near[1]
    return mix(colour, glow, step(65.0, 71.0, reached))


CROWN = {"female": [(126, 114, 76), (136, 124, 84), (166, 152, 110), (206, 194, 156), (240, 232, 210), (255, 246, 234), (255, 250, 240)],
         "male": [(26, 84, 156), (26, 98, 178), (24, 128, 218), (24, 146, 244), (22, 150, 255), (44, 156, 255), (84, 176, 255)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth to the eye, a silver or blue cheek, and a large gill cover."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.10 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (50, 82, 118) if male else (188, 168, 130), 0.55 * step(6.5, 3.0, d))      # the snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-7.6, -6.2, -4.0, -1.0, 2.0, 5.0], [12.4, 14.6, 16.0, 16.4, 16.4, 16.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.2) & (h > -9.0)
    plate = np.hypot((d - 19.8) / 3.6, (h + 1.8) / 5.4)
    head = mix(head, (44, 214, 255) if male else (250, 250, 240), 0.65 * behind * sides * step(1.2, 0.6, plate))
    head = mix(head, (22, 70, 142) if male else (150, 134, 100), 0.60 * sides * step(0.55, 0.22, crease))
    head = mix(head, (56, 206, 255) if male else (236, 240, 252), 0.70 * sides * spot(d, h, (12.0, -3.4), (2.6, 1.3), -28, 0.35))
    # dark specks below the eye of the female
    if not male:
        head = mix(head, (110, 96, 66), 0.45 * sides * spot(d, h, (9.6, -1.6), (2.4, 0.6), -8, 0.3))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (150, 220, 255) if male else (252, 240, 218), 0.32 * (ring > GILL_RING - 0.17) * (k > 2.6) * (k < 5.6))
    head = mix(head, (16, 50, 112) if male else (116, 98, 70), 0.75 * (ring > GILL_RING - 0.075) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (24, 40, 66) if male else (84, 72, 48), 0.8 * (np.hypot((d - 4.9) / 0.42, (h - 4.0) / 0.34) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (92, 124, 160) if male else (226, 204, 166), 0.80 * (d < 3.2) * (above > 0) * (above < 1.1))
    return mix(head, (20, 30, 54) if male else (92, 74, 54), 0.85 * (d < 3.3) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(96, 128, 164), (96, 128, 164), (92, 142, 196), (104, 158, 216)] if form == "male" else [(230, 208, 170), (230, 208, 170), (246, 232, 208), (255, 244, 228)]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], tones)
    return mix(colour, (20, 30, 54) if form == "male" else (92, 74, 54), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil, a thin golden ring around it, an iris that is dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(96, 150, 196), (70, 122, 176), (40, 84, 136), (26, 60, 104)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(56, 120, 184), (40, 98, 160), (28, 74, 126)])
    else:
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(226, 226, 214), (196, 190, 166), (152, 138, 100), (112, 98, 64)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(228, 218, 190), (184, 170, 130), (120, 108, 72)])
    iris = mix(iris, (250, 212, 112), 0.85 * (radius < 0.64))
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.52)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# The female's fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = {"female": dict(base=(240, 224, 178), clear=(255, 250, 224), ray=(206, 192, 152), front=(176, 162, 124)),
       "male": dict(base=(20, 116, 240), clear=(50, 168, 255), ray=(12, 74, 180), front=(20, 50, 110))}


def membrane(form, m, seed):
    fin = FIN[form]
    colour = ramp(m.along, [0.0, 0.30, 1.0], [fin["base"], fin["clear"], fin["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, fin["ray"], 0.55 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, fin["ray"], 0.28 * (twig < 0.22) * (m.gap > 1.4) * (m.along > 0.55))


def paint_dorsal(form, m, p, q):
    colour = membrane(form, m, 7)
    if form == "male":
        colour = mix(colour, (96, 222, 255), 0.45 * step(0.55, 0.25, np.abs(m.along - 0.42) * 2))
        colour = mix(colour, DARK["male"], 0.88 * step(0.80, 0.90, m.along))
    else:   # the dark spot in its rear
        colour = mix(colour, DARK["female"], 0.88 * spot(p, q - SNOUT, (61.6, 15.4), (2.5 + 1.2 * (m.across - 0.5), 1.8), 25, 0.55))
    return mix(colour, FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m, p, q):
    colour = membrane(form, m, 11)
    if form == "male":
        colour = mix(colour, DARK["male"], 0.88 * step(0.76, 0.88, m.along))
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    if form == "female":
        colour = membrane(form, m, 13)
        colour = mix(colour, (176, 156, 110), 0.45 * step(0.16, 0.0, m.along))
        return mix(colour, FIN[form]["front"], 0.45 * step(0.90, 0.99, outer))
    lines = 1 - 0.16 * (np.minimum(m.across, 1 - m.across) * m.gap < 0.24)[..., None]
    colour = ramp(m.along, [0.0, 0.35, 0.8], [ORANGE, YELLOW, (255, 216, 66)]) * lines
    colour = mix(colour, (214, 146, 30), 0.35 * step(0.90, 0.98, outer))
    return mix(colour, DARK["male"], 0.92 * step(0.87, 0.91, m.along))      # the dark margin


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(form, m, seed) * 0.84
    if form == "male":
        colour = mix(colour, DARK["male"], 0.75 * step(0.80, 0.92, m.along))
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m, p, q: paint_paired(form, m, 17), "pelvic": lambda form, m, p, q: paint_paired(form, m, 19)}
PLAIN = {"female": {"mouth": (112, 80, 62), "gills": (112, 92, 82)}, "male": {"mouth": (40, 56, 92), "gills": (24, 62, 124)}}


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
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.8 lengths a second: four small beats a second, of the rear half above all, the pectorals busy.
    swim = animkit.Clip(0.5, 32)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 5.0, 50), ("tail", 7.5, 100), ("caudal_fin", 10.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 14 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 3 * sine(phase, 2, l), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 24)
    animkit.yaw_wave(dart, [("body", 4.2, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-18, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 9.4 + 6.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
