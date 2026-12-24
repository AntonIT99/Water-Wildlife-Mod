"""Arabian killifish (Aphaniops stoliczkanus): model, both textures and animations.

    python tools/species/arabian_killifish.py            writes the four asset files
    python tools/species/arabian_killifish.py --layout   writes textures that show the layout instead

A fish of 5 cm total length at real size: 16 units to the block, so 0.8 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline is measured from a male
lying exactly on his side and checked against a swimming female.

One model carries two textures. The female is olive above and silvery below, with about fourteen narrow dark
bars along the flank and plain clear fins. The male shines blue and silver, his scales run together into pale
bars on the tail stalk, the gill cover is golden, the dorsal fin marbled and the tail crossed by black bands.
His dorsal and anal fins are a little larger. The sheets of the fins are large enough for either sex, and each
texture cuts its own fins out of them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "arabian_killifish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 0.8
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.2           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 18.8            # height of the lower lip, which puts the tips of the male's anal fin at y = 0
MIDDLE = SNOUT - 0.4    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.7, -1.0, 2.7),
    (1.0, 2.6, -2.0, 3.3),
    (3.0, 4.1, -3.5, 4.3),
    (6.0, 5.6, -5.2, 5.3),
    (10.0, 7.0, -7.1, 6.3),
    (14.5, 8.3, -8.7, 7.0),
    (19.0, 9.3, -9.9, 7.4),
    (26.0, 10.4, -11.1, 7.7),
    (34.0, 11.0, -11.8, 7.8),
    (41.0, 10.9, -11.8, 7.4),
    (47.0, 10.6, -11.4, 6.9),
    (52.0, 10.1, -10.7, 6.3),
    (57.0, 9.3, -9.8, 5.7),
    (63.0, 8.2, -8.4, 4.9),
    (68.0, 7.4, -7.4, 4.2),
    (74.0, 6.7, -6.6, 3.2),
    (80.0, 6.4, -6.4, 1.8),
    (83.0, 6.4, -6.5, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (47.0, 68.0, 80.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT                # height of the middle of the tail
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
CHEEK_AT = 14.5
EYE = dict(d=10.2, y=SNOUT + 1.75, radius=3.0)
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
    gill = section([21.4, 21.8, 22.8, 24.2, 24.8, 23.4, 20.8], [(0.46, 0.030), (0.82, 0.125), (0.98, 0.320), (1.03, 0.600), (0.74, 0.890)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(83.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.2, -0.4, -0.4, 0.1, 0.1, -0.7, -1.2)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(35.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(74.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (276, 2), "eye": (276, 80), "jaw": (320, 80), "mouth": (320, 104), "gills": (330, 104),
          "dorsal": (2, 122), "anal": (96, 122), "pelvic": (166, 122), "pectoral": (204, 122)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (53.0, 67.5)
ANAL_BASE = (57.5, 68.5)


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
    """One rounded fan of about ten rays, far back. The male's is higher and reaches further towards the tail."""
    if form == "male":
        return standing(DORSAL_BASE, top, [(56.6, 14.6), (60.6, 17.6), (65.8, 18.6), (71.2, 17.4), (75.2, 14.4), (76.2, 10.6), (74.8, 7.9)], 10)
    return standing(DORSAL_BASE, top, [(56.4, 13.4), (60.0, 15.4), (64.4, 15.9), (68.8, 14.7), (71.8, 12.4), (72.8, 10.2), (72.0, 8.2)], 10)


def anal_rays(form):
    """Rounded too, below the dorsal fin."""
    if form == "male":
        return standing(ANAL_BASE, bot, [(60.0, -14.4), (63.6, -16.8), (68.4, -17.4), (73.2, -16.0), (76.4, -13.0), (76.8, -10.0), (75.6, -8.0)], 9)
    return standing(ANAL_BASE, bot, [(60.0, -13.8), (63.0, -15.6), (67.2, -16.0), (71.2, -14.4), (73.6, -11.8), (73.8, -9.6), (73.0, -8.0)], 9)


def caudal_rays(form=None):
    """A broad fan with a nearly straight rear edge, slightly rounded at the corners."""
    ts = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(ts), [0.0, 0.5, 0.8, 0.93, 1.0], [100.0, 99.7, 98.8, 97.6, 95.6])
    high = np.interp(np.abs(ts), [0.0, 0.5, 0.8, 0.93, 1.0], [0.0, 5.0, 8.2, 9.4, 9.8]) * np.sign(ts)
    return [((80.6, AXIS + 6.3 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(10.8, 3.6), (13.4, 2.4), (14.2, 0.2), (13.2, -2.2), (10.6, -3.9), (7.4, -4.4)], 8)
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
PECTORAL_ORIGIN = np.array([6.9, SNOUT - 4.8, z(26.4)])
PECTORAL_ALONG = unit([0.42, -0.30, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 10.6, z(45.0)])
PELVIC_ALONG = unit([0.20, -0.30, 0.93])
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
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
                [(122, 112, 80), (134, 124, 90), (178, 168, 134), (232, 224, 196), (252, 246, 224), (255, 252, 234), (255, 254, 238), (255, 253, 236)]),
               ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 1.00],
                [(82, 74, 50), (88, 80, 56), (112, 102, 76), (168, 158, 134), (212, 206, 188), (232, 228, 214), (246, 242, 232), (250, 246, 236)])),
    "male": (([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.78, 1.00],
              [(86, 92, 66), (94, 108, 84), (158, 198, 204), (200, 242, 250), (218, 250, 255), (230, 252, 255), (242, 253, 255), (250, 254, 253)]),
             ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.78, 1.00],
              [(50, 52, 38), (52, 58, 46), (66, 92, 102), (104, 148, 166), (134, 180, 198), (160, 200, 216), (198, 224, 234), (230, 240, 242)])),
}
SCALE, ROW = 8, 4       # length of a scale and distance of the rows of scales, in texels
DARK = {"female": (74, 64, 48), "male": (34, 28, 48)}
# The female's bars: place, how far each reaches up and down, and strength. The foremost are short and faint.
BARS = [(29.6, 3.4, -2.2, 0.50), (33.6, 4.2, -3.6, 0.70), (37.6, 4.6, -5.0, 0.85), (41.6, 4.8, -5.8, 1.0), (45.7, 5.0, -5.4, 1.0), (49.7, 5.0, -6.0, 1.0),
        (53.7, 5.0, -5.4, 1.0), (57.7, 4.9, -5.6, 1.0), (61.6, 4.7, -4.9, 1.0), (65.4, 4.5, -4.8, 1.0), (69.1, 4.2, -4.2, 1.0), (72.7, 4.1, -4.0, 0.95),
        (76.2, 4.0, -3.8, 0.90), (79.5, 3.8, -3.4, 0.75)]
PALE_BARS = 2.8     # distance of the male's pale bars on the tail stalk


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
    head *= (1 - 0.15 * step(CHEEK_RING - 0.02, CHEEK_RING + 0.02, ring) * step(2.0, 2.1, k) * step(3.1, 2.7, k))[..., None]
    # the scales of the nape reach forwards over the crown and end in an uneven line
    nape = (t < 0.23) & (middle[0] > 14.5 + 1.8 * (paintkit.cell_random(j, j, 9) - 0.5) + 14 * np.maximum(t - 0.08, 0))
    colour = mix(colour, head, nape * step(26, 15, d) * 0.60)
    return np.where(((ring <= GILL_RING) & ~nape)[..., None], head, colour)


def female_colours(plate, net, edge, d, h, t, middle, chance, dx, dy):
    """Silvery with narrow dark bars that stand free on the flank, below a netted olive back."""
    colour = mix(plate, net, edge * step(0.72, 0.40, t) * 0.62)
    # the straw flush behind the head and the bluish shine of single scales
    colour = mix(colour, (250, 232, 172), 0.45 * spot(d, h, (30.5, -3.6), (5.5, 4.0), -10, 0.5))
    shine = step(0.26, 0.34, t) * step(0.66, 0.50, t) * (chance > 0.6)
    colour = mix(colour, (222, 238, 246), 0.40 * shine)
    ragged = noise(d * 0.8, h * 0.8, 31) - 0.5
    for place, up, down, strength in BARS:
        half = np.interp(h, [down, (up + down) / 2, up], [0.32, 0.72, 0.80])
        reach = step(down - 0.5, down + 0.5, h + ragged) * step(up + 0.9, up - 0.5, h + ragged)
        # leaning a little, the upper end forwards
        bar = step(1.30, 0.75, np.abs(d - place + 0.07 * h + 0.35 * ragged) / half) * reach
        colour = mix(colour, DARK["female"], 0.76 * strength * bar)
    return mix(colour, (150, 138, 108), 0.35 * step(1.0, 0.5, np.abs(d - 81.4)))


def male_colours(plate, net, edge, d, h, t, middle, chance, dx, dy):
    """Pale blue shining hearts of the scales on a darker ground, which run together into bars towards the tail."""
    low = step(0.50, 0.75, t)
    ground = mix(net, plate, 0.25 * low)
    heart = step(1.15, 0.75, np.hypot((dx + 0.3) / (3.1 + 0.9 * low), dy / (2.1 + 0.4 * low)))
    front = mix(ground, plate * (0.92 + 0.12 * chance)[..., None], heart * (0.80 + 0.20 * chance))
    # winding threads on the lower flank in place of clean scales
    threads = np.abs(noise(d * 0.95, h * 1.1, 41) - 0.5) < 0.10
    front = mix(front, net, 0.40 * threads * low * step(0.97, 0.90, t))
    waves = np.abs(((d + 0.05 * h + 0.5 * (noise(d * 0.3, h * 0.5, 43) - 0.5)) / PALE_BARS + 0.5) % 1 - 0.5) * 2
    bars = step(0.72, 0.46, waves) * step(0.10, 0.22, t)
    broken = np.where(noise(d * 0.4, h * 0.9, 47) > 0.80, 0.82, 1.0)
    rear = mix(net * 0.94, plate, bars * broken)
    colour = mix(front, rear, step(47, 57, d + 3 * (chance - 0.5)) * step(0.10, 0.18, t))
    # the blue spot behind the gill cover
    colour = mix(colour, (40, 136, 214), 0.75 * spot(d, h, (26.4, 1.2), (1.7, 1.5), 0, 0.4))
    # the root of the tail fin is as dark as its first band
    return mix(colour, (64, 56, 84), 0.85 * step(79.6, 81.4, d))


CROWN = {"female": [(124, 114, 82), (134, 124, 90), (166, 156, 122), (212, 204, 178), (244, 238, 222), (255, 251, 242), (255, 252, 244)],
         "male": [(84, 86, 58), (92, 96, 68), (110, 120, 92), (138, 166, 154), (176, 218, 226), (222, 242, 248), (244, 250, 250)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth to the eye, a silver or blue cheek, and a large gill cover."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.10 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (134, 134, 100) if male else (186, 170, 134), 0.55 * step(6.5, 3.0, d))      # the snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-7.8, -6.4, -4.2, -1.4, 1.4, 4.0], [13.4, 15.6, 17.0, 17.4, 17.4, 17.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 4.2) & (h > -9.2)
    plate = np.hypot((d - 21.0) / 3.6, (h + 2.2) / 5.2)
    head = mix(head, (255, 226, 84) if male else (250, 251, 246), 0.80 * behind * sides * step(1.2, 0.6, plate))
    head = mix(head, (92, 110, 104) if male else (156, 142, 110), 0.55 * sides * step(0.55, 0.22, crease))
    head = mix(head, (120, 208, 232) if male else (238, 242, 250), 0.70 * sides * spot(d, h, (12.8, -3.8), (2.8, 1.4), -28, 0.35))
    # dark specks below the eye of the female
    if not male:
        head = mix(head, (110, 96, 66), 0.45 * sides * spot(d, h, (10.2, -2.2), (2.2, 0.55), -8, 0.3))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (214, 236, 236) if male else (252, 246, 232), 0.32 * (ring > GILL_RING - 0.17) * (k > 2.6) * (k < 5.6))
    head = mix(head, (58, 84, 98) if male else (122, 106, 80), 0.70 * (ring > GILL_RING - 0.075) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (44, 44, 34) if male else (84, 72, 48), 0.8 * (np.hypot((d - 5.2) / 0.42, (h - 3.4) / 0.34) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (150, 148, 112) if male else (214, 196, 158), 0.80 * (d < 3.2) * (above > 0) * (above < 1.1))
    return mix(head, (52, 48, 40) if male else (92, 76, 56), 0.85 * (d < 3.3) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(124, 122, 92), (142, 140, 106), (196, 206, 194), (236, 244, 242)] if form == "male" else [(170, 154, 120), (196, 180, 144), (240, 230, 208), (255, 248, 236)]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], tones)
    return mix(colour, (52, 48, 40) if form == "male" else (92, 76, 56), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil, a thin golden ring around it, an iris that is dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(214, 226, 214), (176, 194, 176), (126, 138, 104), (84, 88, 58)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(156, 192, 194), (112, 132, 118), (74, 80, 56)])
    else:
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(226, 226, 214), (196, 190, 166), (152, 138, 100), (112, 98, 64)])
        socket = ramp(height, [-0.9, -0.2, 0.5], [(228, 218, 190), (184, 170, 130), (120, 108, 72)])
    iris = mix(iris, (250, 212, 112), 0.85 * (radius < 0.64))
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.52)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# Clear fins cannot be shown by a cut-out texture: they take a pale tone between water and flesh.
FIN = {"female": dict(base=(244, 230, 190), clear=(255, 252, 228), ray=(206, 194, 158), front=(172, 158, 122)),
       "male": dict(base=(224, 200, 96), clear=(248, 224, 128), ray=(172, 150, 72), front=(146, 124, 60))}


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
    if form == "male":      # dusky, marbled with pale specks between the rays, and a narrow pale edge
        dusk = ramp(m.along, [0.0, 0.5, 1.0], [(66, 64, 58), (84, 82, 78), (74, 70, 70)])
        speck = (noise(p * 0.95, q * 0.95, 23) > 0.60) * step(0.10, 0.25, m.across * m.gap)
        colour = mix(dusk, (196, 194, 158), 0.55 * speck)
        colour = mix(colour, (44, 42, 44), 0.55 * (np.minimum(m.across, 1 - m.across) * m.gap < 0.24))
        colour = mix(colour, (206, 208, 190), 0.70 * step(0.88, 0.94, m.along))
    return mix(colour, (40, 38, 40) if form == "male" else FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m, p, q):
    colour = membrane(form, m, 11)
    if form == "male":      # black and white by turns along the rear half of the base, a white edge
        depth = bot(p) - q
        rung = np.floor((p - 60.0) / 1.55) % 2 == 0
        row = step(2.5, 1.9, depth) * (p > 60.0)
        colour = mix(colour, np.where(rung[..., None], (58, 50, 48), (250, 240, 200)), 0.85 * row)
        return mix(colour, (255, 250, 226), 0.70 * step(0.88, 0.94, m.along))
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


# The male's tail from its root to its edge: broad black bands with narrow pale crescents between them, and a pale margin.
BANDS = ([0.00, 0.25, 0.28, 0.35, 0.38, 0.55, 0.58, 0.65, 0.68, 0.87, 0.90, 1.00],
         [(56, 48, 74), (44, 38, 60), (226, 232, 240), (226, 232, 240), (44, 38, 60), (44, 38, 56), (226, 224, 220), (226, 224, 220), (50, 42, 54), (62, 52, 60), (222, 224, 244), (232, 234, 250)])


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    if form == "female":
        colour = membrane(form, m, 13)
        colour = mix(colour, (190, 176, 138), 0.45 * step(0.20, 0.0, m.along))
        return mix(colour, FIN[form]["front"], 0.45 * step(0.90, 0.99, outer))
    lines = 0.16 * (np.minimum(m.across, 1 - m.across) * m.gap < 0.24)
    return mix(ramp(m.along, *BANDS), (120, 108, 116), lines)


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(form, m, seed) * 0.84
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m, p, q: paint_paired(form, m, 17), "pelvic": lambda form, m, p, q: paint_paired(form, m, 19)}
PLAIN = {"female": {"mouth": (112, 80, 62), "gills": (116, 100, 86)}, "male": {"mouth": (96, 74, 64), "gills": (70, 88, 96)}}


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
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.5 lengths a second: over three small beats a second, of the rear half above all, the pectorals busy.
    swim = animkit.Clip(0.6, 36)
    animkit.yaw_wave(swim, [("body", 2.0, 0), ("rear", 5.0, 50), ("tail", 7.5, 100), ("caudal_fin", 10.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 14 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 3 * sine(phase, 2, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 24)
    animkit.yaw_wave(dart, [("body", 4.2, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 8, 0))
    dart.hold("dorsal_fin_2", "rotation", (-18, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.4 + 6.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
