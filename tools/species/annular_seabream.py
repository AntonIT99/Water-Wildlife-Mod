"""Annular seabream (Diplodus annularis): model, texture and animations.

    python tools/species/annular_seabream.py            writes the three asset files
    python tools/species/annular_seabream.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the snout to the
tips of the tail. The fish is drawn in per cent of its total length and scaled at the very end: `d` is the
distance behind the tip of the snout, `y` the height above the mouth. Proportions are measured from five
photographs exactly from the side, turned level: the body is 35 % deep, highest at a third of the length,
the scales end at 83 % and the tail is forked to 92 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "annular_seabream"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.24
UNIT = LENGTH / 100     # one per cent of the fish in units of the model
BELLY = -14.0           # lowest point of the belly, which comes to lie at y = 0.2
DENSITY = 3.6           # texels per per cent: a texel is 0.4 millimetres of fish
EYE_DENSITY = 5.6


def z(d):
    return d - 50.0


def placed(point):
    """From per cent of the fish to units of the model."""
    x, y, along = point
    return x * UNIT, 0.2 + (y - BELLY) * UNIT, along * UNIT


# Outline of head and trunk: height of back and belly, half width. The forehead is steep and straight.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -0.8, 1.5),
    (1.3, 2.8, -2.2, 2.6),
    (3.0, 4.4, -3.3, 3.45),
    (5.5, 6.1, -4.3, 4.2),
    (8.0, 8.4, -5.6, 4.9),
    (11.0, 11.1, -7.1, 5.5),
    (15.0, 14.4, -8.9, 6.1),
    (19.0, 17.1, -10.4, 6.55),
    (23.0, 19.0, -11.6, 6.85),
    (28.0, 20.6, -12.7, 7.0),
    (33.0, 21.2, -13.5, 7.0),
    (38.0, 21.1, -14.0, 6.85),
    (44.0, 20.3, -14.0, 6.5),
    (50.0, 18.7, -13.6, 6.0),
    (55.0, 16.7, -12.6, 5.4),
    (60.0, 14.2, -10.8, 4.7),
    (65.0, 11.3, -8.3, 3.9),
    (69.0, 8.8, -5.7, 3.2),
    (72.0, 7.0, -3.8, 2.65),
    (76.0, 5.8, -2.8, 2.0),
    (80.0, 5.6, -2.6, 1.45),
    (83.0, 5.8, -2.8, 1.0),
])
MOUTH_CORNER = 5.5
JOINTS = (55.0, 72.0, 82.0)       # body | rear | tail | caudal fin
AXIS = 1.5                        # height of the middle of the tail
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Six facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.54, 0.065), (0.90, 0.23), (1.00, 0.45), (0.88, 0.70), (0.52, 0.935)]
REAR_SHAPE = [(0.57, 0.075), (0.91, 0.24), (1.00, 0.46), (0.89, 0.70), (0.54, 0.925)]
TAIL_SHAPE = [(0.64, 0.09), (0.95, 0.27), (1.00, 0.48), (0.94, 0.69), (0.62, 0.89)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.40, 0.68, 0.48, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very tip that slopes down a little."""
    return -1.7 * d / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.0], [0.75, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate.
    `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = [(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
            (0.6 * w, m - 0.05, z(d)), (0.3 * w, m - 0.07, z(d)), (0, m - 0.07, z(d))]
    return rounded(ring, d)


def rings():
    corner = section(MOUTH_CORNER, [(0.60, 0.05), (0.95, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    cheek = section([18.0, 18.0, 17.6, 17.4, 16.8, 15.0, 13.0], [(0.55, 0.06), (0.93, 0.21), (1.0, 0.655), (0.86, 0.84), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek stays
    # flat, so that the eye can sit on it.
    eye = section([11.2, 11.2, 11.2, 11.2, 10.8, 10.2, 9.4], [(0.58, 0.055), (0.95, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (11.2 - MOUTH_CORNER) / (17.5 - MOUTH_CORNER)
    gill = section([23.6, 23.8, 24.4, 25.2, 25.0, 21.5, 16.8], [(0.54, 0.065), (0.90, 0.22), (1.0, 0.47), (0.90, 0.70), (0.53, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.1, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (2.6, 3.2, 4.4, 4.8, 4.2, 3.2, 2.6)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(1.2, [(0.70, 0.12), (0.98, 0.48)])
    lip[:3] = [(0, 2.10, z(0.55)), (1.80, 1.70, z(0.80)), (2.40, mouth(1.2) + 1.25, z(1.25))]
    return [
        snout(0.0, [(0.68, 0.18), (0.98, 0.58)]),
        lip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([32.0, 32.0, 32.0, 32.5, 33.0, 31.5, 29.0], BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(64.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=11.3, y=5.2, radius=3.6)
EYE_RIM = 1.06   # the eye itself is raised to here
SOCKET = 1.25    # and the rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (338, 2), "eye": (424, 2), "jaw": (424, 62), "mouth": (468, 64), "gills": (480, 64),
          "pectoral": (338, 112), "pelvic": (338, 152), "dorsal_1": (2, 176), "dorsal_2": (134, 160), "anal": (246, 176)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 12           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [4.2, 7.4, 9.3, 9.9, 9.8, 9.5, 9.1, 8.7, 8.3, 7.9, 7.6]
    soft = [7.6, 7.7, 7.75, 7.75, 7.7, 7.6, 7.45, 7.25, 7.0, 6.6, 6.0, 5.2]
    bases = np.concatenate([np.linspace(28.0, 54.0, SPINES), np.linspace(56.2, 72.0, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 22], [12, 26, 36, 46, 66]))


def anal_rays():
    lengths = [2.8, 5.0, 6.1, 6.6, 6.7, 6.6, 6.4, 6.2, 6.0, 5.8, 5.5, 5.2, 4.8, 4.3]
    bases = np.concatenate([[55.6, 57.0, 58.4], np.linspace(59.8, 72.0, 11)])
    return lean(bases, lengths, np.interp(np.arange(14), [0, 3, 13], [34, 44, 66]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    shares = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = np.interp(np.abs(spread), shares, [91.6, 92.0, 93.8, 97.0, 99.2, 100.4, 99.9])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), shares, [0, 1.4, 4.1, 8.0, 10.9, 12.3, 13.0])
    caudal = [((81.8 + 0.8 * (1 - abs(t)), AXIS + 4.0 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # long and pointed: the upper rays reach three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.5, 9.0, 14.0, 19.0, 24.0, 27.0, 26.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -9, 2]))
        base = np.array([0.4 * t, 1.65 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(12.6, 4.3), (15.8, 3.3), (15.6, 1.0), (14.3, -1.1), (12.2, -2.7), (9.4, -3.7)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.35, -1.35, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    more = dict(pad=0.6, embed=1.3)
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES], pad=0.6, embed=2.3),
        "dorsal_2": Fin(second, [0, 5, 9, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 8, 13], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.6, embed=2.4),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.5, -2.4, z(26.8)])
PECTORAL_ALONG = unit([0.33, -0.16, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, -12.2, z(31.0)])
PELVIC_ALONG = unit([0.24, -0.36, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, -0.70, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 3.6, 0))
    body = model.bone("body", "root", (0, 3.6, z(37.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -2.2, z(6.2)))
    model.bone("dorsal_fin_1", "body", (0, float(top(28.0)), z(28.0)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(55.6)), z(55.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 7.0, z(4)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        corners = [0, 1, 2, 3]
        body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                 island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)
        body.add([tip[j] * (side, 1, 1) for j in (0, 3, 6)], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in (0, 3, 6)],
                 outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.2), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if index == FIRST_CAUDAL else range(POINTS - 1)):  # back and belly of the slender stalk do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below], d)
    chin = Loft([jaw_ring(0.25, 0.96, tongue=0.05), jaw_ring(1.8), jaw_ring(6.0, 1.015) - (0, 0.08, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for _, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            at = np.mean([p[2] for p in points])
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(at + 50) - 0.25, at), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.017)

    # From per cent to units. The painters keep reading per cent, which the attributes still hold.
    # The far skin shares the faces of the tail fin, so each face is taken once.
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [placed(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = placed(bone.pivot)
    return model, parts


def add_eyes(body, loft):
    """Eyes: an eight-sided disc raised above the flat of the cheek, on the slope of the socket. Returns a
    flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim = circle(SOCKET, -0.15), circle(EYE_RIM, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], rim[(j + 1) % 8], rim[j]] for j in range(8)]
    faces += [[rim[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.22, 0.5)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK = (27, 23, 25)
LINE = (122, 114, 72)       # the fine lines between the rows of scales
BAR = (128, 112, 62)
BACK_TO_BELLY = ([0.00, 0.07, 0.17, 0.30, 0.44, 0.58, 0.74, 0.88, 1.00],
                 [(100, 94, 65), (120, 113, 82), (153, 146, 111), (204, 196, 153), (244, 236, 194), (250, 244, 212), (252, 248, 224), (253, 250, 232), (253, 251, 236)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(100, 92, 60), (117, 108, 74), (152, 143, 106), (216, 209, 175), (242, 238, 214), (250, 248, 230), (252, 250, 238)])
LATERAL_LINE = ([24, 28, 33, 38, 44, 50, 55, 60, 65, 70, 76, 83],
                [10.2, 11.9, 12.9, 13.0, 12.4, 11.1, 9.7, 8.0, 6.2, 4.5, 2.9, 2.0])
ROWS_ABOVE = 6      # lines between the lateral line and the back
ROW = 2.05          # distance of the lines below it at the shoulder
SCALE_LENGTH = 1.75

# Very faint bars, as many of the living fish show them: place and strength.
BARS = [(28.5, 0.7), (34.5, 1.0), (40.0, 0.7), (45.5, 1.0), (51.0, 0.7), (56.5, 1.0), (62.0, 0.8), (67.0, 0.8)]
# The black ring on the stalk of the tail, by girth: front and rear edge.
RING_FRONT = ([0.0, 0.2, 0.5, 0.8, 1.0], [73.4, 73.0, 72.8, 73.3, 74.6])
RING_REAR = ([0.0, 0.2, 0.5, 0.8, 1.0], [79.8, 80.0, 80.0, 79.6, 78.4])


def ragged(d, y, seed):
    """Irregular edges, as wide as a scale or two."""
    return 0.9 * (noise(d * 0.40, y * 0.6, seed) - 0.5) + 0.6 * (paintkit.cell_random(np.floor(d * 1.2), np.floor(y * 1.0), seed) - 0.5)


def black_ring(d, y, t):
    """Strength 0..1 of the black ring before the tail, almost closed below."""
    dark = step(-0.3, 0.3, d - np.interp(t, *RING_FRONT) + ragged(d, y, 22)) * step(-0.3, 0.3, np.interp(t, *RING_REAR) - d + ragged(d, y, 23))
    # scales show faintly in the black, or it would look like a hole
    return dark * np.interp(t, [0.90, 0.99], [1.0, 0.55]) * (0.93 + 0.07 * paintkit.cell_random(np.floor(d * 1.1), np.floor(y * 1.1), 24))


def bars(d, y, t):
    strength = np.zeros_like(d)
    for at, power in BARS:
        middle = at + 0.8 * (noise(y * 0.25, np.full_like(y, at), 26) - 0.5)
        strength = np.maximum(strength, power * step(1.9, 0.6, np.abs(d - middle)))
    return strength * np.interp(t, [0.0, 0.10, 0.45, 0.68], [0.3, 1.0, 0.8, 0.0]) * (0.7 + 0.6 * (noise(d * 0.5, y * 0.35, 27) - 0.3))


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it. The fine
    lines run between the rows: parallel to the back above the lateral line, level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + 50, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [35, 51, 71], [1.0, 0.92, 0.66])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(1.2, 18, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    _, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t, *BACK_TO_BELLY)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 on the line
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.82, t) * step(83, 79, d)
    # The silver: a bright sheen along the flank below the lateral line, bright scales strewn over it.
    colour = mix(colour, (250, 251, 243), 0.50 * step(0.20, 0.0, np.abs(t - 0.52 - 0.05 * (noise(d * 0.12, t * 2, 8) - 0.5))) * step(72, 58, d))
    colour *= (1 + scaled * (0.05 * step(0.75, 0.2, np.hypot((cx - 0.45) * 1.6, across)) - np.where(row < 0.5, 0.09, 0.035) * step(0.20, 0.04, np.abs(cx - 0.95 + 0.4 * across ** 2)) + 0.035 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 253, 238), scaled * np.interp(t, [0.2, 0.4], [0.16, 0.38]) * (chance > 0.76) * (across < 0.62) * step(0.06, 0.25, t))
    # the thin lengthwise lines: a net above the lateral line, dashes in level rows below it
    fade = np.interp(t, [0.0, 0.05, 0.45, 0.65, 0.82, 0.94], [0.4, 0.9, 0.85, 0.75, 0.45, 0.0]) * step(74, 68, d) * np.interp(d, [25, 29], [0.5, 1])
    faint = np.where(row < 0.5, 0.30, 0.36)
    colour = mix(colour, LINE, faint * fade * step(0.60, 0.92, across) * (0.60 + 0.40 * (cx < 0.65)))
    # a yellow breath over the flank, in soft patches
    colour = mix(colour, (232, 208, 108), 0.17 * step(0.30, 0.75, noise(d * 0.09, y * 0.13, 9)) * step(0.80, 0.50, t))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.82, 0.91, 1.0], [0.84, 0.93, 1.0, 1.03, 1.02, 0.99, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 0.2, t * 7, 1) - 0.5))[..., None]
    colour = mix(colour, BAR, 0.32 * bars(d, y, t))
    # lateral line: a thin row of dark pores with a pale edge, one to a scale
    height = y - np.interp(d, *LATERAL_LINE)
    reach = (d > 25) & (d < 83)
    colour = mix(colour, (104, 95, 60), 0.50 * (np.abs(height) < 0.15) * reach * (cx < 0.72))
    colour = mix(colour, (252, 250, 232), 0.45 * (height < -0.15) * (height > -0.43) * reach)
    # stalk of the tail behind the ring: pale silver with a warm tinge
    colour = mix(colour, (242, 234, 212), 0.75 * step(79, 81, d) * step(0.0, 0.2, t))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > 28) * (d < 72) - 0.06 * (t > 0.985) * (d > 55) * (d < 72))[..., None]
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with its dark mark on top
    colour *= (1 - 0.28 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 5.5))[..., None]
    root = np.hypot((d - 27.0) / 2.1, (y + 2.5) / 2.6)
    colour = mix(colour, (246, 241, 222), 0.6 * step(1.05, 0.85, root))
    spot = np.hypot((d - 27.0) / 1.25, (y + 0.35 - 0.25 * (d - 27)) / 0.85)
    colour = mix(colour, (52, 44, 36), 0.90 * step(1.15, 0.9, spot))
    colour = mix(colour, BLACK, black_ring(d, y, t))
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Silver without lines, olive yellow on top; its shapes are the bones under the skin. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.5, block(t) * 13, 2)
    head = mix(ramp(t, *HEAD_TO_THROAT), ramp(t, *BACK_TO_BELLY), step(15.5, 24, d))    # no seam at the nape
    head = mix(head, (150, 138, 92), 0.45 * step(9, 2, d) * step(0.55, 0.28, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.03, 1.0, 0.99, 0.95, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # an olive tinge on the bone before and below the eye
    head = mix(head, (206, 196, 138), 0.40 * step(1.0, 0.45, np.hypot((d - 8.2) / 4.6, (y - 1.8) / 3.0)) * (0.75 + 0.5 * fleck))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(18.3, 9.5), (18.6, 5.0), (18.4, 0.0), (17.6, -3.6), (15.4, -6.0), (12.0, -6.3)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [-6.4, -6.0, -3.6, 0.0, 5.0, 9.5], [12.5, 15.4, 17.6, 18.4, 18.6, 18.3])) & (y < 9.5)
    sides = step(0.85, 0.72, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 7) & (y < 5) & (y > -6.5)
    head *= (1 + cheek * sides * (0.06 * step(5.0, 0.5, np.hypot(d - 14.5, (y + 2.4) * 1.2)) - 0.11 * step(1.5, 0.22, cheek_line)))[..., None]
    head = mix(head, (252, 251, 240), 0.45 * behind * sides * step(9.5, 5.5, y) * step(0.3, 0.75, cheek_line) * step(2.5, 1.0, cheek_line))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 0.28, block(y) * 0.32, 4)) * 3) / 3
    head = mix(head, (222, 230, 226), 0.38 * behind * step(9.5, 5.5, y) * sheen)
    head = mix(head, (150, 144, 116), 0.55 * sides * (cheek_line < 0.20) * step(9.5, 6.0, y))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(15, 18.5, d) * step(0.90, 0.80, t) * (0.03 - 0.07 * rim))[..., None]
    # the bright bare bone of the shoulder above the gill cover, seen on nearly every one
    head = mix(head, (248, 244, 224), 0.55 * step(1.15, 0.7, np.hypot((d - 22.6) / 1.1, (y - 9.0) / 1.7)))
    # pale membrane along the lower edge of the gill cover, a narrow dusky one at its upper corner
    head = mix(head, (250, 247, 234), 0.55 * (ring > GILL_RING - 0.09) * (k > 4.0) * (k < 5.6))
    rim_width = np.interp(y, [-1.5, 0.5, 4.0, 7.0], [0.0, 0.07, 0.08, 0.0])
    head = mix(head, (112, 98, 66), 0.70 * (ring > GILL_RING - rim_width) * (y > -1.5) * (y < 7.0))

    # Thin pale lips around a small mouth, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [1.2, 3.0, 5.0, 6.0], [1.25, 1.0, 0.7, 0.3])
    front = (y > cleft - 0.3) & (d < 6.0)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.12) | (y < cleft + height + 0.3))
    head = mix(head, (228, 216, 200), 0.88 * lip)
    head = mix(head, (138, 128, 96), 0.50 * fold)
    head = mix(head, (104, 84, 74), 0.8 * step(6.4, 5.7, d) * (y > cleft - 0.55) * (y < cleft + 0.26))
    for at in ((6.3, 5.4), (7.2, 6.3)):
        head = mix(head, (66, 58, 38), 0.80 * (np.hypot(d - at[0], y - at[1]) < 0.32))
    return head


def paint_jaw(attrs):
    _, _, d, k, _, _ = (attrs[..., i] for i in range(6))
    d = d + 50
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(222, 211, 196), (224, 216, 202), (232, 230, 216), (244, 243, 234), (250, 249, 243)])
    colour = mix(colour, (140, 130, 108), 0.42 * (np.abs(k - 1.72) < 0.15) * step(0.7, 1.5, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 0.5, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (118, 98, 88), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Silvery iris inside a broad ring of yellow, which is strongest above; a large black pupil with one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    above = b / EYE["radius"]
    silver = ramp(above, [-0.8, 0.0, 0.8], [(238, 236, 218), (246, 242, 216), (240, 226, 150)])
    yellow = ramp(above, [-1.0, -0.4, 0.4, 1.0], [(222, 202, 104), (234, 204, 62), (240, 200, 24), (206, 164, 16)])
    colour = mix(silver, yellow, step(0.70, 0.80, radius))
    colour = np.where((radius <= 0.49)[..., None], (14, 13, 17), colour)
    colour = np.where((radius > 0.96)[..., None], (124, 106, 50), colour)
    rim = ramp(above, [-1.3, -0.4, 0.5, 1.3], [(236, 234, 218), (214, 208, 180), (176, 164, 112), (140, 128, 76)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.85), np.abs(b - 0.85)) < 0.30)[..., None], (252, 252, 248), colour)


RAY = 0.14      # half the thickness of a soft ray
SPINE = 0.25


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: pale yellowish grey
    between bright pointed spines, with a slightly darker margin."""
    colour = ramp(m.along, [0.0, 0.45, 0.80, 1.0], [(196, 187, 134), (212, 204, 156), (200, 190, 138), (166, 154, 100)])
    colour *= (1 + 0.08 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.14 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (150, 138, 88), 0.45, first=SPINES), colour)
    spine = (m.ray < SPINE) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(226, 220, 188), (238, 233, 206), (214, 196, 140)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 6, SPINES], [0.38, 0.28, 0.05])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, SPINE)) & (m.along <= 1.04))


def paint_anal(m):
    """Bright yellow in front, paler and greyer behind."""
    place = m.cell + m.across
    front = step(9.0, 3.0, place)
    colour = mix(ramp(m.along, [0.0, 0.5, 1.0], [(206, 196, 138), (208, 198, 128), (182, 168, 92)]),
                 ramp(m.along, [0.0, 0.4, 1.0], [(236, 208, 84), (242, 200, 32), (232, 178, 14)]), front)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (178, 148, 46), 0.40, first=3)
    colour = np.where(((m.ray < SPINE) & (place < 2.5))[..., None], (250, 236, 160), colour)
    limit = 1 - np.where(m.cell < 3, 0.24, 0.05) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Bright yellow; the spine and the margin are paler."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(240, 228, 160), (240, 212, 64), (240, 204, 26), (230, 188, 24)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (204, 156, 20), 0.45, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.35))[..., None], (250, 238, 172), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m):
    """Pale yellowish grey, a little darker towards the rear, without a black edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [(230, 220, 190), (210, 201, 154), (190, 180, 128), (160, 150, 100)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.09 * step(0.15, 0.45, m.along))[..., None], colour)
    colour = mix(colour, (164, 152, 98), 0.35 * step(0.84, 1.0, outer))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m):
    """Clear: close to the colour of the flank, so that it reads as translucent, with a warm upper edge."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(222, 208, 164), (232, 222, 184), (236, 230, 200), (232, 226, 194)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (196, 182, 134), 0.55, branch=0.62)
    colour = np.where(((m.ray < SPINE) & (m.cell + m.across < 0.45))[..., None], (176, 158, 104), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        part, values = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[part] = painter(values)[part]
        alpha |= part
    for name, plain in (("mouth", (140, 98, 90)), ("gills", (112, 98, 78))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(mask)
    beyond[:, int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~mask)
    alpha &= ~(attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Positions are in units of the model.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` per cent at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0))
    clip.hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 28.0))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.6, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 16 * animkit.sine(phase, 4, l)), s * 9 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.3 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two tail beats a second. The deep front stays stiff, the tail drives,
    # and the pectoral fins scull along with every beat.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.0, 50), ("tail", 10.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (1 + 10 * animkit.sine(phase, 1, l)), s * 6 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 3.0, 1.1)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 7.0, 3.2)
    dart.hold("anal_fin", "position", (0, 1.5 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)
    ground = 7.4 * UNIT - placed((0, 3.6, 0))[1]

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
