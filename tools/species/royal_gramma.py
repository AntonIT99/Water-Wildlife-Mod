"""Royal gramma (Gramma loreto) of the Caribbean reefs: model, texture and animations.

    python tools/species/royal_gramma.py            writes the three asset files
    python tools/species/royal_gramma.py --layout   writes a texture that shows the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 29 % of
the length deep, the scales end at 82 %, and the single dorsal fin runs from 27 to 76 %.

So small a fish gets few faces. They are spent on the round cross-section, the head with the step behind
its gill cover and the outline of the fins; lips, cheek, scales and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "royal_gramma"
WIDTH, HEIGHT = 256, 160
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.3           # texels per percent
EYE_DENSITY = 3.0
SNOUT = 27.0            # height of the snout, which puts the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.4, -1.6, 1.7),
    (1.0, 3.0, -2.5, 2.4),
    (2.8, 5.9, -3.9, 3.2),
    (4.5, 8.0, -4.9, 4.1),
    (6.5, 9.4, -5.9, 4.9),
    (11.0, 11.2, -8.0, 5.8),
    (15.0, 12.6, -9.4, 6.2),
    (20.0, 14.2, -10.8, 6.4),
    (26.0, 15.6, -12.3, 6.8),
    (31.0, 16.1, -12.9, 6.9),
    (37.0, 16.2, -13.1, 6.8),
    (44.0, 15.7, -13.1, 6.4),
    (50.0, 14.7, -12.9, 5.9),
    (56.0, 13.1, -12.4, 5.2),
    (62.0, 11.2, -11.7, 4.5),
    (68.0, 9.2, -10.7, 3.8),
    (73.0, 7.4, -9.9, 3.2),
    (77.0, 6.4, -9.3, 2.6),
    (82.0, 5.8, -8.8, 1.9),
    (87.0, 5.9, -8.9, 0.0),
])
MOUTH_CORNER = 6.5
JOINTS = (50.0, 72.0, 82.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 1.5                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.46, 0.038), (0.81, 0.225), (1.00, 0.53), (0.72, 0.905)]
TAIL_SHAPE = [(0.56, 0.065), (0.86, 0.245), (1.00, 0.52), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.80, 0.65, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a large mouth that slopes down to below the eye."""
    return SNOUT + 0.2 - np.asarray(d) * 3.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


FOREHEAD_AT, CHEEK_AT = 11.0, 19.0
GILLS = [24.0, 25.2, 27.4, 27.6, 24.0, 20.0]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.82, 0.10), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17.5, 16.0], [(0.42, 0.025), (0.79, 0.155), (1.0, 0.58), (0.72, 0.88)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.45, 0.036), (0.82, 0.215), (1.0, 0.53), (0.73, 0.905)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.2, -1.0, 0.0, 0.4, -0.8, -2.2)
    end[:, 0] = (0, 0.28, 0.32, 0.32, 0.28, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.7, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.4, 0.25, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section(38.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 9, 10
EYE = dict(d=10.7, y=SNOUT + 3.7, radius=3.75)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (0, 1), "caudal": (201, 1), "dorsal_1": (1, 84), "dorsal_2": (76, 84), "anal": (1, 121), "pectoral": (204, 65), "pelvic": (87, 121),
          "eye": (228, 103), "jaw": (178, 84), "mouth": (182, 104), "gills": (192, 104)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SPLIT = 8                       # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def dorsal_rays():
    """The third to fifth spine are the highest, and the fin falls from there to the tail, where its soft rays run out into a point."""
    tips = [(29.6, 18.9), (33.0, 21.4), (36.4, 23.3), (39.8, 24.0), (43.2, 23.3), (46.4, 21.9), (49.6, 20.6), (52.8, 19.4), (56.0, 18.4), (59.0, 17.6), (62.0, 17.0), (65.0, 16.6),
            (68.0, 16.4), (71.4, 16.3), (75.0, 16.1), (78.8, 15.8), (82.6, 15.2), (85.0, 14.2), (82.6, 11.9), (80.4, 10.0), (78.8, 8.6), (78.0, 7.7)]
    bases = np.concatenate([27.2 + 22.8 / SPLIT * np.arange(SPINES), np.linspace(61.0, 76.4, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


ANAL_SPINES = 3


def anal_rays():
    """Three spines and ten soft rays that run out behind like the dorsal fin above."""
    tips = [(58.0, -15.2), (61.0, -16.8), (64.4, -18.1), (68.0, -19.0), (71.6, -19.6), (75.4, -19.8), (79.2, -19.3), (82.4, -18.0), (84.4, -16.0), (83.6, -13.8), (81.6, -12.0), (79.6, -10.8), (78.2, -10.0)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(55.0, 76.0, len(tips)), tips)]


def caudal_rays():
    """A fan with a shallow bay in its hind edge and pointed corners."""
    half = [(94.0, 11.0), (97.4, 12.0), (100.0, 11.9), (99.0, 9.4), (97.9, 7.0), (97.1, 4.7), (96.6, 2.4)]
    tips = [*half, (96.4, 0.0), *((d, -y) for d, y in half[::-1])]
    return [((82.0, AXIS + 6.6 * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, len(tips)), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A wide fan, longest in its middle."""
    rays = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [10.0, 14.4, 18.4, 17.8, 13.0]), np.radians(26 * t - 1)
        base = np.array([0.0, 2.4 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out into a long point that reaches past the start of the anal fin."""
    tips = [(19.0, 2.4), (35.0, 0.4), (24.0, -1.7), (17.6, -3.5), (13.2, -4.4), (9.4, -4.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 8, 12], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 2, 7, 12, 14], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.3, SNOUT - 4.4, z(30.0)])
PECTORAL_ALONG = unit([0.36, 0.0, 0.93])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, SNOUT - 11.8, z(27.6)])
PELVIC_ALONG = unit([0.16, -0.42, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.72, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 2, 0))
    body = model.bone("body", "root", (0, SNOUT + 2, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(27.2)), z(27.2)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(55.0)), z(55.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
        # The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth.
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (7.2, 0), flat[k], flat[k + 1], flat[k + 1] - (7.2, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.028)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [uv + corner for uv in (loft.flat[0][0] + (1, 0), loft.flat[0][WIDEST] + (1, 0), loft.flat[CORNER_RING][-1] + (1, -1), loft.flat[0][WIDEST] + (1, 0))],
                          outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    foot, dome = circle(EYE_RIM, -0.30), circle(0.76, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, and violet is dark by nature. So the flank
# carries the brightest violet that is still saturated; the back, which always lies in the light, the deeper and bluer one.

BLACK = (18, 12, 26)
VIOLET = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00],
          [(94, 36, 208), (106, 40, 224), (138, 54, 246), (164, 68, 255), (182, 76, 255), (194, 84, 255), (198, 98, 255), (198, 122, 255)])
YELLOW = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00],
          [(232, 164, 14), (242, 176, 16), (252, 192, 20), (255, 204, 26), (255, 208, 30), (255, 208, 34), (255, 206, 40), (255, 212, 70)])
SHADE = (84, 18, 176)           # the violet in a crease
LIGHT = (196, 118, 255)         # and where bone or scale catch the light
BAND = (92, 40, 22)             # the dark brown line through the eye
AMBER = (232, 150, 40)          # the short streak on the cheek
CELL = 4                        # texels from scale to scale


def turning(t):
    """Where, along the body, the first yellow dots stand and where all is yellow."""
    first = np.interp(t, [0.0, 0.10, 0.25, 0.50, 0.75, 0.92, 1.0], [56, 54, 48, 41, 41, 47, 50])
    return first, np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.80, 1.0], [60, 61.5, 64.5, 66, 64.5, 61])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    violet, yellow = ramp(t, *VIOLET), ramp(t, *YELLOW)
    # The cheek and the breast lean towards magenta, the forehead towards blue.
    violet = mix(violet, (212, 80, 246), 0.45 * step(17, 6, np.hypot(d - 25, (y + 3.5) * 1.25)))
    violet = mix(violet, (110, 52, 238), 0.50 * step(13, 3, d) * step(0.55, 0.30, t))
    violet *= (1 + 0.06 * (noise(d * 0.16, t * 6, 1) - 0.5))[..., None]
    # Scales lie on the grid of the texels, in rows that are shifted by half against each other: single
    # texels that stand still are calmer than round shapes cut by the grid.
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows // CELL
    along = columns + CELL // 2 * (row % 2)
    column, cx, cy = along // CELL, along % CELL, rows % CELL
    centre = d + (1.5 - cx) / DENSITY
    scaled = (~head) * step(0.05, 0.12, t) * step(0.95, 0.86, t) * step(83, 80, d)
    free = ((cx == 3) & (cy > 0) & (cy < 3)) | ((cx == 2) & (cy == 3))
    violet = mix(violet, SHADE, 0.20 * free * scaled)
    violet = mix(violet, LIGHT, 0.13 * ((cx == 1) & (cy == 1)) * scaled)
    yellow = mix(yellow, (222, 142, 12), 0.22 * free * scaled)
    yellow = mix(yellow, (255, 232, 110), 0.20 * ((cx == 1) & (cy == 1)) * scaled)
    # Towards the yellow half the violet turns to magenta, and on every scale stands a dot, larger from row to row.
    first, last = turning(t)
    ripe = (centre - first) / (last - first) + 0.16 * (paintkit.cell_random(column, row, 5) - 0.5)
    violet = mix(violet, (206, 46, 178), 0.62 * step(0.45, 1.0, ripe))
    dot = ((ripe > 0.0) & (cx == 1) & (cy == 1)) | ((ripe > 0.30) & (cx >= 1) & (cx <= 2) & (cy >= 1) & (cy <= 2))
    dot |= (ripe > 0.72) & (cx <= 2) & (cy >= 1)
    # Where the dots nearly touch, only specks of violet are left between their corners, on a tinge of orange: a whole
    # net would look like brickwork.
    speck = ((cx == 3) | (cx == 0)) & (cy == 0)
    violet = mix(violet, (246, 164, 44), step(0.55, 0.74, ripe) * np.where(speck, 0.15, 0.88))
    dots = mix(yellow, (240, 150, 96), 0.75 * step(0.45, 0.05, ripe))
    colour = np.where((dot & ~head)[..., None], dots, violet)
    colour = np.where(((ripe > 1.0) & ~head)[..., None], yellow, colour)
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.94, 0.97, 1.0, 1.02, 1.0, 0.95, 0.92, 0.95])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, (66, 14, 146), 0.60 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.085) & (k > 1.4) & (k < 4.6)))
    crease = np.where((d > turning(t)[1])[..., None], (196, 116, 10), SHADE)
    colour = mix(colour, crease, 0.42 * step(0.045, 0.015, t) * (d > 27) * (d < 76) + 0.35 * step(0.955, 0.985, t) * (d > 55) * (d < 76))
    return paint_face(colour, d, y, k, ring, t)


def paint_face(colour, d, y, k, ring, t):
    """The brown line through the eye, lips, cheek, the edges of the gill cover and the nostril."""
    head, sides = ring <= GILL_RING, step(0.95, 0.80, t)
    # Preopercle: a soft crease that bends forward below the cheek, with light behind it.
    edge = [(18.4, 5.0), (19.4, 1.4), (19.2, -2.6), (17.8, -5.6), (15.0, -7.4), (11.6, -7.4)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-7.6, -7.0, -5.6, -2.6, 1.4, 5.0], [11.6, 15.0, 17.8, 19.2, 19.4, 18.4])
    colour = mix(colour, SHADE, 0.45 * head * sides * step(0.70, 0.25, line) * step(11.0, 15.0, d))
    colour = mix(colour, LIGHT, 0.34 * head * sides * behind * step(0.5, 0.8, line) * step(2.0, 0.9, line))
    colour = mix(colour, LIGHT, 0.30 * head * sides * step(3.0, 0.8, np.hypot(d - 13.4, (y + 3.6) * 1.1)))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, [1.0, 2.0, 3.0, 4.0, 5.0], [25.2, 27.4, 27.6, 24.0, 20.0]) - d
    colour = mix(colour, LIGHT, 0.55 * (head & (rim < 1.5) & (rim > 0.45) & (k > 2.1) & (k < 4.9)))
    colour = mix(colour, (62, 12, 140), 0.80 * (head & (rim <= 0.45) & (k > 1.5) & (k < 4.9)))
    fold, _ = polyline_distance(d, y, [(23.0, -10.0), (18.0, -9.6), (12.0, -7.6)])
    colour = mix(colour, SHADE, 0.42 * head * sides * step(0.6, 0.2, fold))
    # Upper lip along the slanting mouth.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.6, 6.5], [1.4, 1.4, 1.0])
    upper = head & (y >= cleft - 0.25) & (d < 7.2)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (176, 86, 244), 0.55 * lip)
    colour = mix(colour, SHADE, 0.65 * (upper & ~lip & (y < cleft + height + 0.5)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (74, 20, 168), 0.55 * head * step(1.42, 1.14, socket))
    # The line: broad and dark on the lips, through the eye, then rising to the nape and running out there.
    stripe, _ = polyline_distance(d, y, [(0.0, 0.2), (4.0, 1.6), (10.7, 3.9), (15.0, 5.8), (22.6, 9.6)])
    colour = np.where((head & (stripe < np.interp(d, [0, 4, 14, 20, 23], [1.5, 1.0, 0.95, 0.72, 0.4])))[..., None], ramp(d, [0, 7, 16, 23], [(58, 24, 26), (78, 34, 24), BAND, (124, 62, 34)]), colour)
    streak, _ = polyline_distance(d, y, [(16.2, -0.9), (19.0, -0.4), (21.4, 0.5)])
    spot = np.hypot(d - 24.0, y - 0.9)
    colour = mix(colour, AMBER, 0.85 * (head & ((streak < 0.42) | (spot < 0.5))))
    colour = mix(colour, (44, 12, 74), 0.85 * (head & (np.abs(y - cleft) < 0.30) & (d < 7.2)))
    return mix(colour, (48, 14, 104), 0.75 * (head & (np.hypot(d - 3.6, y - 4.6) < 0.42)))


def paint_jaw(mask, attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(164, 74, 242), (152, 56, 244), (150, 56, 244), (158, 78, 242)])
    colour = mix(colour, SHADE, 0.55 * (np.abs(k - 0.62) < 0.15) * step(0.6, 1.6, d))      # fold under the lower lip
    colour = mix(colour, (70, 28, 30), 0.85 * step(3.0, 1.6, d) * (k < 0.95))              # the brown line begins on the chin
    return mix(colour, (44, 12, 74), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """A black pupil in a fine golden ring, on an iris of shining blue that the brown line crosses."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [(122, 92, 255), (72, 74, 236)])
    colour = np.where((np.abs(b - 0.42 * a) < 1.0)[..., None], (52, 24, 44), colour)
    colour = np.where((radius > 1.0)[..., None], (70, 22, 150), colour)
    colour = np.where((radius < 0.64)[..., None], (214, 160, 70), colour)
    colour = np.where((radius < 0.54)[..., None], (10, 8, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.66), np.abs(b - 0.66)) < 0.34)[..., None], (238, 240, 250), colour)


THIN = 0.27                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.7, 1.2, m.gap) * step(0.03, 0.15, m.along))


def paint_dorsal(m, mask, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: violet with a black spot
    between the third and sixth spine and a dark, dotted edge; yellow behind."""
    rays = dorsal_rays()
    base = np.array([ray[0] for ray in rays])
    outline = np.array([ray[1] for ray in rays])
    edge, _ = polyline_distance(p, q, outline[:SPINES + 6])
    foot = q - top(p)
    colour = ramp(foot, [0.0, 1.5, 5.0, 9.0], [(120, 42, 228), (152, 60, 250), (172, 84, 255), (182, 108, 255)])
    colour = lined(colour, m, (104, 32, 214), 0.50)
    gold = lined(ramp(foot, [0.0, 2.0, 9.0], [(238, 170, 18), (252, 196, 28), (255, 212, 66)]), m, (208, 140, 16), 0.50)
    # The rays lean back, so the border does too. It is broken by the grid like that of the body below it.
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    border = p - 0.55 * foot + 1.6 * (paintkit.cell_random(columns // 2, rows // 2, 9) - 0.5)
    colour = mix(colour, (206, 46, 178), 0.60 * step(56.5, 60.5, border))
    colour = np.where((border > 60.5)[..., None], gold, colour)
    # The edge: a dark line with a light tip on every membrane, and violet far back over the yellow.
    hem = (edge < 0.62) & (p > 44)
    colour = np.where((hem & (p < 80))[..., None], np.where((np.abs(m.across - 0.5) < 0.28)[..., None], (236, 176, 60), (92, 26, 176)), colour)
    spot = ((p - 39.8) / 3.3) ** 2 + ((q - SNOUT - 20.9 + 0.12 * (p - 39.8)) / 1.95) ** 2
    colour = np.where((spot < 1.0)[..., None], BLACK, np.where((spot < 1.5)[..., None], mix(colour, (176, 112, 255), 0.5), colour))
    limit = np.where(m.cell < SPINES - 1, 1 - 0.13 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 27.2 + 0.40 * (q - top(27.2))   # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > 27.4) & (p < base[-1, 0])
    colour = np.where((root & (m.cell < 0))[..., None], np.where((p > 60.5)[..., None], (234, 166, 16), (100, 36, 214)), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q):
    """Yellow with a violet foot in front and a violet line along its lower edge."""
    edge, _ = polyline_distance(p, q, [anal_rays()[0][0], *(tip for _, tip in anal_rays()[:9])])
    colour = lined(ramp(m.along, [0.0, 0.3, 1.0], [(238, 168, 18), (252, 194, 28), (255, 214, 70)]), m, (206, 138, 16), 0.55)
    colour = mix(colour, (190, 48, 196), 0.75 * step(59.5, 56.5, p + 0.4 * (bot(p) - q)))
    colour = np.where(((edge > 0.7) & (edge < 1.35) & (p < 81))[..., None], (146, 52, 236), colour)
    colour = np.where((edge <= 0.7)[..., None], (246, 188, 52), colour)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.12 * np.clip(m.across, 0, 1), 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q):
    """Yellow like the stalk, its clear outer half paler and faintly green in life."""
    colour = ramp(p, [81, 86, 92, 100], [(255, 204, 30), (255, 206, 38), (250, 208, 62), (238, 208, 92)])
    colour = lined(colour, m, (186, 140, 22), 0.50)
    colour = mix(colour, (186, 140, 22), 0.45 * step(0.9, 0.5, np.minimum(m.position, 1 - m.position) * 14) * (p > 84))       # the first and last ray are the strongest
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q):
    """Clear in life, with fine magenta rays: the membranes are open in the outer half, so that the dots of the flank show through."""
    colour = ramp(m.along, [0.0, 0.15, 0.5, 1.0], [(120, 34, 214), (160, 50, 240), (176, 66, 238), (206, 104, 224)])
    colour = mix(colour, (208, 74, 200), 0.65 * (m.ray < THIN) * step(0.10, 0.25, m.along))
    open_ = (m.along > 0.50) & (m.ray > 0.36) & (m.along < 0.97)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1))) & ~open_


def paint_pelvic(m, mask, p, q):
    """Violet to the tip, with a bluer leading edge and darker lines between the rays."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(118, 38, 206), (112, 40, 214), (94, 42, 222)])
    colour = lined(colour, m, (74, 20, 172), 0.60)
    (foot, spine), (_, tip) = pelvic_rays()[:2]
    front, _ = polyline_distance(p, q, [foot, spine, tip])
    colour = np.where((front < 0.5)[..., None], (126, 74, 232), colour)
    return colour, m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (196, 118, 150)), ("gills", (62, 14, 128))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), mask, p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 27.2))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering before its crevice: the pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 24 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Along the reef wall: two beats a second that swell and ebb, two lively ones and two weaker
    # ones, while the pectoral fins go on sculling.
    swim = animkit.Clip(2.0, 64)
    for bone, degrees, lag in (("body", -1.5, 0), ("rear", 4.6, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.78 + 0.30 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 17 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.8, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 5.6, 3.6)
    dart.hold("anal_fin", "position", (0, 1.8 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 7.1 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
