"""Red zebra (Maylandia estherae) of Lake Malawi: model, textures of both sexes and animations.

    python tools/species/red_zebra_cichlid.py            writes the four asset files
    python tools/species/red_zebra_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the lower lip to
the end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs from the side: the body is 30 % of the length
deep and deepest over the pelvic fins, the eye is large, the scales end at 79 %, and the dorsal fin runs
from 22 to 70 %.

One model carries two textures: the orange female and the pale blue male. Neither has the dark bars of the
other zebras of the lake. It is a small fish of large groups and gets few faces: they are spent on the round
cross-section, the head and the outline of the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "red_zebra_cichlid"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 128
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.2           # texels per percent
EYE_DENSITY = 2.8
SNOUT = 20.0            # height of the snout, which puts the belly at 0.09 units and the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 3.0, -2.9, 3.2),
    (1.0, 4.3, -3.7, 4.0),
    (2.2, 6.0, -4.6, 4.7),
    (3.8, 7.9, -5.6, 5.2),
    (5.4, 9.4, -6.4, 5.6),
    (8.0, 11.2, -7.6, 6.2),
    (10.9, 12.9, -8.8, 6.7),
    (17.0, 15.4, -10.9, 7.2),
    (23.0, 16.6, -12.5, 7.5),
    (29.0, 16.9, -13.3, 7.5),
    (36.0, 16.5, -13.2, 7.3),
    (42.0, 15.7, -12.7, 6.9),
    (48.0, 14.5, -11.9, 6.3),
    (54.0, 12.9, -10.6, 5.5),
    (60.0, 10.9, -8.8, 4.5),
    (66.0, 8.8, -6.8, 3.6),
    (70.5, 7.4, -5.6, 3.0),
    (75.0, 6.6, -4.9, 2.5),
    (79.0, 6.4, -4.7, 1.9),
    (84.0, 6.4, -4.7, 0.0),
])
MOUTH_CORNER = 5.4
JOINTS = (48.0, 70.5, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.85               # height of the middle of the tail
DORSAL_BASE = (22.4, 70.5)
ANAL_BASE = (55.4, 69.8)
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.50, 0.040), (0.86, 0.205), (1.00, 0.57), (0.71, 0.925)]
REAR_SHAPE = [(0.50, 0.045), (0.86, 0.215), (1.00, 0.56), (0.72, 0.910)]
TAIL_SHAPE = [(0.58, 0.065), (0.92, 0.240), (1.00, 0.50), (0.76, 0.840)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.85, 0.75, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and low, nearly level, as in fish that scrape algae off the rock."""
    return SNOUT + 0.2 - np.asarray(d) * 0.9 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.2):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 16.8
GILLS = [21.4, 22.6, 24.9, 25.6, 22.6, 19.2]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.86, 0.14), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 15.4, 13.8], [(0.46, 0.028), (0.85, 0.130), (1.0, 0.59), (0.73, 0.915)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.028), (0.86, 0.13), (1.0, 0.56), (0.74, 0.905)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.48, 0.036), (0.86, 0.195), (1.0, 0.55), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(84.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.4, -1.0, 0.0, 0.4, -0.8, -2.4)
    tip = snout(0.5, [(0.52, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.7, 0.45, 0.15)     # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.2, [(0.48, 0.06), (0.87, 0.34)]),
        snout(3.8, [(0.47, 0.045), (0.87, 0.26)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(36.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=10.9, y=SNOUT + 5.4, radius=3.05)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (202, 1), "pectoral": (206, 60), "eye": (219.5, 98), "jaw": (190.5, 61), "mouth": (240, 94), "gills": (247, 94),
          "pelvic": (132, 71), "dorsal_1": (1, 91), "dorsal_2": (68, 89), "anal": (157, 95)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 18, 10           # rays of the dorsal fin
SPLIT = 12                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Many spines of nearly even height that lean back, then soft rays that run out into a point over the tail."""
    spines = spread([(24.2, 18.9), (26.6, 21.3), (31.0, 22.8), (38.0, 23.3), (46.0, 22.6), (54.0, 20.9), (61.4, 19.2)], SPINES)
    upper = spread([(63.6, 19.2), (70.0, 19.1), (76.6, 18.2), (82.8, 16.4)], 6)
    lower = spread([(82.8, 16.4), (79.2, 13.0), (76.2, 10.6), (73.4, 8.6)], 5)[1:]
    first, last = DORSAL_BASE
    bases = np.concatenate([first + (JOINTS[0] - first) / SPLIT * np.arange(SPINES), np.linspace(60.2, last, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 3


def anal_rays():
    """Three spines and eight soft rays, drawn out to a point like the dorsal fin above."""
    tips = [(57.2, -13.0), (59.6, -14.8), (62.6, -15.8), (66.2, -16.2), (70.4, -15.9), (74.6, -15.0), (79.0, -13.4), (79.4, -12.5), (76.6, -9.9), (74.2, -8.0), (72.4, -6.6)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, len(tips)), tips)]


def caudal_rays():
    """A fan with blunt corners, a little hollow behind."""
    rays = []
    for t in np.linspace(-1, 1, 15):
        reach = np.interp(abs(t), [0, 0.3, 0.6, 0.86, 1], [96.6, 97.0, 98.4, 100.0, 98.0])
        rays.append(((79.0, AXIS + 5.4 * t), (reach, AXIS + 10.6 * np.sign(t) * abs(t) ** 0.92)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 9):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [9.0, 12.6, 17.0, 19.2, 17.2]), np.radians(20 * t - 4)
        base = np.array([0.0, 2.3 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out to a point."""
    tips = [(11.6, 3.0), (22.6, 2.0), (16.2, -0.4), (12.4, -2.1), (9.4, -3.1), (6.8, -3.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, SPLIT], pad=0.5, embed=2.0),
        "dorsal_2": Fin(second, [0, 7, 12, len(second) - 1], pad=0.5, embed=2.0),
        "anal": Fin(anal_rays(), [0, 3, 7, 10], pad=0.5, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 2, 7, 12, 14], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.7, SNOUT - 4.6, z(26.6)])
PECTORAL_ALONG = unit([0.38, -0.12, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, SNOUT - 11.2, z(31.0)])
PELVIC_ALONG = unit([0.14, -0.27, 0.95])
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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), z(DORSAL_BASE[0])))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), z(ANAL_BASE[0])))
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
                         [flat[k] - (1.0 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (1.0 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    chin = Loft([foremost, jaw_ring(2.2, 1.01), jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    for near, back in zip(chin.rings, chin.rings[1:]):
        jaw.add([near[0], near[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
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
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and on
# the sex. The game halves the light on a flank that faces east or west, so the skin is painted much
# brighter than it looks on a living fish.

GIRTH = [0.00, 0.10, 0.22, 0.42, 0.62, 0.80, 0.92, 1.00]      # from the back to the belly
SKIN = {"male": [(148, 184, 220), (160, 198, 234), (178, 212, 248), (188, 218, 250), (196, 223, 250), (206, 228, 248), (206, 224, 242), (200, 216, 236)],
        "female": [(226, 98, 22), (238, 108, 26), (255, 130, 40), (255, 142, 50), (255, 150, 64), (255, 164, 90), (255, 176, 108), (250, 178, 112)]}
EDGE = {"male": (128, 168, 208), "female": (226, 88, 16)}               # of a scale
MIDDLE = {"male": (224, 240, 255), "female": (255, 182, 108)}
STERN = {"male": (174, 214, 246), "female": (255, 124, 30)}
MESH = 8                        # size of a scale in texels, whose rows meet like the diamonds of a net


def paint_skin(mask, attrs, form):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[form])
    colour *= (1 + 0.09 * (noise(d * 0.18, t * 6, 1) - 0.5) + 0.05 * (noise(d * 0.7, t * 20, 2) - 0.5))[..., None]
    # The stern goes over into the tail in a deeper tone.
    colour = mix(colour, STERN[form], 0.65 * step(54, 80, d) * step(0.08, 0.22, t))
    # Scales: a paler middle and darker edges, clearest on the flank.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    net = ((xs + ys) % MESH == 0) | ((xs - ys) % MESH == 0)
    middle = np.maximum(np.abs((xs + ys) % MESH - MESH / 2), np.abs((xs - ys) % MESH - MESH / 2)) < 2.5
    scaly = ~head * step(0.93, 0.76, t) * step(0.03, 0.14, t) * step(83.2, 80.4, d)
    colour = mix(colour, EDGE[form], (0.24 if form == "male" else 0.27) * net * scaly)
    colour = mix(colour, MIDDLE[form], 0.24 * middle * scaly)
    # the lateral line: its front part high on the flank, the hind one along the middle of the tail
    for points in ([(25.5, 8.6), (36.0, 9.4), (48.0, 8.8), (57.0, 7.2)], [(53.0, 0.8), (66.0, 0.9), (79.0, 0.9)]):
        line, _ = polyline_distance(d, y, points)
        colour = mix(colour, EDGE[form], 0.30 * ~head * (line < 0.28))
    # Form: the middle of the flank catches the light, the edge below the back does not.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.90, 0.95, 0.98, 1.03, 1.02, 0.98, 0.95, 0.98])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    first, last = DORSAL_BASE
    colour *= (1 - 0.24 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 4.6)))[..., None]
    colour *= (1 - 0.14 * step(0.045, 0.015, t) * (d > first) * (d < last) - 0.12 * step(0.955, 0.985, t) * (d > ANAL_BASE[0]) * (d < ANAL_BASE[1]))[..., None]
    colour = mix(colour, CAUDAL[form][0], 0.85 * step(80.6, 83.4, d))
    return np.where(head[..., None], paint_head(colour, d, y, k, ring, t, form), colour)


HEAD = {
    "male": dict(crown=(168, 200, 226), snout=(170, 196, 222), cheek=(214, 230, 250), shine=(164, 206, 246), crease=(108, 138, 176), light=(238, 250, 255), lips=(206, 222, 238), cleft=(74, 88, 118)),
    "female": dict(crown=(236, 108, 26), snout=(255, 122, 28), cheek=(255, 164, 80), shine=(255, 184, 72), crease=(196, 78, 20), light=(255, 190, 112), lips=(255, 144, 52), cleft=(128, 44, 16))}


def paint_head(colour, d, y, k, ring, t, form):
    tone = HEAD[form]
    sides = step(0.94, 0.80, t)
    ex, ey = EYE["d"], EYE["y"] - SNOUT
    colour = mix(colour, tone["crown"], 0.55 * step(0.30, 0.10, t))
    colour = mix(colour, tone["snout"], 0.70 * step(9.5, 3.0, d) * step(0.95, 0.60, t))
    colour = mix(colour, tone["cheek"], 0.50 * step(4.6, 1.2, np.hypot(d - 12.4, y + 2.2)))
    # Gill cover: a gleam on its upper half.
    shine = step(1.1, 0.5, np.hypot((d - 20.2) / 3.8, (y - 0.4) / 5.4)) * step(15.8, 17.0, d)
    colour = mix(colour, tone["shine"], 0.65 * shine * (0.75 + 0.5 * (noise(d * 0.7, y * 0.7, 21) - 0.5)))
    # Cheek and gill cover: relief from soft light and shade on either side of the bone between them.
    line, _ = polyline_distance(d, y, [(15.4, 5.0), (16.2, 1.2), (15.9, -3.0), (14.0, -6.2), (10.2, -6.6)])
    behind = d > np.interp(y, [-6.6, -6.2, -3.0, 1.2, 5.0], [10.2, 14.0, 15.9, 16.2, 15.4])
    colour = mix(colour, tone["crease"], 0.55 * sides * step(0.75, 0.25, line))
    colour = mix(colour, tone["light"], 0.45 * sides * behind * step(0.55, 0.85, line) * step(1.9, 0.9, line))
    # the soft rim of the gill cover, and the fold of the throat below it
    colour = mix(colour, tone["crease"], 0.60 * ((ring > GILL_RING - 0.085) & (k > 1.5) & (k < 4.9)))
    fold, _ = polyline_distance(d, y, [(21.6, -9.0), (17.8, -9.1), (12.6, -7.1)])
    colour = mix(colour, tone["crease"], 0.36 * sides * step(0.75, 0.25, fold))
    # Lips: thick, set off from the snout behind them by a fold.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.6, 5.8], [2.2, 2.0, 0.9])
    upper = (y >= cleft - 0.25) & (d < 6.0)
    lip = upper & (y < cleft + height)
    colour = mix(colour, tone["lips"], 0.85 * lip)
    colour = mix(colour, tone["crease"], 0.50 * (upper & ~lip & (y < cleft + height + 0.6)))
    colour = mix(colour, tone["cleft"], 0.80 * ((np.abs(y - cleft) < 0.33) & (d < 6.1)))
    socket = np.hypot(d - ex, y - ey) / EYE["radius"]
    colour = mix(colour, tone["crease"], 0.50 * step(1.45, 1.15, socket))
    return mix(colour, tone["cleft"], 0.70 * (np.maximum(np.abs(d - 5.2), np.abs(y - 5.8)) < 0.40))      # nostril


def paint_jaw(mask, attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tone = HEAD[form]
    lower = SKIN[form][-2]
    colour = ramp(k, [0.0, 0.5, 1.3, 2.0], [tone["lips"], np.array(tone["lips"]) * 0.97, mix(np.array(tone["lips"], float), lower, 0.5), lower])
    colour = mix(colour, tone["crease"], 0.45 * (np.abs(k - 0.72) < 0.14) * step(0.8, 1.8, d) * step(4.8, 3.2, d))      # fold under the lower lip
    # behind, below the lip, over into the skin of the throat
    colour = mix(colour, lower, step(2.4, 4.8, d) * step(0.35, 0.75, k))
    return mix(colour, tone["cleft"], 0.55 * (k < 0.10))


def paint_eye(mask, attrs, form):
    """Black pupil in a thin golden ring; the iris round it is dark, with a gleam of the skin's colour."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    outer, rim = ((62, 74, 98), (44, 54, 76)) if form == "male" else ((78, 52, 30), (58, 34, 20))
    gold = [(220, 190, 120), (240, 220, 164)] if form == "male" else [(255, 176, 62), (255, 214, 120)]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], [np.array(outer) * 1.3, np.array(outer) * 0.8])
    colour = np.where((radius > 0.97)[..., None], rim, colour)
    colour = np.where((radius < 0.70)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], gold), colour)
    colour = np.where((radius < 0.53)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.36)[..., None], (236, 242, 246), colour)


THIN = 0.32                     # half a ray
# From the base to the tips.
CAUDAL = {"male": [(176, 214, 244), (180, 218, 246), (194, 228, 250), (222, 242, 252)], "female": [(255, 126, 32), (255, 122, 28), (255, 132, 36), (255, 164, 62)]}
DORSAL = {"male": [(170, 208, 240), (176, 214, 246), (188, 224, 250), (212, 238, 253)], "female": [(248, 116, 28), (255, 130, 38), (255, 148, 54), (255, 176, 76)]}
ANAL = {"male": [(182, 212, 238), (184, 216, 244), (196, 226, 250), (222, 240, 252)], "female": [(255, 158, 74), (255, 152, 62), (255, 158, 64), (255, 180, 84)]}
PECTORAL = {"male": [(186, 212, 234), (192, 218, 240), (200, 226, 246), (212, 234, 250)], "female": [(255, 146, 48), (255, 156, 58), (255, 166, 70), (255, 178, 84)]}
PELVIC = {"male": [(176, 204, 230), (170, 200, 230), (178, 208, 236), (196, 220, 242)], "female": [(255, 162, 78), (255, 150, 58), (255, 152, 56), (255, 168, 70)]}
RAY = {"male": (0.80, 0.86, 0.91), "female": (0.95, 0.83, 0.70)}
PALE = {"male": (226, 243, 255), "female": (255, 192, 88)}             # edges of the fins
EGG, EGG_RIM = (255, 202, 44), (238, 150, 30)


def paint_fin(m, tones, form, seed, spines=0):
    """Membrane with darker rays."""
    colour = ramp(m.along, [0.0, 0.3, 0.65, 1.0], tones[form])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 4, seed) - 0.5))[..., None]
    lines = m.ray < np.where(m.cell < spines, THIN + 0.05, THIN)
    return mix(colour, colour * RAY[form], lines * step(0.75, 1.35, m.gap) * step(0.03, 0.15, m.along))


def egg_spots(colour, p, q, spots, strength=1.0):
    for at, up, radius in spots:
        far = np.hypot(p - at, q - SNOUT - up)
        colour = mix(colour, EGG_RIM, strength * 0.75 * (far < radius + 0.45))
        colour = mix(colour, EGG, strength * (far < radius))
    return colour


def paint_dorsal(m, p, q, first, last, form):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour = paint_fin(m, DORSAL, form, 7, spines=SPINES - 1)
    edge, _ = polyline_distance(p, q, [tip for _, tip in dorsal_rays()])
    colour = mix(colour, PALE[form], (0.75 if form == "male" else 0.55) * step(1.15, 0.5, edge) * (p < 80))
    # behind the tip of each spine the membrane falls away, which gives the front part its jagged edge
    limit = np.where(m.cell < SPINES - 1, 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    start, end = DORSAL_BASE
    ahead = p < start + 0.40 * (q - top(start))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > start + 0.2) & (p < end)
    colour = np.where((root & (m.cell < 0))[..., None], DORSAL[form][0], colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, p, q, form):
    """Both sexes have egg spots; those of the male are larger and round, those of the female small and pale."""
    colour = paint_fin(m, ANAL, form, 11, spines=ANAL_SPINES - 1)
    edge, _ = polyline_distance(p, q, [tip for _, tip in anal_rays()])
    colour = mix(colour, PALE[form], 0.65 * step(1.1, 0.5, edge) * (p < 78))
    if form == "male":
        colour = egg_spots(colour, p, q, [(75.4, -12.9, 0.95), (71.4, -11.8, 0.95), (67.6, -12.6, 0.85)])
    else:
        colour = egg_spots(colour, p, q, [(74.6, -12.5, 0.60), (71.2, -11.7, 0.60)], 0.85)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1), 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, p, q, form):
    colour = paint_fin(m, CAUDAL, form, 13)
    colour = mix(colour, PALE[form], 0.40 * step(0.90, 0.97, m.along))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, p, q, form):
    """Clear in life: here a little paler than the flank behind it."""
    colour = paint_fin(m, PECTORAL, form, 14)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, p, q, form):
    """With a pale leading edge, which runs out into the drawn-out first ray."""
    colour = paint_fin(m, PELVIC, form, 12)
    front = m.inside & (m.cell == 0) & (m.across < 0.5)
    colour = mix(colour, PALE[form], 0.75 * front)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


PLAIN = {"male": (("mouth", (190, 146, 150)), ("gills", (112, 134, 164))), "female": (("mouth", (206, 110, 84)), ("gills", (176, 66, 22)))}


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, form)[mask], True
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at[:3], 0, SHARED, form), "dorsal_2": lambda *at: paint_dorsal(*at[:3], SHARED, len(whole), form),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q, form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL_BASE[0]))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering close to the rock, head a little down: the pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.2, 56)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 6.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 24 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (4.0 + 2.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second, one of them a little stronger, while the pectoral fins go on sculling.
    swim = animkit.Clip(1.0, 40)
    for bone, degrees, lag in (("body", -1.6, 0), ("rear", 4.4, 50), ("tail", 10.0, 105), ("caudal_fin", 16.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.92 + 0.12 * sine(phase, 1, l / 2)) * sine(phase, 2, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 15 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 1.4, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 4.0, 3.4)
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
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 7.9 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, texture in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{texture}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, sex)))
    check_layout(fish)
