"""Golden julie (Julidochromis ornatus) of Lake Tanganyika: model, texture and animations.

    python tools/species/golden_julie.py            writes the three asset files
    python tools/species/golden_julie.py --layout   writes a texture that shows the layout instead

An adult of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip lies at
SNOUT. Proportions are measured from photographs of wild fish from the side: a slender, almost cigar-shaped
body, 18 % of the length deep and two thirds as wide, the tail fin set on at 82 %.

So small a fish gets few faces. They are spent on the round cross-section, the head with the step behind its
gill cover and the eye. The outlines of the fins are cut out of plain sheets by the texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "golden_julie"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.12
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.8           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 13.6            # height of the snout, which puts the tips of the pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.0, 1.1),
    (1.0, 1.7, -1.5, 1.6),
    (2.4, 3.3, -2.4, 2.4),
    (4.4, 5.0, -3.2, 3.3),
    (7.5, 6.9, -4.3, 4.2),
    (11.0, 8.2, -5.2, 4.9),
    (17.5, 9.6, -6.4, 5.8),
    (24.0, 10.2, -7.1, 6.2),
    (30.0, 10.8, -7.6, 6.3),
    (37.0, 11.0, -7.7, 6.2),
    (48.0, 10.7, -7.1, 5.6),
    (60.0, 9.5, -5.3, 4.3),
    (72.0, 7.4, -2.9, 2.7),
    (78.0, 6.5, -2.1, 2.0),
    (82.0, 6.3, -1.9, 1.5),
    (87.0, 6.4, -2.0, 0.0),
])
MOUTH_CORNER = 4.4
JOINTS = (48.0, 72.0, 82.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 2.2                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The flank is widest below its middle, so that most of it gets some of the light from above.
BODY_SHAPE = [(0.46, 0.045), (0.86, 0.245), (1.00, 0.56), (0.70, 0.900)]
REAR_SHAPE = [(0.48, 0.050), (0.86, 0.250), (1.00, 0.55), (0.71, 0.895)]
TAIL_SHAPE = [(0.54, 0.065), (0.87, 0.255), (1.00, 0.54), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.40, 0.70, 0.55, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front and nearly level."""
    return SNOUT + 0.1 - np.asarray(d) * 0.16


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


BROW_AT, FOREHEAD_AT, CHEEK_AT = 7.4, 11.4, 18.0
GILLS = [22.0, 23.6, 25.8, 26.0, 23.2, 19.4]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.80, 0.12), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 16.5, 15.0], [(0.44, 0.03), (0.82, 0.160), (1.0, 0.60), (0.72, 0.89)])
    # The rings between them bend forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    brow = section(BROW_AT, [(0.44, 0.020), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for ring, at in ((brow, BROW_AT), (forehead, FOREHEAD_AT)):
        for k in (2, 3):
            ring[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.46, 0.040), (0.85, 0.225), (1.0, 0.57), (0.72, 0.900)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.2, -1.0, 0.0, 0.2, -0.8, -2.2)
    end[:, 0] = (0, 0.28, 0.32, 0.32, 0.28, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.6, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.4, 0.25, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.4, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        brow,
        forehead,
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


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 9, 11, 12
EYE = dict(d=11.3, y=SNOUT + 2.75, radius=2.35)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (2, 88), "dorsal_2": (64, 88), "dorsal_1": (64, 128), "anal": (64, 156), "pelvic": (2, 142),
          "pectoral": (170, 128), "eye": (224, 88), "jaw": (224, 118), "mouth": (224, 146), "gills": (232, 146)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 21, 6            # rays of the dorsal fin
SPLIT = 11                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
FIRST_SPINE = 23.5


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Low spines along nearly the whole back, then soft rays that run out into a point over the root of the tail."""
    spines = spread([(24.9, 11.5), (28.0, 13.0), (33.0, 14.3), (42.0, 15.0), (52.0, 15.0), (62.0, 14.3), (71.0, 13.6)], SPINES)
    soft = [(74.6, 13.5), (79.0, 13.2), (85.6, 12.4), (83.4, 10.3), (81.8, 8.5), (80.6, 7.1)]
    bases = np.concatenate([FIRST_SPINE + (JOINTS[0] - FIRST_SPINE) / SPLIT * np.arange(SPINES), np.linspace(70.0, 79.0, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL_SPINES = 9


def anal_rays():
    """Nine short spines and five soft rays, drawn out behind like the dorsal fin above."""
    spines = spread([(55.6, -8.1), (58.0, -9.0), (62.0, -9.3), (67.0, -8.9), (73.0, -8.0)], ANAL_SPINES)
    tips = np.vstack([spines, [(77.0, -7.6), (84.6, -7.0), (82.8, -5.4), (81.4, -4.0), (80.2, -2.9)]])
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(54.0, 78.6, len(tips)), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A rounded fan, longest in its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [7.4, 10.4, 12.8, 12.6, 9.8]), np.radians(22 * t - 3)
        base = np.array([0.0, 1.6 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first two of them drawn out into a point."""
    tips = [(9.4, 1.9), (18.0, 0.9), (13.4, -0.6), (10.0, -1.9), (7.6, -2.7), (5.6, -3.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 6), tips)]


# Half the height of the rounded tail fin at each length.
CAUDAL = [(80.5, 3.9), (82.0, 4.3), (85.0, 5.9), (88.0, 7.0), (91.0, 7.6), (93.5, 7.6), (96.0, 6.8), (98.0, 5.3), (99.3, 3.5), (99.9, 1.7), (100.0, 0.0)]

# The sheets on the midline from which these fins are cut: in dorsal and anal fin heights from the snout, in the tail from its middle.
SHEETS = {
    "dorsal_1": [[(22.0, 8.5), (36.0, 9.3), (38.0, 15.8), (24.0, 13.2)], [(36.0, 9.3), (49.0, 9.2), (54.0, 15.8), (38.0, 15.8)]],
    "dorsal_2": [[(44.5, 9.0), (62.0, 7.6), (66.0, 15.2), (48.5, 15.8)], [(62.0, 7.6), (79.8, 5.2), (87.0, 12.6), (66.0, 15.2)]],
    "anal": [[(52.4, -4.6), (66.0, -2.8), (70.0, -9.9), (54.2, -10.0)], [(66.0, -2.8), (79.4, -0.8), (86.2, -7.2), (70.0, -9.9)]],
    "caudal": [[(80.4, -4.4), (80.4, 4.4), (90.4, 8.2), (90.4, -8.2)], [(90.4, -8.2), (90.4, 8.2), (100.4, 7.0), (100.4, -7.0)]],
    "pelvic": [[(-1.6, 1.7), (-1.6, -1.8), (8.4, -3.4), (9.4, 2.4)], [(9.4, 2.4), (8.4, -3.4), (18.6, 0.2), (18.6, 1.4)]],
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.7, SNOUT - 2.6, z(27.2)])
PECTORAL_ALONG = unit([0.36, -0.10, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 6.9, z(28.0)])
PELVIC_ALONG = unit([0.16, -0.32, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.62, -0.72, 0]), PELVIC_ALONG))


def add_fins(model):
    """The pectoral fin is a fan; all others are cut from the sheets above."""
    pectoral = Fin(pectoral_rays(), [0, 2, 6, 9], pad=0.4, embed=1.2)

    def cut(mesh, name, place, outward, mirrored=False):
        quads = np.array(SHEETS[name], float)
        if name != "pelvic":
            quads[..., 1] += AXIS if name == "caudal" else SNOUT
        low, high = quads.min(axis=(0, 1)), quads.max(axis=(0, 1))
        # Shifted by less than a texel, so that all fins of the midline share one grid: where the two parts of the dorsal fin overlap they show the same.
        at = np.ceil(np.array(LAYOUT[name]) + (-low[0] * DENSITY, high[1] * DENSITY))
        for quad in quads:
            mesh.add([place(p, q) for p, q in quad], [at + (p * DENSITY, -q * DENSITY) for p, q in quad], outward=outward, island=name,
                     attrs=[tuple(pq) for pq in quad], mirrored=mirrored)

    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        cut(model.mesh(bone), name, lambda p, q: (0, q, z(p)), (-1, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flip = np.array([sign, 1, 1])
        cut(model.mesh(f"pelvic_{side}"), "pelvic", lambda p, q, f=flip: (PELVIC_ORIGIN + p * PELVIC_ALONG + q * PELVIC_ACROSS) * f, (0.2 * sign, 1, 0), sign < 0)
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                        outward=(1, 0.2, 0), mirror=sign < 0, mirrored=sign < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 1.5, 0))
    body = model.bone("body", "root", (0, SNOUT + 1.5, z(30)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(FIRST_SPINE)), z(FIRST_SPINE)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(54)), z(54)))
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
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.7, z(3.4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    add_fins(model)
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [uv + corner for uv in (loft.flat[0][0] + (1, 0), loft.flat[0][WIDEST] + (1, 0), loft.flat[CORNER_RING][-1] + (1, -1), loft.flat[0][WIDEST] + (1, 0))],
                          outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model)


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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 3, 2), (CORNER_RING + 3, 3), (CORNER_RING, 3))])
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
# The game halves the light on a flank that faces east or west, so the yellow is painted lighter than it
# is in life; the back, which always lies in the light, carries its deeper tone.

BLACK = (38, 28, 24)            # a warm brown-black
PALE = (255, 246, 196)          # the lines between the stripes
HEM = (196, 226, 255)           # the bluish white edge of the fins
SUBMARGIN = (84, 70, 44)        # and the dark band inside it
SKIN = ([0.00, 0.20, 0.45, 0.62, 0.72, 0.84, 1.00],
        [(214, 184, 84), (246, 226, 138), (254, 240, 170), (255, 234, 126), (255, 226, 100), (255, 234, 138), (254, 246, 208)])
SHADE = (186, 140, 58)          # a crease or the edge of a scale
LIGHT = (255, 250, 214)         # and where a scale catches the light

ROW_ZERO = AXIS + 0.2           # the row that ends in the middle of the tail
ROW_WIDTH = ([22, 40, 72], [2.05, 1.95, 1.50])
COLUMN = 1.90                   # length of a scale

# The stripes on the body: middle and half width, as shares of the depth below the back.
UPPER = ([22, 40, 60, 72, 80], [0.075, 0.075, 0.080, 0.10, 0.14], [0.062, 0.062, 0.068, 0.09, 0.12])
SECOND = ([22, 40, 60, 72, 80], [0.300, 0.300, 0.296, 0.28, 0.24], [0.080, 0.080, 0.084, 0.095, 0.10])
THIRD = ([22, 40, 60, 72, 82], [0.578, 0.570, 0.565, 0.560, 0.550], [0.078, 0.078, 0.084, 0.108, 0.130])
SPOT = (84.7, 2.2, 2.35, 2.65)  # at the root of the tail fin: middle, half length, half height


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def spot_distance(d, y):
    """Below 1 inside the black spot, whose edge is a little frayed. It lies half on the skin, half on the fin."""
    return np.hypot((d - SPOT[0]) / SPOT[2], (y - SPOT[1]) / SPOT[3]) + 0.16 * (noise(d * 0.9, y * 0.9, 5) - 0.5)


def stripes(d, y):
    """How dark the stripes behind the head are, 0 to 1. Their edges wave with the scales."""
    depth = (top(d) - bot(d))
    share = (top(d) - SNOUT - y) / depth
    wave = (0.20 * np.sin(2 * np.pi * d / COLUMN) + 0.55 * (noise(d * 0.45, 0.3, 7) - 0.5)) / depth
    dark = np.zeros(np.shape(d))
    for (at, middle, wide), last in ((UPPER, 81.2), (SECOND, 81.2), (THIRD, 82.0)):
        away = np.abs(share + wave - np.interp(d, at, middle)) - np.interp(d, at, wide)
        dark = np.maximum(dark, step(0.10, -0.10, away * depth) * (d < last - 1.6 * (np.abs(share + wave - np.interp(d, at, middle)) / np.interp(d, at, wide)) ** 2))
    # Below the end of the dorsal fin the upper two run together.
    joined = (share < 0.36) & (d > 74.5 - 5 * np.abs(share - 0.19)) & (d < 81.0 - 14 * np.abs(share - 0.16))
    # Between the uppermost stripes of both sides the narrow foot of the dorsal fin is dark too.
    return np.maximum(dark, joined | (share < 0.075) & (d < 79.4))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, *SKIN)
    colour *= (1 + 0.05 * (noise(d * 0.18, t * 6, 1) - 0.5))[..., None]     # large, soft clouds
    # Scales: pale in the middle, a little deeper along the free edge, an arc that opens towards the head.
    number, column, across, cx = scale_place(d, h)
    scaled = (~head) * step(0.05, 0.13, t) * step(0.97, 0.86, t) * step(83, 81, d)
    bow = cx + 0.40 * across ** 2
    edge, shine = (bow > 0.78) & (bow < 1.14), (bow > 0.30) & (bow < 0.72)
    colour = mix(colour, SHADE, 0.17 * edge * scaled)
    colour = mix(colour, LIGHT, 0.25 * shine * scaled)
    # Form: back and lower flank turn away from the light.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.93, 0.96, 0.99, 1.02, 1.0, 0.97, 0.95, 0.97])[..., None]
    dark = np.where(head, 0, stripes(d, y))
    black = mix(np.broadcast_to(np.array(BLACK, float), colour.shape), (74, 56, 40), 0.45 * shine * scaled)
    # The skin between the stripes is paler than the flank below them.
    share = (top(d) - SNOUT - y) / (top(d) - bot(d))
    colour = mix(colour, PALE, 0.60 * (~head) * step(0.60, 0.52, share) * step(0.10, 0.16, share))
    colour = mix(colour, black, dark)
    colour = np.where((spot_distance(d, y) < 1)[..., None], BLACK, colour)
    # Shadow behind the gill cover and where the anal fin stands on the body.
    colour = mix(colour, (120, 84, 44), 0.55 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.07) & (k > 1.4) & (k < 4.6)))
    colour = mix(colour, SHADE, 0.30 * step(0.955, 0.985, t) * (d > 54) * (d < 79))
    # The short black bar before the root of the pectoral fin.
    colour = np.where(((~head) & (np.abs(d - 26.9) < 0.60) & (np.abs(y + 2.9) < 1.7))[..., None], BLACK, colour)
    return paint_face(colour, x, d, y, k, ring, t)


# The head: black above a line from the snout below the eye to the gill cover, with pale lines and dashes.
MASK = ([0.0, 3.0, 7.0, 11.3, 17.0, 26.0], [0.4, 0.2, 0.2, 0.1, -0.4, -1.1])
PALE_LINES = [([(27.0, 2.7), (21.0, 3.5), (17.5, 3.8), (14.8, 3.7)], 0.72),         # between the second and the third stripe
              ([(27.0, 7.2), (21.0, 7.0), (16.8, 6.6), (13.6, 6.5), (11.4, 6.3)], 0.62),   # between the first and the second
              ([(9.0, 5.1), (7.4, 3.9), (5.2, 2.8), (3.0, 2.0)], 0.55)]             # from the eye to the snout
# On top of the head, seen from above: distance behind the snout and beside the middle.
DASHES = [([(6.4, 2.6), (7.6, 1.7), (8.6, 0.9)], 0.42), ([(9.8, 3.3), (11.2, 2.4), (12.2, 1.2)], 0.45),
          ([(13.6, 3.0), (15.2, 1.9)], 0.45), ([(17.0, 2.9), (20.6, 2.6)], 0.40)]


def paint_face(colour, x, d, y, k, ring, t):
    """Lips, cheek, the black mask with its pale lines and the edge of the gill cover."""
    head = ring <= GILL_RING
    below = np.interp(d, *MASK) - y         # how far under the mask
    # Cheek and throat are cream, faintly pink, turning yellow on the gill cover.
    cream = ramp(d, [3, 12, 20, 26], [(250, 236, 216), (254, 240, 206), (254, 234, 158), (252, 226, 116)])
    cream = mix(cream, (255, 248, 226), step(0.75, 0.95, t))
    colour = np.where(head[..., None], cream, colour)
    colour = mix(colour, (206, 164, 112), 0.45 * (head & (np.abs(polyline_distance(d, y, [(16.6, -0.8), (17.8, -2.6), (17.0, -4.6)])[0]) < 0.24)))
    wave = 0.35 * (noise(d * 0.6, 3.3, 9) - 0.5)
    colour = mix(colour, BLACK, head * step(0.12, -0.12, below + wave))
    for line, wide in PALE_LINES:
        away, _ = polyline_distance(d, y, line)
        colour = mix(colour, PALE, head * step(wide + 0.12, wide - 0.12, away + 0.5 * wave))
    for line, wide in DASHES:
        away, _ = polyline_distance(d, x, line)
        colour = mix(colour, PALE, head * (k < 1.9) * step(wide + 0.12, wide - 0.12, away))
    # A blue glint runs along the lower edge of the mask, behind the mouth.
    colour = mix(colour, (178, 206, 246), 0.65 * (head & (below > 0.1) & (below < 0.55) & (d > 5) & (d < 20)) * (noise(d * 0.7, 1.7, 13) > 0.40))
    # Thick, greyish blue lips.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0.6, 2.4, 4.4], [1.2, 1.15, 0.8])
    upper = head & (y >= cleft - 0.25) & (d < 4.9)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (164, 160, 168), 0.85 * lip)
    colour = mix(colour, (64, 48, 44), 0.85 * (head & (np.abs(y - cleft) < 0.26) & (d < 5.0)))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, [0, 1, 2, 3, 4, 5], GILLS) - d
    colour = mix(colour, (255, 250, 222), 0.80 * (head & (below > 0) & (rim < 0.85) & (rim > 0.32) & (k < 4.9)))
    colour = mix(colour, (138, 98, 52), 0.70 * (head & (below > 0) & (rim <= 0.32) & (k < 4.9)))
    return mix(colour, (12, 9, 9), 0.75 * (head & (np.hypot(d - 5.7, y - 3.6) < 0.36)))


def paint_jaw(mask, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(208, 206, 220), (236, 222, 218), (248, 234, 216), (254, 246, 226)])
    colour = mix(colour, (170, 136, 108), 0.50 * (np.abs(k - 0.62) < 0.15) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (64, 48, 44), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """The third stripe runs through the eye: a dark iris with a golden ring and a pale blue arc above and below the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.array((30, 22, 20), float), (*a.shape, 3)).copy()
    colour = np.where((radius < 0.94)[..., None], (92, 70, 48), colour)
    colour = np.where(((radius < 0.94) & (radius > 0.64) & (b > 0.35 * EYE["radius"]))[..., None], (168, 220, 244), colour)
    colour = np.where(((radius < 0.90) & (radius > 0.68) & (b < -0.48 * EYE["radius"]))[..., None], (134, 178, 206), colour)
    colour = np.where((radius < 0.64)[..., None], (222, 184, 92), colour)
    colour = np.where((radius < 0.52)[..., None], (10, 9, 12), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.50)) < 0.25)[..., None], (240, 246, 252), colour)


THIN = 0.20                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.6, 1.0, m.gap) * step(0.03, 0.15, m.along))


def edged(colour, edge, hem=0.55, band=1.0):
    """The dark band and the thin pale blue hem along the free edge of a fin."""
    colour = mix(colour, SUBMARGIN, 0.60 * step(band + 0.25, band - 0.15, edge))
    return np.where((edge < hem)[..., None], HEM, colour)


def paint_dorsal(p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: yellow, darker at its foot, where the
    uppermost stripe reaches onto it, and notched behind the tip of each spine."""
    rays = dorsal_rays()
    m = paintkit.FinMap(p, q, rays)
    base = np.array([ray[0] for ray in rays])
    edge, _ = polyline_distance(p, q, [ray[1] for ray in rays[:SPINES + 3]])
    colour = ramp(q - top(p), [0.0, 0.7, 1.4, 4.0, 6.0], [(92, 72, 40), (150, 122, 56), (244, 214, 98), (255, 230, 118), (255, 234, 134)])
    colour = lined(colour, m, (214, 178, 80), 0.55)
    colour = edged(colour, edge)
    limit = np.where(m.cell < SPINES - 1, 1 - 0.09 * (m.cell > 0) * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > FIRST_SPINE + 0.2) & (p < base[-1, 0])
    colour = np.where((root & (m.cell < 0))[..., None], (92, 72, 40), colour)
    (foot, low), (tip, high) = rays[0]
    behind = p >= foot + (q - low) * (tip - foot) / (high - low) - 0.15     # nothing stands in front of the first spine
    return colour, root | behind & (m.cell >= first) & (m.cell <= last) & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1))


def paint_anal(p, q):
    rays = anal_rays()
    m = paintkit.FinMap(p, q, rays)
    edge, _ = polyline_distance(p, q, [rays[0][0], *(tip for _, tip in rays[:ANAL_SPINES + 2])])
    colour = ramp(bot(p) - q, [0.0, 1.0, 4.0], [(255, 230, 118), (252, 226, 112), (255, 234, 134)])
    colour = edged(lined(colour, m, (214, 178, 80), 0.55), edge)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.08 * np.clip(m.across, 0, 1), 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    # The short last rays claim some texels behind the fin too; its hind edge cuts them off.
    hind = np.array([*(tip for _, tip in rays[ANAL_SPINES + 1:]), rays[-1][0]])
    ahead = p <= np.interp(q, hind[:, 1], hind[:, 0]) + 0.15
    return colour, m.inside & (m.along <= limit) & ahead


def paint_caudal(p, q):
    """A rounded fan. Its rays spread from a point inside the tail stalk; the black spot of the skin goes on over its root."""
    y = q - AXIS
    outline = np.array(CAUDAL)
    alpha = np.abs(y) <= np.interp(p, outline[:, 0], outline[:, 1], right=-1)
    edge, _ = polyline_distance(p, np.abs(y), CAUDAL)
    colour = ramp(p, [81, 86, 92, 100], [(255, 234, 130), (255, 228, 112), (254, 228, 116), (252, 230, 132)])
    angle = np.degrees(np.arctan2(y, p - 74.0)) / 3.9
    ray = np.abs(angle - np.round(angle)) * np.radians(3.9) * (p - 74.0)
    colour = mix(colour, (214, 178, 80), 0.45 * (ray < THIN) * step(84, 88, p))
    # Faint rows of darker dots between the rays.
    dots = (ray > 0.32) & (np.abs((np.hypot(p - 74, y) / 1.9 + 0.5 * (np.floor(angle) % 2)) % 1 - 0.5) < 0.24)
    colour = mix(colour, (204, 170, 76), 0.40 * dots * step(87, 89, p))
    colour = edged(colour, np.where(p < 83, 9, edge), 0.60, 1.25)
    return np.where((spot_distance(p, y + AXIS - SNOUT) < 1)[..., None], BLACK, colour), alpha


def paint_pectoral(p, q):
    """Clear in life, with a breath of yellow: here a pale tone that reads as a veil and not as a plate."""
    m = paintkit.FinMap(p, q, pectoral_rays())
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(240, 206, 100), (246, 220, 128), (248, 230, 160), (250, 238, 190)])
    colour = lined(colour, m, (202, 168, 90), 0.60)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(p, q):
    """Yellow, with a pale blue leading edge that runs out into the point."""
    rays = pelvic_rays()
    m = paintkit.FinMap(p, q, rays)
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(246, 212, 96), (240, 208, 96), (238, 218, 140)])
    colour = lined(colour, m, (190, 154, 70), 0.50)
    front, _ = polyline_distance(p, q, [rays[0][0], rays[0][1], rays[1][1]])
    colour = np.where((front < 0.50)[..., None], HEM, colour) * 0.82     # it looks up into the light, unlike the other fins
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (214, 164, 150)), ("gills", (140, 100, 56))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    alpha &= ~(skin & (attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.30 * tongues))
    painters = {"dorsal_1": lambda p, q: paint_dorsal(p, q, 0, SHARED), "dorsal_2": lambda p, q: paint_dorsal(p, q, SHARED, SPINES + SOFT),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - FIRST_SPINE))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering close to the rocks: the pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 6.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 24 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second that swell and ebb, while the pectoral fins go on sculling.
    swim = animkit.Clip(2.0, 64)
    for bone, degrees, lag in (("body", -1.5, 0), ("rear", 4.6, 50), ("tail", 9.0, 105), ("caudal_fin", 14.0, 165)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.80 + 0.26 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 16 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 4))
    fold_dorsal(swim, 0.7, 0.7)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 6, sign * 6))
    fold_dorsal(dart, 2.6, 2.8)
    dart.hold("anal_fin", "position", (0, 1.6 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 1.5) + 6.6 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
