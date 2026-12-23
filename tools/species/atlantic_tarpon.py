"""Atlantic tarpon (Megalops atlanticus): model, texture and animations.

    python tools/species/atlantic_tarpon.py            writes the three asset files
    python tools/species/atlantic_tarpon.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the tip of the lower
jaw to the tips of the tail. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y`
above the entity's origin, with the tip of the anal fin near 0. Outline and fins are measured on a plate
drawn from a specimen and corrected by photographs from the side, where the body is a little deeper: a fifth
of the total length. The jaws are closed here, so the lower one stands up in front of the snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_tarpon"
WIDTH, HEIGHT = 512, 256
DENSITY = 20        # texels per unit: a texel is three millimetres of fish
EYE_DENSITY = 28
LENGTH = 24.0
AXIS = 4.45         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 4.60, 4.40, 0.13),
    (0.30, 4.78, 3.88, 0.32),
    (0.62, 4.87, 3.59, 0.42),
    (1.05, 4.99, 3.22, 0.54),
    (1.60, 5.13, 2.90, 0.65),
    (2.15, 5.31, 2.64, 0.74),
    (3.05, 5.61, 2.31, 0.86),
    (3.75, 5.80, 2.08, 0.92),
    (4.80, 5.99, 1.72, 0.97),
    (6.00, 6.12, 1.46, 1.00),
    (7.40, 6.22, 1.28, 1.02),
    (9.00, 6.27, 1.27, 1.01),
    (10.8, 6.24, 1.44, 0.95),
    (12.9, 6.00, 1.78, 0.81),
    (14.5, 5.80, 2.06, 0.67),
    (15.9, 5.60, 2.52, 0.52),
    (17.3, 5.42, 3.12, 0.38),
    (18.4, 5.35, 3.50, 0.29),
    (19.4, 5.37, 3.52, 0.21),
])
MOUTH_CORNER = 2.15
# Where the jaws meet: it falls steeply behind the tip and then runs along under the cheek.
MOUTH = [(0.0, 4.58), (0.30, 4.60), (0.62, 4.06), (1.05, 3.60), (1.60, 3.415), (2.15, 3.23)]
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part.
JOINTS = (12.9, 17.3, 19.4)
# Cross-sections: for the eight points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Compressed, with a round back and a rather flat belly.
BODY_SHAPE = [(0.32, 0.016), (0.62, 0.070), (0.84, 0.175), (0.96, 0.320), (1.00, 0.490), (0.95, 0.680), (0.76, 0.855), (0.42, 0.965)]
TAIL_SHAPE = [(0.34, 0.030), (0.64, 0.105), (0.85, 0.220), (0.97, 0.350), (1.00, 0.500), (0.93, 0.670), (0.72, 0.840), (0.38, 0.955)]
POINTS = 10     # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.0, 0.03, 0.09, 0.11, 0.10, 0.06, 0.02, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    return np.interp(d, *zip(*MOUTH))


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.93 * w, b + 0.50 * (m - b), z(d)), (0.68 * w, b + 0.18 * (m - b), z(d)), (0.34 * w, b + 0.03 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m = half_width(d), mouth(d)
    return np.array([(0, top(d), z(d)), *((x * w, y, z(d)) for x, y in sides), (w, m, z(d)),
                     *((x * w, m + 0.02, z(d)) for x in (0.7, 0.45, 0.2, 0.0))])


GILL_SWEEP = [3.75, 3.80, 3.90, 4.12, 4.58, 4.80, 4.64, 4.20, 3.75, 3.55]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.015), (0.74, 0.06), (0.93, 0.13), (1.0, 0.45), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0), (0.2, 0.0)])
    corner[5:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.04)], axis=1)
    # the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.10
    fork[:, 2] += (0.30, 0.45, 0.60, 0.74, 0.82, 0.86, 0.82, 0.70, 0.50, 0.32)
    return [
        snout(0.30, [(0.45, 4.775), (0.78, 4.75), (0.95, 4.71), (1.0, 4.655)]),
        snout(0.62, [(0.42, 4.865), (0.76, 4.83), (0.94, 4.75), (1.0, 4.36)]),
        snout(1.05, [(0.40, 4.98), (0.74, 4.95), (0.93, 4.87), (1.0, 4.16)]),
        corner,  # the eye sits on the flat between this ring and the one before
        section([2.95, 2.95, 2.97, 3.02, 3.12, 3.15, 3.10, 3.00, 2.90, 2.85], [(0.36, 0.015), (0.68, 0.065), (0.89, 0.155), (0.99, 0.330), (1.00, 0.520), (0.95, 0.710), (0.74, 0.870), (0.40, 0.970)]),
        gill,
        shoulder,
        section([5.95, 5.95, 5.97, 6.0, 6.1, 6.15, 6.1, 5.95, 5.8, 5.75], BODY_SHAPE),
        section(7.4, BODY_SHAPE),
        section(9.0, BODY_SHAPE),
        section(10.8, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(14.5, BODY_SHAPE),
        section(15.9, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(18.4, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 11, 14, 16
EYE = dict(d=1.60, y=4.56, radius=0.42)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (405, 2), "dorsal": (2, 126), "anal": (74, 126), "pectoral": (174, 126), "pelvic": (246, 126),
          "jaw": (300, 126), "eye": (352, 126), "streamer": (2, 204), "trail": (110, 204),
          "mouth": (174, 204), "gills": (184, 204), "crease": (194, 204), "cap": (204, 204), "throat": (214, 204), "lip": (224, 204)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def plate(x, y):
    """A point measured on the plate, in units of the model."""
    return (x - 56) / 36.4, 1.25 + (311 - y) * 0.0294


# Rays of the fins as measured: (base, tip).
DORSAL_RAYS = [((447, 141), (456, 130)), ((451, 141), (476, 92)), ((455, 141), (493, 60)), ((459, 141), (505, 46)), ((465, 142), (505, 63)), ((472, 142), (505, 85)),
               ((479, 143), (507, 102)), ((486, 144), (511, 113)), ((493, 145), (517, 121)), ((500, 146), (524, 127)), ((507, 147), (531, 131)), ((514, 148), (539, 134)), ((521, 149), (547, 136))]
ANAL_RAYS = [((584, 284), (612, 310)), ((588, 283), (640, 338)), ((594, 283), (662, 353)), ((602, 281), (661, 346)), ((612, 278), (654, 325)), ((622, 274), (649, 304)), ((634, 269), (653, 289)),
             ((646, 264), (663, 278)), ((658, 259), (678, 267)), ((670, 253), (694, 259)), ((682, 248), (711, 253)), ((692, 244), (726, 249)), ((702, 241), (740, 246))]
CAUDAL_TIPS = [(929, 80), (921, 92), (911, 106), (900, 122), (888, 140), (876, 158), (863, 174), (852, 183), (842, 191), (834, 197.5)]
DORSAL = (10.75, 12.80)
ANAL = (14.5, 17.75)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = []
    for base, tip in DORSAL_RAYS:
        (bd, by), (td, ty) = plate(*base), plate(*tip)
        by = float(top(bd))
        dorsal.append(((bd, by), (td + 0.34 * (ty - by), ty)))  # a swimming fish carries it a little lowered
    anal = []
    for base, tip in ANAL_RAYS:
        (bd, _), (td, ty) = plate(*base), plate(*tip)
        anal.append(((bd, float(bot(bd))), (td + 0.10, ty)))
    count = len(CAUDAL_TIPS)
    tips = [plate(*tip) for tip in CAUDAL_TIPS]
    # The lower lobe is as long as the upper one, and a trifle deeper.
    caudal = [((19.5, AXIS + 0.88 * (1 - i / count)), (d, AXIS + (y - AXIS) * 0.98)) for i, (d, y) in enumerate(tips)]
    caudal += [((19.5, AXIS), (21.27, AXIS))]
    caudal += [((19.5, 2 * AXIS - by), (d - 0.09 * (d - 21.2) / 2.8, AXIS - (y - AXIS) * 1.02)) for (_, by), (d, y) in caudal[count - 1::-1]]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.85, 1], [1.05, 1.65, 2.25, 2.80, 3.05, 2.98])
        a = np.radians(-4 + 11 * t)
        base = np.array([0.08 * t, 0.29 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    # the base of a pelvic fin runs along the belly, oblique to its rays
    pelvic = [((-0.17 * t, 0.17 * t), tip) for t, tip in zip(np.linspace(1, -1, 8), [(1.62, 0.50), (1.70, 0.33), (1.70, 0.14), (1.64, -0.05), (1.55, -0.23), (1.43, -0.39), (1.28, -0.52), (1.10, -0.60)])]
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 12], pad=0.10, embed=0.20),
        "anal": Fin(anal, [0, 2, 5, 8, 12], pad=0.10, embed=0.25),
        "caudal": Fin(caudal, [0, 3, 6, 10, 14, 17, 20], pad=0.08, embed=0.45),
        "pectoral": Fin(pectoral, [0, 5, 10], pad=0.08, embed=0.25),
        "pelvic": Fin(pelvic, [0, 4, 7], pad=0.08, embed=0.25),
    }


# The last ray of the dorsal and of the anal fin is drawn out into a filament: its course in the plane of the fin.
STREAMER = [(12.50, 6.12), (13.20, 6.43), (14.40, 6.53), (15.90, 6.38), (17.40, 6.08)]
TRAIL = [(17.45, 3.17), (18.30, 3.20), (19.35, 3.06)]
STRIP = 4  # texels across the strip that shows a filament


def filament(mesh, course, corner, island):
    """A narrow strip along the course; the ray is painted straight along the middle of the strip."""
    course = np.asarray(course, float)
    way = np.gradient(course, axis=0)
    across = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True) * STRIP / 2 / DENSITY
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(course, axis=0).T))])
    place = lambda p: (0.0, p[1], z(p[0]))
    for i in range(len(course) - 1):
        points = [place(course[i] + across[i]), place(course[i + 1] + across[i + 1]), place(course[i + 1] - across[i + 1]), place(course[i] - across[i])]
        ends = corner[0] + arc[i] * DENSITY, corner[0] + arc[i + 1] * DENSITY
        uvs = [(ends[0], corner[1]), (ends[1], corner[1]), (ends[1], corner[1] + STRIP), (ends[0], corner[1] + STRIP)]
        attrs = [(arc[i] / arc[-1], 0), (arc[i + 1] / arc[-1], 0), (arc[i + 1] / arc[-1], STRIP), (arc[i] / arc[-1], STRIP)]
        mesh.add(points, uvs, outward=(-1, 0, 0), island=island, attrs=attrs)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.66, 2.24, z(4.95)])
PECTORAL_ALONG = unit([0.40, -0.36, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.60, 0.80, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.40, 1.36, z(9.1)])
PELVIC_ALONG = unit([0.26, -0.56, 0.79])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.25, -0.75, -0.55]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 3.8, 0))
    body = model.bone("body", "root", (0, 3.8, z(8.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 3.22, z(2.25)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL[0])) - 0.1, z(DORSAL[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[0])) + 0.1, z(ANAL[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    model.skin_corner = corner

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            if k == WIDEST:                     # two wide faces are enough where nobody looks
                ring = loft.rings[i], loft.rings[i + 1]
                points = [ring[a][b] * (side, 1, 1) for a, b in ((0, WIDEST), (1, WIDEST), (1, POINTS - 1), (0, POINTS - 1))]
                if i < CORNER_RING - 1:
                    mesh.add(points, patch("mouth"), outward=(0, -1, 0.2), island="mouth")
                else:
                    end = loft.rings[CORNER_RING]
                    mesh.add([points[0], end[5] * (side, 1, 1), end[7] * (side, 1, 1)], patch("mouth", 3), outward=(0, -1, -0.5), island="mouth")
                    mesh.add([points[0], end[7] * (side, 1, 1), end[9] * (side, 1, 1), points[3]], patch("mouth"), outward=(0, -1, -0.5), island="mouth")
        elif i == GILL_RING:                    # the step under the edge of the gill cover, in its own shadow
            if STEP[k] or STEP[k + 1]:
                name = "crease" if k < 4 else "gills" if k < 7 else "throat"
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
            else:
                skin(mesh, points, flat, attrs, side, axis(i, points))
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)
        body.add([tip[5] * (side, 1, 1), tip[9], tip[0]], patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.42), (FIRST_TAIL, tail, 0.32), (FIRST_CAUDAL, caudal, 0.20)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.02)
    for side in (1, -1):
        for corners in ((0, 2, 7, 9), (2, 3, 6, 7), (3, 4, 5, 6)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap"), outward=(0, 0, 1), island="cap")

    # Lower jaw: heavy, and its tip rises in front of the snout. Between the rows the tongue closes it from above.
    def jaw_ring(d, scale=1.0, tongue=0.08):
        lip, *below = chin_points(d, scale)
        lip = (lip[0], lip[1] + (0.03 if d == 0 else 0.11 if d < 0.5 else 0.0), lip[2])  # it stands a little in front of the snout
        drop = 0.012 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(0.26, 1.06, 0.0), jaw_ring(0.62, 1.05), jaw_ring(1.05, 1.04), jaw_ring(1.60, 1.03), jaw_ring(MOUTH_CORNER + 0.03, 1.015)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, 1, 0), island="lip" if i == 0 else "mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.05) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.075) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    filament(model.mesh("dorsal_fin_1"), STREAMER, LAYOUT["streamer"], "streamer")
    filament(model.mesh("anal_fin"), TRAIL, LAYOUT["trail"], "trail")
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter.

# How far below the outline of the back its colour gives way to the silver.
EDGE = [(0.00, 0.10), (1.05, 0.18), (2.15, 0.43), (3.05, 0.66), (4.1, 0.90), (5.5, 1.10), (7.4, 1.16), (12.0, 1.08), (16.0, 0.82), (19.4, 0.55)]
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in units.
BACK = ([0.00, 0.22, 0.50, 1.00, 1.80], [(124, 148, 152), (86, 110, 114), (62, 84, 86), (48, 67, 67), (42, 58, 57)])
FLANK = ([0.00, 0.25, 0.60, 1.20, 2.20, 3.00, 3.80], [(158, 186, 194), (194, 220, 230), (216, 238, 246), (222, 242, 252), (226, 243, 252), (234, 246, 250), (246, 251, 250)])
PITCH = [(4.0, 10.5, 6.6), (9.0, 11.0, 6.8), (13.0, 10.2, 6.4), (17.0, 8.4, 5.4), (20.5, 7.0, 4.8)]  # size of the scales along the body: length, distance of the rows in texels


def edge(d):
    return top(d) - np.interp(d, *zip(*EDGE))


def scales(d, xs, ys, corner):
    """The net of large scales. Each covers the front of the one behind it; what shows is bounded by round
    rear edges. Returns the number of the scale, its row, the distance to its rear edge in texels and how far
    above the middle of the scale a texel lies, in units."""
    table = np.array(PITCH)
    grid = np.linspace(0, LENGTH, 961)
    count = np.concatenate([[0], np.cumsum(np.diff(grid) * DENSITY / np.interp(grid[1:], table[:, 0], table[:, 1]))])
    length, pitch = np.interp(d, table[:, 0], table[:, 1]), np.interp(d, table[:, 0], table[:, 2])
    along = np.interp(d, grid, count)
    # the rows run along the middle of the body and draw together towards the tail
    middle = corner[1] - np.interp(d, [4.8, 9.0, 13.0, 19.5], [3.95, 3.84, 3.95, 4.43]) * DENSITY
    rows = (ys + 0.5 - middle) / pitch
    nearest, number, own = np.full(d.shape, np.inf), np.zeros(d.shape), np.zeros(d.shape)
    for shift in (-1, 0, 1):
        row = np.round(rows) + shift
        off = np.abs(rows - row)
        place = along - 0.5 * (row % 2) + 0.52 * np.minimum(off, 1.0) ** 1.6
        rear = np.ceil(place)
        gap = np.where(off <= 0.9, rear - place, np.inf)
        closer = gap < nearest
        nearest, number, own = np.where(closer, gap, nearest), np.where(closer, rear, number), np.where(closer, row, own)
    return number, own, nearest * length, (own - rows) * pitch / DENSITY


def paint_skin(mask, attrs, corner):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    number, row, gap, off = scales(d, xs, ys, corner)
    chance = paintkit.cell_random(number, row, 5)

    # Measured round the back, so that the crown of the back is not one flat colour.
    above = (y - edge(d)) + 0.55 * step(0.10, 0.0, t)
    above = above - 0.7 * off + 0.10 * (chance - 0.5)  # each scale has nearly one tone
    dark = step(-0.26, 0.20, above)
    colour = mix(ramp(-above, *FLANK), ramp(above, *BACK), dark)
    # olive in large soft patches on the back, faint sheens on the silver: rose behind, blue in front
    colour = mix(colour, (78, 88, 58), 0.38 * dark * step(0.35, 0.75, noise(d * 0.5, t * 6, 9)))
    colour = mix(colour, (186, 210, 236), 0.40 * (1 - dark) * step(0.35, 0.80, noise(d * 0.4, t * 4, 12)))
    colour = mix(colour, (232, 224, 222), 0.35 * (1 - dark) * step(0.45, 0.85, noise(d * 0.45, t * 4, 31)))

    scaled = step(0.985, 0.93, t) * step(FIRST_CAUDAL + 0.35, FIRST_CAUDAL - 0.3, ring)
    rim, shine = (gap < 1.05), (gap >= 1.05) & (gap < 3.0)
    under = step(5.0, 9.0, gap)  # just behind the edge of the scale in front
    tone = np.where(rim, -0.13 - 0.09 * dark, 0.0) + shine * (0.035 + 0.10 * dark) - 0.05 * under + 0.07 * (chance - 0.5)
    colour *= (1 + scaled * tone)[..., None]
    # here and there a scale catches the light
    colour = mix(colour, (252, 254, 252), scaled * (~rim) * (gap < 6) * (chance > 0.74) * (0.30 * (1 - dark) + 0.08 * dark))
    # the lateral line: a short pore on each scale of one row
    colour *= (1 - 0.07 * scaled * (row == 0) * (np.abs(off) < 0.5 / DENSITY) * (gap > 2) * (gap < 6))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.84, 0.93, 1.0], [0.95, 1.0, 1.01, 1.02, 1.0, 0.97, 0.98, 1.0])[..., None]

    # a dusky line where the fins stand on the body, and the scaly sheath of the anal fin
    colour *= (1 - 0.20 * (t < 0.03) * (d > DORSAL[0]) * (d < DORSAL[1]))[..., None]
    colour = mix(colour, (150, 164, 168), 0.55 * step(0.90, 0.99, t) * step(ANAL[0] - 0.2, ANAL[0] + 0.7, d) * step(ANAL[1] + 0.2, ANAL[1] - 0.8, d))

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.35, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 5) % 1 < 0.42) | (noise(y * 6, d * 1.3, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.60 + 0.35 * streak))
    colour *= (1 - 0.08 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.40 + 0.54 * paintkit.cell_random(np.floor(y * 5), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.35, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.26 * behind * (k > 2.8) * (k < 7.4))[..., None]

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (156, 170, 173)
PREOPERCLE = [(3.02, 5.02), (3.16, 4.60), (3.20, 4.20), (3.12, 3.80), (2.94, 3.52), (2.62, 3.38)]  # its edge, from the temple down and forward
SUBOPERCLE = [(3.20, 4.30), (3.44, 3.62), (3.76, 3.10), (3.45, 2.80), (2.95, 2.62)]              # where the plates of the gill cover meet
MAXILLA = [(0.72, 4.46), (0.98, 4.12), (1.35, 3.98), (1.85, 3.84), (2.30, 3.66), (2.56, 3.50), (2.62, 3.36), (2.50, 3.23), (2.15, 3.17)]  # the bone of the upper jaw: from the snout back behind the eye


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Bare plates of bone: an olive crown, the rest a polished silver with grooves where plates meet."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 2.6, block(y) * 2.6, 2)
    above = y - edge(d) + 0.10 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.18, 0.60], [(98, 114, 110), (66, 84, 80), (48, 64, 62)])
    side = ramp(-above, [0.0, 0.25, 0.80, 1.60, 2.60], [(172, 192, 192), (204, 222, 224), (220, 236, 240), (230, 243, 247), (244, 250, 249)])
    dark = step(-0.24, 0.12, above)
    head = mix(side, crown, dark)
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]
    silver = above < 0

    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    seam, _ = paintkit.polyline_distance(d, y, SUBOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 1.9) & (y > 3.3)
    # a breath of brass on the cheek, of blue on the gill cover
    head = mix(head, (226, 214, 176), 0.34 * cheek * step(0.30, 0.70, noise(block(d) * 1.5, block(y) * 1.5, 4)))
    head = mix(head, (184, 206, 226), 0.34 * behind * step(0.30, 0.70, noise(block(d) * 1.2, block(y) * 1.2, 14)))
    # relief: the plates bulge, fall away towards their edges and catch the light just behind them
    head *= (1 - 0.13 * cheek * step(0.30, 0.04, line) - 0.05 * behind * step(0.40, 0.05, line))[..., None]
    head = mix(head, (104, 118, 122), 0.62 * (line < 0.030) * silver)
    head = mix(head, (248, 251, 249), 0.45 * (line > 0.035) * (line < 0.10) * behind)
    head = mix(head, (126, 142, 146), 0.42 * (seam < 0.028) * silver)
    # rays of the gill membrane under the throat
    head *= (1 - 0.06 * (t > 0.86) * (d > 2.5) * ((y * 5 + d * 1.6) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale skin, then a thin dark line
    head = mix(head, (244, 247, 244), 0.50 * step(GILL_RING - 0.17, GILL_RING - 0.10, ring) * (k > 3.4) * (k < 7.4) * silver)
    head = mix(head, (70, 82, 86), 0.60 * (ring > GILL_RING - 0.045) * (k > 2.9) * step(7.6, 6.6, k))

    # The upper jaw: a long pale blade below the eye, set off by a groove, its rear end behind the eye.
    blade, _ = paintkit.polyline_distance(d, y, MAXILLA)
    upper = np.interp(d, [p[0] for p in MAXILLA[:7]], [p[1] for p in MAXILLA[:7]])
    inside = (d > 0.62) & (d < 2.62) & (y < upper)
    head = mix(head, (232, 240, 238), 0.25 * inside)
    head *= (1 - 0.12 * silver * ~inside * step(0.20, 0.03, blade) * (d > 0.9))[..., None]
    head = mix(head, (92, 106, 108), (0.26 + 0.28 * step(2.1, 2.5, d)) * (blade < 0.030) * (d > 0.95))
    # snout and the line of the mouth
    head = mix(head, (60, 76, 74), 0.85 * step(0.95, 0.45, d + 0.55 * (4.80 - y)))
    head = mix(head, (58, 68, 72), 0.80 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.075) * (k < WIDEST + 0.1))
    head = mix(head, (24, 32, 34), 0.85 * (np.hypot((d - 0.98) / 1.4, y - 4.78) < 0.045))  # nostril
    # the eye sits in a shallow dusky ring
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (70, 80, 78), 0.62 * (socket < 1.13))
    head *= (1 - 0.13 * (socket >= 1.13) * step(1.45, 1.13, socket) * silver)[..., None]
    return head


def paint_jaw(attrs):
    """The lower jaw: a dusky tip and lip, polished silver below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 5.0], [(176, 190, 192), (212, 225, 227), (226, 237, 238), (236, 244, 243), (240, 246, 244)])
    colour = mix(colour, LIP, 0.92 * step(0.62, 0.22, d + 0.10 * (k - 1)))
    colour *= (1 + 0.05 * (noise(d * 4, k * 3, 6) - 0.5))[..., None]
    return mix(colour, (92, 104, 106), 0.60 * (k < 1.14) * (d > 0.3))


LIP = (74, 88, 84)


def paint_eye(attrs):
    """A very large eye: a dusky iris with a bronze ring, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(150, 148, 122), (134, 128, 96), (108, 101, 72), (74, 76, 62)])
    colour = mix(colour, (214, 188, 116), 0.80 * (radius < 0.53))
    colour = np.where((radius < 0.45)[..., None], (10, 13, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (62, 70, 68), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (238, 244, 246), colour)
    return colour, radius <= 1.04


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=0.6):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.12 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, 0.028, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.75 * (m.position < 0.08))
    keep = m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))
    return colour, keep | (m.ray < 0.028)


DUSKY = (72, 84, 90)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(130, 145, 149), (114, 129, 134), (86, 99, 105)]), (86, 99, 105), 0.55, leading=DUSKY)


def paint_anal(m):
    """Scaly and pale at its base, dusky outside, darkest in the pointed front."""
    colour, keep = sheet(m, ([0.0, 0.22, 0.5, 1.0], [(206, 220, 224), (168, 183, 188), (112, 126, 131), (82, 94, 100)]), (88, 101, 107), 0.5, leading=DUSKY, seed=8)
    return colour, keep


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(186, 192, 180), (172, 178, 164), (152, 159, 148)]), (132, 140, 130), 0.55, leading=(126, 134, 126), seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(224, 230, 216), (206, 212, 194), (176, 184, 170)]), (152, 161, 150), 0.55, leading=(134, 145, 138), seed=10)


def paint_caudal(m):
    """Dusky grey, darker along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (128, 143, 148), (104, 118, 124), (72, 84, 90)])
    colour *= (1 + 0.09 * (noise(m.position * 40, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (82, 95, 101), 0.028, 0.5, branch=0.45)
    colour = mix(colour, DUSKY, 0.70 * step(0.90, 0.96, outer))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < 0.028)


def paint_filament(attrs):
    """Two texels thick in its first half, then one."""
    along, across = attrs[..., 0], np.floor(attrs[..., 1])
    colour = ramp(along, [0.0, 0.3, 1.0], [(120, 134, 138), (102, 115, 120), (92, 104, 109)])
    return colour, (across == 2) | (across == 1) & (along < 0.5)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs, model.skin_corner)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (70, 74, 78)), ("gills", (88, 100, 106)), ("cap", CAUDAL_BASE), ("crease", (54, 70, 70)), ("throat", (170, 184, 190)), ("lip", LIP)):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    for name in ("streamer", "trail"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = paint_filament(attrs)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, height, lean, below):
        """Lowers the dorsal fin, whose filament must stay above the back, and draws the anal fin in."""
        clip.hold("dorsal_fin_1", "scale", (1, height, 1))
        clip.hold("dorsal_fin_1", "rotation", (-lean, 0, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hanging in the water as tarpon do for hours: a slow beat of the tail, the pectoral fins scull in turn.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 50), ("tail", 3.0, 95), ("caudal_fin", 4.5, 140)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 9 * sine(phase, 2, l)), s * 7 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-2 + 4 * sine(phase, 1, l + 60))))
    fold(idle, 1, 0, 0.0)
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * sine(phase, 2, 0), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.12 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * sine(phase, 1, 120), 0, 1.0 * sine(phase, 1, 60)))
    clips["idle"] = idle

    # Cruising: 1.2 calm beats a second. The front half stays stiff, and over two beats the fish rolls a little.
    swim = animkit.Clip(1.66, 32)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.5, 55), ("tail", 8.0, 105), ("caudal_fin", 11.0, 155)], cycles=2)
    swim.rotate("root", lambda phase: (0, 0, 3.0 * sine(phase, 1, 40)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 8, s * 3 * sine(phase, 1, 100)))
        swim.hold(f"pelvic_{side}", "rotation", (5, sign * 5, 0))
    fold(swim, 0.92, 1, 0.0)
    clips["swim"] = swim

    # Fleeing: close to six beats a second, wide, with all of the tail; dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 55), ("tail", 14.0, 105), ("caudal_fin", 18.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 10, 0))
    fold(dart, 0.42, 3, 0.25)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -2.8 + 1.3 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.70, 2, 0.1)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
