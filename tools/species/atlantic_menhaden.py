"""Atlantic menhaden (Brevoortia tyrannus): model, texture and animations.

    python tools/species/atlantic_menhaden.py            writes the three asset files
    python tools/species/atlantic_menhaden.py --layout   writes a texture that shows the layout instead

An adult of 28 cm total length at real size: 16 units to the block, so 4.48 units from the tip of the lower
jaw to the tips of the tail. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y`
above the entity's origin, with the belly at 0.2. Outline and fins were measured on H. L. Todd's drawing of
a specimen from Woods Hole (1877) and checked on photographs from the side: the body is 27 % of the length
deep and half as wide as deep, the head takes up 28 %, the dorsal fin begins at 44 %. The menhaden filters
plankton with its mouth wide open, so the mouth is a real hollow with sides that unfold.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_menhaden"
WIDTH, HEIGHT = 512, 256
DENSITY = 100       # texels per unit: a texel is a little more than half a millimetre of fish
EYE_DENSITY = 168
LENGTH = 4.48
AXIS = 0.85         # height of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk without the fins: height of back and belly, half width. The belly is curved
# deeper than the back, and the body is deepest just behind the head.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.860, 0.790, 0.030),
    (0.08, 0.955, 0.655, 0.095),
    (0.24, 1.045, 0.495, 0.168),
    (0.46, 1.128, 0.365, 0.232),
    (0.62, 1.182, 0.310, 0.256),
    (0.80, 1.250, 0.272, 0.277),
    (1.04, 1.330, 0.236, 0.293),
    (1.30, 1.392, 0.212, 0.302),
    (1.62, 1.425, 0.200, 0.302),
    (2.00, 1.405, 0.232, 0.288),
    (2.30, 1.355, 0.302, 0.262),
    (2.58, 1.280, 0.384, 0.226),
    (2.96, 1.150, 0.516, 0.164),
    (3.34, 1.036, 0.650, 0.108),
    (3.55, 1.010, 0.690, 0.082),
    (3.72, 1.018, 0.682, 0.064),
])
MOUTH_CORNER = 0.46
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part and stays attached.
JOINTS = (2.58, 3.34, 3.72)
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Strongly compressed, with a round back and a
# belly that narrows to a sharp keel.
BODY_SHAPE = [(0.38, 0.024), (0.72, 0.105), (0.94, 0.255), (1.00, 0.480), (0.84, 0.735), (0.40, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.320), (1.00, 0.500), (0.90, 0.700), (0.52, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.004, 0.012, 0.024, 0.028, 0.026, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. The mouth is large and points upward, so it falls steeply."""
    return np.interp(d, [0.0, 0.03, 0.16, MOUTH_CORNER], [0.832, 0.812, 0.715, 0.515])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def lip_width(d):
    return np.interp(d, [0.0, 0.03, 0.16, MOUTH_CORNER], [0.036, 0.062, 0.140, 0.232])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = lip_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.42 * (m - b), z(d)), (0.44 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def points(*rows):
    return np.array([(x, y, z(d)) for d, x, y in rows])


GILL_SWEEP = [0.90, 0.92, 0.99, 1.17, 1.25, 1.16, 0.93, 0.76]  # the rear edge of the gill cover
CHEEK_SWEEP = [0.74, 0.74, 0.77, 0.83, 0.85, 0.78, 0.68, 0.62]  # the edge of the preopercle


def rings():
    corner = points((0.27, 0, 1.056), (0.27, 0.098, 1.042), (0.27, 0.170, 0.992), (0.29, 0.200, 0.765), *[(0, 0, 0)] * 4)
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, [(0.38, 0.024), (0.72, 0.105), (0.95, 0.26), (1.02, 0.50), (0.90, 0.75), (0.46, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 1.14
    fork[:, 2] += (0.07, 0.10, 0.13, 0.15, 0.15, 0.13, 0.10, 0.07)
    return [
        points((0.015, 0, 0.884), (0.015, 0.032, 0.878), (0.02, 0.056, 0.862), (0.025, 0.063, 0.838), (0.03, 0.062, 0.812), (0.04, 0.036, 0.822), (0.04, 0.018, 0.830), (0.04, 0, 0.832)),
        points((0.10, 0, 0.966), (0.10, 0.064, 0.954), (0.11, 0.112, 0.905), (0.13, 0.138, 0.815), (0.16, 0.140, 0.715), (0.16, 0.090, 0.770), (0.16, 0.045, 0.798), (0.16, 0, 0.806)),
        corner,
        # the eye sits on the flat between this ring and the one before
        points((0.55, 0, 1.162), (0.55, 0.114, 1.146), (0.555, 0.206, 1.062), (0.575, 0.248, 0.770), (0.61, 0.258, 0.520), (0.59, 0.214, 0.395), (0.55, 0.106, 0.342), (0.51, 0, 0.348)),
        section(CHEEK_SWEEP, [(0.38, 0.022), (0.73, 0.100), (0.96, 0.27), (1.03, 0.52), (0.92, 0.76), (0.46, 0.94)]),
        gill,
        shoulder,
        section([1.50, 1.50, 1.50, 1.53, 1.56, 1.52, 1.44, 1.40], BODY_SHAPE),
        section(2.02, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.96, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 11, 12
# Behind the palate the roof of the mouth drops to the throat: the points of that edge, from the lip to the middle.
GULLET = points((0.455, 0.226, 0.519), (0.43, 0.170, 0.640), (0.42, 0.088, 0.715), (0.42, 0, 0.735))
JAW_PIVOT = np.array([0.0, 0.440, z(0.510)])
GAPE = 38  # degrees of the open mouth of a filtering fish: the lower jaw then lies level
EYE = dict(d=0.412, y=0.893, radius=0.094)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "eye": (400, 130), "mouth": (440, 130), "gills": (440, 140), "crease": (450, 140), "cap": (460, 140), "throat": (470, 140), "fold": (480, 140),
          "jaw": (440, 152), "dorsal": (2, 190), "anal": (110, 200), "pectoral": (210, 200), "pelvic": (290, 200)}
MOUTH_LENGTH = 46  # of the strip on which the inside of the mouth darkens from the lips to the gullet
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL = (1.96, 2.54)
ANAL = (2.70, 3.31)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A single short dorsal fin, high in front, with a hollow rear edge.
    dorsal = lean(np.linspace(*DORSAL, 15), [0.15, 0.34, 0.450, 0.440, 0.395, 0.350, 0.310, 0.275, 0.247, 0.226, 0.210, 0.200, 0.195, 0.195, 0.205], np.linspace(36, 66, 15))
    anal = lean(np.linspace(*ANAL, 15), [0.09, 0.180, 0.215, 0.200, 0.180, 0.160, 0.143, 0.130, 0.120, 0.112, 0.107, 0.104, 0.104, 0.108, 0.118], np.linspace(40, 64, 15), down=True)

    # Tail fin: deeply forked, with pointed lobes, the lower a little longer.
    spread = np.linspace(-1, 1, 21)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0.270, 0.315, 0.420, 0.575, 0.770, 0.880, 0.960]) * np.where(spread < 0, 1.03, 1.0)
    angle = np.radians(35 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((3.735, AXIS + 0.168 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.85, 1], [0.18, 0.28, 0.39, 0.49, 0.53, 0.51])
        a = np.radians(-5 + 10 * t)
        base = np.array([0.018 * t, 0.055 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.030, -0.030, 5), [(0.235, 0.055), (0.240, 0.026), (0.215, -0.006), (0.180, -0.034), (0.135, -0.050)])]
    return {
        "dorsal": Fin(dorsal, [0, 3, 14]),
        "anal": Fin(anal, [0, 2, 14], embed=0.06),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 4, 8], embed=0.05),
        "pelvic": Fin(pelvic, [0, 4], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.200, 0.400, z(1.235)])
PECTORAL_ALONG = unit([0.26, -0.08, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.062, 0.262, z(1.88)])
PELVIC_ALONG = unit([0.18, -0.34, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(1.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL[1])) - 0.02, z(DORSAL[1])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL[1])) + 0.02, z(ANAL[1])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def mouth_patch(points):
        """Places on the strip for the inside of the mouth: the deeper, the darker."""
        x, y = LAYOUT["mouth"]
        depth = [np.clip((p[2] - z(0)) / MOUTH_CORNER, 0, 1) for p in points]
        return [(x + 1.5 + (MOUTH_LENGTH - 3) * t, y + v) for t, v in zip(depth, (1.5, 1.5, 4.5, 4.5))]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            if i == 0:
                mesh.add(points, mouth_patch(points), outward=(0, -1, 0), island="mouth")
            else:   # the roof goes far back before it drops to the throat, which makes the mouth a hollow
                flip = np.array([side, 1, 1])
                a, b = GULLET[k - WIDEST] * flip, GULLET[k - WIDEST + 1] * flip
                for quad, outward in (([points[0], a, b, points[3]], (0, -1, 0)), ([a, points[1], points[2], b], (0, 0, -1))):
                    mesh.add(quad, mouth_patch(quad), outward=outward, island="mouth")
        elif i == GILL_RING:                    # the step under the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 6 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], min(j, 4), 0, loft.girth[0][min(j, 4)]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.12), (FIRST_TAIL, tail, 0.07), (FIRST_CAUDAL, caudal, 0.04)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([end[j] * (side, 1, 1) for j in corners], patch("cap"), outward=(0, 0, 1), island="cap")

    # Lower jaw: a trough of its own. Closed, its tip fits into the notch of the upper jaw and stands out a hair.
    def jaw_ring(d, scale=1.0, floor=0.35):
        lip, *below = chin_points(d, scale)
        drop = 0.003 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - floor * (lip[1] - bot(d)), z(d)), (lip[0], lip[1] - 0.001, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, floor=0.0), jaw_ring(0.08, 1.02, 0.45), jaw_ring(0.24, 1.03, 0.70), jaw_ring(MOUTH_CORNER + 0.008, 1.02, 0.60)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, mouth_patch(points), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], max(j, 1), 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The side of the mouth: folded away inside the head, it unfolds between the jaws when the lower one drops.
    turn = np.radians(GAPE - 1)
    lip = lambda d, share, y=0.0: np.array([share * lip_width(d), mouth(d) + y, z(d)])

    def fold(point):
        """Where a place on the upper jaw lies in the closed lower jaw, which carries it there when it opens."""
        ahead, above = JAW_PIVOT[2] - point[2], point[1] - JAW_PIVOT[1]
        return np.array([point[0], JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    # its hind edge reaches back into the head, so that no gap opens at the corner of the mouth
    deep = np.array([0.205, 0.0, z(0.525)])
    front, back = lip(0.20, 0.95, -0.006), deep + (0, 0.440, 0)
    front_up, back_up = fold(lip(0.17, 0.93, 0.014)), fold(deep + (0, 0.560, 0))
    for side in (1, -1):
        for corners in ((front, back, front_up), (back, back_up, front_up)):
            jaw.add([p * (side, 1, 1) for p in corners], patch("fold", 3), outward=(side, 0, 0), island="fold")
        # and so does the floor of the mouth
        floor = [chin.rings[-1][0], chin.rings[-1][1] - (0.02, 0.02, 0), (0.17, 0.43, z(0.62)), (0, 0.39, z(0.62))]
        jaw.add([np.asarray(p) * (side, 1, 1) for p in floor], mouth_patch(floor), outward=(0, 1, 0), island="mouth")

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 1, 2), (CORNER_RING + 1, 3), (CORNER_RING, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.014) for a in angles]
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
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0105)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter, always tinted blue, never as neutral grey.

# The edge between the dark back and the bright flank: height at each length.
EDGE = [(0.00, 0.845), (0.10, 0.885), (0.28, 0.985), (0.55, 1.070), (0.90, 1.150), (1.30, 1.205), (1.70, 1.225), (2.20, 1.180), (2.60, 1.110), (3.00, 1.010), (3.40, 0.925), (3.72, 0.905)]
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in units.
BACK = ([0.00, 0.05, 0.12, 0.22, 0.40], [(122, 142, 108), (78, 112, 98), (42, 82, 86), (27, 63, 74), (21, 51, 62)])
FLANK = ([0.00, 0.05, 0.13, 0.24, 0.38, 0.55, 0.78, 1.00],
         [(168, 178, 124), (214, 212, 146), (246, 241, 192), (230, 242, 226), (208, 235, 246), (208, 235, 255), (226, 244, 255), (244, 252, 255)])
SCALE = (5.0, 9.0)  # texels: about 48 scales along the body, higher than long
# The mark of the species: one large spot behind the gill cover, then rows of smaller, fainter ones: place, radius, strength.
SHOULDER_SPOT = (1.400, 1.010, 0.062)
SPOTS = [
    (1.60, 1.130, 0.024, 0.60), (1.79, 1.140, 0.027, 0.65), (1.97, 1.125, 0.022, 0.55), (2.17, 1.105, 0.024, 0.50), (2.40, 1.060, 0.020, 0.40),
    (1.62, 0.985, 0.034, 0.80), (1.82, 1.015, 0.030, 0.72), (2.03, 1.000, 0.030, 0.62), (2.24, 0.985, 0.024, 0.52), (2.47, 0.950, 0.022, 0.42), (2.72, 0.915, 0.020, 0.32),
    (1.56, 0.850, 0.026, 0.60), (1.73, 0.885, 0.032, 0.72), (1.93, 0.880, 0.026, 0.60), (2.13, 0.865, 0.026, 0.50), (2.36, 0.850, 0.022, 0.38), (2.60, 0.840, 0.020, 0.30),
    (1.66, 0.750, 0.026, 0.55), (1.85, 0.765, 0.024, 0.50), (2.06, 0.745, 0.022, 0.40), (2.28, 0.750, 0.020, 0.30),
    (1.60, 0.645, 0.020, 0.38), (1.78, 0.640, 0.022, 0.36), (2.00, 0.635, 0.018, 0.28),
]
SPOT = (44, 50, 52)


def edge(d):
    return np.interp(d, *zip(*EDGE))


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Scales higher than long, whose rear edges stand nearly upright and are finely toothed.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, rows - row
    corner = np.abs(cy - 0.5) > 0.40      # the edge is a little rounded above and below
    column += corner * (cx > 1 - 1.01 / SCALE[0])
    cx = along - column
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = y - edge(d)
    whole = np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)
    above = 0.70 * above + 0.30 * whole + 0.020 * (chance - 0.5)

    dark = above > 0
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(-above, *FLANK))
    # blue and olive over the back in large soft patches
    colour = np.where(dark[..., None], mix(colour, (30, 74, 98), 0.40 * step(0.40, 0.75, noise(d * 2.2, t * 6, 9))), colour)
    # sheens on the silver: brass in broad patches above, a breath of rose and blue below
    colour = np.where(dark[..., None], colour, mix(colour, (255, 232, 142), 0.40 * step(0.42, 0.78, noise(d * 2.6, t * 7, 12)) * step(-0.02, -0.08, above) * step(-0.50, -0.30, above)))
    colour = np.where(dark[..., None], colour, mix(colour, (255, 226, 226), 0.30 * step(0.50, 0.85, noise(d * 2.0, t * 5, 13)) * step(-0.28, -0.40, above) * step(0.95, 0.80, t)))
    colour = np.where(dark[..., None], colour, mix(colour, (200, 226, 250), 0.40 * step(0.50, 0.85, noise(d * 2.0, t * 5, 14)) * step(-0.20, -0.32, above) * step(0.90, 0.75, t)))

    scaled = step(0.985, 0.90, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    tooth = ys % 2
    rim = (cx > 1 - 1.01 / SCALE[0]) * (0.70 + 0.30 * tooth)
    shine = (cx > 0.15) * (cx < 0.62) * (np.abs(cy - 0.5) < 0.40)
    colour *= (1 + scaled * np.where(dark, 0.05 - 0.24 * rim + 0.14 * (chance - 0.5), 0.03 - 0.105 * rim + 0.07 * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 252), scaled * shine * np.where(dark, 0.08 * chance, 0.42 * chance))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.84, 0.93, 1.0], [0.92, 1.0, 1.02, 1.02, 1.0, 0.97, 0.98, 1.0])[..., None]
    # the keel: a saw of pointed scutes along the middle of the belly
    colour *= (1 - 0.16 * (t > 0.968) * (xs % 6 < 2) * (d > 0.80) * (d < 2.68))[..., None]

    # the spots, their edges following the texels
    for sd, sy, radius, strength in SPOTS:
        away = np.hypot(d - sd, y - sy) / radius + 0.95 * (noise(xs * 0.30, ys * 0.30, 31) - 0.5)
        colour = mix(colour, SPOT, strength * np.where(away < 0.75, 1.0, np.where(away < 1.1, 0.5, 0.0)))
    away = np.hypot((d - SHOULDER_SPOT[0]) / 0.95, y - SHOULDER_SPOT[1]) / SHOULDER_SPOT[2] + 0.40 * (noise(xs * 0.22, ys * 0.22, 32) - 0.5)
    colour = mix(colour, (20, 24, 30), np.where(away < 0.92, 0.94, np.where(away < 1.12, 0.45, 0.0)))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.18 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.12 * (t > 0.980) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((y * 24) % 1 < 0.42) | (noise(y * 30, d * 7, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(y * 24), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.34 * behind * (k > 1.4) * (k < 6.4))[..., None]

    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


CAUDAL_BASE = (176, 170, 84)
PREOPERCLE = [(0.735, 1.085), (0.790, 0.960), (0.815, 0.800), (0.800, 0.640), (0.735, 0.505), (0.620, 0.425)]  # its edge, from the temple down and forward
SUBOPERCLE = [(0.830, 0.640), (0.930, 0.560), (1.060, 0.520), (1.180, 0.530)]  # the seam below the large plate of the gill cover
MAXILLA_UPPER = [(0.065, 0.822), (0.190, 0.738), (0.330, 0.655), (0.460, 0.590), (0.535, 0.530)]  # the long bone of the upper jaw
MAXILLA_END = [(0.535, 0.530), (0.550, 0.475), (0.515, 0.442), (0.465, 0.458)]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Bare plates without scales: dark crown and snout, bright silver below with gold on the temple. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 11, by * 11, 2)
    above = y - edge(d) + 0.030 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.05, 0.14], [(98, 112, 84), (54, 82, 76), (30, 62, 68)])
    crown = crown * (0.86 + 0.28 * noise(xs // 2 * 0.22, ys // 2 * 0.45, 17))[..., None]
    plate = ramp(-above, [0.0, 0.05, 0.16, 0.36, 0.56, 0.75], [(158, 164, 120), (212, 212, 164), (222, 236, 226), (206, 232, 250), (220, 241, 255), (244, 252, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.30, 0.07) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    low, high = PREOPERCLE[-1][1], PREOPERCLE[0][1]
    silver = above < 0
    behind = silver & (d > edge_d)
    cheek = silver & ~behind & (d > 0.30) & (y > low - 0.02)
    # gold on the temple and the upper gill cover, brass in patches on the cheek
    brass = np.round(step(0.30, 0.75, noise(bd * 6, by * 6, 4)) * 3) / 3
    head = mix(head, (250, 220, 118), (0.62 * behind * step(0.78, 0.98, y) + 0.42 * cheek * step(0.55, 0.75, y)) * brass)
    # cool sheen on the middle of the gill cover
    head = mix(head, (196, 218, 250), 0.40 * behind * step(0.45, 0.75, noise(bd * 5, by * 5, 6)) * (y < 0.85) * (y > 0.45))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.10 * cheek * step(0.08, 0.01, line) - 0.10 * behind * step(0.07, 0.015, line))[..., None]
    crease = (y < high) & (above < 0.02)
    head = mix(head, (112, 124, 122), 0.66 * (line < 0.0095) * crease)
    head = mix(head, (255, 254, 240), 0.60 * (line > 0.0095) * (line < 0.024) * behind * crease)
    # grooves run down over the plate of the gill cover, fanning out from its upper front corner
    fan = np.degrees(np.arctan2(d - 0.80, 1.10 - y))
    groove = behind & (y < 0.98) & (y > 0.50) & (fan > 4) & (np.abs((fan / 9) % 1 - 0.5) < 0.14) & (line > 0.03)
    head *= (1 - 0.10 * groove)[..., None]
    seam, _ = paintkit.polyline_distance(d, y, SUBOPERCLE)
    head = mix(head, (134, 148, 152), 0.55 * (seam < 0.0085))
    head = mix(head, (255, 255, 250), 0.45 * (seam > 0.0085) * (seam < 0.020) * (y < 0.60))
    # rays of the gill membrane under the throat
    head *= (1 - 0.10 * (t > 0.86) * (t < 0.98) * (d > 0.56) * ((t * 24) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (255, 254, 246), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.10, ring) * (k > 2.2) * (k < 6.4) * silver)
    head = mix(head, (70, 82, 88), 0.72 * (ring > GILL_RING - 0.045) * (k > 1.6) * step(6.6, 5.6, k))

    # The snout is dusky to its tip; below it the long pale bone of the upper jaw reaches back past the eye.
    snout_dark = step(0.26, 0.12, d) * step(-0.09, -0.04, above)
    head = mix(head, (46, 72, 72), 0.85 * snout_dark)
    upper = np.interp(d, *zip(*MAXILLA_UPPER))
    bone = (y < upper) & (d < 0.548) & (y > np.interp(d, [0, 0.46, 0.51, 0.55], [0.0, 0.450, 0.440, 0.475]))
    head = mix(head, (236, 234, 204), 0.70 * bone)
    jaw_line = np.minimum(paintkit.polyline_distance(d, y, MAXILLA_UPPER)[0], paintkit.polyline_distance(d, y, MAXILLA_END)[0])
    head = mix(head, (120, 130, 124), 0.62 * (jaw_line < 0.0075) * (d > 0.05))
    head = mix(head, (66, 72, 74), 0.78 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.012) * (k < WIDEST + 0.1))
    head = mix(head, (16, 32, 38), 0.80 * (np.hypot((d - 0.175) / 1.3, y - 0.900) < 0.014))  # nostril
    # the eye lies in clear fatty tissue, an oval that is higher than long in front and behind
    lid = np.hypot((d - EYE["d"]) / 1.42, y - EYE["y"]) / EYE["radius"]
    head = mix(head, (214, 222, 206), 0.40 * (lid < 1.08) * silver * (socket > 1.06))
    head = mix(head, (84, 96, 94), 0.55 * (socket < 1.04))
    return head


def paint_jaw(attrs):
    """The lower jaw: dusky at its tip and along the lip, silver below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(180, 190, 184), (214, 230, 236), (222, 240, 252), (232, 246, 255), (242, 251, 255)])
    colour = mix(colour, (72, 88, 86), 0.80 * step(0.10, 0.03, d + 0.02 * (k - 1)))
    colour *= (1 + 0.06 * (noise(d * 20, k * 4, 6) - 0.5))[..., None]
    colour = mix(colour, (140, 150, 148), 0.45 * (np.abs(k - 2.05 - 0.4 * d) < 0.07) * (d > 0.10))  # a seam between the bones
    return mix(colour, (96, 106, 104), 0.60 * (k < 1.12) * (d > 0.05))


def paint_eye(attrs):
    """A moderate eye: pale iris with a breath of gold, a round black pupil, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.4, 0.9], [(240, 244, 236), (238, 240, 222), (230, 222, 176), (150, 148, 112)])
    colour = mix(colour, (255, 230, 142), 0.8 * (radius < 0.60))
    colour = np.where((radius < 0.50)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.92)[..., None], (92, 102, 98), colour)
    colour = np.where((np.maximum(np.abs(a + 0.020), np.abs(b - 0.020)) < 0.0095)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, 0.0050, strength, branch=0.6)
    if leading is not None:
        colour = mix(colour, leading, 0.75 * (m.position < 0.07))
    keep = m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))
    return colour, keep | (m.ray < 0.0050)


def paint_dorsal(m):
    colour, keep = sheet(m, ([0.0, 0.5, 1.0], [(184, 184, 120), (222, 212, 134), (180, 174, 108)]), (112, 116, 76), 0.55, leading=(84, 92, 70))
    return mix(colour, (74, 82, 66), 0.65 * step(0.80, 0.95, m.along)), keep


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(242, 238, 200), (236, 226, 160), (216, 204, 134)]), (184, 172, 112), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(166, 172, 158), (164, 166, 140), (152, 152, 124)]), (132, 132, 106), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(252, 252, 228), (250, 246, 204), (238, 232, 184)]), (196, 192, 152), 0.55, leading=(160, 160, 126), seed=10)


def paint_caudal(m):
    """Yellow to olive, dusky along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [CAUDAL_BASE, (212, 196, 78), (202, 184, 64), (150, 142, 60)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 132, 56), 0.0055, 0.5, branch=0.45)
    reach = np.interp(outer, [0, 0.4, 1.0], [0.72, 0.84, 0.95])   # the dusky edge is evenly wide on short and long rays
    colour = mix(colour, (66, 72, 50), 0.80 * step(reach - 0.05, reach + 0.03, m.along))
    colour = mix(colour, (96, 98, 56), 0.60 * step(0.90, 0.95, outer))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < 0.0050)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("gills", (84, 88, 88)), ("cap", (140, 138, 74)), ("crease", (28, 54, 60)), ("throat", (176, 184, 180)), ("fold", (158, 162, 154))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # inside the mouth: pale behind the lips, dark towards the gill rakers and the gullet
    x, y = LAYOUT["mouth"]
    depth = np.arange(MOUTH_LENGTH) / (MOUTH_LENGTH - 1)
    colour[y:y + PATCH, x:x + MOUTH_LENGTH] = ramp(depth, [0.0, 0.05, 0.14, 0.40, 0.75, 1.0], [(96, 106, 98), (140, 140, 128), (170, 152, 144), (118, 96, 96), (58, 44, 50), (26, 20, 26)])
    alpha[y:y + PATCH, x:x + MOUTH_LENGTH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body and leans the dorsal fin back."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a menhaden never quite stops, so a light beat keeps running through the tail while the
    # pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.6, 105), ("caudal_fin", 5.5, 160)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two quick beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.4, 60), ("tail", 8.5, 115), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.03, 0.01)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 14, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.13, 0.05)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.56 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.05, 0.02)
    clips["flop"] = flop

    # Filtering plankton: the mouth held wide open; the game blends it over the swimming.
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
