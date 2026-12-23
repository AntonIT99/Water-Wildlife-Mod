"""Largehead hairtail or cutlassfish (Trichiurus lepturus): model, texture and animations.

    python tools/species/largehead_hairtail.py            writes the three asset files
    python tools/species/largehead_hairtail.py --layout   writes a texture that shows the layout instead

A fish of 100 cm total length at real size: 16 units to the block, so 16 units from the tip of the lower jaw to
the end of the whip that this fish has in place of a tail fin. Lengths below are `d`, units behind the tip of the
lower jaw; heights are `y` above the entity's origin, with the belly at 0.2. Outline, eye and jaws are measured on
whole fish photographed from the side: greatest depth 6 % of the length, eye at 5 % and 2 % wide, edge of the gill
cover at 12 %, dorsal fin from 10 to 84 %. It has no pelvic fins, and its anal fin is a row of spines under the skin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "largehead_hairtail"
WIDTH, HEIGHT = 512, 256
DENSITY = 54        # texels per unit on the trunk and the fins
HEAD_DENSITY = 90   # the head is what one looks at
EYE_DENSITY = 100
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.40, 1.108, 0.222, 0.166),
    (2.00, 1.128, 0.212, 0.168),
    (2.80, 1.148, 0.204, 0.170),
    (3.60, 1.162, 0.200, 0.172),
    (4.75, 1.170, 0.200, 0.172),
    (5.90, 1.160, 0.202, 0.168),
    (7.05, 1.132, 0.214, 0.160),
    (8.20, 1.090, 0.240, 0.149),
    (9.25, 1.036, 0.284, 0.134),
    (10.30, 0.968, 0.344, 0.114),
    (11.25, 0.896, 0.412, 0.092),
    (12.20, 0.816, 0.488, 0.066),
    (13.00, 0.750, 0.548, 0.044),
    (14.00, 0.698, 0.594, 0.027),
    (15.00, 0.676, 0.616, 0.017),
    (16.00, 0.652, 0.640, 0.005),
])
CHAIN = ("body", "rear", "rear_2", "rear_3", "tail", "tail_2", "caudal_fin")     # the last one is the end of the whip
JOINTS = (3.60, 5.90, 8.20, 10.30, 12.20, 14.00)
SEAM = 8.20         # here the skin of the trunk is parted into two strips on the texture
# Cross-section of the trunk: for the points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. A flattened oval, not a plate.
BODY_SHAPE = [(0.46, 0.040), (0.81, 0.190), (1.00, 0.515), (0.89, 0.785), (0.52, 0.955)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 3         # index of the lip on the rings of the upper jaw; the points after it are the palate
CORNER = 0.80   # corner of the mouth, below the middle of the eye
UPPER_TIP = 0.10    # the lower jaw is longer


def mouth(d):
    """Height of the gape."""
    return np.interp(d, [0.0, 0.35, CORNER], [0.468, 0.458, 0.425])


def beak(d, top_, *upper):
    """A ring of the upper jaw: crown, two points of its side, the lip, and the flat palate."""
    (x1, y1), (x2, y2), w = upper
    lip = float(mouth(d))
    return [(d, 0.0, top_), (d, x1, y1), (d, x2, y2), (d, w, lip), (d, 0.66 * w, lip), (d, 0.33 * w, lip), (d, 0.0, lip)]


# The head, ring by ring: d, half width x and height y of every point. Rings 0 to 2 are the upper jaw.
# From ring 2 to ring 4 the flat between points 2 and 3 carries the eye.
HEAD = [
    beak(UPPER_TIP, 0.545, (0.017, 0.540), (0.028, 0.520), 0.032),
    beak(0.35, 0.684, (0.046, 0.672), (0.070, 0.630), 0.088),
    beak(0.60, 0.804, (0.060, 0.794), (0.088, 0.762), 0.128),
    # corner of the mouth: the last points are the root of the lower jaw
    [(0.80, 0.000, 0.884), (0.80, 0.070, 0.872), (0.80, 0.106, 0.832), (0.80, 0.150, 0.425), (0.80, 0.134, 0.352), (0.80, 0.078, 0.302), (0.80, 0.000, 0.290)],
    [(1.00, 0.000, 0.956), (1.00, 0.080, 0.942), (1.00, 0.124, 0.902), (1.00, 0.172, 0.425), (1.00, 0.151, 0.334), (1.00, 0.087, 0.278), (1.00, 0.000, 0.264)],
    # edge of the preopercle and the dip behind it
    [(1.24, 0.000, 1.034), (1.24, 0.090, 1.014), (1.26, 0.144, 0.940), (1.29, 0.194, 0.560), (1.24, 0.170, 0.352), (1.16, 0.098, 0.260), (1.12, 0.000, 0.246)],
    [(1.32, 0.000, 1.060), (1.32, 0.091, 1.038), (1.34, 0.143, 0.958), (1.37, 0.187, 0.570), (1.32, 0.162, 0.350), (1.24, 0.095, 0.256), (1.20, 0.000, 0.242)],
    # rear edge of the gill cover: it ends in a point high on the side and runs forward below
    [(1.50, 0.000, 1.112), (1.56, 0.092, 1.088), (1.76, 0.156, 0.960), (1.96, 0.192, 0.690), (1.76, 0.172, 0.400), (1.50, 0.098, 0.252), (1.42, 0.000, 0.224)],
]
STEP = (0.0, 0.003, 0.012, 0.018, 0.015, 0.005, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d):
    """Half ring of the trunk."""
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])


STATIONS = (2.80, 3.60, 4.75, 5.90, 7.05, 8.20, 8.20, 9.25, 10.30, 11.25, 12.20, 13.00, 14.00, 15.00, 16.00)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    return [*head, shoulder, *(section(d) for d in STATIONS)]


MOUTH_RING, GILL_RING = 3, 7
FIRST = [GILL_RING + 2 + len(STATIONS) - 1 - STATIONS[::-1].index(joint) for joint in JOINTS]     # the ring at each joint
SEAM_RING = GILL_RING + 2 + len(STATIONS) - 1 - STATIONS[::-1].index(SEAM)      # first ring of the second strip
EYE = dict(d=0.805, y=0.690, radius=0.150)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 2), "trunk_2": (2, 68), "head": (2, 134), "jaw": (180, 134), "eye": (268, 128), "pectoral": (308, 130), "teeth": (350, 134),
          "mouth": (424, 134), "gills": (434, 134)}
DORSAL_ROWS = (180, 508, 168, 29)       # first and last column, first row, height of a row
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in three pieces: the head, drawn finer, and two strips of the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=WIDEST)
        self.sizes = {}
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, SEAM_RING), "trunk", DENSITY),
                                    (slice(SEAM_RING, None), "trunk_2", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            shift = np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0)
            self.flat[part] = list(flat + shift)
            self.sizes[name] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# The dorsal fin: one long hem of about 130 rays. It is cut upright at the joints of the body, where a bend leaves the
# cut closed, and into further pieces so that it can ripple. (link of the body, from, to)
DORSAL = [("body", 1.62, 3.60), ("rear", 3.60, 4.75), ("rear", 4.75, 5.90), ("rear_2", 5.90, 7.05), ("rear_2", 7.05, 8.20),
          ("rear_3", 8.20, 9.25), ("rear_3", 9.25, 10.30), ("tail", 10.30, 12.20), ("tail_2", 12.20, 13.50)]
FIN_HEIGHT = ([1.62, 2.60, 3.60, 4.75, 7.05, 8.20, 9.25, 10.30, 11.25, 12.20, 13.00, 13.50], [0.07, 0.31, 0.375, 0.395, 0.380, 0.350, 0.315, 0.265, 0.210, 0.145, 0.080, 0.020])
EMBED, PAD = 0.05, 0.02
OVERLAP = 0.05      # each piece runs on into the next, so that no slit opens while they ripple
RAY_SPACING = 5 / DENSITY
SLANT = 0.42        # how far a ray leans back for each unit it rises


def fin_height(d):
    return np.interp(d, *FIN_HEIGHT)


def dorsal_places():
    """The first column and the upper row of each piece on the texture."""
    first, last, y, high = DORSAL_ROWS
    x, places = first, []
    for _, a, b in DORSAL:
        wide = int(np.ceil((b + OVERLAP - a) * DENSITY)) + 3
        if x + wide > last:
            x, y = first, y + high
        places.append((x, y))
        x += wide
    return places


def pectoral_fin():
    # p runs along the fin, q across it, the leading edge at +q
    rays = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.065, -0.065, 10), along_contour([(0.56, 0.120), (0.54, 0.030), (0.44, -0.080), (0.31, -0.140), (0.18, -0.145)], 10))]
    return Fin(rays, [0, 3, 6, 9], embed=0.05)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. It points upwards.
PECTORAL_ORIGIN = np.array([0.164, 0.470, z(2.02)])
PECTORAL_ALONG = unit([0.17, 0.62, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.1, 1, -0.9]), PECTORAL_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It is narrower than the upper
# jaw, whose fangs hang down outside it, and reaches out in front of it.
JAW = [(0.000, 0.012, 0.468, 0.412), (0.100, 0.029, 0.466, 0.376), (0.350, 0.077, 0.456, 0.326), (0.850, 0.146, 0.422, 0.289)]
JAW_POINTS = 5
TEETH_LONG, TEETH_HIGH = 0.62, 0.155     # the sheets that carry the teeth


def jaw_ring(d, w, lip, chin):
    depth = lip - chin
    return [(0, lip, z(d)), (w, lip, z(d)), (0.885 * w, chin + 0.437 * depth, z(d)), (0.52 * w, chin + 0.08 * depth, z(d)), (0, chin, z(d))]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.68, 0))
    body = model.bone("body", "root", middle(2.6))
    trunk = [body]
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    jaw = model.bone("jaw", "body", (0, 0.415, z(0.86)))
    for i, (link, a, b) in enumerate(DORSAL):
        model.bone(f"dorsal_fin_{i + 1}", link, (0, float(top(a) + top(b)) / 2, z((a + b) / 2)))
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)

    loft = SplitLoft()

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = trunk[sum(i >= first for first in FIRST)]
        if i < MOUTH_RING and k >= LIP or i == SEAM_RING - 1:
            continue        # the palate, below; and the seam, which has no length
        if i == GILL_RING:              # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # The palate is one flat strip; the back of the mouth stands upright, out of sight behind the jaw.
    left = (-1, 1, 1)
    for front, back in zip(loft.rings, loft.rings[1:MOUTH_RING + 1]):
        body.add([front[LIP], back[LIP], back[LIP] * left, front[LIP] * left], patch("mouth"), outward=(0, -1, 0), island="mouth")
    corner = loft.rings[MOUTH_RING]
    for corners in ((corner[3], corner[3] * left, corner[4] * left, corner[4]), (corner[4], corner[4] * left, corner[5] * left, corner[5])):
        body.add(corners, patch("gills"), outward=(0, 0, -1), island="gills")
    # Point of the upper jaw.
    tip = loft.rings[0]
    body.add([tip[0], tip[LIP], tip[LIP] * left], [loft.flat[0][j] + (1, 0) for j in (0, LIP, LIP)], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    for index, mesh in zip(FIRST[:-1], trunk[1:]):
        ring = loft.rings[index]
        skin = loft.flat[index - (index == SEAM_RING)]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.55 * ring[:, 0].max()
        front = (ring - centre) * (0.84, 0.95, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [skin[k] - (reach * DENSITY, 0), skin[k] - (0.5, 0), skin[k + 1] - (0.5, 0), skin[k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a blade of its own, so that the mouth can open.
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads(sectors=range(1, JAW_POINTS - 1)):
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                island="jaw", attrs=attrs, mirrored=side < 0)
    for i, (front, back) in enumerate(zip(chin.rings, chin.rings[1:])):
        # The point sticks out in front of the upper jaw, so its skin is seen from above as well.
        lip = [chin.flat[i + (j in (1, 2))][1] + chin_corner + shift for j, shift in enumerate(((1, 1), (-1, 1), (-1, 2), (1, 2)))]
        jaw.add([front[1], back[1], back[1] * left, front[1] * left], patch("mouth") if i else lip, outward=(0, 1, 0), island="mouth" if i else "jaw", mirrored=i == 0)
    front = chin.rings[0]
    jaw.add([front[1], front[4], front[1] * left], [chin.flat[0][j] + chin_corner + (1, 0) for j in (1, 4, 1)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Teeth: a sheet along each jaw, cut out by the texture. The fangs of the upper jaw hang down outside the lower one
    # and show with the mouth shut; those of the lower jaw then stand inside the upper one.
    tx, ty = LAYOUT["teeth"]
    lips = np.array([[ring[LIP, 2] - z(0), ring[LIP, 0]] for ring in loft.rings[:MOUTH_RING + 1]]).T
    lower = np.array(JAW).T
    for mesh, first, width_at, foot, sign in ((body, 0.115, lambda d: 0.96 * np.interp(d, *lips), lambda d: mouth(d) + 0.012, -1),
                                              (jaw, 0.045, lambda d: 0.80 * np.interp(d, lower[0], lower[1]), lambda d: np.interp(d, lower[0], lower[2]) - 0.012, 1)):
        ds = first + np.array([0.0, 0.24, TEETH_LONG])
        for a, b in zip(ds, ds[1:]):
            for side in (1, -1):
                feet = [(side * float(width_at(d)), float(foot(d)), z(d)) for d in (a, b)]
                points = [feet[0], feet[1], (feet[1][0], feet[1][1] + sign * TEETH_HIGH, feet[1][2]), (feet[0][0], feet[0][1] + sign * TEETH_HIGH, feet[0][2])]
                row = ty + (0 if sign < 0 else TEETH_ROWS + 1)
                us = [tx + (d - first) * TEETH_DENSITY for d in (a, b)]
                mesh.add(points, [(us[0], row), (us[1], row), (us[1], row + TEETH_ROWS), (us[0], row + TEETH_ROWS)], outward=(side, 0, 0), island="teeth", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (4, 2), (4, 3), (2, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.030) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    for i, ((_, a, b), (px, py)) in enumerate(zip(DORSAL, dorsal_places())):
        cuts = [a, *(d for d in (2.60,) if a < d < b), b + OVERLAP * (i < len(DORSAL) - 1)]
        high = max(float(fin_height(d)) for d in cuts) + PAD
        for c, e in zip(cuts, cuts[1:]):
            corners = [(c, -EMBED), (e, -EMBED), (e, float(fin_height(e)) + PAD), (c, float(fin_height(c)) + PAD)]
            model.mesh(f"dorsal_fin_{i + 1}").add([(0, float(top(d)) + h, z(d)) for d, h in corners], [(px + (d - a) * DENSITY, py + (high - h) * DENSITY) for d, h in corners],
                                                  outward=(-1, 0, 0), island="dorsal", attrs=corners)
    pectoral = pectoral_fin()
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                        mirror=side == "left", mirrored=side == "left")

    # From afar. Head and trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=MOUTH_RING, lip=LIP, eye=eye, tolerance=FAR_TOLERANCE)
    head = model.far["body"].faces
    ends = [GILL_RING + 1, *FIRST, len(loft.rings) - 1]
    model.add_far(loft, np.zeros(2), {name: (a, b - (b == SEAM_RING)) for name, a, b in zip(CHAIN, ends, ends[1:])},
                  mouth=0, lip=LIP, eye=[], without=("jaw",), tolerance=FAR_TOLERANCE)
    model.far["body"].faces += head
    return model, pectoral


TEETH_DENSITY = 100
TEETH_ROWS = 14
FAR_TOLERANCE = 0.0031

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Mirror-bright, with the blue of polished steel. From the middle of the back (0) to that of the belly (1), by the share of the girth.
SHADES = ([0.00, 0.045, 0.10, 0.17, 0.27, 0.42, 0.60, 0.78, 0.90, 1.00],
          [(74, 100, 152), (98, 128, 182), (138, 170, 216), (178, 206, 244), (206, 228, 253), (222, 238, 254), (232, 244, 254), (210, 230, 253), (218, 235, 254), (232, 243, 254)])
# How each facet is lifted or lowered, from the back (0) to the belly (6). On either side of an edge the two values
# make up for part of the light the game gives to the one facet and not to the other.
EASING_AT = [0.0, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 6.0]
EASING = [0.97, 1.02, 0.98, 1.04, 1.00, 0.97, 1.03, 1.02, 1.05, 1.04]
LATERAL_LINE = [(1.90, 0.80), (2.35, 0.70), (2.90, 0.52), (3.60, 0.42), (4.75, 0.385), (7.05, 0.395), (9.25, 0.455), (11.25, 0.545), (12.60, 0.615)]


def unclipped(colour, limit=253):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def paint_trunk(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    uneven = 0.030 * (noise(d * 2.4, t * 6, 1) - 0.5) + 0.014 * (noise(d * 9, t * 18, 2) - 0.5)
    colour = ramp(np.clip(t + uneven * step(0.0, 0.06, t) * step(0.60, 0.40, t), 0, 1), *SHADES)
    flank = step(0.10, 0.20, t) * step(0.97, 0.88, t)

    # What a mirror shows: long soft bands of light and of blue water, some with a breath of violet.
    band = 0.65 * noise(d * 0.75, t * 11, 3) + 0.35 * noise(d * 2.0, t * 20, 4)
    colour = mix(colour, (164, 194, 238), 0.62 * step(0.52, 0.76, band) * flank)
    colour = mix(colour, (255, 255, 255), 0.70 * step(0.44, 0.24, band) * flank)
    colour = mix(colour, (208, 198, 240), 0.34 * step(0.56, 0.80, noise(d * 0.9, t * 8, 5)) * flank)
    # Muscle blocks shine through as fine upright lines, bent at the lateral line.
    fold = np.abs(t - 0.62) * 1.1
    block = (d * 6.0 + fold * 3.0) % 1.0
    colour *= (1 - 0.040 * flank * step(0.28, 0.10, np.abs(block - 0.5)) * step(12.5, 11.0, d))[..., None]
    # Two straight creases along the flank above the lateral line, and the line itself, which drops behind the pectoral fin.
    for at, strength in ((0.355, 0.26), (0.485, 0.22)):
        colour = mix(colour, (142, 172, 218), strength * step(0.016, 0.004, np.abs(t - at)) * step(2.4, 3.4, d) * step(12.4, 11.0, d))
    away, _ = paintkit.polyline_distance(d, y, LATERAL_LINE)
    # On the living fish it is a bright thread between dusky edges.
    colour = mix(colour, (120, 146, 194), 0.60 * step(0.050, 0.030, away) * step(12.6, 11.6, d))
    colour = mix(colour, (255, 255, 255), 0.85 * step(0.018, 0.008, away) * step(12.6, 11.6, d))

    colour = colour * np.interp(k, EASING_AT, EASING)[..., None]
    # Row of dark dots where the rays of the dorsal fin stand on the back.
    colour *= (1 - 0.16 * (t < 0.05) * (d > 1.7) * (d < 13.4))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.30 * step(0.16, 0.02, behind) * step(1.0, 1.8, k) * step(5.6, 4.8, k))[..., None]
    # The whip turns dusky towards its end.
    colour = mix(colour, (112, 128, 166), 0.70 * step(12.4, 14.2, d))
    colour = mix(colour, (52, 58, 80), 0.85 * step(13.8, 15.6, d))
    return unclipped(colour)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(1.27, 0.930), (1.30, 0.780), (1.325, 0.570), (1.28, 0.400), (1.19, 0.290)]


def paint_head(attrs):
    """Steel-blue crown, bright cheek and gill cover, dusky tips of the jaws."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    head = ramp(t, [0.0, 0.10, 0.20, 0.32, 0.55, 0.80, 1.0], [(70, 92, 140), (92, 118, 170), (146, 176, 218), (196, 218, 248), (220, 237, 254), (220, 236, 254), (232, 243, 254)])
    sheen = 0.6 * noise(d * 4.0, y * 8.0, 11) + 0.4 * noise(d * 9.0, y * 16.0, 12)
    side = step(1.6, 2.2, k)
    head = mix(head, (166, 194, 236), 0.55 * step(0.54, 0.74, sheen) * side)
    head = mix(head, (255, 255, 255), 0.60 * step(0.44, 0.28, sheen) * side)
    head = mix(head, (212, 200, 238), 0.30 * step(0.55, 0.80, noise(d * 3.2, y * 5, 13)) * side)

    # Snout: dusky ridge and tip, a grey-blue lip; the upper jaw bone lies as a plate below the eye.
    front = step(0.62, 0.30, d)
    head = mix(head, (104, 124, 166), 0.60 * front * step(2.6, 1.0, k))
    head = mix(head, (62, 66, 90), 0.82 * step(0.30, 0.12, d + 0.6 * np.maximum(0, 0.56 - y)))
    head = mix(head, (98, 116, 158), 0.60 * step(0.030, 0.010, y - mouth(d)) * (d < CORNER) * (y > mouth(d) - 0.004))
    head = mix(head, (112, 132, 176), 0.62 * line(d, y, [(0.30, 0.545), (0.52, 0.522), (0.74, 0.492), (0.92, 0.440), (0.98, 0.392)], 0.006))
    head = mix(head, (92, 106, 144), 0.72 * line(d, y, [(CORNER, 0.424), (0.90, 0.404), (0.97, 0.376)], 0.008) * (ring >= MOUTH_RING - 0.02))
    # The nostril, a slit in front of the eye.
    head = mix(head, (36, 44, 70), 0.85 * step(1.15, 0.85, np.hypot((d - 0.545) / 0.034, (y - 0.690) / 0.026)) * (k > 1.4))

    # Relief: the crease of the preopercle, the ribs and the rim of the gill cover.
    cover = d > np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cheek = step(5.0, 4.4, k) * step(1.7, 2.1, k)
    head *= (1 - 0.30 * cheek * cover * step(0.045, 0.010, crease))[..., None]
    head *= (1 - 0.10 * cheek * cover * step(0.15, 0.04, crease))[..., None]
    head = mix(head, (255, 255, 255), 0.60 * cheek * ~cover * step(0.05, 0.015, crease))
    for a, b in (((1.40, 0.66), (1.86, 0.74)), ((1.40, 0.60), (1.82, 0.58)), ((1.38, 0.53), (1.68, 0.42))):
        head *= (1 - 0.13 * line(d, y, [a, b], 0.004) * cheek)[..., None]
    head = mix(head, (255, 255, 255), 0.55 * step(GILL_RING - 0.26, GILL_RING - 0.10, ring) * step(1.8, 2.4, k) * step(5.6, 5.0, k))
    head *= (1 - 0.22 * step(GILL_RING - 0.07, GILL_RING - 0.01, ring) * cheek)[..., None]
    # The socket of the eye.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (104, 126, 170), 0.62 * step(1.30, 1.08, away) * (k > 1.9))
    return unclipped(head * np.interp(k, EASING_AT, EASING)[..., None])


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip, chin = (np.interp(d, [r[0] for r in JAW], [r[j] for r in JAW]) for j in (2, 3))
    down = np.clip((lip - y) / (lip - chin), 0, 1)
    colour = ramp(down, [0.0, 0.20, 0.40, 0.75, 1.0], [(148, 168, 208), (196, 214, 240), (224, 239, 254), (216, 233, 254), (232, 243, 254)])
    colour = mix(colour, (142, 164, 208), 0.45 * step(0.12, 0.04, np.abs(down - 0.52)) * (d > 0.22))
    colour = mix(colour, (60, 62, 84), 0.84 * step(0.24, 0.05, d + 0.05 * down))
    return unclipped(colour * np.interp(k, [1, 1.97, 2.03, 4], [1.0, 1.0, 1.05, 1.05])[..., None])


def paint_eye(attrs):
    """Large silver iris, round black pupil, a thin dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(244, 250, 254), (232, 241, 250), (200, 216, 236), (134, 156, 192)])
    colour = mix(colour, (150, 160, 172), 0.55 * step(0.62, 0.50, radius))
    colour = np.where((radius < 0.48)[..., None], (10, 12, 20), colour)
    colour = mix(colour, (62, 76, 108), 0.80 * step(0.86, 0.98, radius))
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.085)[..., None], (246, 250, 252), colour)
    return colour, radius <= 1.0


def paint_dorsal(attrs):
    """Clear, yellowish white, with fine rays; the edge is dark in front."""
    d, h = attrs[..., 0], attrs[..., 1]
    foot = d - SLANT * h        # where the ray through this texel stands on the back
    across = foot / RAY_SPACING % 1.0
    along = h / np.maximum(fin_height(d), 1e-6)
    colour = ramp(along, [0.0, 0.25, 0.7, 1.0], [(180, 200, 228), (212, 225, 238), (232, 239, 238), (240, 242, 228)])
    colour = mix(colour, (142, 156, 176), 0.42 * (across < 0.30))
    front = step(6.2, 3.2, d)
    colour = mix(colour, (56, 62, 86), front * (0.85 * step(0.74, 0.92, along) + 0.22 * step(0.45, 0.8, along)))
    colour = mix(colour, (104, 116, 146), 0.55 * step(11.4, 13.2, d))
    # The skin is deeply notched between the tips of the rays: so the fin looks as thin and clear as it is.
    return colour, along <= 1 - 0.26 * np.sin(np.pi * np.clip((across - 0.28) / 0.72, 0, 1))


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(206, 222, 246), (228, 238, 250), (242, 246, 246), (232, 236, 234)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.008) & (m.along > 0.5) & m.inside
    colour = mix(colour, (142, 158, 184), 0.30 * ((m.ray < 0.009) | twig))
    colour = mix(colour, (112, 124, 152), 0.55 * step(0.12, 0.04, m.position))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_teeth(colour, alpha):
    """Two rows of teeth, foot at the top: that of the upper jaw with its long fangs in front, that of the lower one."""
    x0, y0 = LAYOUT["teeth"]
    upper = ((2, 7, 3), (9, 10, 4), (17, 7, 3), (24, 4, 2), (30, 5, 3), (36, 4, 2), (42, 4, 3), (48, 3, 2), (54, 3, 2))
    lower = ((2, 6, 3), (9, 7, 3), (16, 5, 2), (22, 6, 3), (29, 5, 2), (35, 6, 3), (42, 4, 2), (48, 4, 2), (54, 3, 2))
    for y, teeth in ((y0, upper), (y0 + TEETH_ROWS + 1, lower)):
        for at, long_, wide in teeth:
            for row in range(long_ + 1):
                width = max(1, int(np.ceil(wide * (1 - row / (long_ + 1)))))
                lean = (wide - width) // 2
                for column in range(width):
                    colour[y + row, x0 + at + lean + column] = mix(np.array((236, 232, 222.0)), (255, 253, 246), row / (long_ + 1))
                    alpha[y + row, x0 + at + lean + column] = True


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (148, 112, 118)), ("gills", (92, 84, 104))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    # The few long faces seen from afar cut across the curved outline on the texture, so the paint goes on beyond it.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    mask, attrs = paintkit.bake(faces, "dorsal", WIDTH, HEIGHT)
    fin, shown = paint_dorsal(attrs)
    colour[mask], alpha[mask] = fin[mask], shown[mask]
    # A piece may end within a texel, which then belongs to nobody: it repeats its neighbour, or a gap would show there.
    for (_, a, b), (px, py) in zip(DORSAL, dorsal_places()):
        rows, end = slice(py, py + DORSAL_ROWS[3]), int(px + (b + OVERLAP * (b < DORSAL[-1][2]) - a) * DENSITY)
        for column in (end, end + 1):
            if not mask[rows, column].any():
                colour[rows, column], alpha[rows, column] = colour[rows, column - 1], alpha[rows, column - 1]
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    fin, shown = paint_pectoral(paintkit.FinMap(attrs[..., 0], attrs[..., 1], pectoral.rays))
    colour[mask], alpha[mask] = fin[mask], shown[mask]
    paint_teeth(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BODY_PIVOT = 2.6
RIPPLE_TURN = 1     # the sign that makes the pieces of the dorsal fin join
NODES = np.array([0.0, *JOINTS, LENGTH])


def ripple(clip, cycles, degrees, lag=62):
    """The dorsal fin swings from side to side in a wave that runs backwards. Each piece leans as far as the wave is high
    at its middle and turns as steeply as it is there, so that the upper edges of neighbours meet. The first hardly moves."""
    middles = np.array([(a + b) / 2 for _, a, b in DORSAL])
    for i, middle in enumerate(middles):
        size = degrees * (0.35 if i == 0 else 1.0)
        steep = np.interp(middle, middles, np.gradient(np.arange(len(DORSAL)) * np.radians(lag), middles)) * float(fin_height(middle))
        clip.rotate(f"dorsal_fin_{i + 1}", lambda phase, i=i, size=size, steep=steep: (
            0, RIPPLE_TURN * size * steep * animkit.sine(phase, cycles, lag * i + 90), size * animkit.sine(phase, cycles, lag * i)))


def turns(headings):
    """What each bone turns against the one before it, so that the links point along these headings in degrees."""
    return np.diff(np.concatenate([[0.0], headings]))


def follow(clip, headings):
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: (0, turns(headings(phase))[i], 0))


def fold_dorsal(clip, share):
    """Lays the fin down. Squeezing it flattens the slope of its foot as well; a small turn lays that back on the body."""
    for i, (_, a, b) in enumerate(DORSAL):
        slope = float(top(b) - top(a)) / (b - a)
        clip.hold(f"dorsal_fin_{i + 1}", "scale", (1, share, 1))
        clip.hold(f"dorsal_fin_{i + 1}", "rotation", (float(np.degrees(np.arctan(slope) - np.arctan(share * slope))), 0, 0))


def lowest(headings):
    """How far a fish on its side reaches below its middle plane when its links point along these headings."""
    low, slopes = [], np.sin(np.radians(headings))
    side = slopes[0] * (NODES[1] - BODY_PIVOT)
    low += [slopes[0] * (0.0 - BODY_PIVOT) - 0.03, slopes[0] * (1.3 - BODY_PIVOT) - 0.19, side - 0.17]
    for i in range(1, len(CHAIN)):
        side += slopes[i] * (NODES[i + 1] - NODES[i])
        low.append(side - float(half_width(NODES[i + 1])))
    return min(low)


def animations():
    clips = {}

    # Waiting for prey: it stands in the water with its head up, held by the ripple of the dorsal fin. In truth it often
    # stands upright; more than this would take snout and tail out of the box that can be hit.
    idle = animkit.Clip(3.0, 48)
    idle.hold("root", "rotation", (-10, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    animkit.yaw_wave(idle, [("rear_2", 0.6, 0), ("rear_3", 1.2, 45), ("tail", 2.2, 90), ("tail_2", 3.5, 140), ("caudal_fin", 5.0, 190)])
    ripple(idle, 2, 9)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * 10 * animkit.sine(phase, 3, l), s * 6 * animkit.sine(phase, 3, l + 80)))
    idle.rotate("jaw", lambda phase: (1.5 - 1.5 * np.cos(2 * np.pi * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, half a length a second: the body is held nearly straight, the fin drives it, only the rear swings a little.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 0.8, 0), ("rear_2", 1.8, 40), ("rear_3", 3.4, 85), ("tail", 5.5, 130), ("tail_2", 7.5, 180), ("caudal_fin", 9.0, 230)])
    ripple(swim, 2, 10)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 3 * animkit.sine(phase, 1, 90 * s)), -s * 6))
    clips["swim"] = swim

    # Fleeing: the whole body throws waves like an eel, three beats a second, with the fin laid down.
    dart = animkit.Clip(0.34, 20)
    middles = (NODES[:-1] + NODES[1:]) / 2 / LENGTH
    follow(dart, lambda phase: (6 + 27 * middles) * np.cos(2 * np.pi * (phase - middles / 0.80)))
    fold_dorsal(dart, 0.40)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, -sign * 10))
    clips["dart"] = dart

    # Out of the water, on its left side: bursts in which head and whip lift and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 48)

    def writhe(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (1.0 if phase < 0.75 else 0.0) + 0.15 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
        curl = beat * (1.0 if beat > 0 else 0.45)
        bends = np.array([0, 9, 11, 12, 13, 13, 10]) * curl
        return np.cumsum(bends) - 21 * curl
    follow(flop, writhe)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.68 + 0.01 - lowest(FLOP_SIDE * writhe(phase)), 0))
    flop.rotate("jaw", lambda phase: (9 + 7 * animkit.sine(phase, 2, 40), 0, 0))
    ripple(flop, 4, 5)
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 6 * animkit.sine(phase, 4)), 0))
    clips["flop"] = flop

    # Snapping at and holding prey, played on top of the others, which also opens and closes it: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_SIDE = -1      # which way a positive heading points once the root is rolled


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
    fish, fin = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        print("skin", SplitLoft().sizes, "eye", EYE_SIZE, "pectoral", fin.size(DENSITY), "dorsal", dorsal_places())
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin))
