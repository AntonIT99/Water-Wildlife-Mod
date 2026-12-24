"""Chinese trumpetfish (Aulostomus chinensis): model, texture, yellow variant and animations.

    python tools/species/chinese_trumpetfish.py            writes the asset files
    python tools/species/chinese_trumpetfish.py --layout   writes a texture that shows the layout instead

A fish of 55 cm total length at real size: 16 units to the block, so 8.8 units from the chin to the tip of
the tail fin. Places on the fish are `d`, percent of the total length behind the tip of the lower jaw, and
heights are percent of the total length above the belly, which lies at y = 0.2. Lengths along the body are
measured on a fish photographed exactly from the side: eye at 23.5 %, edge of the gill cover at 33 %, pelvic
fins at 56 %, soft dorsal and anal fin from 76 % to 84 %, root of the tail fin at 94 %. That one was slender;
the depth of the body, 7.6 %, is that of the larger fish in the other photos.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "chinese_trumpetfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 88        # texels per unit on the trunk and the fins
HEAD_DENSITY = 100
EYE_DENSITY = 130
LENGTH = 8.8
PERCENT = LENGTH / 100
BELLY = 0.2


def z(d):
    return d * PERCENT - LENGTH / 2


def high(y):
    return BELLY + y * PERCENT


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the fish: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.2, 6.35, 2.55, 0.98),
    (10.0, 6.00, 2.50, 0.95),
    (16.0, 6.25, 2.05, 1.20),
    (21.4, 6.95, 1.30, 1.66),
    (25.6, 7.35, 0.72, 2.02),
    (28.8, 7.50, 0.40, 2.28),
    (33.5, 7.52, 0.22, 2.52),
    (42.0, 7.60, 0.02, 2.68),
    (52.0, 7.60, 0.00, 2.68),
    (62.0, 7.45, 0.12, 2.42),
    (70.0, 7.20, 0.38, 2.06),
    (76.0, 6.90, 0.70, 1.66),
    (80.5, 6.12, 1.42, 1.20),
    (85.0, 4.78, 2.66, 0.80),
    (93.6, 4.70, 2.66, 0.56),
    (96.0, 4.70, 2.66, 0.40),
])
JOINTS = (70.0, 85.0, 93.6)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. The snout is a tall tube with a flat back, the trunk an oval.
SNOUT_SHAPE = np.array([(0.62, 0.045), (0.95, 0.210), (1.00, 0.540), (0.90, 0.800), (0.50, 0.965)])
HEAD_SHAPE = np.array([(0.58, 0.040), (0.88, 0.170), (1.00, 0.620), (0.86, 0.830), (0.46, 0.970)])
BODY_SHAPE = np.array([(0.52, 0.045), (0.89, 0.205), (1.00, 0.500), (0.87, 0.775), (0.52, 0.945)])
POINTS = 7      # of a half ring
LIP = 3         # index of the widest point, where the texture is anchored; on the upper jaw it is the lip, and what follows the palate
CORNER = 4.2    # corner of the mouth
MOUTH = [(0.7, 5.72), (2.2, 5.18), (CORNER, 4.30)]  # the cleft climbs steeply towards the tip


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, shape=BODY_SHAPE):
    """Half ring of the fish."""
    return np.array([(fx * half_width(d) * PERCENT, high(top(d) - fy * (top(d) - bot(d))), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def beak(d, w, crest, lip):
    """A ring of the upper jaw: an arch over the flat palate."""
    h = crest - lip
    ring = [(0.0, crest), (0.60 * w, crest - 0.08 * h), (0.95 * w, crest - 0.42 * h), (w, lip), (0.66 * w, lip), (0.33 * w, lip), (0.0, lip)]
    return np.array([(x * PERCENT, high(y), z(d)) for x, y in ring])


def swept(ring, back):
    """Moves the points of a ring along the fish: the edges of the gill cover are curved."""
    return ring + np.stack([np.zeros(POINTS), np.zeros(POINTS), np.array(back) * PERCENT], axis=1)


STATIONS = (42.0, 52.0, 62.0, 70.0, 76.0, 80.5, 85.0, 93.6)
MOUTH_RING, EYE_RING, GILL_RING = 2, 5, 8
FIRST = [GILL_RING + 2 + STATIONS.index(joint) for joint in JOINTS]     # the ring at each joint
# The flesh of the tail ends in a rounded edge between the rays.
FLESH = list(zip((95.0, 95.4, 95.7, 95.8, 95.7, 95.4, 95.0), np.linspace(4.95, 2.41, POINTS)))


def rings():
    gill = swept(section(33.5, HEAD_SHAPE * (1.02, 1)), (-1.2, -0.9, -0.1, 0.5, 0.2, -1.0, -2.2))
    shoulder = gill - np.array([(0.0, 0.0, 0.0), (0.004, 0.0, -0.006), (0.018, 0.0, -0.006), (0.024, 0.0, -0.006), (0.022, 0.0, -0.006), (0.010, -0.004, -0.006), (0.0, -0.008, -0.006)])
    return [beak(0.7, 0.62, 6.30, MOUTH[0][1]), beak(2.2, 0.98, 6.62, MOUTH[1][1]),
            section(CORNER, SNOUT_SHAPE), section(10.0, SNOUT_SHAPE), section(16.0, SNOUT_SHAPE), section(21.4, HEAD_SHAPE), section(25.6, HEAD_SHAPE),
            swept(section(28.8, HEAD_SHAPE), (0.0, 0.0, 0.3, 0.3, -0.2, -0.9, -1.4)), gill, shoulder,
            *(section(d) for d in STATIONS), np.array([(0.0, high(y), z(d)) for d, y in FLESH])]


EYE = dict(d=23.5, y=4.55, radius=1.42 * PERCENT)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 2), "head": (2, 92), "jaw": (2, 194), "caudal": (320, 92), "dorsal": (392, 92), "anal": (392, 148), "pectoral": (320, 160), "pelvic": (320, 206),
          "spine": (440, 206), "barbel": (480, 206), "eye": (110, 194), "mouth": (160, 194), "gills": (170, 194)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=LIP)
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, None), "trunk", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            shift = np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0)
            self.flat[part] = list(flat + shift)
            self.__dict__[f"{name}_size"] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (z, y)."""
    def upright(points):
        return [(z(d), high(y)) for d, y in points]
    count = 20
    dorsal_base = upright([(d, float(top(d))) for d in np.linspace(76.0, 84.4, count)])
    dorsal_tips = along_contour(upright([(79.4, 11.0), (80.4, 10.95), (82.0, 9.6), (84.0, 8.5), (86.0, 7.5), (87.1, 6.5)]), count)
    anal_base = upright([(d, float(bot(d))) for d in np.linspace(75.4, 84.4, count)])
    anal_tips = along_contour(upright([(78.8, -3.2), (79.8, -3.2), (81.6, -1.9), (83.8, -0.8), (85.8, 0.2), (86.9, 1.1)]), count)
    caudal_base = [(z(94.6 + 0.5 * np.sin(np.pi * i / 14)), high(y)) for i, y in enumerate(np.linspace(4.95, 2.41, 15))]
    caudal_tips = along_contour(upright([(97.3, 6.75), (98.5, 6.25), (99.6, 5.0), (99.95, 4.1), (99.95, 3.26), (99.6, 2.36), (98.5, 1.11), (97.3, 0.61)]), 15)

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.070, -0.070, 12), along_contour([(0.29, 0.175), (0.35, 0.080), (0.355, -0.020), (0.31, -0.115), (0.22, -0.175)], 12))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.045, -0.045, 7), along_contour([(0.28, 0.120), (0.31, 0.030), (0.29, -0.060), (0.21, -0.120)], 7))]
    return {
        "dorsal": Fin(list(zip(dorsal_base, dorsal_tips)), [0, 3, 10, 19], embed=0.05),
        "anal": Fin(list(zip(anal_base, anal_tips))[::-1], [0, 9, 16, 19], embed=0.05),
        "caudal": Fin(list(zip(caudal_base, caudal_tips))[::-1], [0, 4, 7, 10, 14], embed=0.07),
        "pectoral": Fin(pectoral, [0, 4, 11], embed=0.05),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.205, high(2.35), z(34.6)])
PECTORAL_ALONG = unit([0.50, -0.20, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0.25]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.095, high(0.30), z(56.5)])
PELVIC_ALONG = unit([0.26, -0.56, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [1, -0.60, 0]), PELVIC_ALONG))

# The free spines on the back, each a small sail: where they stand, how long a base and how high they are.
SPINES = np.linspace(39.0, 67.6, 10)
SPINE_BASE, SPINE_LEAN, SPINE_HEIGHT = 2.1, 1.75, 1.55

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It is a hair narrower than the
# upper jaw, reaches out in front of it and ends inside the snout.
JAW = [(0.0, 0.32, 5.90, 4.75), (0.6, 0.58, 5.88, 3.55), (1.9, 0.86, 5.44, 2.72), (4.7, 0.92, 4.20, 2.62)]
JAW_POINTS = 5
HINGE = (4.3, 3.70)
BARBEL = [(0.62, 3.70), (1.00, 3.30), (0.42, 1.70), (0.16, 1.75)]

# The floor of the snout: a second skin inside it, which sags out below once the bone `throat` is stretched in `gape`.
# Place, half width, depth below the pivot.
THROAT_Y, THROAT_SCALE = 4.1, (1.38, 2.2, 1.0)
THROAT = [(4.8, 0.62, 0.66), (11.0, 0.62, 1.38), (19.0, 0.86, 1.72), (27.5, 1.30, 1.66)]


def jaw_ring(d, w, lip, chin):
    depth = lip - chin
    return [(x * PERCENT, high(y), z(d)) for x, y in ((0, lip), (w, lip), (0.92 * w, chin + 0.42 * depth), (0.50 * w, chin + 0.04 * depth), (0, chin))]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, high(float((top(d) + bot(d)) / 2)), z(d))
    model.bone("root", None, (0, high(3.8), 0))
    body = model.bone("body", "root", middle(42.0))
    trunk = [body]
    for name, parent, joint in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    jaw = model.bone("jaw", "body", (0, high(HINGE[1]), z(HINGE[0])))
    throat = model.bone("throat", "body", (0, high(THROAT_Y), z(16.0)))
    spines = model.bone("dorsal_fin_1", "body", (0, high(float(top(SPINES[0]))), z(SPINES[0])))
    model.bone("dorsal_fin_2", "rear", (0, high(float(top(76.0))), z(76.0)))
    model.bone("anal_fin", "rear", (0, high(float(bot(75.4))), z(75.4)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = SplitLoft()
    left = (-1, 1, 1)

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def axis(i, points):
        """The middle of the body at this ring."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = trunk[sum(i >= first for first in FIRST)]
        if i < MOUTH_RING and k >= LIP:
            continue        # the palate, below
        if i == GILL_RING:              # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, flat, inside=axis(i, points), island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # The palate is one flat strip; the back of the mouth stands upright, out of sight behind the jaw.
    for front, back in zip(loft.rings, loft.rings[1:MOUTH_RING + 1]):
        body.add([front[LIP], back[LIP], back[LIP] * left, front[LIP] * left], patch("mouth"), outward=(0, -1, 0), island="mouth")
    corner = loft.rings[MOUTH_RING]
    for a, b in ((3, 4), (4, 5)):
        body.add([corner[a], corner[a] * left, corner[b] * left, corner[b]], patch("gills"), outward=(0, 0, -1), island="gills")
    # Point of the upper jaw.
    tip = loft.rings[0]
    body.add([tip[0], tip[2], tip[POINTS - 1], tip[2] * left], [loft.flat[0][j] + (1.2, 0) for j in (0, 2, LIP, 2)], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It shows the skin that lies over it.
    for index, mesh in zip(FIRST, trunk[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # Lower jaw: a piece of its own, so that the mouth can open.
    chin = Loft([jaw_ring(*ring) for ring in JAW], HEAD_DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads(sectors=range(1, JAW_POINTS - 1)):
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, high(float(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                island="jaw", attrs=attrs, mirrored=side < 0)
    for front, back in zip(chin.rings, chin.rings[1:]):
        jaw.add([front[1], back[1], back[1] * left, front[1] * left], patch("mouth"), outward=(0, 1, 0), island="mouth")
    front = chin.rings[0]
    jaw.add([front[1], front[3], front[3] * left, front[1] * left], [chin.flat[0][j] + chin_corner + shift for j, shift in ((1, (1, 1)), (3, (3, 0)), (3, (5, 0)), (1, (5, 1)))],
            outward=(0, 0, -1), island="jaw", mirrored=True)
    bx, by = LAYOUT["barbel"]
    low = np.min(BARBEL, axis=0)
    jaw.add([(0, high(y), z(d)) for d, y in BARBEL], [(bx + (d - low[0]) * PERCENT * 160, by + (3.70 - y) * PERCENT * 160) for d, y in BARBEL], outward=(-1, 0, 0),
            island="barbel", attrs=[(d, y) for d, y in BARBEL])

    # The sagging floor of the snout. Its texels are those of the skin that hides it.
    at = [ring[LIP, 2] for ring in loft.rings[MOUTH_RING:GILL_RING + 1]]
    flats = np.stack(loft.flat[MOUTH_RING:GILL_RING + 1])
    bags = []
    for d, w, h in THROAT:
        points = [np.array((x * w * PERCENT, high(THROAT_Y - y * h), z(d))) for x, y in ((1.0, 0.0), (0.80, 0.62), (0.0, 1.0))]
        # below the fold of the throat, so that it is not stretched across it
        bags.append([(p, np.array([np.interp(z(d), at, flats[:, 4:, c] @ share) for c in (0, 1)])) for p, share in zip(points, ((0.35, 0.65, 0), (0, 0.65, 0.35), (0, 0, 1)))])
    for a, b in zip(bags, bags[1:]):
        for k in range(2):
            corners = (a[k], b[k], b[k + 1], a[k + 1])
            for side in (1, -1):
                throat.add([p * (side, 1, 1) for p, _ in corners], [uv for _, uv in corners], inside=(0, high(THROAT_Y), np.mean([p[2] for p, _ in corners])), island="head", mirrored=True)

    # Eyes: a low eight-sided dome on the flat side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, high(EYE["y"]), z(EYE["d"])])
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
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")
    # One sail after the other, all with the same texels.
    sx, sy = LAYOUT["spine"]
    for i, d in enumerate(SPINES):
        foot = 0.35
        points, uvs, attrs = [], [], []
        for p, q in ((0.0, -foot), (SPINE_LEAN + 0.25, SPINE_HEIGHT + 0.15), (SPINE_BASE, -foot)):
            points.append((0, high(float(top(d + min(p, SPINE_BASE))) + q), z(d + p)))
            uvs.append((sx + p * PERCENT * DENSITY, sy + (SPINE_HEIGHT + 0.15 - q) * PERCENT * DENSITY))
            attrs.append((p, q))
        spines.add(points, uvs, outward=(-1, 0, 0), island="spine", attrs=attrs, mirrored=i > 0)

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.014)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=MOUTH_RING, lip=LIP, eye=eye, tolerance=FAR_TOLERANCE)
    head = model.far["body"].faces
    for face in head:
        # add_far lets the lower jaw taper to a point; this one is deep up to its blunt end.
        for i, (x, y, at_z) in enumerate(face.points):
            share = (at_z - z(MOUTH[0][0])) / (z(CORNER) - z(MOUTH[0][0]))
            lip = high(float(np.interp(at_z, [z(d) for d, _ in MOUTH], [h for _, h in MOUTH])))
            if share < 0.999 and y < lip:
                face.points[i] = (x, lip + (y - lip) * (1.3 - 0.3 * share) / (0.4 + 0.6 * share), at_z)
    ends = [GILL_RING + 1, *FIRST, len(loft.rings) - 1]
    model.add_far(loft, np.zeros(2), {name: (a, b) for name, a, b in zip(("body", "rear", "tail", "caudal_fin"), ends, ends[1:])},
                  mouth=0, lip=LIP, eye=[], keep=("caudal",), without=("jaw", "throat"), tolerance=FAR_TOLERANCE)
    model.far["body"].faces += head
    return model, parts


FAR_TOLERANCE = 0.0052

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Colours from the middle of the back (0) to the middle of the belly (1), by the share of the girth.
SHADE_AT = [0.00, 0.10, 0.30, 0.52, 0.70, 0.84, 1.00]
BROWN = dict(
    shades=[(80, 56, 40), (104, 72, 49), (150, 104, 70), (178, 126, 88), (200, 152, 114), (228, 194, 158), (238, 216, 186)],
    pale=(236, 216, 186), stripe=0.72, bar=0.26, dark=(34, 25, 24), black=0.86, dots=1.0, dot=(252, 250, 240), stalk=(172, 146, 76), stalked=0.85,
    fin=(196, 170, 138), ray=(98, 70, 52), tail=(206, 178, 74), tailray=(140, 112, 46), spot=(28, 22, 22), spotted=1.0, sail=(196, 156, 112),
    crease=(66, 44, 34), snout=(178, 136, 102), mouth=(150, 96, 88), gills=(74, 44, 42), iris=[(232, 206, 150), (222, 176, 98), (190, 122, 62)], lore=0.75, scale=0.05)
YELLOW = dict(
    shades=[(196, 146, 12), (214, 164, 14), (250, 200, 26), (254, 209, 36), (254, 213, 46), (254, 220, 70), (254, 226, 98)],
    pale=(254, 236, 124), stripe=0.20, bar=0.07, dark=(150, 112, 18), black=0.20, dots=0.30, dot=(255, 246, 170), stalk=(250, 208, 34), stalked=0.4,
    fin=(246, 222, 92), ray=(206, 164, 26), tail=(250, 210, 40), tailray=(212, 164, 20), spot=(120, 88, 20), spotted=0.55, sail=(246, 206, 60),
    crease=(150, 106, 10), snout=(248, 204, 34), mouth=(196, 130, 80), gills=(128, 82, 30), iris=[(250, 226, 120), (246, 200, 60), (206, 140, 30)], lore=0.30, scale=0.03)

STRIPES = (0.185, 0.355, 0.515, 0.675)
# The pale bars, close and even along the trunk; the last ones meet the white dots.
BARS = np.concatenate([np.arange(35.5, 72.0, 4.2), [73.6, 77.6, 80.8, 83.6, 88.0, 92.0]])
# How each facet is lifted or lowered from the back (0) to the belly (6), to make up for part of the light between neighbours.
EASING_AT = [0.0, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 3.97, 4.03, 6.0]
EASING = [0.97, 1.01, 0.99, 1.04, 1.00, 0.97, 1.03, 1.02, 1.06, 1.08]


def unclipped(colour, limit=253):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def places(attrs):
    """Attributes of a texel, with place and height in percent of the length."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    return (y - BELLY) / PERCENT, (d + LENGTH / 2) / PERCENT, k, ring, t


def paint_trunk(attrs, look):
    y, d, k, ring, t = places(attrs)
    colour = ramp(t, SHADE_AT, look["shades"])
    colour *= (1 + 0.09 * (noise(d * 0.9, t * 9, 1) - 0.5) + 0.06 * (noise(d * 2.6, t * 22, 2) - 0.5))[..., None]
    # Tiny scales: a fine net, hardly more than a breath.
    net = ((np.floor(d * PERCENT * DENSITY / 2) + np.floor(t * 40)) % 2) * step(0.86, 0.70, t)
    colour *= (1 - look["scale"] * net)[..., None]

    near = np.abs(d[..., None] - BARS).min(axis=-1)
    across = step(0.62, 0.22, near) * step(0.03, 0.12, t) * step(0.86, 0.72, t)
    colour = mix(colour, look["pale"], look["bar"] * across * step(80, 74, d))
    # Four pale stripes from the head to the tail stalk, a little brighter where a bar crosses them.
    away = np.abs(t[..., None] - np.array(STRIPES)).min(axis=-1)
    stripe = step(0.024, 0.012, away)
    colour = mix(colour, look["pale"], look["stripe"] * stripe * (0.70 + 0.45 * across).clip(0, 1) * step(85, 79, d))

    # The hind end turns black along the bases of soft dorsal and anal fin, paler in between; behind it the stalk is olive yellow.
    edge = np.maximum(step(0.42, 0.16, t), step(0.60, 0.86, t))
    zone = step(74.6, 77.0, d) * step(86.6, 85.2, d)
    colour = mix(colour, look["dark"], look["black"] * zone * (0.55 + 0.45 * edge))
    colour = mix(colour, look["stalk"], look["stalked"] * step(85.4, 87.2, d) * (1 - 0.35 * step(0.30, 0.05, t)))
    # Rows of white dots cross it, along the stripes.
    rows = np.array([0.23, 0.50, 0.77])
    dots = np.zeros(np.shape(d))
    for bar in BARS[-6:]:
        for row in rows if bar < 84 else rows[1:2]:
            along = (d - bar) * PERCENT * DENSITY
            girth = 1.03 * (top(bar) - bot(bar)) * 1.12 * PERCENT * DENSITY
            reach = (3.6, 1.9) if bar < 84 else (1.9, 3.4)
            dots = np.maximum(dots, step(1.12, 0.88, np.hypot(along / reach[0], (t - row) * girth / reach[1])))
    colour = mix(colour, look["dot"], look["dots"] * dots)

    colour = colour * np.interp(k, EASING_AT, EASING)[..., None]
    # The groove of the back in which the spines fold, and the shadow under the edge of the gill cover.
    colour *= (1 - 0.16 * step(0.022, 0.010, t) * step(74, 70, d))[..., None]
    behind = d - np.interp(k, range(POINTS), [32.3, 32.6, 33.4, 34.0, 33.7, 32.5, 31.3])
    colour *= (1 - 0.30 * step(1.3, 0.2, behind) * step(1.0, 1.8, k) * step(5.8, 5.0, k))[..., None]
    colour = mix(colour, look["tail"], 0.75 * step(FIRST[2] - 0.1, FIRST[2] + 0.5, ring))
    return unclipped(colour)


def line(d, y, points, half, soft=0.12):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


PREOPERCLE_EDGE = [(27.3, 6.2), (28.5, 5.0), (28.9, 3.6), (28.3, 2.1), (26.6, 1.2)]
CHEEK_EDGE = [(6.2, 3.55), (11.0, 3.35), (16.0, 2.95), (20.5, 2.35), (24.0, 1.75), (26.6, 1.2)]   # where the skin of the throat begins


def paint_head(attrs, look):
    y, d, k, ring, t = places(attrs)
    colour = ramp(t, SHADE_AT, look["shades"])
    snout = step(23.0, 17.0, d)
    colour = mix(colour, look["snout"], 0.45 * snout * step(0.95, 0.75, t))
    colour *= (1 + 0.09 * (noise(d * 0.9, t * 9, 11) - 0.5) + 0.05 * (noise(d * 2.4, t * 20, 12) - 0.5))[..., None]
    # The tube is finely lined lengthwise and crossed by some narrow pale bars.
    colour *= (1 - 0.05 * snout * (np.floor(t * 30) % 2) * step(4.5, 6.0, d))[..., None]
    for at, strength in ((7.4, 0.6), (10.2, 1.0), (13.4, 0.8), (16.6, 1.0), (19.6, 0.5)):
        wave = at + 0.5 * (noise(y * 0.9, at, 13) - 0.5) - 0.12 * (y - 4)
        colour = mix(colour, look["pale"], (look["bar"] + 0.22 * look["stripe"]) * strength * step(0.42, 0.16, np.abs(d - wave)) * step(0.02, 0.10, t) * step(0.92, 0.80, t))
    # The stripes of the trunk begin on the gill cover.
    for row, start in ((0.185, 26.6), (0.355, 26.4), (0.60, 29.6)):
        colour = mix(colour, look["pale"], 0.62 * look["stripe"] * step(0.024, 0.010, np.abs(t - row)) * step(start, start + 1.4, d))
    # The dark streak through the eye.
    streak = np.maximum(line(d, y, [(17.4, 4.75), (19.6, 4.95), (22.0, 4.95)], 0.13, 0.28), 0.65 * line(d, y, [(25.0, 4.55), (28.4, 4.55)], 0.28, 0.35))
    colour = mix(colour, look["dark"], look["lore"] * streak * (k > 1))
    colour = mix(colour, look["dark"], 0.8 * look["lore"] * step(1.2, 0.8, np.hypot((d - 20.4) / 0.42, (y - 5.55) / 0.22)) * (k > 1))  # nostril

    # Relief: skin of the throat, crease of the preopercle, bright rim of the gill cover.
    below = y < np.interp(d, *np.array(CHEEK_EDGE).T)
    throat = step(4.4, 6.0, d) * step(27.0, 25.0, d) * below
    colour = mix(colour, look["pale"], 0.24 * throat)
    colour = mix(colour, look["crease"], 0.42 * line(d, y, CHEEK_EDGE, 0.07, 0.16) * (k > 2))
    crease, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    side = step(5.6, 4.6, k) * step(1.5, 2.2, k)
    cover = d > np.interp(y, [1.2, 2.1, 3.6, 5.0, 6.2], [26.6, 28.3, 28.9, 28.5, 27.3])
    colour = mix(colour, look["crease"], 0.50 * side * cover * step(0.45, 0.10, crease))
    colour *= (1 - 0.12 * side * cover * step(1.5, 0.4, crease))[..., None]
    colour = mix(colour, look["pale"], 0.35 * side * ~cover * step(0.55, 0.15, crease))
    colour = mix(colour, look["pale"], 0.40 * step(GILL_RING - 0.26, GILL_RING - 0.08, ring) * side)

    # Mouth: the pale lip of the upper jaw, the black dash on the maxilla and the fold behind the corner.
    lip = np.interp(d, *np.array(MOUTH).T)
    front = d < CORNER + 0.1
    colour = mix(colour, look["pale"], 0.40 * front * step(0.45, 0.20, y - lip) * (y > lip - 0.02))
    colour = mix(colour, look["dark"], look["lore"] * line(d, y, [(3.7, 5.25), (5.3, 4.75)], 0.20, 0.15))
    colour = mix(colour, look["crease"], 0.60 * line(d, y, [(4.2, 4.25), (4.9, 3.9)], 0.08, 0.14))

    socket = np.hypot((d - EYE["d"]) * PERCENT, (y - EYE["y"]) * PERCENT) / EYE["radius"]
    colour = mix(colour, look["crease"], 0.55 * step(1.30, 1.08, socket) * (k > 1.5))
    return unclipped(colour * np.interp(k, EASING_AT, EASING)[..., None])


def paint_jaw(attrs, look):
    y, d, k, ring, t = places(attrs)
    lip, chin = (np.interp(d, [r[0] for r in JAW], [r[j] for r in JAW]) for j in (2, 3))
    down = np.clip((lip - y) / (lip - chin), 0, 1)
    colour = ramp(down, [0.0, 0.2, 0.6, 1.0], [look["pale"], look["shades"][4], look["shades"][4], look["shades"][5]])
    colour = mix(colour, look["snout"], 0.35 * step(0.15, 0.35, down) * step(0.95, 0.7, down))
    return unclipped(colour * (1 + 0.08 * (noise(d * 1.6, y * 2, 21) - 0.5))[..., None])


def paint_eye(attrs, look):
    """Golden iris, darker above, a large pupil drawn out forwards, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.9], look["iris"])
    pupil = np.where(a < 0, np.hypot(a / 0.60, b / 0.46), np.hypot(a / 0.46, b / 0.46))
    colour = mix(colour, (196, 88, 40), 0.55 * step(1.45, 1.15, pupil))
    colour = np.where((pupil < 1)[..., None], (12, 11, 16), colour)
    colour = mix(colour, look["crease"], 0.80 * step(0.86, 0.98, radius))
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (244, 246, 240), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=2.0, thickness=0.0065):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_soft(m, front, look):
    """Soft dorsal and anal fin: `front` is 0 at the first ray. A black bar lies at the base, tallest in front."""
    colour = np.broadcast_to(np.asarray(look["fin"], float), (*m.along.shape, 3)) * (1 - 0.10 * m.along)[..., None]
    colour = rays_of(m, colour, look["ray"], 0.62)
    bar = np.interp(front, [0, 0.35, 1.0], [0.44, 0.30, 0.18])
    colour = mix(colour, look["dark"], look["black"] * step(bar + 0.06, bar - 0.06, m.along))
    colour = mix(colour, look["ray"], 0.45 * step(0.05, 0.02, front))
    return colour, rounded(m, 0.0)


def paint_caudal(m, p, q, look):
    """Yellowish, with a black spot in the upper half and a smaller one below."""
    colour = np.broadcast_to(np.asarray(look["tail"], float), (*m.along.shape, 3))
    colour = mix(colour, look["fin"], 0.75 * step(0.55, 1.0, m.along))
    colour = rays_of(m, colour, look["tailray"], 0.45, branch=0.5)
    for d, y, size, strength in ((96.7, 5.55, 0.72, 1.0), (96.5, 2.05, 0.50, 0.7)):
        colour = mix(colour, look["spot"], strength * look["spotted"] * step(1.12, 0.88, np.hypot((p - z(d)) / (size * PERCENT), (q - high(y)) / (0.75 * size * PERCENT))))
    return colour, rounded(m) & (m.along >= 0)


def paint_paired(m, look, tone):
    colour = np.broadcast_to(np.asarray(look["fin"], float), (*m.along.shape, 3))
    colour = mix(colour, look["shades"][3], 0.45 * step(0.35, 0.0, m.along))
    colour = rays_of(m, colour, look["ray"], 0.40)
    return colour * tone, rounded(m)


def paint(model, parts, look):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, look)[mask]
        alpha |= mask
    for name in ("mouth", "gills"):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = look[name], True
    # The few long faces seen from afar cut across the curved outline of the skin on the texture, so the paint goes on beyond it.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, look)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    painters = {"dorsal": lambda m, p, q: paint_soft(m, m.position, look), "anal": lambda m, p, q: paint_soft(m, 1 - m.position, look),
                "caudal": lambda m, p, q: paint_caudal(m, p, q, look), "pectoral": lambda m, p, q: paint_paired(m, look, 1.0),
                "pelvic": lambda m, p, q: paint_paired(m, look, 0.74)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    # A sail: the dark spine in front, a scrap of pale membrane sloping down behind it from two thirds of its height.
    mask, attrs = paintkit.bake(faces, "spine", WIDTH, HEIGHT)
    p, q = attrs[..., 0], attrs[..., 1]
    spine, _ = paintkit.segment_distance(p, q, (0.12, -0.35), (SPINE_LEAN, SPINE_HEIGHT))
    colour[mask] = np.where((spine < 0.17)[..., None], look["ray"], look["sail"])[mask]
    alpha[mask] = ((spine < 0.17) | (q < 1.05 - 1.15 * (p - 1.2)))[mask]
    mask, attrs = paintkit.bake(faces, "barbel", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = look["shades"][5], True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def ripple(clip, cycles, degrees):
        """The soft dorsal and the anal fin, opposite each other, drive the hovering fish."""
        clip.rotate("dorsal_fin_2", lambda phase: (0, 0.35 * degrees * animkit.sine(phase, cycles, 60), degrees * animkit.sine(phase, cycles)))
        clip.rotate("anal_fin", lambda phase: (0, 0.35 * degrees * animkit.sine(phase, cycles, 90), -degrees * animkit.sine(phase, cycles, 30)))

    # Standing in the water like a stick: only the hind fins ripple, the small pectorals scull.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("rear", 0.7, 0), ("tail", 2.0, 70), ("caudal_fin", 4.0, 130)])
    ripple(idle, 4, 13)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 3, l + 80), s * (-4 + 13 * animkit.sine(phase, 3, l)), s * 7 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: two beats a second, all from the hind third; head and trunk stay stiff.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 6.0, 30), ("tail", 10.5, 95), ("caudal_fin", 12.0, 150)])
    ripple(swim, 1, 8)
    swim.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (4, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, s * 6, s * 2 * animkit.sine(phase, 1, 60)))
    clips["swim"] = swim

    # Fleeing: the hind body whips, all fins lie on the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 11.0, 30), ("tail", 16.0, 95), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-24, sign * 10, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.12, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.62, 1)).hold("dorsal_fin_2", "rotation", (-5.5, 0, 0))
    dart.hold("anal_fin", "scale", (1, 0.62, 1)).hold("anal_fin", "rotation", (5.5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two quick bursts in which the tail lifts and slaps back, then a pause with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.285 + 0.34 * max(0.0, -curl(phase)) + 0.13 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -17), ("tail", -17), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.4, 1))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Sucking in prey, played on top of the others, which also opens and closes it: the jaw drops and the floor of the snout sags.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (38, 0, 0))
    gape.hold("throat", "scale", THROAT_SCALE)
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
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE)
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts, BROWN))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_yellow.png", *paint(fish, fin_parts, YELLOW))
