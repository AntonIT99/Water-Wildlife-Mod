"""Broadnosed pipefish (Syngnathus typhle): model, texture and animations.

    python tools/species/broadnosed_pipefish.py            writes the asset files
    python tools/species/broadnosed_pipefish.py --layout   writes a texture that shows the layout instead

A fish of 25 cm total length at real size: 16 units to the block, so 4 units from the lower jaw to the tip of the
tail fin. Places on the fish are `d`, percent of the total length behind the snout, and heights are percent of the
total length above the belly, which lies at y = 0.2. Heights of head and snout are measured on two photos exactly
from the side, widths on one from straight above, the places of gill cover (19.5 %) and dorsal fin (43 to 57 %) on
the plate in Day's "British and Irish Fishes": eye at 12.1 %, body 3.9 % deep, 3.0 % wide, 3.3 % at the gill covers.

What tells it from all other pipefishes is the snout: a blade, at its thinnest still two thirds as deep as the head,
which grows deeper again towards a blunt mouth. The lower jaw closes it from the front like a flap.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "broadnosed_pipefish"
WIDTH, HEIGHT = 256, 64
DENSITY = 80        # texels per unit on the trunk and the fins
HEAD_DENSITY = 100
EYE_DENSITY = 190
FAN_DENSITY = 120   # of the small fans: tail fin and pectoral fins
LENGTH = 4.0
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
    (3.2, 2.88, 0.28, 0.70),
    (8.0, 2.80, 0.46, 0.64),
    (10.8, 3.02, 0.36, 0.86),
    (13.8, 3.55, 0.14, 1.32),
    (16.6, 3.90, 0.02, 1.66),
    (19.6, 3.72, 0.02, 1.60),
    (27.0, 3.90, 0.00, 1.50),
    (38.0, 3.88, 0.02, 1.50),
    (43.0, 3.72, 0.10, 1.45),
    (50.0, 3.42, 0.52, 1.28),
    (57.0, 3.16, 0.76, 1.13),
    (65.0, 2.92, 0.94, 0.94),
    (72.0, 2.72, 1.08, 0.78),
    (80.0, 2.52, 1.20, 0.62),
    (88.0, 2.36, 1.28, 0.47),
    (95.8, 2.28, 1.32, 0.34),
])
JOINTS = (50.0, 61.0, 72.0, 83.0, 95.8)
CHAIN = ("body", "rear", "tail", "tail_2", "tail_3", "caudal_fin")
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half width
# and of the depth below the back. The bony rings have edges: seven along the trunk, four along the tail.
SNOUT_SHAPE = np.array([(0.60, 0.030), (1.00, 0.240), (0.96, 0.760), (0.55, 0.970)])
HEAD_SHAPE = np.array([(0.44, 0.030), (0.90, 0.300), (1.00, 0.640), (0.60, 0.945)])
TRUNK_SHAPE = np.array([(0.66, 0.055), (0.97, 0.380), (1.00, 0.590), (0.64, 0.920)])
TAIL_SHAPE = np.array([(0.80, 0.060), (1.00, 0.280), (1.00, 0.720), (0.80, 0.940)])
SHAPES_AT = [8.0, 14.5, 18.0, 27.0, 43.0, 60.0]
SHAPES = np.stack([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, TRUNK_SHAPE, TRUNK_SHAPE, TAIL_SHAPE])
POINTS = 6          # of a half ring
SIDE = 2            # the point where the texture is anchored


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, widen=1.0):
    """Half ring of the fish."""
    shape = np.array([[np.interp(d, SHAPES_AT, SHAPES[:, i, j]) for j in (0, 1)] for i in range(4)])
    return np.array([(fx * widen * half_width(d) * PERCENT, high(top(d) - fy * (top(d) - bot(d))), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def swept(ring, back):
    """Moves the points of a ring along the fish: the edge of the gill cover is curved."""
    return ring + np.stack([np.zeros(POINTS), np.zeros(POINTS), np.array(back) * PERCENT], axis=1)


# The upper jaw ends in the cleft of the mouth, which falls steeply backwards. Place, height and half width of each point.
CLEFT = [(0.85, 3.00, 0.0), (0.88, 2.93, 0.48), (1.25, 2.25, 0.84), (1.95, 1.05, 0.84), (2.15, 0.30, 0.50), (2.25, 0.16, 0.0)]
# The lower jaw from its tip down to the chin: the outer edge, how wide it is there, and the edge along the cleft.
JAW = [((0.20, 2.74), 0.34, (0.66, 2.70)), ((0.00, 1.95), 0.52, (1.34, 2.05)), ((0.45, 0.80), 0.52, (2.05, 1.15)), ((1.95, 0.12), 0.40, (2.60, 0.50))]
JAW_WIDTH = (0.46, 0.78, 0.80, 0.58)    # half widths along the cleft
HINGE = (2.1, 0.45)

STATIONS = (27.0, 38.0, 50.0, 61.0, 72.0, 83.0, 95.8)
GILL_RING, EYE_RING = 6, 3
FIRST = [GILL_RING + 2 + STATIONS.index(joint) for joint in JOINTS]     # the ring at each joint
# The flesh of the tail ends in a rounded edge between the rays.
FLESH = list(zip((96.5, 96.6, 96.8, 96.8, 96.6, 96.5), np.linspace(2.26, 1.34, POINTS)))


def rings():
    gill = swept(section(19.6, 1.04), (-1.0, -0.8, 0.0, 0.2, -0.7, -1.2))
    shoulder = gill - np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.009, 0.0, -0.002), (0.011, 0.0, -0.002), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    return [np.array([(w * PERCENT, high(y), z(d)) for d, y, w in CLEFT]), *(section(d) for d in (3.2, 8.0, 10.8, 13.8)),
            swept(section(16.6), (0.0, 0.0, 0.2, 0.2, -0.2, -0.4)), gill, shoulder,
            *(section(d) for d in STATIONS), np.array([(0.0, high(y), z(d)) for d, y in FLESH])]


EYE = dict(d=12.1, y=2.30, radius=0.66 * PERCENT)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 3), "head": (2, 30), "jaw": (92, 30), "eye": (108, 30), "dorsal": (126, 30), "caudal": (182, 30), "pectoral": (210, 30), "mouth": (232, 30), "gills": (242, 30)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=SIDE)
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


DORSAL = (43.0, 57.0)
DORSAL_RAYS = 19
DORSAL_JOINT = 9        # the ray that both halves of the fin share, above the joint of body and rear


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (z, y)."""
    at = np.linspace(*DORSAL, DORSAL_RAYS)
    height = np.interp(at, [43.0, 44.5, 47.0, 52.0, 55.5, 57.0], [1.5, 2.1, 2.35, 2.2, 1.7, 1.0])
    dorsal = [((z(d), high(float(top(d)))), (z(d + 0.75), high(float(top(d)) + h))) for d, h in zip(at, height)]
    caudal_base = [(z(96.3 + 0.3 * np.sin(np.pi * i / 9)), high(y)) for i, y in enumerate(np.linspace(1.36, 2.24, 10))]
    caudal_tips = along_contour([(z(d), high(y)) for d, y in [(98.6, 0.20), (99.5, 0.62), (99.95, 1.35), (99.95, 2.25), (99.5, 2.98), (98.6, 3.40)]], 10)
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.030, -0.030, 7), along_contour([(0.055, 0.055), (0.080, 0.030), (0.084, -0.025), (0.058, -0.052)], 7))]
    return {
        "dorsal": Fin(dorsal, [0, 4, DORSAL_JOINT, 14, DORSAL_RAYS - 1], pad=0.012, embed=0.03),
        "caudal": Fin(list(zip(caudal_base, caudal_tips)), [0, 3, 6, 9], pad=0.012, embed=0.025),
        "pectoral": Fin(pectoral, [0, 6], pad=0.012, embed=0.02),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.056, high(1.75), z(20.5)])
PECTORAL_ALONG = unit([0.62, -0.10, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, high(float((top(d) + bot(d)) / 2)), z(d))
    model.bone("root", None, (0, high(1.95), 0))
    trunk = [model.bone("body", "root", middle(38.0))]
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    body = trunk[0]
    jaw = model.bone("jaw", "body", (0, high(HINGE[1]), z(HINGE[0])))
    # Both halves of the fin turn about the foot of the ray they share, so that they stay together there.
    slope = lambda d: (0, high(float(top(d))), z(d))
    dorsal = [model.bone("dorsal_fin_1", "body", slope(50.0)), model.bone("dorsal_fin_2", "rear", slope(50.0))]
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)

    loft = SplitLoft()
    left = np.array((-1, 1, 1))

    def patch(name):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)]

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = trunk[sum(i >= first for first in FIRST)]
        if i == GILL_RING:              # the edge of the gill cover, which stands off only on the side
            if 1 <= k <= 3:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
        axis = (0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points])))
        mesh.add(points, flat, inside=axis, island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)

    # The dark of the mouth, a little inside the cleft.
    cleft = loft.rings[0] * (0.9, 1, 1) + (0, 0, 0.010)
    for a, b in ((1, 2), (2, 3), (3, 4)):
        body.add([cleft[a], cleft[a] * left, cleft[b] * left, cleft[b]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It shows
    # the skin that lies over it.
    for index, mesh in zip(FIRST, trunk[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.012 + 0.55 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [loft.flat[index][k] - (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][k + 1], loft.flat[index][k + 1] - (reach * DENSITY, 0)],
                         inside=centre, island="trunk", mirrored=True)

    # The lower jaw, a flap in front of the tube: two flat sides, a narrow blunt front and the inside.
    jx, jy = LAYOUT["jaw"]

    def jaw_point(edge, x):
        d, y = edge
        return np.array((x * PERCENT, high(y), z(d))), (jx + 1 + d * PERCENT * HEAD_DENSITY, jy + 1 + (2.8 - y) * PERCENT * HEAD_DENSITY), (d, y)

    edges = [(jaw_point(outer, w), jaw_point(inner, wide)) for (outer, w, inner), wide in zip(JAW, JAW_WIDTH)]
    for (a, b), (c, d) in zip(edges, edges[1:]):
        for side in (1, -1):
            quad = (a, c, d, b)
            jaw.add([p * (side, 1, 1) for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0, 0), island="jaw", attrs=[at for _, _, at in quad], mirrored=side < 0)
        shift = lambda point, by: tuple(np.add(point[1], (by, 0)))
        jaw.add([a[0], a[0] * left, c[0] * left, c[0]], [shift(a, 1), shift(a, 2), shift(c, 2), shift(c, 1)], outward=(0, 0.01, -1), island="jaw", mirrored=True)
    a, b = edges[0]
    jaw.add([a[0], a[0] * left, b[0] * left, b[0]], [a[1], a[1], b[1], b[1]], outward=(0, 1, 0), island="jaw", mirrored=True)
    b, d = edges[0][1], edges[2][1]
    jaw.add([b[0], b[0] * left, d[0] * left, d[0]], patch("mouth"), outward=(0, 1, 1), island="mouth")

    # Eyes: a low six-sided dome on the flat side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING, 1), (EYE_RING + 1, 1), (EYE_RING + 1, 2), (EYE_RING, 2))])
    _, slant, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))])
    normal, slant = normal * np.sign(normal[0]), slant * np.sign(slant[0])
    normal = unit(normal + slant)       # it sits on the edge between two faces
    spot = np.array([0.0, high(EYE["y"]), z(EYE["d"])])
    spot[0] = np.interp(EYE["d"], [10.8, 13.8], [loft.rings[i][2, 0] for i in (EYE_RING, EYE_RING + 1)]) - 0.003
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.002) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.010) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins. The dorsal fin is one sheet, of which each half moves with a bone of its own.
    parts = fins()
    fin = parts["dorsal"]
    for index, quad in enumerate(fin.quads()):
        dorsal[index // 2].add([(0, q, p) for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT["dorsal"]) for pq in quad], outward=(-1, 0, 0), island="dorsal", attrs=[tuple(pq) for pq in quad])
    parts["caudal"].add_to(trunk[-1], (0, 0, 0), (0, 0, 1), (0, 1, 0), FAN_DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, FAN_DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                                 mirror=side == "left", mirrored=side == "left")

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * EYE_RIM, a, 0.008)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=0, lip=SIDE, eye=eye, tolerance=FAR_TOLERANCE)
    head = model.far["body"].faces
    ends = [GILL_RING + 1, *FIRST, len(loft.rings) - 1]
    model.add_far(loft, np.zeros(2), {name: (a, b) for name, a, b in zip(CHAIN, ends, ends[1:])}, mouth=0, lip=SIDE, eye=[], keep=("caudal",), tolerance=FAR_TOLERANCE)
    # The two skins keep different points, so the trunk reaches a little under the gill cover, lest a gap opens.
    for face in model.far["body"].faces:
        face.points = [(x, y, at - 0.05 if at < z(21) else at) for x, y, at in face.points]
    model.far["body"].faces += head
    return model, parts


FAR_TOLERANCE = 0.0040

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Colours from the middle of the back (0) to the middle of the belly (1), by the share of the girth.
SHADE_AT = [0.00, 0.12, 0.28, 0.48, 0.66, 0.82, 1.00]
SHADES = [(104, 110, 44), (112, 118, 46), (148, 154, 56), (174, 174, 66), (204, 194, 84), (238, 222, 124), (248, 234, 146)]
DARK = (66, 70, 28)
PALE = (232, 230, 178)
CREASE = (72, 66, 28)
GOLD = (206, 160, 62)
FIN, RAY = (202, 204, 134), (150, 150, 82)
TAIL_FIN, TAIL_RAY = (178, 164, 88), (112, 98, 44)
MOUTH, GILLS = (74, 58, 36), (92, 84, 38)
RING_PITCH = 1.45       # percent of the length: 18 rings to the trunk, 35 to 37 to the tail


def unclipped(colour, limit=253):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def places(attrs):
    """Attributes of a texel, with place and height in percent of the length."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    return (y - BELLY) / PERCENT, (d + LENGTH / 2) / PERCENT, k, ring, t


def flecks(d, t, size, share, seed):
    """Small pale flecks, one at most in each cell, away from its edges."""
    u, v = d / size, t * 11.0 / (size / 0.62)
    cu, cv = np.floor(u), np.floor(v)
    a, b = (0.3 + 0.4 * paintkit.cell_random(cu, cv, seed + n) for n in (1, 2))
    return (paintkit.cell_random(cu, cv, seed) < share) * step(0.50, 0.30, np.hypot(u - cu - a, v - cv - b))


def paint_trunk(attrs):
    y, d, k, ring, t = places(attrs)
    colour = ramp(t, SHADE_AT, SHADES)
    colour *= (1 + 0.10 * (noise(d * 0.6, t * 6, 1) - 0.5) + 0.06 * (noise(d * 1.6, t * 14, 2) - 0.5))[..., None]
    # Darker saddles along the back, a few rings each, that fray downwards.
    cloud = noise(d * 0.21, t * 1.2, 3) * 0.7 + noise(d * 0.75, t * 5, 4) * 0.3
    colour = mix(colour, DARK, 0.62 * step(0.47, 0.66, cloud) * step(0.66, 0.34, t))
    # Fine dark scribbles over back and flank.
    scribble = np.abs(noise(d * 1.1, t * 8, 6) - 0.5)
    colour = mix(colour, DARK, 0.30 * step(0.07, 0.03, scribble) * step(0.74, 0.56, t))
    # The bony rings: each has a thin pale edge, and the joint before it is a little darker.
    place = ((d - 19.6) / RING_PITCH) % 1
    side = step(0.02, 0.14, t) * step(0.97, 0.86, t)
    fade = np.interp(d, [19, 22, 70, 95], [0.0, 1.0, 1.0, 0.45])
    colour = mix(colour, PALE, 0.26 * fade * side * (place < 0.26))
    colour = mix(colour, DARK, 0.17 * fade * side * (place > 0.74))
    # Edges of the armour: pale along the ridges, with a darker line below the one on the flank.
    for ridge, strength in ((1.0, 0.26), (3.0, 0.24), (4.0, 0.22)):
        colour = mix(colour, PALE, strength * step(0.26, 0.10, np.abs(k - ridge)))
    colour = mix(colour, DARK, 0.20 * step(0.24, 0.08, np.abs(k - 3.45)) * step(60, 45, d))
    colour = mix(colour, PALE, 0.42 * flecks(d, t, 1.05, 0.40, 5) * step(0.06, 0.16, t) * step(0.80, 0.70, t) * step(92, 80, d))
    # Shade behind the gill cover, and the tail stalk turning brown towards its fin.
    colour = mix(colour, CREASE, 0.35 * step(1.0, 0.1, d - 19.6) * (k > 1) * (k < 4))
    colour = mix(colour, TAIL_FIN, 0.55 * step(90, 96, d))
    return unclipped(colour)


def line(d, y, points, half, soft=0.14):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


COVER = [(14.4, 3.15), (15.8, 3.30), (17.6, 2.95), (18.6, 2.10), (18.3, 1.60)]    # upper and hind edge of the gill cover


def paint_head(attrs):
    y, d, k, ring, t = places(attrs)
    colour = ramp(t, SHADE_AT, SHADES)
    colour *= (1 + 0.10 * (noise(d * 0.9, t * 7, 11) - 0.5) + 0.06 * (noise(d * 2.2, t * 16, 12) - 0.5))[..., None]
    snout = step(11.0, 9.0, d)
    # The blade is a little darker and browner, with the pale lower edge that the photos show, notched with dark.
    colour = mix(colour, (130, 126, 48), 0.40 * snout * step(0.78, 0.62, t))
    colour = mix(colour, PALE, 0.30 * step(0.70, 0.78, t) * step(0.98, 0.90, t) * step(2.0, 3.0, d))
    colour = mix(colour, DARK, 0.22 * step(0.86, 0.92, t) * (np.floor(d / 0.75) % 2) * step(15, 13, d) * step(2.0, 3.0, d))
    colour = mix(colour, DARK, 0.45 * step(0.50, 0.68, noise(d * 0.5, t * 4, 13)) * step(0.50, 0.25, t) * step(9, 12, d))
    # The dark line along the snout through the eye.
    scribble = np.abs(noise(d * 0.95, t * 7, 14) - 0.5)
    colour = mix(colour, DARK, 0.30 * step(0.07, 0.03, scribble) * step(0.74, 0.60, t) * step(2.5, 4.0, d))
    streak = np.maximum(line(d, y, [(4.0, 2.05), (8.0, 2.10), (11.4, 2.25)], 0.14, 0.22), 0.8 * line(d, y, [(12.8, 2.25), (15.0, 2.35)], 0.14, 0.24))
    colour = mix(colour, DARK, 0.50 * streak * (k > 1))
    colour = mix(colour, PALE, 0.46 * flecks(d, t, 0.78, 0.50, 15) * step(0.10, 0.20, t) * step(0.86, 0.74, t) * (1 - 0.8 * streak))

    # Gill cover: bulging, yellower, with a dark crease around it.
    crease, _ = paintkit.polyline_distance(d, y, COVER)
    inside = (d > 14.2) & (d < np.interp(y, [0.8, 1.25, 2.1, 2.95, 3.3], [16.8, 18.0, 18.6, 17.6, 15.8])) & (k > 1) & (k < 4.4)
    colour = mix(colour, (212, 194, 78), 0.38 * inside * step(0.2, 0.7, crease))
    colour = mix(colour, CREASE, 0.45 * step(0.34, 0.08, crease) * (k > 1) * (k < 3))
    colour = mix(colour, CREASE, 0.30 * line(d, y, [(13.0, 1.35), (13.7, 0.75), (13.6, 0.3)], 0.08, 0.20) * (k > 2))
    # The lip along the cleft and the fold behind it.
    lip = d - np.interp(y, [0.16, 0.30, 1.05, 2.25, 2.93, 3.0], [2.25, 2.15, 1.95, 1.25, 0.88, 0.85])
    colour = mix(colour, PALE, 0.35 * step(0.40, 0.20, lip))
    colour = mix(colour, CREASE, 0.35 * step(0.42, 0.55, lip) * step(1.0, 0.7, lip) * (k > 1.2) * (k < 4))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) * PERCENT / EYE["radius"]
    colour = mix(colour, CREASE, 0.50 * step(1.65, 1.20, socket) * (k > 0.8))
    return unclipped(colour)


def paint_jaw(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    colour = ramp(y, [0.0, 0.8, 2.0, 2.8], [SHADES[5], SHADES[4], SHADES[3], SHADES[2]])
    colour *= (1 + 0.10 * (noise(d * 1.8, y * 1.8, 21) - 0.5))[..., None]
    rim = paintkit.polyline_distance(d, y, [outer for outer, _, _ in JAW])[0]
    return unclipped(mix(colour, PALE, 0.32 * step(0.36, 0.12, rim)))


def paint_eye(attrs):
    """Golden brown ring, a dark line running through it, a round pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(214, 176, 84), GOLD, (166, 122, 48)])
    colour = mix(colour, (112, 80, 34), 0.55 * step(0.24, 0.10, np.abs(b)))
    colour = mix(colour, (244, 214, 116), 0.75 * step(0.70, 0.56, radius))
    colour = np.where((radius < 0.50)[..., None], (14, 13, 14), colour)
    colour = mix(colour, CREASE, 0.80 * step(0.88, 1.04, radius))
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.12)[..., None], (240, 242, 232), colour)
    return colour, np.ones(a.shape, bool)


def paint_dorsal(m):
    """Clear in life: pale, paler still towards its edge, with a ray at every other texel only hinted at."""
    colour = np.broadcast_to(np.asarray(FIN, float), (*m.along.shape, 3)) * (0.94 + 0.10 * m.along)[..., None]
    colour = mix(colour, RAY, 0.42 * (m.ray < 0.006))
    colour = mix(colour, SHADES[1], 0.45 * step(0.22, 0.02, m.along))
    return colour, m.inside & (m.along <= 1 - 0.12 * np.sin(np.pi * m.across))


def paint_caudal(m):
    colour = np.broadcast_to(np.asarray(TAIL_FIN, float), (*m.along.shape, 3))
    # Ten rays would run together on so few texels: five dark ones, wider apart towards the edge.
    fan = np.abs((m.position * 4.5 + 0.5) % 1 - 0.5)
    colour = mix(colour, TAIL_RAY, 0.75 * step(0.34, 0.22, fan) * step(0.05, 0.2, m.along))
    colour = mix(colour, FIN, 0.45 * step(0.80, 0.98, m.along))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    colour = np.broadcast_to(mix(np.asarray(FIN, float), SHADES[3], 0.45), (*m.along.shape, 3))
    fan = np.abs((m.position * 4 + 0.5) % 1 - 0.5)
    return mix(colour, RAY, 0.55 * step(0.34, 0.20, fan) * step(0.05, 0.3, m.along)), m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", GILLS)):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, seen = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], seen[mask]
    # The few long faces seen from afar cut across the curved outline of the skin on the texture, so the paint goes on beyond it.
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    for name, painter in (("dorsal", paint_dorsal), ("caudal", paint_caudal), ("pectoral", paint_pectoral)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def ripple(clip, cycles, degrees):
        """The waves run backwards along the dorsal fin, which alone drives the fish. Its halves swing about the ray they
        share and hardly roll: a roll turns one of them into the light, and the fin falls into two."""
        roll = lambda phase: 0.5 * degrees * animkit.sine(phase, cycles, 45)
        clip.rotate("dorsal_fin_1", lambda phase: (0, degrees * animkit.sine(phase, cycles), roll(phase)))
        clip.rotate("dorsal_fin_2", lambda phase: (0, degrees * animkit.sine(phase, cycles, 90), roll(phase)))

    def scull(clip, cycles, open_by, degrees):
        for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
            clip.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (open_by + degrees * animkit.sine(phase, cycles, l)), s * 0.5 * degrees * animkit.sine(phase, cycles, l + 80)))

    # Hanging among the blades, head a little up, almost still.
    idle = animkit.Clip(3.0, 90)
    animkit.yaw_wave(idle, [("rear", 0.7, 0), ("tail", 1.1, 40), ("tail_2", 1.5, 80), ("tail_3", 1.8, 120), ("caudal_fin", 2.3, 160)])
    ripple(idle, 9, 6)
    scull(idle, 6, 0, 14)
    idle.rotate("root", lambda phase: (-5 + 0.7 * animkit.sine(phase, 1, 40), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1), 0))
    clips["idle"] = idle

    # Gliding by the dorsal fin: a slow bend passes down the tail, no beat.
    swim = animkit.Clip(2.0, 80)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.4, 20), ("tail", 2.1, 60), ("tail_2", 2.6, 100), ("tail_3", 3.0, 140), ("caudal_fin", 3.6, 180)])
    ripple(swim, 8, 8)
    scull(swim, 6, 6, 10)
    clips["swim"] = swim

    # Fleeing: the whole tail whips, the fins lie on the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 6.5, 25), ("tail", 9.0, 60), ("tail_2", 10.5, 95), ("tail_3", 11.5, 130), ("caudal_fin", 13.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, 0))
    for half in (1, 2):
        dart.hold(f"dorsal_fin_{half}", "scale", (1, 0.3, 1))
    clips["dart"] = dart

    # Out of the water, on its side: the stiff rod bends into a bow and straightens, twice, then rests with a twitch.
    flop = animkit.Clip(1.6, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4.5 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    bends = (("body", 5), ("rear", -10), ("tail", -11), ("tail_2", -11), ("tail_3", -11), ("caudal_fin", -9))

    def lift(phase):
        """How far the fish must rise for the lowest point of the bow to lie on the ground, at y = 0."""
        at, angle, rise = 38.0, np.radians(bends[0][1] * curl(phase)), 0.0
        heights = [-np.sin(angle) * -at * PERCENT - 0.02]
        for joint, (_, degrees) in zip((*JOINTS, 100.0), (*bends[1:], ("", 0))):
            rise -= np.sin(angle) * (joint - at) * PERCENT
            heights.append(rise - float(half_width(joint)) * PERCENT)
            at, angle = joint, angle + np.radians(degrees * curl(phase))
        return -min(*heights, -1.66 * PERCENT)
    flop.track("root", "position", lambda phase: (0, lift(phase) - high(1.95), 0))
    for bone, degrees in bends:
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    for half in (1, 2):
        flop.hold(f"dorsal_fin_{half}", "scale", (1, 0.4, 1))
    for side, sign in (("right", 1), ("left", -1)):
        flop.hold(f"pectoral_{side}", "rotation", (0, sign * 30, 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
