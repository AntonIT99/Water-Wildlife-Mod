"""Cardinalfish of the Mediterranean (Apogon imberbis): model, texture and animations.

    python tools/species/cardinalfish.py            writes the three asset files
    python tools/species/cardinalfish.py --layout   writes a texture that shows the layout instead

A fish of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the
tips of the tail. Everything is measured from a living fish exactly from the side, in percent of the
total length: `u` behind the tip of the snout, `v` above the line that was laid through snout and
tail. `place` turns both into units: `d` behind the snout, `y` above the entity's origin. The belly is
at 0.1; the spread anal and pelvic fins hang below it.

Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "cardinalfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 230       # texels per unit: a scale of the flank is about 8 x 10 texels
EYE_DENSITY = 270   # a little finer, for the two white lines
LENGTH = 1.6
UNIT = LENGTH / 100
AXIS = 0.1 + 12.8 * UNIT


def z(d):
    return d - LENGTH / 2


def place(points):
    points = np.asarray(points, float)
    return np.stack([points[..., 0] * UNIT, AXIS + points[..., 1] * UNIT], axis=-1)


# Outline of head and trunk: height of back and belly in percent, half width in units.
STATIONS = np.array([
    (0.0, -0.6, -4.3, 0.036),
    (2.6, 1.6, -6.0, 0.060),
    (6.5, 4.6, -8.1, 0.087),
    (10.3, 6.9, -9.7, 0.103),
    (15.5, 9.9, -11.6, 0.119),
    (21.6, 13.0, -12.7, 0.130),
    (25.7, 14.4, -12.8, 0.133),
    (30.0, 15.3, -12.4, 0.133),
    (37.0, 15.5, -11.5, 0.129),
    (45.0, 14.8, -10.8, 0.115),
    (50.4, 13.0, -9.5, 0.100),
    (54.6, 10.8, -7.2, 0.088),
    (63.0, 8.6, -4.9, 0.066),
    (72.0, 7.5, -4.7, 0.047),
    (81.0, 7.8, -5.9, 0.0),
])
OUTLINE = Profile(("top", "bot", "w"), [(u * UNIT, AXIS + t * UNIT, AXIS + b * UNIT, w) for u, t, b, w in STATIONS])
MOUTH = (AXIS - 2.5 * UNIT, 6.5 * UNIT, AXIS - 5.9 * UNIT)      # height of the cleft at the tip, then length and height of its corner
JOINTS = (45 * UNIT, 63 * UNIT, 79.5 * UNIT)        # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.035), (0.80, 0.165), (1.00, 0.45), (0.88, 0.74), (0.50, 0.950)]
TAIL_SHAPE = [(0.48, 0.055), (0.86, 0.200), (1.00, 0.48), (0.88, 0.77), (0.50, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.007, 0.014, 0.016, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slopes down steeply."""
    return MOUTH[0] - d * (MOUTH[0] - MOUTH[2]) / MOUTH[1]


def section(us, shape):
    """Half ring. Each point may sit at its own length, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(us, float) * UNIT, (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.40 * (m - b), z(d)), (0.50 * w, b + 0.08 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides, back):
    """Half ring of the upper jaw. It ends at the mouth: its last three points are one, in the middle
    of the palate. `back` is how far the sides sweep back, which rounds the lips seen from above."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[(0, m - 0.001, z(d))] * 3])
    ring[:, 2] += back * ring[:, 0] / w
    return ring


def rings():
    corner = section(6.5, [(0.44, 0.02), (0.88, 0.14), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH[1])
    # Forehead and throat run straight past the eye, so one long flat facet carries it.
    cheek = section([15.5, 15.5, 15.6, 15.6, 14.6, 12.4, 11.0], [(0.42, 0.030), (0.86, 0.150), (1.0, 0.62), (0.87, 0.83), (0.50, 0.960)])
    gill = section([24.5, 24.8, 26.4, 28.4, 26.6, 20.5, 17.5], [(0.40, 0.03), (0.81, 0.155), (1.0, 0.47), (0.90, 0.75), (0.50, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk runs out into a thin edge on the fin
    end = section([80.6, 80.9, 81.4, 81.8, 81.4, 80.9, 80.6], TAIL_SHAPE) * (0, 1, 1)
    return [
        snout(0.3 * UNIT, [(0.55, 0.12), (0.92, 0.45)], 0.018),
        snout(2.6 * UNIT, [(0.48, 0.05), (0.90, 0.26)], 0.010),
        corner,
        cheek,
        gill,
        shoulder,
        section(37, BODY_SHAPE),
        section(45, BODY_SHAPE),
        section(54.6, BODY_SHAPE),
        section(63, TAIL_SHAPE),
        section(72, TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL = 2, 4, 7, 9
EYE = dict(d=10.7 * UNIT, y=AXIS + 0.9 * UNIT, radius=0.0735)
EYE_FOOT, EYE_TOP = 1.10, 0.89      # the dome stands on a slope between these shares of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_FOOT * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (316, 2), "jaw": (372, 4), "mouth": (410, 4), "gills": (410, 14), "caudal": (316, 58),
          "dorsal_1": (2, 146), "dorsal_2": (76, 146), "anal": (146, 146), "pectoral": (222, 160), "pelvic": (222, 210)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rays(pairs):
    """(base u, base v, tip u, tip v) in percent to the rays of a fin on the midline."""
    return [tuple(map(tuple, place([(a, b), (c, e)]))) for a, b, c, e in pairs]


# First dorsal fin: six spines. The second: one spine and nine soft rays; anal fin: two and eight.
# The first one starts a little below the back, so that it still touches the simpler back seen from afar.
DORSAL_1 = rays([(28.6, 14.1, 34.0, 18.8), (30.2, 14.2, 39.2, 22.2), (32.0, 14.3, 43.6, 23.0), (34.0, 14.3, 44.6, 21.6), (36.0, 14.3, 44.2, 18.7), (37.8, 14.4, 43.0, 16.2)])
DORSAL_2 = rays([(45.2, 14.7, 49.0, 24.4), (46.3, 14.4, 52.2, 27.9), (47.4, 14.0, 54.9, 27.7), (48.5, 13.6, 56.8, 26.0), (49.6, 13.2, 57.4, 23.6), (50.7, 12.8, 57.7, 21.2),
                 (51.8, 12.2, 57.9, 18.8), (52.9, 11.6, 58.1, 16.4), (54.0, 11.0, 58.3, 14.0), (55.0, 10.6, 58.4, 12.0)])
ANAL = rays([(46.4, -10.5, 47.8, -13.4), (47.3, -10.3, 50.6, -18.6), (48.4, -10.0, 53.8, -22.5), (49.6, -9.7, 55.8, -23.5), (50.8, -9.2, 57.4, -22.4), (52.0, -8.6, 58.4, -19.9),
             (53.1, -8.0, 59.2, -17.2), (54.2, -7.4, 59.9, -14.4), (55.3, -6.9, 60.5, -11.6), (56.4, -6.5, 60.9, -9.0)])

# The tail: its outline from the upper edge of the stalk round to the lower one.
CAUDAL_TOP = [(78, 7.4), (81, 8.0), (87, 9.3), (93, 10.6), (97, 11.1), (100, 10.7)]
CAUDAL_BOTTOM = [(78, -5.3), (81, -6.1), (87, -8.7), (92, -11.0), (96, -12.6), (98.6, -12.7)]
CAUDAL_END = [(100, 10.7), (99.6, 8.8), (97.6, 5.2), (95.0, 2.0), (93.0, -0.6), (93.8, -3.4), (95.8, -7.2), (97.8, -10.6), (98.6, -12.7)]
# Faces a little larger than that.
CAUDAL_FACES = [[(78, 7.8), (90, 10.5), (93.8, 0), (78, 0)], [(90, 10.5), (100, 11.8), (100, 8.2), (93.8, 0)],
                [(78, -5.8), (90, -10.6), (93.8, 0), (78, 0)], [(90, -10.6), (98.8, -13.4), (98.8, -11.0), (93.8, 0)]]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


PECTORAL_ORIGIN = np.array([0.124, AXIS - 4.6 * UNIT, z(29.8 * UNIT)])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.046, AXIS - 11.9 * UNIT, z(30.0 * UNIT)])
PELVIC_ALONG = unit([0.26, -0.50, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.5, 1, 0]), PELVIC_ALONG))


def fan_fin(lengths, angles, base, columns, pad):
    """A paired fin: rays spread from a short base, from the upper (last) to the lower (first) one."""
    spread = []
    for t, length, angle in zip(np.linspace(-1, 1, len(lengths)), lengths, np.radians(angles)):
        foot = np.array([0.006 * t, base * t])
        spread.append((tuple(foot), tuple(foot + length * np.array([np.cos(angle), np.sin(angle)]))))
    return Fin(spread, columns, pad=pad, embed=0.03)


def pectoral_fin():
    t = np.linspace(-1, 1, 11)
    return fan_fin(np.interp(t, [-1, -0.6, -0.1, 0.3, 0.7, 1], [0.125, 0.190, 0.255, 0.280, 0.272, 0.235]), np.interp(t, [-1, 1], [-27, 11]), 0.034, [0, 3, 6, 10], 0.012)


def pelvic_fin():
    """A spine and five soft rays."""
    return fan_fin([0.185, 0.225, 0.228, 0.212, 0.186, 0.150], np.linspace(-16, 26, 6), 0.022, [0, 2, 5], 0.010)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS + 0.02, 0))
    body = model.bone("body", "root", (0, AXIS + 0.02, z(0.50)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, mouth(MOUTH[1]), z(MOUTH[1])))
    for name, parent, fin_rays in (("dorsal_fin_1", "body", DORSAL_1), ("dorsal_fin_2", "rear", DORSAL_2), ("anal_fin", "rear", ANAL)):
        d, y = fin_rays[0][0]
        model.bone(name, parent, (0, y, z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH[1])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), inside=(0, 0.60, z(0.08)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            # the last attribute is the height on the unrolled skin
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin",
                     attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring, flat = loft.rings[index], loft.flat[index]
        centre, reach = np.array([0, (ring[0, 1] + ring[-1, 1]) / 2, ring[0, 2]]), 0.42 * ring[:, 0].max()
        inner = (ring - centre) * (0.90, 0.965, 1) + centre - (0, 0, reach)
        for a, b in ((0, 2), (2, 3), (3, 5)):
            for side in (1, -1):
                mesh.add([inner[a] * (side, 1, 1), ring[a] * (side, 1, 1), ring[b] * (side, 1, 1), inner[b] * (side, 1, 1)],
                         [flat[j] - (reach * DENSITY * i, 0) + corner for j, i in ((a, 1), (a, 0), (b, 0), (b, 1))], inside=centre, island="skin", mirrored=True)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        flat = [loft.flat[0][j] + (1, 0) for j in (0, 1, 2, 3)]
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                 attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip((0, 1, 2, 3), flat)], mirrored=side < 0)
    body.add([tip[j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (3, -1))], [loft.flat[0][j] + (1, 0) + corner for j in (0, 3, 3)],
             outward=(0, 0, -1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It reaches a little beyond the upper one.
    def jaw_ring(d, scale=1.0, back=0.0):
        ring = np.array(chin_points(d, scale))
        ring[0, 1] -= 0.001
        ring[:, 2] += back * ring[:, 0] / ring[0, 0]
        return ring
    chin = Loft([jaw_ring(0.0, 0.98, 0.018), jaw_ring(2.6 * UNIT, 1.0, 0.010), jaw_ring(6.9 * UNIT, 1.012) - (0, 0.001, 0)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH[1])) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(0.05), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in ((0, 1), (1, 2)):
        jaw.add([chin.rings[i][0] * (side, 1, 1) - (0, 0.003, 0) for i, side in ((a, 1), (b, 1), (b, -1), (a, -1))], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 3)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in (0, 1, 2, 3)], mirrored=side < 0)
    jaw.add([chin.rings[0][j] * (side, 1, 1) for j, side in ((0, 1), (3, 1), (0, -1))], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 3, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins on the midline.
    faces = [place(face) for face in CAUDAL_FACES]
    every = np.concatenate(faces)
    start = np.array(LAYOUT["caudal"]) - np.floor([every[:, 0].min() * DENSITY, -every[:, 1].max() * DENSITY])
    for face in faces:
        caudal.add([(0, y, z(d)) for d, y in face], [start + (d * DENSITY, -y * DENSITY) for d, y in face], outward=(-1, 0, 0), island="caudal", attrs=[tuple(p) for p in face])
    parts = {"dorsal_1": Fin(DORSAL_1, [0, 2, 5], pad=0.012, embed=0.060), "dorsal_2": Fin(DORSAL_2, [0, 1, 3, 9], pad=0.012, embed=0.030),
             "anal": Fin(ANAL, [0, 1, 3, 9], pad=0.012, embed=0.030), "pectoral": pectoral_fin(), "pelvic": pelvic_fin()}
    for part, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        fin, (x, y) = parts[part], LAYOUT[part]
        fin.add_to(model.mesh(bone), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, (x + fin.low[0] * DENSITY % 1, y + 1 - fin.high[1] * DENSITY % 1), part, outward=(-1, 0, 0))
    for side in (1, -1):
        name = "right" if side > 0 else "left"
        for part, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
            parts[part].add_to(model.mesh(f"{part}_{name}"), origin, along, across, DENSITY, LAYOUT[part], part, outward=(1, 0.2, 0), mirror=side < 0, mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, without=("jaw",), tolerance=0.016)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns
    a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 1, 2), (CORNER_RING + 1, 3), (CORNER_RING, 3))]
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

    foot, dome = circle(EYE_FOOT, -0.006), circle(EYE_TOP, 0.018)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    reach = 0.94 * EYE["radius"]
    return [(spot + a * back + b * up + 0.014 * normal, eye_corner + EYE_DENSITY * np.array([a, -b]))
            for a, b in ((reach, reach), (-reach, reach), (-reach, -reach), (reach, -reach))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the red is painted brighter than
# it looks on a living fish; in that light it comes out as rich as it should.

GIRTH = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.88, 1.00]
# Ground colour from the back to the belly, and that of the free edges of the scales.
SKIN = [(146, 70, 50), (160, 70, 48), (204, 74, 48), (250, 86, 48), (255, 90, 46), (255, 92, 48), (255, 102, 58), (255, 126, 82)]
RIM = [(192, 116, 84), (204, 116, 84), (234, 118, 82), (255, 122, 80), (255, 130, 80), (255, 140, 90), (255, 148, 102), (255, 162, 118)]
HEAD = [(148, 68, 48), (162, 70, 48), (202, 76, 50), (246, 88, 54), (255, 94, 52), (255, 98, 54), (255, 106, 62), (255, 128, 86)]
DARK = (88, 34, 34)

ROW_WIDTH = ([0.45, 0.75, 1.02, 1.28], [0.046, 0.046, 0.036, 0.031])
SCALE_LENGTH = ([0.0, 0.80, 1.28], [0.0375, 0.0375, 0.0305])
_AT = np.linspace(0, 1.6, 801)
_COLUMNS = np.concatenate([[0], np.cumsum(0.002 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h):
    """Row and column of the scale at a place, and where on it the place lies: from its middle, -1..1
    across the row, and 0..1 from its front to its free rear edge."""
    row = (AXIS + 0.02 - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    across = (row - number) * 2
    along = np.interp(d, _AT, _COLUMNS) + 0.5 * (number % 2) + 0.30 * across ** 2      # rounded edges
    return number, np.floor(along), across, along - np.floor(along)


def stroke(colour, tone, u, v, line, half, strength):
    """A line whose edges are blended over a texel; `half` may change along it."""
    distance, along = paintkit.polyline_distance(u, v, line)
    wide = np.interp(along, np.linspace(0, 1, len(half)), half)
    return mix(colour, tone, strength * step(wide + 0.22, wide - 0.22, distance))


def blotch(u, v, at, size):
    """1 in the middle of a soft spot, 0 outside."""
    return step(1.0, 0.35, np.hypot((u - at[0]) / size[0], (v - at[1]) / size[1]))


def specks(d, h, seed, share):
    """Single dark pigment cells, each one texel."""
    i, j = np.round(d * DENSITY), np.round(h * DENSITY)
    return paintkit.cell_random(i, j, seed) < share


def paint_skin(attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + LENGTH / 2
    u, v = d / UNIT, (y - AXIS) / UNIT
    number, column, across, cx = scales(d, h)
    chance = paintkit.cell_random(column, number + 40, 5)

    colour = ramp(t, GIRTH, SKIN)
    # the brown of the back spreads over the whole stalk of the tail
    colour = mix(colour, (214, 76, 52), 0.55 * step(52, 76, u))
    # each scale: deep at its hidden front, glowing towards the middle, a pale free edge
    colour *= (1 + 0.10 * np.interp(cx, [0, 0.15, 0.6, 1], [-1.0, -0.6, 0.6, 0.4]) + 0.05 * (chance - 0.5))[..., None]
    edge = step(0.66, 0.80, cx) * step(1.02, 0.85, np.abs(across))
    strength = np.interp(u, [22, 30, 55, 76, 80], [0.25, 0.62, 0.55, 0.35, 0.10]) * step(1.0, 0.90, t) * step(0.0, 0.03, t)
    colour = mix(colour, ramp(t, GIRTH, RIM), strength * edge)
    # behind the pectoral fin the silver below the skin shines through in upright bars, one to a column of scales
    bars = np.interp(d, _AT, _COLUMNS) + 0.10 * np.sin(h * 30)
    shine = step(0.36, 0.20, np.abs(bars - np.floor(bars) - 0.5)) * step(0.42, 0.52, t) * step(0.86, 0.74, t) * step(31, 35, u) * step(55, 47, u)
    colour = mix(colour, (255, 164, 120), 0.40 * shine)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.18, 0.32, 0.50, 0.70, 0.84, 1.0], [0.88, 0.94, 1.00, 1.05, 1.04, 0.98, 0.96, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 11, t * 6, 1) - 0.5))[..., None]
    colour *= (1 - 0.14 * specks(d, h, 3, 0.06) * step(0.60, 0.30, t))[..., None]
    lateral = np.interp(u, [25, 33, 43, 53.5, 64, 78], [9.4, 10.6, 9.5, 6.0, 2.6, 1.2])
    colour *= (1 - 0.20 * (np.abs(v - lateral) < 0.20) * (u > 26) * (u < 78))[..., None]
    # one to three dark spots at the root of the tail, here two that have run together and a small one
    spot = np.maximum.reduce([blotch(u, v, (75.2, 1.7), (2.1, 1.8)), blotch(u, v, (76.9, 0.7), (1.6, 1.3)), 0.80 * blotch(u, v, (76.3, 3.9), (0.95, 0.90))])
    colour = mix(colour, (72, 28, 30), 0.86 * spot)
    # into the fin: dusky where the scales end
    colour = mix(colour, (206, 80, 56), 0.55 * step(77, 80.5, u))
    # and in uneven tongues
    colour = np.where((u > 81.2 - 2.4 * paintkit.cell_random(np.round(h * DENSITY / 2), 0, 31))[..., None], (206, 80, 56), colour)
    # shadows: along the fins and behind the gill cover
    colour *= (1 - 0.08 * (t < 0.03) * ((u > 29) & (u < 40) | (u > 44.5) & (u < 56)))[..., None]
    colour *= (1 - 0.22 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5))[..., None]
    root = np.hypot((u - 30.2) / 2.2, (v + 4.6) / 2.9)
    colour = mix(colour, (255, 122, 78), 0.55 * step(1.15, 0.80, root))
    head = paint_head(y, d, k, ring, t, h)
    nape = step(17, 25, u) * step(0.40, 0.16, t)
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(y, d, k, ring, t, h):
    head = ramp(t, GIRTH, HEAD)
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.86, 1.0], [0.90, 0.96, 1.02, 1.03, 1.00, 0.96, 1.0])[..., None]
    head *= (1 + 0.08 * (noise(d * 26, h * 24, 2) - 0.5))[..., None]
    u, v = d / UNIT, (y - AXIS) / UNIT
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place
    head *= (1 - 0.20 * specks(d, h, 9, 0.11) * step(0.72, 0.40, t))[..., None]

    # cheek and gill cover: relief from soft light and shade along the edge of the preopercle
    edge = [(19.4, 4.5), (20.2, 1.0), (20.2, -4.0), (19.2, -7.6), (16.0, -10.0), (12.0, -10.4)]
    line, _ = paintkit.polyline_distance(u, v, edge)
    behind = u > np.interp(v, [-10.0, -7.6, -4.0, 1.0, 4.5], [16.0, 19.2, 20.2, 20.2, 19.4])
    head *= (1 - sides * (v < 5) * (0.15 * ~behind * step(1.7, 0.2, line) - 0.07 * behind * step(1.6, 0.4, line)))[..., None]
    # gold and silver shine on the cheek below the eye and on the gill cover
    head = mix(head, (255, 158, 112), 0.36 * sides * blotch(u, v, (15.0, -6.4), (4.2, 2.4)))
    head = mix(head, (255, 150, 108), 0.34 * sides * blotch(u, v, (23.4, -3.0), (2.6, 4.6)))

    # The dark streak from the tip of the snout to the eye, and behind it as a smudge.
    grain = 0.75 + 0.5 * (noise(d * 70, h * 70, 4) - 0.25)
    head = stroke(head, DARK, u, v, [(0.6, -0.9), (3.4, -0.3), (7.0, 0.5)], [0.55, 1.05, 1.35], 0.72)
    head = mix(head, DARK, np.clip(0.80 * grain * blotch(u, v, (17.4, 0.9), (2.7, 2.3)), 0, 0.8))
    head = mix(head, (150, 50, 40), np.clip(0.50 * grain * blotch(u, v, (21.6, 0.6), (3.6, 2.2)), 0, 0.5))
    # socket of the eye
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.18 * step(1.32, 1.08, around))[..., None]

    # edge of the gill cover
    head = mix(head, (188, 58, 40), 0.50 * (ring > GILL_RING - 0.075) * (k > 1.6) * (k < 5.2))

    # The large mouth: pale lips, and the bone of the upper jaw that widens to below the eye.
    cleft = mouth(d)
    front = (y > cleft - 0.008) & (d < MOUTH[1] + 0.004)
    lip = front & (y < cleft + 0.0165)
    head = mix(head, (255, 146, 110), 0.80 * lip)
    head = mix(head, (176, 58, 46), 0.55 * (front & ~lip & (y < cleft + 0.0225)))
    head = stroke(head, (176, 58, 44), u, v, [(6.2, -4.7), (9.0, -6.1), (11.8, -7.9)], [0.16, 0.16, 0.12], 0.45)
    head = stroke(head, (255, 158, 112), u, v, [(6.4, -5.4), (9.0, -6.8), (11.6, -8.6)], [0.30, 0.55, 0.70], 0.55)
    head = stroke(head, (140, 42, 38), u, v, [(6.4, -6.1), (8.8, -7.7), (11.4, -9.5)], [0.24, 0.22, 0.14], 0.72)
    head = mix(head, (112, 32, 34), 0.80 * front * (y < cleft + 0.0045))
    head = mix(head, (96, 38, 34), 0.70 * (np.hypot(u - 4.4, v - 1.5) < 0.48))      # nostril
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [0.0, 0.35, 0.8, 1.0, 2.0, 3.0], [(255, 160, 132), (255, 146, 112), (255, 108, 66), (255, 104, 60), (255, 116, 70), (255, 136, 92)])
    colour = mix(colour, (196, 66, 48), 0.40 * (np.abs(k - 0.70) < 0.16) * step(0.012, 0.03, d))      # fold under the lower lip
    colour *= (1 + 0.07 * (noise(d * 34, k * 5, 6) - 0.5))[..., None]
    colour = np.where((ring < 0.25)[..., None], mix(colour, (214, 96, 72), 0.55), colour)      # the foremost facet catches the most light
    return mix(colour, (140, 44, 42), 0.40 * (k < 0.10) * (ring > 0.25))


def paint_eye(attrs):
    """Nearly black, the pupil hardly darker than the iris, with a thin bright ring round it. Two white
    lines cross the iris, one above and one below the pupil: the mark by which divers know the fish."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(62, 42, 58), (44, 32, 52), (52, 40, 48)])
    colour = np.where((radius > 0.86)[..., None], ramp(b, [-1.0, 0.0, 1.0], [(172, 78, 56), (128, 62, 48), (150, 108, 62)]), colour)      # bronze rim
    colour = np.where((radius > 1.0)[..., None], ramp(b, [-1.1, 0.0, 1.1], [(214, 84, 54), (186, 70, 48), (160, 78, 50)]), colour)
    colour = np.where((radius < 0.475)[..., None], (118, 120, 146), colour)
    colour = np.where((radius < 0.42)[..., None], (10, 10, 18), colour)
    for sign in (1, -1):
        line = sign * (0.615 - 0.16 * a ** 2)       # they bend a little towards each other at the ends
        half = np.interp(np.abs(a), [0, 0.5, 0.66, 0.74], [0.080, 0.080, 0.060, 0.0])
        colour = np.where(((np.abs(b - line) < half) & (radius < 0.92))[..., None], (250, 250, 255), colour)
    return colour


THIN = 0.0028   # half a ray, a little more than half a texel


def paint_fin(m, spines, base, middle, edge, ray_tone, seed, ray_strength=0.6, hollow=0.05):
    """Pale between red rays, so that the fin looks thin, and redder towards its edge."""
    colour = ramp(m.along, [0.0, 0.30, 0.65, 1.0], [base, middle, middle, edge])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.55) & (m.cell >= spines)
    lines = ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.4 / DENSITY, m.gap)
    colour = mix(colour, ray_tone, ray_strength * lines)
    return colour, m.inside & (m.along <= 1 - hollow * np.sin(np.pi * np.clip(m.across, 0, 1)))


BASE, PALE, RED, RAY, TIP = (236, 88, 58), (250, 142, 114), (238, 80, 50), (200, 54, 40), (92, 36, 38)


def paint_dorsal_1(m, p, q):
    colour, _ = paint_fin(m, 6, BASE, PALE, RED, RAY, 21)
    colour = mix(colour, (222, 82, 54), 0.70 * step(1.0, 0.4, m.cell + m.across))      # the front edge
    colour = mix(colour, (138, 52, 46), 0.55 * step(20.4, 22.4, (q - AXIS) / UNIT))
    return colour, m.inside & ((m.along <= 1 - 0.20 * np.clip(m.across, 0, 1) ** 0.8) | (m.ray < THIN * 1.4) & (m.along <= 1.0))


def paint_dorsal_2(m, p, q):
    colour, alpha = paint_fin(m, 1, BASE, PALE, RED, RAY, 22)
    u, v = p / UNIT, (q - AXIS) / UNIT
    colour = mix(colour, (222, 82, 54), 0.70 * step(1.0, 0.3, m.cell + m.across))
    colour = mix(colour, TIP, 0.88 * step(22.4, 26.2, v + 0.18 * (u - 54)))
    return colour, alpha


def paint_anal(m, p, q):
    colour, alpha = paint_fin(m, 2, BASE, PALE, RED, RAY, 23)
    colour = mix(colour, (226, 82, 54), 0.70 * step(2.0, 1.2, m.cell + m.across))
    colour = mix(colour, TIP, 0.55 * step(-20.4, -23.0, (q - AXIS) / UNIT))
    return colour, alpha


def paint_pectoral(m, p, q):
    """Clear in life: here close to the tone of the flank behind it, so that it reads as a veil."""
    return paint_fin(m, 0, (246, 86, 52), (255, 114, 74), (255, 140, 102), (222, 68, 46), 24, 0.45)


def paint_pelvic(m, p, q):
    colour, alpha = paint_fin(m, 1, (214, 78, 52), (212, 116, 92), (204, 88, 64), (176, 52, 40), 25)
    return mix(colour, (226, 160, 140), 0.65 * step(0.45, 0.20, m.cell + m.across)), alpha      # pale spine in front


def paint_caudal(d, y):
    """Slightly forked. The rays spread from the stalk; the ends of the lobes are dark."""
    u, v = d / UNIT, (y - AXIS) / UNIT
    upper, lower = (np.interp(u, *np.transpose(line)) for line in (CAUDAL_TOP, CAUDAL_BOTTOM))
    share = np.clip((v - lower) / np.maximum(upper - lower, 1e-6), 0, 1)      # 0 at the lower edge, 1 at the upper
    end = np.array(CAUDAL_END)[::-1]
    limit = np.interp(v, end[:, 1], end[:, 0])
    alpha = (v <= upper) & (v >= lower) & (u <= limit)
    along = np.clip((u - 79) / (limit - 79), 0, 1)
    colour = ramp(along, [0.0, 0.25, 0.65, 1.0], [(206, 80, 56), (236, 104, 76), (248, 130, 102), (240, 104, 74)])
    count = np.where(along < 0.45, 14, 28)
    gap = (upper - lower) * UNIT / count
    ray = (np.abs(share * count - np.round(share * count)) * gap < THIN) * step(0.008, 0.013, gap)
    colour = mix(colour, RAY, 0.52 * ray)
    colour *= (1 + 0.08 * (noise(u * 0.4, share * 9, 13) - 0.5))[..., None]
    rim = np.minimum(upper - v, v - lower)
    colour = mix(colour, (190, 58, 44), 0.75 * step(1.3, 0.6, rim) * step(78, 84, u))      # strong outer rays
    colour = mix(colour, TIP, 0.90 * np.maximum(step(94.6, 98.6, u + 0.45 * (v - 9.0)) * (v > 3), step(92.8, 97.0, u - 0.45 * (v + 11.0)) * (v < -4)))
    return colour, alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (190, 78, 74)), ("gills", (150, 44, 34))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    # what the square eye of the far version shows beside the round one
    x, y = LAYOUT["eye"]
    box = np.zeros_like(alpha)
    box[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    colour[box & ~alpha], alpha[box & ~alpha] = ramp(0.40, GIRTH, HEAD), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "anal": paint_anal, "pectoral": paint_pectoral, "pelvic": paint_pelvic, "caudal": paint_caudal}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(p, q) if name == "caudal" else painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, front, hind):
        """Lays the fins of the midline back by these angles; their bases sink into the body."""
        clip.hold("dorsal_fin_1", "rotation", (-front, 0, 0)).hold("dorsal_fin_2", "rotation", (-hind, 0, 0)).hold("anal_fin", "rotation", (hind, 0, 0))

    # Hanging in front of its cave: the pectoral fins scull in turn, the body sways a little and
    # sinks and rises, and the raised fins are never quite still.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.6, 50), ("tail", 3.2, 105), ("caudal_fin", 6.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-16 + 19 * sine(phase, 5, l)), s * 12 * sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 + 4 * sine(phase, 1, l + 40), s * 3 * sine(phase, 1, l), s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 4 * sine(phase, 1, 200), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1, 240), 3.0 * sine(phase, 2, 130), 0))
    idle.rotate("anal_fin", lambda phase: (2 - 2 * sine(phase, 1, 280), 3.0 * sine(phase, 2, 150), 0))
    idle.track("root", "position", lambda phase: (0, 0.016 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # An unhurried cruise: two beats a second, mostly from the long stalk of the tail.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.0, 50), ("tail", 9.5, 105), ("caudal_fin", 15.0, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 10 * sine(phase, 2, l)), s * 6 * sine(phase, 2, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (13, 2.5 * sine(phase, 2, 60), s * 2))
    fold(swim, 9, 8)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid down.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.5, 50), ("tail", 14.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (27, sign * 8, 0))
    fold(dart, 27, 40)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.136 - AXIS - 0.02 + 0.09 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (15 + 5 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (18, 0, 0))
    fold(flop, 18, 22)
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
        every = np.concatenate([face.points for face in fish.faces()])
        print("space", every.min(axis=0).round(3), every.max(axis=0).round(3))
    check_layout(fish)
