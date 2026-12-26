"""Firemouth cichlid (Thorichthys meeki) of southern Mexico, Belize and Guatemala: model, texture and animations.

    python tools/species/firemouth_cichlid.py            writes the three asset files
    python tools/species/firemouth_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the lower lip to the
tip of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip lies at
SNOUT. Proportions are measured from photographs from the side: the body is 35 % of the length deep, the
scales end at 78 %, the forehead rises in a straight line to the nape, and the mouth lies below the middle
of the tail.

Colours are those of a grown fish in condition, as it shows them under water: pearly grey, with a fire red
throat and belly, the black blotch on the lower edge of the gill cover and turquoise dots on the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "firemouth_cichlid"
WIDTH, HEIGHT = 256, 256
LENGTH = 2.24
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.6           # texels per percent
EYE_DENSITY = 3.4
SNOUT = 20.8            # height of the snout, which puts the tips of the anal fin at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -1.6, 1.3),
    (1.0, 2.4, -2.4, 1.8),
    (2.6, 3.6, -3.3, 2.4),
    (5.0, 5.3, -4.4, 3.1),
    (8.4, 8.2, -5.9, 3.9),
    (12.7, 11.9, -8.2, 4.8),
    (16.3, 15.0, -9.8, 5.5),
    (19.8, 18.0, -10.9, 6.1),
    (25.3, 20.8, -12.0, 6.8),
    (30.8, 21.8, -12.9, 7.0),
    (36.7, 21.9, -13.3, 6.9),
    (42.3, 21.2, -13.1, 6.5),
    (48.0, 19.8, -12.7, 5.9),
    (53.6, 17.9, -11.7, 5.2),
    (59.3, 15.5, -10.1, 4.4),
    (64.9, 12.5, -7.9, 3.5),
    (67.8, 10.6, -6.2, 3.0),
    (71.5, 8.4, -4.4, 2.4),
    (75.5, 7.5, -3.7, 2.0),
    (78.4, 7.4, -3.7, 1.7),
    (83.0, 7.7, -4.0, 0.0),
])
MOUTH_CORNER = 5.0
JOINTS = (46.5, 67.0, 78.4)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.85               # height of the middle of the tail: above the mouth
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side: a narrow back, a sloping
# upper flank, a nearly upright middle, and a lower flank that turns under to the belly.
BODY_SHAPE = [(0.40, 0.030), (0.76, 0.155), (0.96, 0.360), (1.00, 0.600), (0.71, 0.910)]
REAR_SHAPE = [(0.42, 0.036), (0.77, 0.165), (0.97, 0.370), (1.00, 0.595), (0.71, 0.900)]
TAIL_SHAPE = [(0.50, 0.055), (0.82, 0.190), (0.98, 0.390), (1.00, 0.600), (0.72, 0.860)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and before the corner of the mouth it is the lip
STEP = (0.0, 0.0, 0.0, 0.70, 0.95, 0.70, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
    return SNOUT + 0.3 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


FOREHEAD_AT, CHEEK_AT = 11.5, 20.6
GILLS = [22.0, 23.6, 25.6, 27.6, 28.6, 23.8, 18.6]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.76, 0.11), (0.95, 0.36), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    # The head is a wedge: narrow over the eyes and broadest low down, at the gill covers.
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 20.2, 18.2, 15.2], [(0.36, 0.024), (0.66, 0.095), (0.93, 0.44), (1.0, 0.66), (0.76, 0.915)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section([FOREHEAD_AT] * 5 + [11.0, 10.0], [(0.38, 0.022), (0.7, 0.10), (0.95, 0.5), (1.0, 0.66), (0.76, 0.91)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.38, 0.028), (0.73, 0.140), (0.96, 0.375), (1.03, 0.610), (0.75, 0.910)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(83.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.4, -1.2, 0.0, 0.4, 0.2, -1.0, -2.4)
    end[:, 0] = (0, 0.26, 0.30, 0.32, 0.32, 0.26, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.7, [(0.44, 0.08), (0.78, 0.30), (0.96, 0.66)])
    tip[:4, 2] += (0.5, 0.35, 0.15, 0.0)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.6, [(0.42, 0.05), (0.78, 0.22), (0.96, 0.60)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section([28.4, 29.6, 31.2, 32.6, 33.2, 31.4, 29.6], BODY_SHAPE),
        section(38.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.0, REAR_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(72.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 12, 14
EYE = dict(d=16.0, y=SNOUT + 9.9, radius=3.35)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "eye": (224, 3), "jaw": (222, 36), "mouth": (222, 56), "gills": (232, 56),
          "dorsal_1": (1, 116), "dorsal_2": (70, 116), "caudal": (193, 116), "anal": (1, 192), "pectoral": (126, 192), "pelvic": (192, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 9            # rays of the dorsal fin
SPLIT = 9                       # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
DORSAL_AT = 25.3                # where the dorsal fin begins
DORSAL_STEP = (JOINTS[0] - DORSAL_AT) / SPLIT


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines that rise quickly to an even height and sink again, then soft rays that run out into a long point over the tail."""
    spines = spread([(27.4, 25.2), (30.4, 28.2), (34.5, 30.3), (39.0, 31.4), (44.5, 31.3), (50.0, 29.9), (55.5, 27.6), (60.5, 25.3), (65.0, 23.6)], SPINES)
    soft = [(69.0, 22.7), (73.5, 22.1), (79.0, 21.9), (88.5, 21.0), (82.0, 18.6), (78.6, 16.4), (76.0, 14.4), (74.0, 12.6), (72.4, 11.0)]
    bases = np.concatenate([DORSAL_AT + DORSAL_STEP * np.arange(SPINES), np.linspace(61.6, 68.4, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL_SPINES = 9


def anal_rays():
    """Nine spines, more than most cichlids have, and eight soft rays drawn out like those above."""
    spines = spread([(47.4, -16.8), (50.6, -19.2), (54.6, -20.4), (59.4, -20.3), (64.4, -19.2), (69.0, -17.9)], ANAL_SPINES)
    soft = [(73.0, -17.1), (78.0, -16.7), (88.0, -16.4), (82.0, -13.2), (79.0, -10.8), (76.8, -8.6), (75.0, -6.8), (73.6, -5.4)]
    bases = np.concatenate([np.linspace(45.0, 61.2, ANAL_SPINES), np.linspace(62.4, 70.2, len(soft))])
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


def caudal_rays():
    """Its hind edge is a little hollow, and the ray next to each corner is drawn out."""
    upper = [(89.5, 8.9), (100.0, 9.3), (97.6, 7.7), (96.5, 6.3), (95.9, 4.8), (95.5, 3.2), (95.3, 1.6)]
    lower = [(d - (0.8 if d == 100.0 else 0.0), -1.06 * h) for d, h in upper]
    tips = [*upper, (95.2, 0.0), *lower[::-1]]
    return [((JOINTS[2], AXIS + 5.2 * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, len(tips)), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Long, reaching back over the anal fin."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.45, 1], [8.0, 11.8, 18.0, 22.0, 18.0]), np.radians(15 * t - 2)
        base = np.array([0.0, 1.9 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out into a thread."""
    tips = [(12.6, 2.9), (21.5, 2.2), (15.6, 0.0), (12.4, -1.9), (9.6, -3.2), (7.0, -3.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.3)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    peak = SPINES + 3 - SHARED      # the ray that forms the point
    anal = anal_rays()
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPLIT], pad=0.5, embed=2.2),
        "dorsal_2": Fin(second, [0, 5, SPINES - SHARED, peak, peak + 1, len(second) - 1], pad=0.5, embed=2.2),
        "anal": Fin(anal, [0, 2, 5, 9, ANAL_SPINES + 2, ANAL_SPINES + 3, len(anal) - 1], pad=0.5, embed=2.0),
        "caudal": Fin(caudal_rays(), [0, 1, 3, 7, 11, 13, 14], pad=0.5, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 9], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.7, SNOUT - 3.0, z(31.0)])
PECTORAL_ALONG = unit([0.34, -0.17, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 11.3, z(30.6)])
PELVIC_ALONG = unit([0.13, -0.23, 0.96])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.91, 0]), PELVIC_ALONG))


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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_AT)), z(DORSAL_AT)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(48)), z(48)))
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
        for js in ((0, 1, 2, 3), (0, 3, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[WIDEST], tip[WIDEST] * flip, lip[WIDEST] * flip, lip[WIDEST]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[WIDEST], lip[WIDEST] * flip, hinge[WIDEST] * flip, hinge[WIDEST]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[WIDEST], hinge[WIDEST] * flip, hinge[WIDEST + 1] * flip, hinge[WIDEST + 1]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.6 * ring[:, 0].max()      # a gentle slope, so that it takes the light as the flank does
        inner = (ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (reach * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (reach * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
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

    foot, dome = circle(EYE_RIM, -0.45), circle(0.74, 0.95)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.6, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the pearly grey is painted lighter than it
# looks in the end.

SKIN = ([0.00, 0.07, 0.18, 0.32, 0.48, 0.62, 0.76, 0.90, 1.00],
        [(116, 116, 108), (128, 128, 120), (152, 154, 148), (178, 182, 180), (194, 199, 202), (202, 204, 206), (212, 204, 200), (226, 200, 188), (232, 196, 180)])
SHADE = (96, 98, 108)           # the grey in a crease
LIGHT = (232, 238, 240)         # and where bone or scale catch the light
RED = ([-13, -9, -5, 0, 6], [(255, 88, 40), (255, 88, 38), (255, 94, 42), (252, 108, 56), (244, 122, 78)])
DEEP_RED = (204, 50, 28)
BLACK = (22, 22, 30)
TURQUOISE = (98, 222, 214)
GOLD = (222, 196, 98)

# The upper edge of the red, from the corner of the mouth over cheek and gill cover and down along the belly.
RED_EDGE = ([2, 5, 9, 14, 19, 22, 25, 29, 33, 39, 46, 53, 60, 66], [-1.6, -1.9, -3.4, -3.9, -2.8, -1.2, -0.8, -1.4, -3.2, -5.4, -7.6, -9.4, -10.2, -9.0])
GILL_SPOT = dict(d=24.6, y=-3.7, long=2.9, high=3.35)
FLANK_SPOT = dict(d=49.2, y=5.2, long=2.6, high=3.3)

ROW_ZERO = SNOUT + 2.4          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 48, 78], [2.55, 2.45, 1.75])
COLUMN = 2.05                   # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    trunk = ~head
    colour = ramp(t, *SKIN)
    # Large, soft clouds, and the bluish sheen of the hind flank.
    colour *= (1 + 0.06 * (noise(d * 0.16, t * 6, 1) - 0.5))[..., None]
    colour = mix(colour, (164, 190, 206), 0.38 * step(34, 52, d) * step(0.22, 0.36, t) * step(0.86, 0.66, t))
    # Faint dark bars on the back and the upper flank.
    bars = np.zeros(d.shape)
    for middle, wide in ((31.0, 1.7), (39.6, 1.9), (49.2, 2.2), (58.4, 1.8), (66.4, 1.5), (73.4, 1.3)):
        bars = np.maximum(bars, step(wide + 1.6, wide - 0.6, np.abs(d - middle - 0.10 * (y - 6))))
    colour = mix(colour, (82, 86, 98), 0.42 * bars * trunk * step(0.80, 0.50, t))
    # Scales: each a little deeper along its free, rounded edge, and some with a glint in the middle.
    number, column, across, cx = scale_place(d, h)
    scaled = trunk * step(0.05, 0.12, t) * step(0.96, 0.86, t) * step(82.5, 81, d)
    bow = cx + 0.42 * across ** 2
    rim = (bow > 0.72) & (bow < 1.12)
    colour = mix(colour, SHADE, 0.27 * rim * scaled)
    colour = mix(colour, LIGHT, 0.17 * ((bow > 0.30) & (bow < 0.66)) * scaled * step(0.16, 0.30, t))
    # The red: whole on throat and belly, and above it still on the edges of the scales, thinning out upwards.
    above = y - np.interp(d, *RED_EDGE) + 1.1 * (noise(d * 0.45, y * 0.45, 7) - 0.5)
    fire = ramp(y, *RED)
    fade = step(66, 47, d)
    full = step(0.7, -0.7, above) * (0.35 + 0.65 * fade)
    colour = mix(colour, fire, 0.95 * full)
    colour = mix(colour, DEEP_RED, 0.24 * rim * scaled * full)
    strength = step(8.0, 0.5, above) * step(70, 58, d) * (paintkit.cell_random(column, number + 40, 9) < 0.92 - 0.075 * np.maximum(above, 0))
    colour = mix(colour, (238, 92, 50), 0.66 * ((bow > 0.50) & (bow < 1.12)) * strength * scaled * (above > 0))
    glint = (np.abs(across) < 0.5) & (np.abs(cx - 0.34) < 0.24)
    chosen = paintkit.cell_random(column, number + 40, 5) > 0.80
    colour = mix(colour, (134, 222, 226), 0.55 * glint * chosen * scaled * step(0.14, 0.24, t) * (above > 0.5))
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.92, 0.95, 0.99, 1.03, 1.01, 0.96, 0.93, 0.95])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, (104, 62, 58), 0.50 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.16) & (k > 2.4) & (k < 5.6)))
    colour = mix(colour, (70, 70, 72), 0.40 * step(0.040, 0.012, t) * (d > 25) * (d < 69))
    colour = mix(colour, DEEP_RED, 0.30 * step(0.960, 0.988, t) * (d > 45) * (d < 71))
    # The dark line from the eye to the blotch in the middle of the flank, broken by the gill cover and
    # by paler scales, goes on faintly to the small spot on the root of the tail.
    line, way = polyline_distance(d, y, [(20.6, 8.6), (26.0, 7.6), (32.0, 6.9), (44.6, 5.4)])
    colour = mix(colour, (44, 44, 56), 0.74 * step(1.75, 0.85, line + 0.5 * rim * trunk) * (0.75 + 0.25 * (cx < 0.7)))
    after, _ = polyline_distance(d, y, [(53.0, 4.6), (74.5, 2.4)])
    colour = mix(colour, (62, 64, 78), 0.34 * step(1.5, 0.7, after) * trunk * (bow < 0.8))
    spot = np.hypot((d - FLANK_SPOT["d"]) / FLANK_SPOT["long"], (y - FLANK_SPOT["y"]) / FLANK_SPOT["high"]) + 0.10 * (rim - 0.5)
    colour = mix(colour, TURQUOISE, 0.72 * (spot > 0.90) * (spot < 1.24) * (np.abs(cx - 0.45) < 0.34) * (np.abs(across) < 0.62) * (d < 50))
    colour = mix(colour, BLACK, 0.94 * step(1.06, 0.92, spot))
    root = np.hypot(d - 77.0, (y - 2.5) * 0.85)
    colour = mix(colour, (36, 36, 46), 0.82 * step(1.65, 1.15, root))
    # The skin of the tail stalk goes over into the fin.
    colour = mix(colour, (156, 150, 156), 0.75 * step(79.5, 82.5, d))
    return paint_face(colour, d, y, k, ring, t)


def paint_face(colour, d, y, k, ring, t):
    """Lips, cheek, the edges of the gill cover with its blotch, the nostril and the shining dots."""
    head, sides = ring <= GILL_RING, step(0.97, 0.84, t)
    # Cheek and gill cover, with relief from soft light and shade on either side of the bone between them.
    edge = [(20.4, 6.4), (21.4, 3.0), (21.2, -1.0), (19.6, -4.4), (16.2, -6.6), (12.0, -6.4)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-6.6, -4.4, -1.0, 3.0, 6.4], [16.2, 19.6, 21.2, 21.4, 20.4])
    colour = mix(colour, (112, 44, 40), 0.44 * head * sides * step(0.62, 0.22, line) * step(11.0, 15.0, d))
    colour = mix(colour, (252, 216, 200), 0.26 * head * sides * behind * step(0.45, 0.7, line) * step(1.7, 0.9, line))
    colour = mix(colour, LIGHT, 0.34 * head * sides * step(4.2, 1.0, np.hypot(d - 12.8, (y - 1.2) * 1.2)))
    # The blotch on the lower edge of the gill cover: black, with a shining rim above and in front.
    s = GILL_SPOT
    spot = np.hypot((d - s["d"]) / s["long"], (y - s["y"]) / s["high"])
    glow = mix(np.broadcast_to(np.array(TURQUOISE, float), colour.shape), GOLD, step(0.6, -0.8, (y - s["y"]) / s["high"]))
    colour = mix(colour, glow, 0.95 * head * (spot < 1.30) * (spot >= 0.92))
    colour = mix(colour, BLACK, 0.97 * head * (spot < 0.92))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, [1, 2, 3, 4, 5, 6], [23.6, 25.6, 27.6, 28.6, 23.8, 18.6]) - d
    seam = head & (rim < 1.15) & (rim > 0.4) & (k > 2.5) & (k < 5.8) & (spot > 1.30)
    colour = mix(colour, np.where((y > -1)[..., None], (226, 214, 208), (255, 138, 92)), 0.55 * seam)
    colour = mix(colour, (92, 36, 34), 0.70 * (head & (rim <= 0.4) & (k > 2.3) & (k < 5.8)))
    # Throat: the fold between the gill membranes.
    fold, _ = polyline_distance(d, y, [(20.0, -9.0), (15.5, -8.0), (10.0, -5.6)])
    colour = mix(colour, DEEP_RED, 0.55 * head * sides * step(0.6, 0.2, fold))
    # Lips: bluish grey, paler than the snout.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.6, 5.0], [1.5, 1.35, 0.8])
    upper = head & (y >= cleft - 0.25) & (d < 5.4)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (186, 194, 214), 0.75 * lip)
    colour = mix(colour, SHADE, 0.50 * (upper & ~lip & (y < cleft + height + 0.45)))
    colour = mix(colour, (70, 40, 46), 0.80 * (head & (np.abs(y - cleft) < 0.28) & (d < 5.6)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (98, 98, 92), 0.50 * head * step(1.50, 1.15, socket))
    # Shining dots in a row under the eye and on the cheek.
    for at, high in ((9.6, 3.6), (12.4, 4.4), (15.2, 4.7), (18.0, 5.2), (11.2, 1.4), (15.6, 1.6), (24.2, 3.6)):
        colour = mix(colour, (120, 214, 232), 0.70 * head * (np.maximum(np.abs(d - at), np.abs(y - high)) < 0.38))
    return mix(colour, (62, 60, 66), 0.75 * (head & (np.hypot(d - 9.0, y - 6.9) < 0.42)))


def paint_jaw(mask, attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.55, 0.80, 1.1, 2.0], [(186, 194, 214), (188, 190, 208), (236, 124, 92), (255, 96, 48), (255, 88, 38)])
    colour = mix(colour, (120, 60, 66), 0.50 * (np.abs(k - 0.68) < 0.12) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (70, 40, 46), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """Large black pupil in a turquoise ring, an olive golden iris round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    high = b / EYE["radius"]
    colour = ramp(high, [-0.9, 0.9], [(176, 164, 84), (104, 98, 58)])
    colour = np.where((radius > 1.0)[..., None], (78, 78, 72), colour)
    colour = np.where((radius < 0.70)[..., None], ramp(high, [-0.7, 0.7], [(160, 240, 226), (84, 200, 204)]), colour)
    colour = np.where((radius < 0.53)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.32)[..., None], (236, 242, 246), colour)


THIN = 0.24                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.7, 1.2, m.gap) * step(0.03, 0.15, m.along))


def dotted(colour, mask, p, q, rays, distance, strength, start=1.8, clear=1.5, tone=(140, 224, 230)):
    """Rows of turquoise dots on the membranes, alternating from one to the next. Each is a square of two by two
    whole texels, wherever its place falls between them."""
    texel, corner = 1 / DENSITY, np.argwhere(mask)[0]
    from_p, from_q = p[tuple(corner)], q[tuple(corner)]
    for cell, (a, b) in enumerate(zip(np.asarray(rays, float), np.asarray(rays, float)[1:])):
        base, tip = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        length = np.linalg.norm(tip - base)
        for way in np.arange(start + distance / 2 * (cell % 2), length - clear, distance):
            share = way / length
            if np.linalg.norm(b[0] + (b[1] - b[0]) * share - a[0] - (a[1] - a[0]) * share) < 1.25:
                continue
            at = base + (tip - base) * share
            u, v = (from_p + (np.floor((at[0] - from_p) / texel) + 0.5) * texel, from_q + (np.floor((at[1] - from_q) / texel) + 0.5) * texel)
            colour = mix(colour, tone, strength * (np.maximum(np.abs(p - u), np.abs(q - v)) < 0.6 * texel))
    return colour


def paint_dorsal(m, mask, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: rosy grey with turquoise dots
    and a red hem that is notched behind the tip of each spine; the last rays are amber."""
    rays = dorsal_rays()
    base = np.array([ray[0] for ray in rays])
    outline = np.array([ray[1] for ray in rays])
    edge, _ = polyline_distance(p, q, outline[:SPINES + 4])
    foot = q - top(p)
    colour = ramp(foot, [0.0, 1.5, 5.0, 10.0], [(112, 104, 102), (146, 132, 134), (172, 148, 152), (182, 150, 156)])
    colour = mix(colour, (206, 160, 84), 0.55 * step(SPINES + 3.4, SPINES + 5.5, m.cell + m.across) * step(0.25, 0.7, m.along))
    colour = lined(colour, m, (106, 92, 98), 0.50)
    colour = dotted(colour, mask, p, q, rays, 3.3, 0.72, clear=2.4)
    hem = np.interp(p, [26, 32, 70, 80, 88], [0.9, 1.6, 1.3, 0.9, 0.5])
    colour = np.where((edge < hem)[..., None], (226, 86, 54), colour)
    colour = np.where(((edge >= hem) & (edge < hem + 0.45) & (p < 78))[..., None], mix(colour, (104, 66, 70), 0.45), colour)
    limit = np.where(m.cell < SPINES - 1, 1 - 0.13 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < DORSAL_AT + 0.40 * (q - top(DORSAL_AT))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > DORSAL_AT + 0.2) & (p < base[-1, 0])
    colour = np.where((root & (m.cell < 0))[..., None], (112, 108, 102), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q):
    """Red at its foot, greyer outwards, with dots and a dark hem in front; amber on the last rays."""
    rays = anal_rays()
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays[:ANAL_SPINES + 3]])
    foot = bot(p) - q
    colour = ramp(foot, [0.0, 2.0, 5.0, 9.0], [(204, 92, 70), (194, 118, 104), (170, 136, 142), (150, 132, 146)])
    colour = mix(colour, (170, 140, 140), 0.6 * step(62, 70, p))
    colour = mix(colour, (212, 162, 80), 0.55 * step(ANAL_SPINES + 2.4, ANAL_SPINES + 4.5, m.cell + m.across) * step(0.25, 0.7, m.along))
    colour = lined(colour, m, (112, 74, 78), 0.50)
    colour = dotted(colour, mask, p, q, rays, 3.3, 0.66, start=2.6, clear=1.8)
    colour = np.where((edge < 0.85)[..., None], ramp(p, [46, 66, 86], [(48, 42, 58), (66, 54, 74), (122, 118, 160)]), colour)
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.12 * np.clip(m.across, 0, 1), 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q):
    """Rosy grey, with rows of turquoise dots; the outer edges are reddish and end in a point."""
    rays = caudal_rays()
    colour = ramp(p, [78, 83, 90, 100], [(150, 150, 154), (164, 156, 162), (180, 158, 164), (188, 160, 150)])
    colour = lined(colour, m, (112, 104, 114), 0.46)
    colour = dotted(colour, mask, p, q, rays[1:-1], 3.6, 0.70, start=4.6)
    for ends in (rays[:2], rays[:-3:-1]):
        border, _ = polyline_distance(p, q, [ends[0][0], ends[0][1], ends[1][1]])
        colour = mix(colour, (214, 92, 68), 0.90 * step(1.25, 0.75, border) * (p > 80))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q):
    """Clear in life: here close to the tone of the flank behind it, with darker rays."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(214, 112, 82), (206, 158, 144), (196, 184, 182), (204, 198, 200)])
    colour = lined(colour, m, (150, 118, 116), 0.55)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q):
    """Red brown behind a blackish leading edge with a blue gleam."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(204, 74, 42), (160, 76, 60), (122, 82, 84)])
    colour = lined(colour, m, (106, 56, 56), 0.55)
    (foot, spine), (_, tip) = pelvic_rays()[:2]
    front, _ = polyline_distance(p, q, [foot, spine, tip])
    colour = np.where((front < 0.62)[..., None], ramp(m.along, [0.0, 0.3, 1.0], [(96, 48, 50), (46, 44, 62), (74, 92, 130)]), colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (206, 128, 118)), ("gills", (112, 58, 54))):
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
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL_AT))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its ground: the long pectoral fins scull by turns, the tail only trails after.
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

    # Cruising close over the ground: two beats a second that swell and ebb, two lively ones and two weaker
    # ones, while the pectoral fins go on sculling.
    swim = animkit.Clip(2.0, 64)
    for bone, degrees, lag in (("body", -1.5, 0), ("rear", 4.6, 50), ("tail", 10.0, 105), ("caudal_fin", 15.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.78 + 0.30 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 17 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 2.0, 1.6)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 9, sign * 6))
    fold_dorsal(dart, 6.6, 5.4)
    dart.hold("anal_fin", "position", (0, 2.6 * UNIT, 0))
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
