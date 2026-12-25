"""Featherfin cichlid (Cyathopharynx furcifer) of Lake Tanganyika: model, textures and animations.

    python tools/species/featherfin_cichlid.py            writes the model, the animations and both textures
    python tools/species/featherfin_cichlid.py --layout   writes textures that show the layout instead

An adult of 17 cm total length at real size: 16 units to the block, so 2.72 units from the lower lip to the
ends of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip lies at
SNOUT. Proportions are measured from the drawings of the types and from photographs of living fish: the
body is 27 % of the length deep and 12 % wide, the eye 8 % across, the snout lies low under an evenly arched
back, the dorsal fin runs from 23 to 68 % and ends in a point above the tail, and the tail is a lyre.

The sexes differ. Females are silvery, faintly brown above, with clear fins. Males are steel-blue with patches
of blue, turquoise, green and copper that shine scale by scale, golden from the forehead to the nape, and carry pelvic fins drawn
out into threads as far as the root of the tail, each ending in a yellow lobe that passes for an egg. Those fins
are the bones `pelvic_left_male` and `pelvic_right_male`. The sheets of the dorsal and anal fin are as long
as the male's; the female's texture leaves their ends clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, segment_distance, step

NAME = "featherfin_cichlid"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 2.72
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent
EYE_DENSITY = 4.6
SNOUT = 24.6            # height of the snout, which puts the ends of the male's pelvic fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -1.2, 1.9),
    (1.0, 2.5, -2.0, 2.5),
    (2.6, 4.0, -3.0, 3.1),
    (4.8, 5.7, -4.2, 3.7),
    (7.5, 7.5, -5.5, 4.3),
    (11.0, 9.5, -6.9, 4.9),
    (15.0, 11.4, -8.2, 5.3),
    (20.0, 13.0, -9.5, 5.9),
    (25.0, 14.5, -10.6, 6.2),
    (31.0, 15.3, -11.3, 6.2),
    (38.0, 15.0, -11.6, 6.0),
    (45.0, 13.8, -11.2, 5.5),
    (50.0, 12.5, -10.4, 5.0),
    (55.0, 10.9, -9.2, 4.4),
    (60.0, 9.3, -7.6, 3.8),
    (64.0, 8.0, -6.1, 3.3),
    (68.0, 6.9, -4.7, 2.8),
    (72.0, 6.2, -3.6, 2.3),
    (76.0, 5.9, -3.0, 1.8),
    (82.0, 6.0, -3.1, 0.0),
])
MOUTH_CORNER = 4.8
JOINTS = (50.0, 68.0, 76.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 1.45               # height of the middle of the tail
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Six facets a side.
BODY_SHAPE = [(0.38, 0.030), (0.76, 0.165), (1.00, 0.45), (0.90, 0.71), (0.54, 0.92)]
REAR_SHAPE = [(0.40, 0.035), (0.77, 0.180), (1.00, 0.46), (0.88, 0.71), (0.52, 0.92)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.200), (1.00, 0.48), (0.88, 0.72), (0.54, 0.92)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.30, 0.65, 0.65, 0.45, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down a little."""
    return SNOUT + 0.2 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.50 * (m - b), z(d)), (0.52 * w, b + 0.12 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.4], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.66 * w, m, z(d)), (0.33 * w, m, z(d)), (0, m, z(d))], d)


FOREHEAD_AT, CHEEK_AT = 11.4, 18.4
GILLS = [22.0, 23.0, 25.4, 26.6, 25.4, 22.4, 19.4]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.80, 0.12), (1.0, 0.0), (0.7, 0.0), (0.4, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 17.8, 16.6, 15.4], [(0.38, 0.028), (0.76, 0.130), (1.0, 0.60), (0.90, 0.80), (0.54, 0.945)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.40, 0.022), (0.80, 0.09), (1.0, 0.66), (0.88, 0.82), (0.52, 0.95)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.38, 0.030), (0.76, 0.150), (1.0, 0.48), (0.91, 0.72), (0.55, 0.92)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(82.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.4, -1.4, -0.2, 0.6, -0.2, -1.4, -2.4)
    end[:, 0] = (0, 0.26, 0.30, 0.30, 0.30, 0.26, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.35, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.35, 0.2, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.4, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section(35.0, BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=11.6, y=SNOUT + 3.0, radius=3.9)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (336, 1), "dorsal_1": (1, 128), "dorsal_2": (136, 128), "anal": (322, 134), "pelvic": (438, 48),
          "eye": (450, 1), "jaw": (450, 78), "mouth": (480, 78), "gills": (490, 78), "pelvic_male": (1, 213), "pectoral": (232, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 13, 14           # rays of the dorsal fin
DORSAL_START, DORSAL_END = 23.0, 67.6
SPLIT = SPINES - 1              # the last spine stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines that lean back and rise to an even arch, then soft rays, of which the middle ones are drawn out
    into a point that reaches over the root of the tail."""
    spines = spread([(25.0, 18.6), (28.5, 21.2), (33.0, 23.0), (39.0, 24.1), (46.0, 24.3), (54.0, 23.4)], SPINES)
    soft = spread([(56.4, 22.9), (63.0, 21.0), (70.0, 18.4), (77.0, 15.6), (84.6, 12.6), (79.0, 11.0), (74.4, 9.4), (70.6, 7.8)], SOFT)
    bases = np.concatenate([np.linspace(DORSAL_START, JOINTS[0], SPINES), np.linspace(51.4, DORSAL_END, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL_SPINES = 3
ANAL_START, ANAL_END = 49.4, 66.0


def anal_rays():
    """Three spines and nine soft rays, pointed behind like the dorsal fin above."""
    tips = spread([(51.2, -13.6), (54.2, -15.8), (58.4, -17.2), (64.0, -17.8), (72.0, -17.7), (81.0, -17.0), (76.4, -13.2), (72.0, -9.8), (69.4, -7.2)], 13)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(ANAL_START, ANAL_END, len(tips)), tips)]


TAIL_TIP = 14.2                 # how far the ends of the tail lie from its middle
TAIL_ROOT = 4.1


def caudal_rays():
    """A lyre: deeply forked, the outer rays drawn out into points."""
    half = [(100.0, TAIL_TIP), (95.0, 9.9), (91.2, 6.7), (88.6, 4.0), (87.0, 1.9), (86.4, 0.0)]
    tips = spread(half + [(d, -y) for d, y in half[-2::-1]], 19)
    return [((76.0, AXIS + TAIL_ROOT * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, 19), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. Long and pointed, its upper rays the longest."""
    rays = []
    for t in np.linspace(1, -1, 11):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.45, 0.8, 1], [6.0, 9.0, 15.0, 21.5, 25.5, 24.0]), np.radians(15 * t - 9)
        base = np.array([0.0, 1.6 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """The female's: a spine and five soft rays, a pointed fin of the usual length. The first ray is the lowest."""
    tips = [(12.6, -1.9), (15.8, -0.9), (12.8, 0.9), (9.8, 2.0), (7.2, 2.7), (5.0, 2.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(-1.3, 1.3, 6), tips)]


# The male's pelvic fin: distance from its root, height of its front edge under the straight line to its end, and width there. It
# narrows into a thread and ends in the lobe.
THREAD = [(-1.6, 0.0, 2.2), (4.0, -2.4, 4.4), (10.0, -4.1, 5.0), (17.0, -5.0, 4.4), (25.0, -5.0, 2.5), (34.0, -4.2, 1.25), (43.0, -2.7, 0.95),
          (49.2, -1.3, 0.95), (50.2, -1.5, 1.9), (51.6, -1.3, 2.3), (53.0, -0.7, 1.4)]


def thread_bars():
    """Here a `ray` is a bar across the fin, from its front edge to its hind edge."""
    return [((p, q), (p + 0.12 * width, q + width)) for p, q, width in THREAD]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.5, embed=1.2)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    lobe = SOFT - 5             # the ray with the point, counted in the hind part
    return {
        "dorsal_1": Fin(first, [0, 3, 7, SPLIT], pad=0.5, embed=1.7),
        "dorsal_2": Fin(second, [0, 5, lobe, len(second) - 1], pad=0.5, embed=1.7),
        "anal": Fin(anal_rays(), [0, 3, 8, 12], pad=0.5, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 1, 4, 9, 14, 17, 18], pad=0.5, embed=1.2),
        "pectoral": Fin(pectoral_rays(), [0, 1, 5, 10], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 3, 5], **more),
        "pelvic_male": Fin(thread_bars(), [0, 2, 3, 4, 5, 7, 10], pad=0.5, embed=0.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def across(along, toward):
    """The direction across a fin: at right angles to `along`, as near to `toward` as can be."""
    return unit(np.asarray(toward, float) - along * np.dot(along, toward))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ALONG = unit([0.30, 0.10, 0.94])
PELVIC_ALONG = unit([0.13, -0.34, 0.92])
THREAD_ALONG = unit([0.07, -0.235, 0.96])
PLANES = {"pectoral": (np.array([5.6, SNOUT - 3.4, z(27.4)]), PECTORAL_ALONG, across(PECTORAL_ALONG, [-0.22, 1, 0])),
          "pelvic": (np.array([2.4, SNOUT - 9.5, z(28.0)]), PELVIC_ALONG, across(PELVIC_ALONG, [-0.40, 0.92, 0])),
          "pelvic_male": (np.array([2.4, SNOUT - 9.5, z(28.0)]), THREAD_ALONG, across(THREAD_ALONG, [-0.40, 0.92, 0]))}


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
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name in ("pectoral", "pelvic"):
        model.bone(f"{name}_left", "body", PLANES[name][0] * (-1, 1, 1))
        model.bone(f"{name}_right", "body", PLANES[name][0])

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
        for js in ((0, 1, 2, 3), (0, 3, POINTS - 1)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (9.6, 0), flat[k], flat[k + 1], flat[k + 1] - (9.6, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move. It reaches a little further forward than the upper one.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    centre = np.array((0, front[0][1], front[3][2]))
    for side in (1, -1):
        for js in ((0, 1, 2), (2, 3)):
            jaw.add([centre, *(front[j] * (side, 1, 1) for j in js)], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, *js)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, plane in PLANES.items():
        for side in ("right", "left"):
            if name == "pelvic_male":
                mesh = model.male[f"pelvic_{side}"] = Mesh()
            else:
                mesh = model.mesh(f"{name}_{side}")
            parts[name].add_to(mesh, *plane, DENSITY, LAYOUT[name], name, outward=(1, 0.3, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0125)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [uv + corner for uv in (loft.flat[0][0] + (1, 0), loft.flat[0][WIDEST] + (1, 0), loft.flat[CORNER_RING][-1] + (1, -1), loft.flat[0][WIDEST] + (1, 0))],
                          outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values(), *model.male.values()) for face in mesh.faces}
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

    foot, dome = circle(EYE_RIM, -0.35), circle(0.76, 0.80)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and
# is told the sex as `male`. The game halves the light on a flank that faces east or west, so the flank is
# painted brighter than a photograph shows it, and tinted: plain silver would turn into grey.

GIRTH = [0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00]     # from the back to the belly
SKIN = {"female": [(150, 136, 114), (170, 156, 132), (212, 202, 184), (244, 240, 234), (252, 250, 250), (255, 252, 246), (250, 250, 255), (244, 250, 255)],
        "male": [(34, 46, 92), (40, 56, 116), (52, 84, 176), (58, 104, 196), (66, 122, 196), (76, 126, 184), (92, 130, 184), (102, 136, 190)]}
SHADE = {"female": (146, 134, 124), "male": (22, 30, 70)}        # a crease or the edge of a scale
LIGHT = {"female": (255, 253, 246), "male": (128, 196, 232)}     # where bone or scale catch the light
MOUTH_LINE = {"female": (74, 60, 56), "male": (18, 22, 44)}

ROW_ZERO = AXIS
ROW_WIDTH = ([26, 50, 76], [2.05, 1.90, 1.25])
COLUMN = 1.70                   # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def blob(d, y, at, size):
    """1 in the middle of an oval place on the flank, 0 at its edge and beyond."""
    return step(1.0, 0.25, np.hypot((d - at[0]) / size[0], (y - at[1]) / size[1]))


def paint_skin(mask, attrs, male):
    sex = "male" if male else "female"
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, GIRTH, SKIN[sex])
    colour *= (1 + 0.05 * (noise(d * 0.16, t * 6, 1) - 0.5))[..., None]
    number, column, across_scale, cx = scale_place(d, h)
    luck = cell_random(column, number + 40, 5)
    scaled = (~head) * step(0.04, 0.10, t) * step(0.94, 0.80, t) * step(78, 74, d)
    if male:
        # The patches that shine: each scale shows one tone, so that their borders run along scales.
        cd, cy = np.where(head, d, (column + 0.5 - 0.5 * (number % 2)) * COLUMN), y
        ragged = 0.30 * (luck - 0.5) * ~head
        for at, size, tone, strength in (((40, 9.0), (24, 5.0), (52, 104, 255), 0.85), ((64, 3.0), (15, 4.6), (40, 176, 224), 0.75), ((31, 3.8), (9.0, 4.4), (48, 214, 206), 0.85),
                                         ((43, -3.4), (16, 6.0), (226, 146, 74), 0.80), ((61, -0.6), (8, 4.0), (72, 196, 128), 0.66), ((30, -6.4), (8, 3.4), (70, 176, 150), 0.48)):
            colour = mix(colour, tone, strength * step(0.12, 0.62, blob(cd, cy, at, size) + ragged) * ~head)
        colour = mix(colour, (216, 162, 62), 0.86 * ~head * step(0.25, 0.70, blob(cd, cy, (21.0, 14.0), (10.5, 6.0)) + ragged))      # the gold of the nape
    else:
        # A faint sheen: cool along the upper flank, warm below the middle.
        colour = mix(colour, (190, 220, 255), 0.62 * step(0.14, 0.26, t) * step(0.50, 0.34, t) * step(80, 40, d))
        colour = mix(colour, (255, 226, 196), 0.50 * step(0.48, 0.58, t) * step(0.80, 0.66, t) * step(24, 34, d) * step(74, 56, d))
    # Scales: only the free edge is drawn, an arc that opens towards the head.
    bow = cx + 0.42 * across_scale ** 2
    colour = mix(colour, SHADE[sex], (0.34 if male else 0.17) * step(1.0, 0.45, t) * ((bow > 0.78) & (bow < 1.12)) * scaled)
    # The gleam in the middle of the scales.
    glint = np.abs(across_scale) * 0.8 + np.abs(cx - 0.38) * 1.5 < 0.60
    where = step(0.10, 0.20, t) * step(0.78, 0.58, t) * step(77, 68, d)
    colour = mix(colour, colour * 0.45 + np.array((120, 196, 236) if male else (250, 250, 255)) * 0.55, (0.75 if male else 0.60) * glint * (0.25 + 0.75 * step(0.35, 0.9, luck)) * where * scaled)
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.94, 0.97, 1.0, 1.03, 1.0, 0.96, 0.94, 0.97])[..., None]
    # The flesh runs out into the fin in the fin's own tone.
    colour = mix(colour, (44, 84, 160) if male else (236, 230, 218), 0.90 * step(74.5, 80.5, d))
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, SHADE[sex], 0.62 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.09) & (k > 1.4) & (k < 5.4)))
    colour = mix(colour, SHADE[sex], 0.35 * step(0.040, 0.012, t) * (d > DORSAL_START) * (d < DORSAL_END + 1))
    return paint_face(colour, d, y, k, ring, t, male)


def paint_face(colour, d, y, k, ring, t, male):
    """Snout, cheek, the edges of the gill cover, lips and nostril."""
    sex = "male" if male else "female"
    shade, light = SHADE[sex], LIGHT[sex]
    head, sides = ring <= GILL_RING, step(0.97, 0.84, t)
    plate = head * step(0.28, 0.42, t) * sides
    if male:
        colour = mix(colour, (66, 138, 196), 0.75 * plate)
        colour = mix(colour, (60, 86, 150), 0.60 * head * step(9.5, 5.0, d) * step(0.50, 0.30, t))
        rough = 0.5 * (noise(d * 0.8, y * 0.8, 12) - 0.5)
        gold = blob(d, y, (18.0, 12.0), (13.0, 7.4))
        gold = np.where(gold > 0, gold + rough, 0)       # from the forehead over the nape and down behind the eye
        colour = mix(colour, (216, 162, 62), 0.88 * head * step(0.08, 0.36, gold))
        colour = mix(colour, (206, 160, 66), 0.75 * head * step(0.10, 0.45, blob(d, y, (20.6, 5.0), (4.2, 6.6))))
        streak = np.maximum(blob(d + 0.12 * y, y, (22.8, 1.6), (2.6, 5.6)), 0.8 * blob(d, y, (9.6, 8.6), (3.2, 2.6)))
        streak = np.where(streak > 0, streak + 0.5 * (noise(d * 0.75, y * 0.75, 11) - 0.5), 0)
        colour = mix(colour, (52, 224, 206), 0.85 * head * step(0.10, 0.45, streak))      # what shines on the gill cover
        colour = mix(colour, (74, 150, 236), 0.60 * head * step(0.10, 0.70, blob(d, y, (13.0, -3.6), (6.0, 2.4))))
    else:
        colour = mix(colour, (244, 244, 240), 0.65 * plate)
        colour = mix(colour, (186, 170, 146), 0.45 * head * step(18, 7, d) * step(0.42, 0.24, t))
        colour = mix(colour, (250, 230, 176), 0.42 * head * step(0.0, 0.7, blob(d, y, (21.4, 0.2), (3.6, 4.6))))
        colour = mix(colour, (212, 228, 250), 0.50 * head * step(0.0, 0.7, blob(d, y, (20.4, -3.6), (4.0, 2.8))))
    # The bone between cheek and gill cover.
    edge = [(17.4, 4.6), (18.2, 1.4), (18.0, -2.4), (17.0, -5.2), (14.4, -6.6), (11.0, -5.8)]
    line, _ = polyline_distance(d, y, edge)
    colour = mix(colour, shade, 0.40 * head * sides * step(0.55, 0.22, line))
    colour = mix(colour, light, (0.30 if male else 0.45) * head * sides * step(2.8, 0.8, np.hypot(d - 11.4, (y + 3.4) * 1.3)))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, np.arange(float(POINTS)), GILLS) - d
    colour = mix(colour, light, 0.60 * (head & (rim < 1.25) & (rim > 0.40) & (k > 1.6) & (k < 5.6)))
    colour = mix(colour, shade, 0.80 * (head & (rim <= 0.40) & (k > 1.5) & (k < 5.6)))
    # Lips: thin, the upper one dusky.
    cleft = mouth(d) - SNOUT
    upper = head & (y >= cleft - 0.25) & (d < 5.2)
    lip = upper & (y < cleft + np.interp(d, [1.0, 4.8], [1.15, 0.7]))
    colour = mix(colour, (92, 120, 176) if male else (206, 190, 172), 0.65 * lip)
    colour = mix(colour, MOUTH_LINE[sex], 0.80 * (head & (np.abs(y - cleft) < 0.22) & (d < 5.2)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, shade, 0.50 * head * step(1.40, 1.10, socket))
    return mix(colour, MOUTH_LINE[sex], 0.75 * (head & (np.hypot(d - 5.6, y - 3.6) < 0.36)))


def paint_jaw(mask, attrs, male):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(78, 106, 160), (74, 122, 172), (76, 116, 160), (82, 106, 146)] if male else [(224, 210, 194), (242, 238, 230), (246, 246, 244), (244, 246, 248)]
    colour = ramp(k, [0.0, 0.5, 1.4, 3.0], tones)
    colour = mix(colour, SHADE["male" if male else "female"], 0.40 * (np.abs(k - 0.70) < 0.16) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, MOUTH_LINE["male" if male else "female"], 0.6 * (k < 0.08))


def paint_eye(mask, attrs, male):
    """Large black pupil in a fine bright ring; the iris is silvery, a male's darker with gold above. One highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    iris = [(196, 214, 216), (170, 182, 172), (196, 166, 92)] if male else [(236, 240, 238), (216, 216, 200), (172, 158, 128)]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], iris)
    colour = np.where((radius > 0.97)[..., None], (40, 52, 92) if male else (152, 142, 130), colour)
    colour = np.where((radius < 0.64)[..., None], (255, 240, 178), colour)
    colour = np.where((radius < 0.52)[..., None], (10, 10, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.70), np.abs(b - 0.70)) < 0.26)[..., None], (240, 244, 250), colour)


THIN = 0.17                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.5, 0.9, m.gap) * step(0.03, 0.15, m.along))


# What of the length of the sheet the female's fins fill, from the first ray to the last.
FEMALE_REACH = {"dorsal": ([0.0, 0.2, 0.5, 0.70, 0.82, 0.92, 1.0], [0.88, 0.82, 0.80, 0.80, 0.74, 0.86, 0.95]), "anal": ([0.0, 0.3, 0.62, 0.85, 1.0], [0.90, 0.82, 0.74, 0.86, 0.95])}


def paint_high(m, p, q, name, rays, spines, male):
    """Dorsal and anal fin, notched behind the tips of the spines. The male's are blue with fine slanting streaks and a
    dark hem that is yellow at the point; the female's are clear with a breath of yellow."""
    reach = 1.0 if male else np.interp(m.position, *FEMALE_REACH[name])
    share = m.along / reach
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), [np.hypot(*np.subtract(*ray)) for ray in rays]) * reach
    below = (1 - share) * length        # distance from the edge
    between = np.clip(m.across, 0, 1)
    limit = np.where(m.cell < spines - 1, 1 - (0.80 / np.maximum(length, 1)) * between ** 0.8, 1 - 0.02 * np.sin(np.pi * between))
    # Streaks cross the membranes in rows, parallel to the edge of the fin and rising behind.
    rows = (share * length * 0.62 - 0.16 * (p - 23)) % 1
    if male:
        colour = ramp(share, [0.0, 0.45, 1.0], [(44, 78, 176), (62, 104, 214), (46, 66, 168)])
        colour = mix(colour, (120, 190, 252), 0.62 * ((rows < 0.40) & (between > 0.16) & (between < 0.84)) * step(0.06, 0.16, share) * step(0.92, 0.80, share))
        colour = lined(colour, m, (26, 34, 92), 0.55)
        colour = np.where((below < 0.55 + length * (1 - limit))[..., None], (26, 30, 74), colour)
        point = rays[int(np.argmax([ray[1][0] for ray in rays]))][1]
        colour = mix(colour, (248, 206, 48), 0.95 * step(3.4, 1.6, np.hypot(p - point[0], q - point[1])))
    else:
        colour = ramp(share, [0.0, 0.3, 0.75, 1.0], [(222, 214, 200), (244, 240, 230), (250, 248, 240), (248, 238, 204)])
        colour = mix(colour, (240, 224, 156), 0.50 * ((rows < 0.36) & (between > 0.16) & (between < 0.84)) * step(0.14, 0.24, share) * step(0.92, 0.80, share))
        colour = lined(colour, m, (188, 178, 160), 0.50)
        colour = np.where((below < 0.50 + length * (1 - limit))[..., None], (206, 186, 140), colour)
    # The last cells are so slanted that FinMap also finds a few places in them beyond the hind edge of the fin.
    (ax, ay), (bx, by) = max((ray[1] for ray in rays), key=lambda tip: tip[0]), rays[-1][1]
    beyond = ((ax - bx) * (q - by) - (ay - by) * (p - bx)) * np.sign(ay - rays[-1][0][1]) / np.hypot(ax - bx, ay - by) < -0.45
    return colour, ~(beyond & (p > bx)) & (share <= limit) | (m.ray < THIN) & (share <= 1) & (m.cell < spines)


def paint_dorsal(m, mask, p, q, male, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays = dorsal_rays()
    colour, shown = paint_high(m, p, q, "dorsal", rays, SPINES, male)
    ahead = p < DORSAL_START + 0.5 * (q - top(DORSAL_START))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > DORSAL_START + 0.2) & (p < rays[-1][0][0])
    colour = np.where((root & (m.cell < 0))[..., None], SKIN["male" if male else "female"][0], colour)
    return colour, root | (m.cell >= first) & (m.cell <= last) & shown & ~ahead


def paint_anal(m, mask, p, q, male):
    colour, shown = paint_high(m, p, q, "anal", anal_rays(), ANAL_SPINES, male)
    return colour, m.inside & shown


def paint_caudal(m, mask, p, q, male):
    """The outer edge of each lobe curves outwards, which makes the lyre. In males the lobes are dark blue."""
    away = np.abs(q - AXIS)
    share = np.clip((p - 76) / 24, 0, 1)
    edge = TAIL_ROOT + (TAIL_TIP - TAIL_ROOT) * share - 1.3 * np.sin(np.pi * share ** 0.85)     # it sags towards the middle
    if male:
        colour = mix(ramp(p, [76, 84, 92, 100], [(44, 84, 160), (54, 108, 206), (58, 104, 212), (40, 58, 150)]), (34, 46, 118), 0.75 * step(2.8, 0.4, edge - away))
        colour = mix(colour, (112, 190, 250), 0.55 * ((np.abs(m.across - 0.5) < 0.32) & ((p * 0.42 + away * 0.25) % 1 < 0.42)) * step(0.12, 0.24, m.along) * step(0.92, 0.80, m.along) * step(1.2, 2.2, edge - away))
        colour = lined(colour, m, (28, 40, 108), 0.50)
    else:
        colour = mix(ramp(p, [76, 84, 92, 100], [(232, 226, 214), (244, 240, 230), (248, 244, 234), (232, 220, 192)]), (176, 166, 150), 0.60 * step(1.5, 0.3, edge - away))
        colour = mix(colour, (240, 224, 160), 0.40 * ((np.abs(m.across - 0.5) < 0.32) & ((p * 0.42 + away * 0.25) % 1 < 0.42)) * step(0.12, 0.24, m.along) * step(0.92, 0.80, m.along))
        colour = lined(colour, m, (190, 180, 164), 0.50)
    inside = m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * np.clip(m.across, 0, 1))) & (away <= edge + 0.05)
    thread = (p > 90) & (p <= 100) & (np.abs(edge - away - 0.30) <= 0.36)       # the drawn-out ends, one or two texels wide
    return np.where((thread & ~inside)[..., None], (40, 58, 150) if male else (190, 180, 158), colour), inside | thread


def paint_pectoral(m, mask, p, q, male):
    """Clear in life: here close to the tone of the flank behind it, with darker rays."""
    tones = [(48, 76, 140), (70, 112, 178), (88, 132, 190), (84, 116, 170)] if male else [(226, 216, 200), (246, 240, 226), (252, 248, 238), (246, 240, 222)]
    colour = lined(ramp(m.along, [0.0, 0.15, 0.6, 1.0], tones), m, (36, 52, 104) if male else (192, 180, 160), 0.60)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q, male):
    colour = lined(ramp(m.along, [0.0, 0.4, 1.0], [(214, 206, 190), (232, 228, 216), (236, 226, 192)]), m, (176, 166, 148), 0.50)
    colour = mix(colour, (250, 248, 240), 0.70 * (segment_distance(p, q, *pelvic_rays()[0])[0] < 0.36))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_thread(m, mask, p, q, male):
    """Dark blue with a pale blue front edge and fine lines that run together into the thread; the lobe is yellow and orange."""
    colour = ramp(p, [-2, 8, 24, 50], [(52, 74, 150), (50, 76, 172), (54, 88, 190), (60, 96, 196)])
    fan = step(30, 22, p)
    colour = mix(colour, (30, 38, 100), 0.55 * fan * ((m.along * 4.0) % 1 < 0.34))
    front = np.interp(p, [s[0] for s in THREAD], [s[1] for s in THREAD])
    colour = mix(colour, (150, 206, 255), 0.75 * (np.abs(q - front - 0.35) < 0.24) * step(46, 36, p))
    start = THREAD[-4][0] + 0.35
    colour = np.where((p > start)[..., None], ramp(p, [start, THREAD[-1][0]], [(255, 158, 28), (255, 214, 54)]), colour)
    return colour, m.inside & (m.along >= -0.02) & (m.along <= 1.02)


def fin_map(p, q, rays):
    """FinMap lets the first cell that reaches a point have it. Behind the point of the dorsal and anal fin the cells
    in front reach over their ends into those behind, so there the points go to the cell that really holds them."""
    m, back = paintkit.FinMap(p, q, rays), paintkit.FinMap(p, q, rays[::-1])
    better = (m.along > 1) & back.inside & (back.along < m.along)
    m.cell = np.where(better, len(rays) - 2 - back.cell, m.cell)
    m.across, m.along, m.gap = np.where(better, 1 - back.across, m.across), np.where(better, back.along, m.along), np.where(better, back.gap, m.gap)
    m.position = (m.cell + m.across) / (len(rays) - 1)
    return m


def paint(model, parts, sex):
    faces, male = model.faces() + [face for mesh in model.male.values() for face in mesh.faces], sex == "male"
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, male)[mask], True
    for name, plain in (("mouth", (176, 140, 146) if male else (212, 176, 168)), ("gills", (30, 32, 62) if male else (124, 96, 92))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "pelvic_male": paint_thread, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(fin_map(p, q, whole if name.startswith("dorsal") else parts[name].rays), mask, p, q, male)
        if name.startswith(("dorsal", "anal")):     # texels without company at the edge
            shown = np.pad(fin_alpha & mask, 1).astype(int)
            fin_alpha = fin_alpha & (sum(np.roll(shown, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))[1:-1, 1:-1] > 3)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The male's threads hang on the same bones as the female's short pelvic fins, so these turn by small
# angles only: at the end of a thread ten degrees are a tenth of the fish.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL_START))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in open water: the long pectoral fins scull by turns, the pelvic fins sway, the lyre trails after.
    idle = animkit.Clip(2.8, 70)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 18 * sine(phase, 4, l)), s * 11 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), s * (-2 + 3 * sine(phase, 1, l + 60)), 0))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two even beats a second, a smooth wave of which most lies behind the middle; the threads stream along the belly.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.6, 50), ("tail", 9.0, 105), ("caudal_fin", 13.0, 160)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 8 * sine(phase, 1, l)), s * 5 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8 + 1.2 * sine(phase, 1, 40), 2.5 * sine(phase, 2, 90) - s * 1.0, 0))
    fold_dorsal(swim, 0.8, 1.2)
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (11, 0, 0))
    fold_dorsal(dart, 4.0, 5.6)
    dart.hold("anal_fin", "position", (0, 3.0 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 6.6 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (13 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    his = [face for mesh in fish.male.values() for face in mesh.faces]
    everything = fish.faces() + his
    print(f"{len(fish.faces())} faces and {len(his)} of the male, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(everything) if args.layout else paint(fish, fin_parts, form)))
    if args.layout:
        for part in sorted({face.island for face in everything}):
            every = np.concatenate([face.uvs for face in everything if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(everything)
