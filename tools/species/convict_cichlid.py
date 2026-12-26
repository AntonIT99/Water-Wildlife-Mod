"""Convict cichlid (Amatitlania nigrofasciata) of Central America: model, texture and animations of female and male.

    python tools/species/convict_cichlid.py            writes the model, the animations and both textures
    python tools/species/convict_cichlid.py --layout   writes textures that show the layout instead

An adult of 11 cm total length at real size: 16 units to the block, so 1.76 units from the snout to the end
of the tail fin. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the jaws, `y` the height above the entity's origin, and that tip lies at SNOUT.
Proportions are measured from wild fish of both sexes, photographed exactly from the side: the body is 36 % of the
length deep, the scales end at 79 %, and the dorsal fin runs from 24 to 71 %.

The sexes differ. Females have copper scales on the belly and a green and yellow sheen on short fins; males are
grey and draw dorsal and anal fin out to the end of the tail. One set of sheets as long as the male's serves
both: the female's texture leaves their ends clear. His forehead bulges a little, which is the bone `nape_male`, a low
shell over the same skin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "convict_cichlid"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.76
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.2           # texels per percent
EYE_DENSITY = 4.6
SNOUT = 24.6            # height of the snout, which puts the tips of the male's pelvic and anal fins at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.2, -2.2, 2.4),
    (1.0, 3.7, -3.4, 3.1),
    (2.8, 5.6, -4.5, 3.7),
    (5.2, 8.0, -5.5, 4.3),
    (8.6, 12.1, -7.3, 5.2),
    (13.0, 16.3, -9.2, 6.1),
    (19.0, 19.7, -11.2, 7.0),
    (24.0, 21.3, -12.5, 7.5),
    (30.0, 22.0, -13.5, 7.8),
    (37.0, 22.1, -14.0, 7.6),
    (43.0, 21.5, -13.9, 7.1),
    (50.0, 19.8, -13.2, 6.3),
    (57.0, 17.0, -11.9, 5.3),
    (63.0, 13.7, -10.2, 4.4),
    (70.0, 9.4, -7.8, 3.3),
    (75.0, 7.2, -6.6, 2.6),
    (79.0, 6.6, -6.3, 2.0),
    (82.4, 6.9, -6.7, 0.0),
])
MOUTH_CORNER = 5.2
JOINTS = (47.0, 70.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.1                # height of the middle of the tail
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Six facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.40, 0.040), (0.80, 0.215), (1.00, 0.49), (0.85, 0.755), (0.47, 0.945)]
REAR_SHAPE = [(0.42, 0.045), (0.80, 0.220), (1.00, 0.50), (0.84, 0.760), (0.46, 0.940)]
TAIL_SHAPE = [(0.52, 0.065), (0.85, 0.240), (1.00, 0.50), (0.86, 0.750), (0.54, 0.930)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.50, 0.90, 0.85, 0.45, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, sloping down a little."""
    return SNOUT + 0.4 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the
    edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.52 * (m - b), z(d)), (0.52 * w, b + 0.13 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.4], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), *((fx * w, m, z(d)) for fx in (1, 0.66, 0.33, 0))], d)


BROW_AT, FOREHEAD_AT, CHEEK_AT = 8.6, 13.0, 19.6
GILLS = [24.0, 25.2, 27.4, 28.0, 26.6, 24.0, 21.0]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.80, 0.16), (1.0, 0.0), (0.9, 0.0), (0.5, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 19.0, 17.6, 16.2], [(0.42, 0.030), (0.80, 0.170), (1.0, 0.54), (0.86, 0.78), (0.48, 0.945)])
    # The rings between them bend forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    brow = section(BROW_AT, [(0.42, 0.030), (0.82, 0.13), (1.0, 0.56), (0.88, 0.80), (0.50, 0.95)])
    forehead = section(FOREHEAD_AT, [(0.42, 0.030), (0.82, 0.14), (1.0, 0.56), (0.87, 0.79), (0.49, 0.95)])
    for ring, at in ((brow, BROW_AT), (forehead, FOREHEAD_AT)):
        for k in (2, 3):
            ring[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.40, 0.036), (0.80, 0.205), (1.0, 0.50), (0.86, 0.760), (0.48, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(82.4, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-1.4, -0.7, 0.0, 0.3, 0.0, -0.7, -1.4)
    end[:, 0] = (0, 0.26, 0.30, 0.30, 0.30, 0.26, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.7, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.5, 0.3, 0.1)       # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.8, [(0.44, 0.06), (0.84, 0.32)]),
        corner,
        brow,
        forehead,
        cheek,
        gill,
        shoulder,
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.5, REAR_SHAPE),
        section(62.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, BROW_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 6, 9, 12, 13
# The male's forehead: how far the points 0 and 1 of forehead and cheek stand above the skin.
HUMP = {4: ((0, 1.2, -0.7), (0.45, 1.0, -0.5)), 5: ((0, 1.5, -0.4), (0.45, 1.1, 0))}
EYE = dict(d=12.9, y=SNOUT + 7.0, radius=3.05)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "dorsal_2": (284, 2), "anal": (284, 80), "caudal": (1, 142), "dorsal_1": (84, 142), "pectoral": (184, 142),
          "pelvic": (262, 142), "eye": (470, 2), "jaw": (470, 40), "mouth": (470, 70), "gills": (482, 70)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 18, 8            # rays of the dorsal fin
SPLIT = 10                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
FORMS = ("female", "male")


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays(form="male"):
    """Spines that lean back under an even edge, then soft rays that run out into a point: a short one over the root of the
    tail fin in the female, a thread as far as the end of the tail in the male."""
    spines = spread([(25.6, 23.4), (28.4, 26.2), (33.0, 28.2), (39.0, 28.9), (45.0, 28.5), (51.0, 27.2), (57.0, 25.1), (62.0, 23.1), (66.6, 21.5)], SPINES)
    soft = {"female": [(70.4, 21.4), (75.4, 21.9), (82.6, 22.6), (82.2, 19.0), (80.2, 15.8), (78.2, 13.2), (76.4, 11.4), (75.0, 10.2)],
            "male": [(71.6, 22.0), (79.4, 23.9), (90.0, 25.3), (99.0, 24.9), (91.6, 20.9), (85.4, 17.0), (80.0, 13.6), (75.8, 10.8)]}[form]
    bases = np.concatenate([24.0 + 23.0 / SPLIT * np.arange(SPINES), np.linspace(64.7, 71.2, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL_SPINES = 9


def anal_rays(form="male"):
    """Nine short spines and seven soft rays, drawn out like those of the dorsal fin."""
    spines = spread([(47.4, -16.4), (50.0, -18.0), (54.0, -18.5), (60.0, -18.3), (65.0, -17.9), (69.8, -17.8)], ANAL_SPINES)
    soft = {"female": [(73.4, -18.2), (77.6, -18.9), (82.6, -19.7), (81.2, -15.8), (78.8, -12.8), (76.6, -10.8), (75.0, -9.5)],
            "male": [(75.2, -19.0), (82.0, -20.8), (89.6, -22.7), (97.4, -24.0), (90.0, -19.2), (82.8, -14.0), (76.4, -10.3)]}[form]
    bases = np.concatenate([np.linspace(45.0, 62.0, ANAL_SPINES), np.linspace(63.6, 71.2, 7)])
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


def caudal_rays(form="male"):
    """A broad fan with a gently rounded edge."""
    tips = spread([(89.6, 14.6), (93.0, 14.9), (96.2, 12.6), (98.8, 7.4), (100.0, 0.0), (98.8, -7.4), (96.2, -12.6), (93.0, -14.9), (89.6, -14.6)], 17)
    return [((79.0, AXIS + 6.0 * t), (tip[0], AXIS + tip[1])) for t, tip in zip(np.linspace(1, -1, 17), tips)]


def pectoral_rays(form="male"):
    """In the fin's own plane: p runs along the fin, q across it. A fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 12):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [10.5, 14.4, 18.4, 19.6, 17.4]), np.radians(22 * t - 5)
        base = np.array([0.0, 2.2 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays(form="male"):
    """A spine and five soft rays, the first of them drawn out, in the male into a thread."""
    longest = {"female": (19.4, 3.0), "male": (23.6, 3.6)}[form]
    tips = [(13.0, 3.6), longest, (16.0, 0.0), (12.8, -2.4), (10.0, -4.0), (7.6, -4.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


RAYS = {"dorsal_1": dorsal_rays, "dorsal_2": dorsal_rays, "anal": anal_rays, "caudal": caudal_rays, "pectoral": pectoral_rays, "pelvic": pelvic_rays}


def fins():
    """The sheets of the fins, in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 1], [0, 2, 5, SPLIT], pad=0.4, embed=2.2),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 5, 10, 12, 14, 16], pad=0.4, embed=2.0),
        "anal": Fin(anal_rays(), [0, 2, 8, 10, 12, 15], pad=0.4, embed=1.8),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.4, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 3, 7, 11], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic_rays(), [0, 1, 2, 5], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.4, SNOUT - 3.0, z(29.4)])
PECTORAL_ALONG = unit([0.40, -0.12, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6, SNOUT - 12.6, z(31.0)])
PELVIC_ALONG = unit([0.17, -0.40, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.72, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 3, 0))
    body = model.bone("body", "root", (0, SNOUT + 3, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("nape", "body", (0, float(top(FOREHEAD_AT)), z(FOREHEAD_AT)))
    model.bone("dorsal_fin_1", "body", (0, float(top(24)), z(24)))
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

    # The bulging forehead of the male lies over the skin and shows the same texels.
    hump = model.male["nape"] = Mesh()
    raised = [np.array(ring) for ring in loft.rings]
    for i, shifts in HUMP.items():
        for k, shift in enumerate(shifts):
            raised[i][k] += shift
    for i in range(BROW_RING, GILL_RING):
        for k in (0, 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in (1, -1):
                points = [raised[a][b] * (side, 1, 1) for a, b in corners]
                hump.add(points, [loft.flat[a][b] + corner for a, b in corners], inside=axis(points), island="skin", mirrored=True)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 6)):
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
                         [flat[k] - (7.6, 0), flat[k], flat[k + 1], flat[k + 1] - (7.6, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.3) + np.array([(0, 0, 0), (0, 0, 0.1), (0, 0.1, 0.7), (0, 0.3, 1.3)])      # a rounded chin
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, z(4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for js in ((0, 1), (1, 2), (2, 3)):     # its blunt front, in strips from side to side
        points = [front[js[0]], front[js[0]] * flip, front[js[1]] * flip, front[js[1]]]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (js[0], js[0], js[1], js[1])], outward=(0, 0, -1), island="jaw", mirrored=True)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.019)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (GILL_RING - 1, 2), (GILL_RING - 1, 3), (CORNER_RING, 3))])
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

    foot, dome = circle(EYE_RIM, -0.30), circle(0.76, 0.80)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and is told the
# sex as `form`. The game halves the light on a flank that faces east or west, so the ground between the
# bars is painted paler than it looks in water.

TONES = [0.00, 0.07, 0.18, 0.32, 0.48, 0.64, 0.82, 1.00]
SKIN = {"female": [(104, 106, 96), (122, 124, 114), (156, 160, 160), (186, 192, 204), (202, 208, 226), (208, 212, 230), (208, 208, 222), (214, 214, 220)],
        "male": [(88, 92, 94), (104, 108, 112), (136, 142, 152), (174, 184, 204), (194, 206, 234), (194, 204, 232), (176, 184, 206), (156, 162, 178)]}
BAR = {"female": (28, 27, 34), "male": (50, 50, 60)}
SHADE = {"female": (104, 100, 104), "male": (78, 82, 94)}       # a crease or the edge of a scale
LIGHT = {"female": (240, 242, 248), "male": (212, 222, 240)}    # where bone or scale catch the light
HEAD = {"female": [(112, 108, 84), (126, 122, 96), (160, 154, 126), (186, 180, 156), (200, 192, 176), (204, 196, 190), (186, 204, 206), (150, 206, 214)],
        "male": [(92, 94, 92), (106, 108, 106), (134, 138, 142), (150, 156, 164), (156, 162, 174), (150, 158, 170), (130, 156, 164), (108, 160, 168)]}
MOUTH_LINE = (44, 38, 42)
COPPER, EMBER = (255, 160, 72), (255, 118, 48)

# The bars from the front to the back: a line of places (d, y) down the flank with the half width there. The first two spring from
# one root on the nape, the fork; the front one breaks off behind the eye and goes on as the spot on the gill cover.
BARS = [
    [(21.6, 22.0, 1.9), (19.6, 16.0, 1.7), (18.6, 11.5, 1.2)],
    [(25.6, 23.0, 2.5), (28.4, 14.0, 2.7), (31.0, 4.0, 2.5), (31.4, -5.0, 2.0), (30.8, -12.0, 1.4)],
    [(36.0, 23.0, 2.1), (38.2, 12.0, 2.2), (39.4, 1.0, 2.1), (39.0, -9.0, 1.7), (38.4, -14.0, 1.4)],
    [(43.6, 22.0, 2.1), (45.6, 11.0, 2.3), (46.6, 1.0, 2.1), (46.2, -9.0, 1.7), (45.6, -14.0, 1.5)],
    [(51.0, 20.0, 2.0), (52.6, 10.0, 2.2), (53.4, 1.0, 2.0), (53.2, -8.0, 1.7), (52.8, -13.0, 1.6)],
    [(57.8, 17.0, 1.9), (59.0, 8.0, 2.0), (59.8, 0.0, 1.9), (59.8, -11.0, 1.6)],
    [(64.4, 13.0, 1.9), (65.4, 6.0, 1.9), (66.0, 0.0, 1.8), (66.2, -9.0, 1.6)],
    [(71.0, 9.0, 1.6), (71.8, 0.0, 1.6), (71.8, -8.0, 1.4)],
    [(80.4, 8.0, 2.0), (80.4, 3.5, 2.6), (80.4, -3.5, 2.6), (80.4, -8.0, 2.0)],
]
GILL_SPOT = (23.4, 4.2, 2.2, 3.3)


def bars(d, y, soft=0.5):
    """How dark the bars make a place on the flank, 0..1."""
    dark = np.zeros(np.shape(d))
    for line in BARS:
        at = np.array(line)[::-1]
        centre, half = np.interp(y, at[:, 1], at[:, 0]), np.interp(y, at[:, 1], at[:, 2])
        ends = step(at[0, 1] - 1.5, at[0, 1] + 0.5, y) if line is BARS[0] else 1.0
        dark = np.maximum(dark, step(half + soft, half - soft, np.abs(d - centre)) * ends)
    return dark


ROW_ZERO = SNOUT + 0.2          # the row that ends in the middle of the tail
ROW_WIDTH = ([28, 50, 79], [2.55, 2.45, 1.75])
COLUMN = 2.1                    # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def paint_skin(mask, attrs, form):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, female = d + 50, y - SNOUT, form == "female"
    head = ring <= GILL_RING
    colour = ramp(t, TONES, SKIN[form])
    colour *= (1 + 0.07 * (noise(d * 0.18, t * 6, 1) - 0.5))[..., None]     # large, soft clouds
    number, column, across, cx = scale_place(d, h)
    luck = paintkit.cell_random(column, number + 40, 5)
    scaled = (~head) * step(0.05, 0.12, t) * step(0.96, 0.86, t) * step(80, 77, d)
    # Bars: their edges follow the scales a little, and they run out on the belly.
    dark = bars(d + 0.7 * (luck - 0.5) * ~head, y) * step(0.985, 0.88, t)
    tone = mix(np.broadcast_to(np.array(BAR[form], float), colour.shape), (58, 54, 38) if female else (64, 62, 52), 0.6 * step(0.34, 0.10, t))
    colour = np.where(head[..., None], colour, mix(colour, tone, (0.94 if female else 0.80) * dark))
    if female:      # copper scales on the lower flank, whole scales at a time, dimmer where a bar crosses them
        cd, cy = (column + 0.5 - 0.5 * (number % 2)) * COLUMN, y + across * 0.5 * np.interp(d, *ROW_WIDTH)
        inside = 1 - ((cd - 47.0) / 18.5) ** 2 - ((cy + 4.6) / 8.6) ** 2
        copper = (inside > 0.75 * luck - 0.08 + 0.25 * across ** 2) * (~head)
        colour = mix(colour, mix(np.broadcast_to(np.array(COPPER, float), colour.shape), EMBER, step(0.2, 0.9, luck)), copper * (0.95 - 0.86 * dark) * step(0.98, 0.90, t))
    # Scales: only the free, rounded edge is drawn, an arc that opens towards the head, and a glint in the middle.
    bow = cx + 0.42 * across ** 2
    colour = mix(colour, colour * 0.62, 0.42 * ((bow > 0.80) & (bow < 1.12)) * scaled)
    glint = (np.abs(across) < 0.5) & (np.abs(cx - 0.45) < 0.24)
    colour = mix(colour, colour * 0.55 + np.array(LIGHT[form]) * 0.45, 0.45 * glint * step(0.25, 0.9, luck) * scaled * (1 - 0.75 * dark))
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.94, 0.97, 1.0, 1.03, 1.0, 0.95, 0.93, 0.96])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, (52, 48, 58), 0.60 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.07) & (k > 1.4) & (k < 5.6)))
    colour = mix(colour, (60, 58, 58), 0.40 * step(0.035, 0.012, t) * (d > 24) * (d < 72) + 0.35 * step(0.965, 0.99, t) * (d > 45) * (d < 72))
    return np.where(head[..., None], paint_head(d, y, k, ring, t, form), colour)


def paint_head(d, y, k, ring, t, form):
    """Smooth: lips, cheek, the edges of the gill cover, the nostril, the root of the first bar and the spot on the gill cover."""
    female = form == "female"
    shade, light = SHADE[form], LIGHT[form]
    colour = ramp(t, TONES, HEAD[form])
    colour *= (1 + 0.06 * (noise(d * 0.3, y * 0.3, 7) - 0.5))[..., None]
    sides = step(0.97, 0.86, t)
    # Behind the bone of the cheek the ground is that of the flank already.
    colour = mix(colour, ramp(t, TONES, SKIN[form]), 0.75 * step(18.5, 24.0, d) * step(0.86, 0.76, t))
    colour = mix(colour, (226, 214, 170) if female else (170, 176, 184), 0.50 * sides * step(4.4, 1.2, np.hypot(d - 15.2, (y + 1.4) * 1.0)))
    # Relief: the edge of the front gill cover.
    edge = [(18.4, 6.6), (19.9, 2.4), (19.9, -2.4), (18.8, -5.8), (16.4, -8.2), (12.8, -8.4)]
    line, _ = polyline_distance(d, y, edge)
    behind = d > np.interp(y, [-8.4, -8.2, -5.8, -2.4, 2.4, 6.6], [12.8, 16.4, 18.8, 19.9, 19.9, 18.4])
    colour = mix(colour, shade, 0.60 * sides * step(0.65, 0.22, line) * step(12.4, 16.0, d))
    colour = mix(colour, light, 0.38 * sides * behind * step(0.5, 0.8, line) * step(2.0, 0.9, line))
    # The rays under the throat shine turquoise.
    throat = step(0.74, 0.84, t) * step(8.0, 13.0, d)
    colour = mix(colour, (96, 200, 214) if female else (76, 142, 152), 0.65 * throat)
    fold, _ = polyline_distance(d, y, [(25.0, -8.6), (20.5, -9.4), (14.0, -7.8), (9.0, -6.0)])
    colour = mix(colour, shade, 0.50 * step(0.55, 0.18, fold))
    # Bars.
    tone = np.array(BAR[form], float)
    strength = 0.90 if female else 0.72
    colour = mix(colour, tone, strength * bars(d, y))
    sd, sy, rd, ry = GILL_SPOT
    colour = mix(colour, tone, strength * step(1.12, 0.84, np.hypot((d - sd - 0.10 * (y - sy)) / rd, (y - sy) / ry)))
    low = np.hypot((d - 23.6) / 1.7, (y + 4.6) / 2.0)
    colour = mix(colour, tone, 0.55 * strength * step(1.15, 0.7, low))
    # A dusky bridge between the eyes, and one from the eye to the nape.
    colour = mix(colour, (72, 70, 62), (0.55 if female else 0.40) * step(2.2, 1.0, np.abs(d - 13.4 - 0.25 * (y - 12))) * step(9.4, 11.0, y))
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, range(POINTS), GILLS) - d
    colour = mix(colour, light, 0.60 * ((rim < 1.25) & (rim > 0.40) & (k > 2.1) & (k < 5.6)))
    colour = mix(colour, (48, 44, 52), 0.75 * ((rim <= 0.40) & (k > 1.5) & (k < 5.8)))
    # Lips: thick and pale, with the fold of the upper jaw behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [1.0, 2.8, 5.4], [1.75, 1.55, 0.9])
    upper = (y >= cleft - 0.25) & (d < 5.8)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (212, 204, 194) if female else (172, 178, 186), 0.80 * lip * step(5.6, 4.0, d))
    colour = mix(colour, shade, 0.45 * (upper & ~lip & (y < cleft + height + 0.42) & (d < 4.4)))
    colour = mix(colour, MOUTH_LINE, 0.85 * ((np.abs(y - cleft) < 0.26) & (d < 5.8)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (76, 70, 68), 0.55 * step(1.45, 1.10, socket))
    return mix(colour, (52, 46, 44), 0.80 * (np.hypot(d - 6.9, y - 6.0) < 0.40))


def paint_jaw(mask, attrs, form):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    lip, chin, throat = {"female": ((212, 204, 194), (196, 190, 178), (152, 204, 210)), "male": ((172, 178, 186), (146, 154, 164), (112, 156, 164))}[form]
    colour = ramp(k, [0.0, 0.8, 1.2, 2.0, 3.0], [lip, lip, chin, chin, throat])
    colour = mix(colour, SHADE[form], 0.40 * (np.abs(k - 0.95) < 0.12) * step(0.4, 1.4, d) * step(5.2, 4.0, d))     # fold under the lower lip
    return mix(colour, MOUTH_LINE, 0.7 * (k < 0.10))


def paint_eye(mask, attrs, form):
    """Large black pupil in a narrow pale ring, a dark iris round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    iris = [(124, 98, 104), (62, 50, 58)] if form == "female" else [(128, 84, 66), (60, 48, 50)]
    ring = [(244, 226, 232), (196, 172, 206)] if form == "female" else [(246, 196, 144), (206, 150, 108)]
    colour = ramp(b / EYE["radius"], [-0.9, 0.9], iris)
    colour = np.where((radius > 1.0)[..., None], (92, 86, 84), colour)
    colour = np.where((radius < 0.66)[..., None], ramp(b / EYE["radius"], [-0.6, 0.6], ring), colour)
    colour = np.where((radius < 0.52)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.58), np.abs(b - 0.62)) < 0.30)[..., None], (240, 244, 248), colour)


THIN = 0.24                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.6, 1.1, m.gap) * step(0.03, 0.15, m.along))


def dots(m, p, first, spacing=2.3):
    """Rows of dots on the membranes, set off from ray to ray."""
    way = (p - first) / spacing + 0.5 * (m.cell % 2)
    return (np.abs(m.across - 0.5) < 0.24) & (np.abs(way % 1 - 0.5) < 0.20)


def base_of(m, rays):
    """The place on the back or belly from which each point of a fin rises."""
    return np.interp(m.position * (m.count - 1), range(m.count), [ray[0][0] for ray in rays])


def paint_dorsal(m, mask, p, q, form, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`. The bars of the flank run out in its foot."""
    rays, female = dorsal_rays(form), form == "female"
    foot_d = base_of(m, rays)
    along = np.clip(m.along, 0, 1)
    spiny = step(66.0, 62.5, foot_d)
    if female:
        colour = ramp(along, [0.0, 0.35, 0.62, 0.90], [(134, 134, 120), (126, 146, 122), (120, 206, 172), (168, 230, 198)])
        colour = mix(colour, (176, 174, 184), 0.70 * step(36, 27, foot_d))      # in front plain grey, clear in life
        soft = ramp(along, [0.0, 0.3, 0.6, 1.0], [(196, 196, 66), (206, 212, 74), (158, 164, 92), (118, 124, 100)])
    else:
        colour = ramp(along, [0.0, 0.35, 0.65, 0.92], [(116, 120, 128), (122, 130, 134), (134, 164, 156), (150, 176, 168)])
        colour = mix(colour, (150, 152, 162), 0.60 * step(36, 27, foot_d))
        soft = ramp(along, [0.0, 0.4, 1.0], [(120, 124, 134), (112, 116, 128), (82, 84, 96)])
    colour = mix(soft, colour, spiny)
    dark = np.zeros(p.shape)
    for line in BARS[1:7]:
        dark = np.maximum(dark, step(line[0][2] + 0.6, line[0][2] - 0.6, np.abs(foot_d - line[0][0] - 0.4)))
    colour = mix(colour, BAR[form], (0.82 if female else 0.62) * dark * step(0.72, 0.40, along) * step(68, 64, foot_d))
    colour = lined(colour, m, (74, 76, 70) if female else (66, 68, 78), 0.55)
    if female:
        gold = (np.abs(m.across - 0.55) < 0.34) & (np.abs(along - np.interp(foot_d, [46, 64], [0.42, 0.28])) < 0.16 * paintkit.cell_random(m.cell, 0, 3)) & (foot_d > 46) & (foot_d < 66)
        colour = mix(colour, (255, 206, 52), 0.80 * gold)
    else:
        colour = mix(colour, (206, 220, 232), 0.42 * dots(m, p, 66) * (foot_d > 64.5) * (along > 0.12) * (along < 0.72))
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays[:SPINES + 3]])
    hem = np.where(m.cell < SPINES - 1, 1 - m.across * 0.13 - along, 1) < 0.10
    colour = mix(colour, (40, 40, 48), 0.85 * ((edge < 0.45) | hem) * (m.cell < SPINES + 3))
    # The membrane is notched behind the tip of each spine.
    limit = np.where(m.cell < SPINES - 1, 1 - 0.15 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    ahead = p < 24 + 0.45 * (q - top(24))       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > 24.2) & (p < rays[-1][0][0])
    colour = np.where((root & (m.cell < 0))[..., None], (96, 96, 90), colour)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, root | shown & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1)) & ~ahead


def paint_anal(m, mask, p, q, form):
    """The female's is yellow at its foot and turquoise at its edge, the male's grey with a warm tinge and rows of pale dots."""
    rays, female = anal_rays(form), form == "female"
    foot_d = base_of(m, rays)
    along = np.clip(m.along, 0, 1)
    soft = step(61, 65, foot_d)
    if female:
        colour = mix(ramp(along, [0.0, 0.25, 0.5, 0.8], [(176, 168, 140), (222, 212, 84), (104, 206, 180), (92, 208, 222)]),
                     ramp(along, [0.0, 0.3, 0.6, 1.0], [(222, 218, 62), (190, 216, 76), (96, 194, 150), (76, 170, 176)]), soft)
    else:
        colour = mix(ramp(along, [0.0, 0.5, 1.0], [(164, 152, 150), (156, 146, 146), (126, 124, 134)]),
                     ramp(along, [0.0, 0.4, 1.0], [(124, 126, 136), (112, 116, 128), (80, 82, 94)]), soft)
    dark = np.zeros(p.shape)
    for line in BARS[3:7]:
        dark = np.maximum(dark, step(line[-1][2] + 0.5, line[-1][2] - 0.5, np.abs(foot_d - line[-1][0] - 0.3)))
    colour = mix(colour, BAR[form], (0.72 if female else 0.50) * dark * step(0.55, 0.25, along))
    colour = lined(colour, m, (52, 104, 104) if female else (68, 68, 78), 0.55)
    if not female:
        colour = mix(colour, (206, 220, 232), 0.42 * dots(m, p, 66) * (foot_d > 63) * (along > 0.12) * (along < 0.72))
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays[:ANAL_SPINES + 3]])
    colour = mix(colour, (36, 52, 72) if female else (42, 42, 52), 0.80 * (edge < 0.42))
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.18 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.05 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    return colour, m.inside & (m.along <= limit)


def paint_caudal(m, mask, p, q, form):
    """The last bar ends in the root of the fin. The female's has bright yellow rays in the middle, the male's rows of pale dots."""
    female, h = form == "female", q - AXIS
    if female:
        colour = ramp(p, [80, 86, 93, 100], [(190, 178, 92), (186, 178, 112), (166, 164, 124), (142, 148, 136)])
        colour = lined(colour, m, (112, 108, 74), 0.55)
        shine = (m.ray < THIN + 0.12) * step(82, 84, p) * step(95, 88, p) * step(9.5, 5.5, np.abs(h))
        colour = mix(colour, (250, 228, 58), 0.75 * shine)
    else:
        colour = ramp(p, [80, 88, 100], [(126, 130, 142), (130, 136, 148), (108, 114, 126)])
        colour = lined(colour, m, (70, 72, 84), 0.60)
        colour = mix(colour, (212, 224, 234), 0.42 * dots(m, p, 80, 2.6) * (p > 83.5) * (p < 95.5))
    colour = mix(colour, BAR[form], (0.92 if female else 0.80) * step(83.8, 82.6, p + 0.10 * np.abs(h)))
    rays = caudal_rays()
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    colour = mix(colour, (70, 78, 88) if female else (60, 62, 74), 0.65 * (edge < 0.55))
    colour = mix(colour, (84, 82, 74) if female else (66, 68, 80), 0.50 * step(0.9, 0.5, np.minimum(m.position, 1 - m.position) * 16) * (p > 82))
    return colour, m.inside & (m.along <= 1 - 0.018 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pectoral(m, mask, p, q, form):
    """Clear in life: here close to the tone of the flank behind it, with darker rays."""
    female = form == "female"
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(176, 170, 168), (190, 186, 174), (196, 194, 178), (186, 188, 178)] if female else [(140, 144, 156), (150, 156, 168), (152, 160, 172), (140, 148, 160)])
    # Bars and copper scales of the flank shine through it.
    dark = np.maximum(step(2.6, 1.6, np.abs(p - 10.8)), step(2.4, 1.5, np.abs(p - 18.6)))
    if female:
        colour = mix(colour, COPPER, 0.42 * step(5.0, 8.0, p + 1.5 * (paintkit.cell_random(m.cell, 0, 9) - 0.5)) * step(3.0, 1.0, q))
    colour = mix(colour, BAR[form], (0.36 if female else 0.26) * dark)
    colour = lined(colour, m, (116, 110, 90) if female else (82, 86, 98), 0.62)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m, mask, p, q, form):
    female = form == "female"
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(156, 158, 142), (118, 142, 108), (76, 118, 104), (46, 62, 66)] if female else [(118, 120, 130), (98, 102, 114), (78, 82, 94), (48, 50, 62)])
    colour = lined(colour, m, (62, 84, 76) if female else (62, 64, 76), 0.60)
    (foot, spine), (_, tip) = pelvic_rays(form)[:2]
    front, _ = polyline_distance(p, q, [foot, spine])
    colour = mix(colour, (120, 206, 208) if female else (164, 186, 204), 0.80 * (front < 0.45))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


PLAIN = {"female": {"mouth": (186, 140, 130), "gills": (92, 78, 82)}, "male": {"mouth": (160, 126, 126), "gills": (74, 70, 80)}}


def paint(model, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs, form)[mask], True
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, SPINES + SOFT),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, RAYS[name](form)), mask, p, q, form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 24))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its ground: the pectoral fins scull by turns, the tail only trails after.
    idle = animkit.Clip(2.6, 64)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.7, 50), ("tail", 3.2, 100), ("caudal_fin", 5.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-15 + 22 * sine(phase, 4, l)), s * 14 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second that swell and ebb, while the pectoral fins go on sculling.
    swim = animkit.Clip(2.0, 64)
    for bone, degrees, lag in (("body", -1.4, 0), ("rear", 4.2, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 160)):
        swim.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * (0.80 + 0.28 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-1 + 16 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 4))
    fold_dorsal(swim, 1.8, 1.4)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.0, 50), ("tail", 15.5, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 9, sign * 6))
    fold_dorsal(dart, 5.0, 4.2)
    dart.hold("anal_fin", "position", (0, 2.0 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 3) + 8.0 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -20), ("caudal_fin", -18)):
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
    own = sum(len(mesh.faces) for mesh in fish.male.values())
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the male {own} more")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, sex)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
