"""Princess cichlid (Neolamprologus brichardi) of Lake Tanganyika: model, texture and animations.

    python tools/species/princess_cichlid.py            writes the three asset files
    python tools/species/princess_cichlid.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the ends
of the threads of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and that tip
lies at SNOUT. Proportions are measured from photographs of living fish from the side: the body is 23 % of
the length deep, the scales end at 64 %, and all behind that is the lyre of the tail.

So small a fish gets few faces. They are spent on the round cross-section, the head with the step behind its
gill cover and the eye. The threads of the fins cost nearly nothing: each lies on one long, narrow sheet from
which the texture cuts it out, curved and tapering.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "princess_cichlid"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.8           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 16.4            # height of the snout, which puts the tips of anal and caudal fin at 0


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.1, 1.3),
    (1.0, 2.0, -1.8, 1.8),
    (2.4, 3.3, -2.9, 2.5),
    (4.2, 4.8, -4.3, 3.2),
    (7.5, 7.4, -6.2, 4.1),
    (11.0, 9.6, -7.7, 4.8),
    (14.0, 10.8, -8.6, 5.2),
    (17.0, 11.6, -9.3, 5.5),
    (22.0, 12.4, -10.0, 5.8),
    (28.0, 12.6, -10.4, 5.8),
    (34.0, 12.1, -10.3, 5.4),
    (40.0, 10.9, -9.8, 4.8),
    (45.0, 9.3, -8.6, 4.1),
    (50.0, 7.3, -7.1, 3.4),
    (55.0, 5.3, -5.8, 2.7),
    (59.0, 4.2, -5.0, 2.2),
    (64.0, 3.9, -4.7, 1.5),
    (69.0, 4.0, -4.8, 0.0),
])
MOUTH_CORNER = 4.2
JOINTS = (40.0, 55.0, 64.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.4                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The flank is widest below its middle, so that most of it gets some of the light from above.
BODY_SHAPE = [(0.43, 0.038), (0.82, 0.235), (1.00, 0.57), (0.72, 0.905)]
REAR_SHAPE = [(0.46, 0.045), (0.83, 0.240), (1.00, 0.56), (0.72, 0.895)]
TAIL_SHAPE = [(0.54, 0.065), (0.86, 0.250), (1.00, 0.54), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.45, 0.75, 0.60, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very front, sloping down as steeply as the forehead rises."""
    return SNOUT + 0.2 - np.asarray(d) * 0.45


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


FOREHEAD_AT, CHEEK_AT = 10.0, 16.5
GILLS = [19.4, 20.6, 23.4, 23.7, 20.8, 17.2]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.02), (0.80, 0.12), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 15.0, 13.6], [(0.42, 0.025), (0.79, 0.150), (1.0, 0.60), (0.72, 0.89)])
    # The ring between them bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    forehead = section(FOREHEAD_AT, [(0.44, 0.022), (0.84, 0.10), (1.0, 0.56), (0.72, 0.88)])
    for k in (2, 3):
        forehead[k] = corner[k] + (cheek[k] - corner[k]) * (FOREHEAD_AT - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section(GILLS, [(0.44, 0.036), (0.82, 0.215), (1.0, 0.57), (0.73, 0.905)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(69.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (-2.2, -1.0, 0.0, 0.4, -0.8, -2.2)
    end[:, 0] = (0, 0.28, 0.32, 0.32, 0.28, 0)     # a hair off the fin, or the two would flicker through each other
    tip = snout(0.6, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.4, 0.25, 0.1)      # the lips are the foremost part of the upper jaw
    return [
        tip,
        snout(2.4, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        forehead,
        cheek,
        gill,
        shoulder,
        section(31.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(48.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11
EYE = dict(d=10.6, y=SNOUT + 2.9, radius=2.7)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (2, 88), "dorsal_2": (120, 88), "dorsal_1": (120, 138), "anal": (120, 178), "pelvic": (2, 190),
          "pectoral": (198, 2), "eye": (198, 50), "jaw": (226, 50), "mouth": (198, 78), "gills": (206, 78)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 18, 8            # rays of the dorsal fin
SPLIT = 12                      # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Spines that rise quickly to an even height, then soft rays that run out into a point over the tail."""
    spines = spread([(19.9, 14.6), (21.4, 16.8), (23.8, 18.7), (27.0, 19.8), (31.0, 20.1), (38.0, 19.0), (46.0, 17.0), (53.0, 15.0), (57.5, 14.0)], SPINES)
    upper = [(60.0, 13.6), (63.0, 13.3), (66.0, 13.2)]
    lower = spread([(66.0, 13.2), (62.4, 9.2), (60.2, 6.9), (58.6, 5.0)], 6)[1:]
    bases = np.concatenate([17.8 + 22.2 / SPLIT * np.arange(SPINES), np.linspace(50.8, 57.4, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, upper, lower]))]


ANAL_SPINES = 6


def anal_rays():
    """Six spines and six soft rays, drawn out behind like the dorsal fin above."""
    tips = [(42.4, -11.6), (44.6, -12.4), (47.0, -13.1), (49.8, -13.7), (52.8, -14.2), (55.8, -14.6), (59.0, -14.9), (63.4, -15.2), (62.4, -12.9), (61.2, -11.0), (59.8, -9.3), (58.2, -7.8)]
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(39.6, 56.6, len(tips)), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A fan, longest above its middle."""
    rays = []
    for t in np.linspace(1, -1, 10):
        length, angle = np.interp(t, [-1, -0.6, 0, 0.5, 1], [7.6, 10.6, 14.0, 15.2, 13.6]), np.radians(20 * t - 3)
        base = np.array([0.0, 1.8 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    """A spine and five soft rays, the first of them drawn out into the thread."""
    tips = [(10.0, 1.9), (15.0, 1.7), (11.0, -0.4), (8.8, -1.6), (7.0, -2.4), (5.4, -2.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.0, -1.0, 6), tips)]


# The threads: their course, from inside the fin to the end, and how wide they are on either side of it.
# Three quarters of a texel would tear into dots, so they never get thinner than one.
THREADS = {"dorsal": [(60.0, 13.45), (66.0, 13.1), (70.0, 13.0), (74.0, 12.6), (76.6, 11.9)],
           "anal": [(57.0, -14.6), (63.4, -15.0), (67.0, -15.45), (70.0, -15.7), (73.0, -15.6)],
           "pelvic": [(8.0, 1.45), (15.0, 1.5), (19.0, 1.15), (22.6, 0.4)]}
THREAD_WIDTH = (0.42, 0.24)

# The lyre of the tail: height of its outer and its inner edge above the middle, at each length.
OUTER = ([61.0, 64.0, 67.0, 71.0, 76.0, 81.0, 86.0, 91.0, 96.0, 100.0], [4.3, 4.7, 5.9, 8.2, 10.8, 12.8, 14.0, 14.6, 14.65, 14.1])
INNER = ([76.6, 77.2, 78.8, 81.0, 84.0, 87.5, 91.5, 96.0, 100.0], [0.0, 2.4, 5.4, 8.4, 10.9, 12.7, 13.75, 14.0, 13.55])

# The sheets on the midline from which these fins are cut: in dorsal and anal fin heights from the snout, in the tail from its middle.
SHEETS = {
    "dorsal_1": [[(16.6, 10.0), (28.0, 10.4), (33.0, 21.2), (22.0, 20.4)], [(28.0, 10.4), (43.0, 8.0), (49.0, 17.8), (33.0, 21.2)]],
    "dorsal_2": [[(37.0, 8.4), (50.0, 5.0), (56.0, 16.0), (43.0, 19.4)], [(50.0, 5.0), (59.6, 2.8), (67.0, 11.6), (56.0, 16.0)],
                 [(56.0, 16.0), (67.0, 11.6), (77.4, 11.0), (77.4, 13.2)]],
    "anal": [[(37.6, -8.0), (49.0, -5.6), (52.0, -15.4), (41.0, -12.9)], [(49.0, -5.6), (59.8, -3.6), (64.4, -13.2), (52.0, -15.4)],
             [(52.0, -15.4), (64.4, -13.2), (73.6, -15.0), (73.6, -16.4)]],
    "caudal": [[(p, sign * q) for p, q in quad] for sign in (1, -1)
               for quad in ([(60.5, 0.0), (60.5, 5.2), (78.6, 14.0), (78.6, 0.0)], [(78.6, 3.8), (78.6, 14.0), (100.4, 15.6), (100.4, 12.6)])],
    "pelvic": [[(-1.6, 1.6), (-1.6, -1.6), (7.6, -3.6), (10.0, 2.6)], [(10.0, 2.6), (7.6, -3.6), (23.0, -0.4), (23.0, 1.2)]],
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.1, SNOUT - 3.2, z(24.6)])
PECTORAL_ALONG = unit([0.36, -0.08, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 9.3, z(24.0)])
PELVIC_ALONG = unit([0.14, -0.21, 0.96])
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
    model.bone("root", None, (0, SNOUT + 2, 0))
    body = model.bone("body", "root", (0, SNOUT + 2, z(28)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(18)), z(18)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(40)), z(40)))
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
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
# The game halves the light on a flank that faces east or west, so the beige is painted lighter than it
# is in life; the back, which always lies in the light, carries its deeper tone.

BLACK = (22, 18, 24)
BLUE = (136, 212, 255)          # the lines on the cheek
HEM = (206, 234, 255)           # the bluish white edge of the fins and their threads
SKIN = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.66, 0.82, 1.00],
        [(148, 134, 120), (162, 147, 133), (192, 176, 163), (214, 199, 190), (225, 211, 206), (230, 219, 218), (238, 231, 232), (246, 242, 240)])
SHADE = (150, 118, 112)         # a crease or the edge of a scale
LIGHT = (250, 238, 236)         # and where bone or scale catch the light

ROW_ZERO = AXIS + 0.2           # the row that ends in the middle of the tail
ROW_WIDTH = ([22, 40, 64], [2.05, 1.90, 1.45])
COLUMN = 1.80                   # length of a scale


def scale_place(d, h):
    row = (ROW_ZERO - h) / np.interp(d, *ROW_WIDTH)
    number = np.round(row)
    along = d / COLUMN + 0.5 * (number % 2)
    return number, np.floor(along), (row - number) * 2, along - np.floor(along)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, *SKIN)
    colour *= (1 + 0.05 * (noise(d * 0.18, t * 6, 1) - 0.5))[..., None]     # large, soft clouds
    # Lavender on the shoulder, warm orange towards the tail.
    colour = mix(colour, (204, 190, 222), 0.38 * step(20, 26, d) * step(46, 32, d) * step(0.12, 0.3, t) * step(0.9, 0.7, t))
    colour = mix(colour, (236, 190, 146), 0.38 * step(42, 60, d) * step(0.10, 0.25, t) * step(0.95, 0.75, t))
    # The skin of the tail stalk takes on the tone of the fin before it ends there.
    colour = mix(colour, (222, 192, 154), 0.75 * step(61, 66, d))
    # Scales: pale in the middle, a little deeper along the free edge, an arc that opens towards the head.
    number, column, across, cx = scale_place(d, h)
    scaled = (~head) * step(0.05, 0.13, t) * step(0.95, 0.82, t) * step(69, 67, d)
    bow = cx + 0.40 * across ** 2
    colour = mix(colour, SHADE, 0.22 * ((bow > 0.78) & (bow < 1.14)) * scaled)
    colour = mix(colour, LIGHT, 0.20 * ((bow > 0.30) & (bow < 0.72)) * scaled)
    # The orange dot at the foot of each scale, clearest on the hind half.
    dot = (np.abs(across) < 0.50) & (cx < 0.24)
    colour = mix(colour, (226, 142, 66), 0.50 * dot * scaled * step(30, 48, d) * step(0.22, 0.36, t) * step(0.88, 0.72, t))
    # Form: the upper flank catches the light, back and lower flank turn away from it.
    colour *= np.interp(t, [0, 0.06, 0.2, 0.40, 0.62, 0.80, 0.92, 1], [0.93, 0.96, 0.99, 1.02, 1.0, 0.96, 0.94, 0.97])[..., None]
    # Shadow behind the gill cover and where the fins stand on the body.
    colour = mix(colour, (132, 104, 104), 0.55 * ((ring > GILL_RING + 0.9) & (ring < GILL_RING + 1.10) & (k > 1.4) & (k < 4.6)))
    colour = mix(colour, SHADE, 0.40 * step(0.045, 0.015, t) * (d > 17.5) * (d < 58) + 0.30 * step(0.955, 0.985, t) * (d > 40) * (d < 58))
    return paint_face(colour, d, y, k, ring, t)


# The marks on the head: the bar behind the eye and the crescent on the gill cover form a T that lies on its side.
BAR = [(12.6, 2.6), (15.6, 1.9), (18.4, 0.9)]
CRESCENT = [(21.9, 2.3), (21.9, 0.2), (20.9, -2.9)]
SPOT = (19.6, 4.2)


def paint_face(colour, d, y, k, ring, t):
    """Lips, cheek with its blue lines, the black marks, the yellow spot and the edge of the gill cover."""
    head, sides = ring <= GILL_RING, step(0.97, 0.86, t)
    # The cheek below the eye is pale and silvery.
    cheek = head * step(0.6, -1.6, y) * step(4.2, 6.5, d) * step(1.0, 0.9, t)
    colour = mix(colour, (236, 240, 250), 0.85 * cheek)
    # Bluish lips.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0.6, 2.4, 4.2], [1.15, 1.10, 0.8])
    upper = head & (y >= cleft - 0.25) & (d < 4.7)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (206, 200, 222), 0.75 * lip)
    colour = mix(colour, SHADE, 0.55 * (upper & ~lip & (y < cleft + height + 0.45)))
    colour = mix(colour, (74, 56, 62), 0.85 * (head & (np.abs(y - cleft) < 0.26) & (d < 4.8)))
    # Lines on the cheek: blue ones, with faint yellow between them.
    for line, tone, strength, wide in (([(5.2, -2.2), (7.6, -1.3), (10.6, -1.0), (13.6, -0.6), (16.4, -1.0)], BLUE, 0.95, 0.40),
                                       ([(6.0, -3.6), (9.0, -2.9), (12.6, -2.9), (15.6, -3.4)], (240, 206, 112), 0.65, 0.34),
                                       ([(7.0, -5.0), (10.0, -4.5), (13.6, -4.7), (17.0, -5.0)], BLUE, 0.60, 0.36),
                                       ([(13.6, 4.8), (15.6, 4.9), (17.4, 5.4)], BLUE, 0.75, 0.34)):
        away, _ = polyline_distance(d, y, line)
        broken = 0.55 + 0.45 * (noise(d * 0.9, y * 0.3, 17) > 0.36)     # rows of dots in life, not drawn with a ruler
        colour = mix(colour, tone, strength * broken * (head & (away < wide)) * sides)
    # The T, with bright blue beside it.
    bar, along = polyline_distance(d, y, BAR)
    crescent, down = polyline_distance(d, y, CRESCENT)
    wide, tall = np.interp(along, [0, 1], [0.95, 1.15]), np.interp(down, [0, 0.5, 1], [0.85, 1.05, 0.70])
    beside = np.minimum(bar - wide, crescent - tall)
    colour = np.where((head & (beside < 0.55) & (d > 13.2))[..., None], BLUE, colour)
    colour = np.where((head & (beside < 0.0))[..., None], BLACK, colour)
    spot = np.hypot((d - SPOT[0]) / 1.75, (y - SPOT[1]) / 1.25)
    colour = np.where((head & (spot < 1.0))[..., None], (255, 200, 34), colour)
    # The rim of the gill cover: a light seam before the dark crease.
    rim = np.interp(k, [0, 1, 2, 3, 4, 5], GILLS) - d
    colour = mix(colour, (226, 240, 252), 0.85 * (head & (rim < 0.85) & (rim > 0.32) & (k > 2.0) & (k < 4.9)))
    colour = mix(colour, (120, 92, 96), 0.70 * (head & (rim <= 0.32) & (k > 1.5) & (k < 4.9)))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (138, 116, 116), 0.45 * head * step(1.45, 1.15, socket) * (beside > 0))
    return mix(colour, (96, 78, 76), 0.75 * (head & (np.hypot(d - 5.6, y - 3.4) < 0.36)))


def paint_jaw(mask, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(208, 202, 224), (214, 206, 222), (228, 222, 230), (240, 234, 234)])
    colour = mix(colour, SHADE, 0.50 * (np.abs(k - 0.62) < 0.15) * step(0.6, 1.6, d))      # fold under the lower lip
    return mix(colour, (74, 56, 62), 0.6 * (k < 0.08))


def paint_eye(mask, attrs):
    """Black pupil in a fine silvery ring, then the broad blue iris, dark at its rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.array((40, 52, 78), float), (*a.shape, 3)).copy()
    colour = np.where((radius < 0.92)[..., None], ramp(b / EYE["radius"], [-0.8, 0.0, 0.8], [(74, 150, 214), (52, 122, 196), (92, 178, 236)]), colour)
    colour = np.where((radius < 0.60)[..., None], (214, 212, 206), colour)
    colour = np.where((radius < 0.47)[..., None], (10, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.50)) < 0.25)[..., None], (240, 246, 252), colour)


THIN = 0.20                     # half a ray


def lined(colour, m, tone, strength):
    """Draws the rays, where they stand far enough apart to be told from the membrane."""
    return mix(colour, tone, strength * (m.ray < THIN) * step(0.6, 1.0, m.gap) * step(0.03, 0.15, m.along))


def dotted(m, p, length=1.5):
    """Pale dots between the rays, in rows that shift from one membrane to the next."""
    return (np.abs(m.across - 0.5) < 0.30) & (np.abs((p / length + 0.5 * (m.cell % 2)) % 1 - 0.5) < 0.27)


def thread(name, p, q):
    """Whether a texel belongs to the thread of a fin."""
    away, along = polyline_distance(p, q, THREADS[name])
    return away < np.interp(along, [0.3, 1.0], THREAD_WIDTH)


def paint_dorsal(p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: a veil of yellowish grey with pale dots
    behind, a yellow-orange tint below its edge, and a bluish white hem that is notched behind the tip of each spine."""
    rays = dorsal_rays()
    m = paintkit.FinMap(p, q, rays)
    base = np.array([ray[0] for ray in rays])
    edge, _ = polyline_distance(p, q, [ray[1] for ray in rays[:SPINES + 3]])
    colour = ramp(q - top(p), [0.0, 1.5, 4.5, 8.0], [(186, 166, 146), (208, 194, 166), (222, 208, 172), (230, 208, 152)])
    colour = lined(colour, m, (168, 142, 116), 0.45)
    colour = mix(colour, (226, 236, 236), 0.60 * dotted(m, p) * step(38, 48, p) * step(0.12, 0.25, m.along))
    colour = mix(colour, (246, 188, 86), 0.42 * step(2.4, 1.2, edge) * step(62, 52, p))
    colour = np.where((edge < np.interp(p, [19, 24, 60], [0.45, 0.70, 0.70]))[..., None], HEM, colour)
    limit = np.where(m.cell < SPINES - 1, 1 - 0.10 * (m.cell > 0) * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.2) & (p > 18.0) & (p < base[-1, 0])
    colour = np.where((root & (m.cell < 0))[..., None], (176, 154, 136), colour)
    (foot, low), (tip, high) = rays[0]
    behind = p >= foot + (q - low) * (tip - foot) / (high - low) - 0.15     # nothing stands in front of the first spine
    alpha = root | behind & (m.cell >= first) & (m.cell <= last) & ((m.along <= limit) | (m.ray < THIN) & (m.along <= 1))
    if last > SPLIT:
        tail = thread("dorsal", p, q - SNOUT)
        colour, alpha = np.where((tail & (p > 60))[..., None], HEM, colour), alpha | tail
    return colour, alpha


def paint_anal(p, q):
    rays = anal_rays()
    m = paintkit.FinMap(p, q, rays)
    edge, _ = polyline_distance(p, q, [rays[0][0], *(tip for _, tip in rays[:8])])
    colour = ramp(bot(p) - q, [0.0, 1.5, 5.0, 9.0], [(214, 196, 184), (218, 206, 184), (226, 214, 180), (228, 220, 196)])
    colour = lined(colour, m, (176, 156, 134), 0.45)
    colour = mix(colour, (232, 242, 244), 0.60 * dotted(m, p) * step(44, 50, p) * step(0.12, 0.25, m.along))
    limit = np.where(m.cell < ANAL_SPINES - 1, 1 - 0.09 * np.clip(m.across, 0, 1), 1 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    tail = thread("anal", p, q - SNOUT)
    colour = np.where(((edge < 0.70) | tail)[..., None], HEM, colour)
    # The short last rays claim some texels behind the fin too; its hind edge cuts them off.
    hind = np.array([*(tip for _, tip in rays[7:]), rays[-1][0]])
    ahead = p <= np.interp(q, hind[:, 1], hind[:, 0]) + 0.15
    return colour, m.inside & (m.along <= limit) & ahead | tail


def paint_caudal(p, q):
    """The lyre. Its rays are drawn at even shares of the height of a lobe, so they bend with it."""
    p = p + np.where(q < AXIS, 1.6 * step(80, 98, p), 0)        # the lower thread is a little shorter
    height, high = np.abs(q - AXIS), np.interp(p, *OUTER)
    low = np.where(p < INNER[0][0], -1.0, np.interp(p, *INNER))
    alpha = (height <= high) & (height >= low) & (p <= OUTER[0][-1])
    colour = ramp(p, [61, 66, 72, 84], [(228, 186, 146), (222, 194, 156), (222, 208, 170), (222, 220, 200)])
    ray = height / high * 7
    space = np.abs(ray - np.floor(ray) - 0.5)
    colour = mix(colour, (178, 148, 118), 0.45 * ((space > 0.5 - THIN * 7 / high) & (high > 4.8)) * step(63, 66, p))
    dots = (space < 0.30) & (np.abs((p / 1.7 + 0.5 * (np.floor(ray) % 2)) % 1 - 0.5) < 0.27)
    colour = mix(colour, (240, 246, 240), 0.62 * dots * step(65, 69, p) * step(1.6, 2.6, high - low))
    # The outer edge is white all along, and so is the whole thread.
    white = (high - height) / 1.12 < np.interp(p, [63, 68, 80], [0.35, 0.62, 0.85])
    return np.where(((white & (p > 63.5)) | (high - low < 1.5))[..., None], HEM, colour), alpha


def paint_pectoral(p, q):
    """Clear in life: here close to the tone of the flank behind it, so that it reads as a veil and not as a plate."""
    m = paintkit.FinMap(p, q, pectoral_rays())
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(214, 190, 178), (226, 208, 202), (232, 218, 216), (238, 230, 232)])
    colour = lined(colour, m, (182, 156, 152), 0.60)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(p, q):
    """Pale, with a white leading edge that runs out into the thread."""
    rays = pelvic_rays()
    m = paintkit.FinMap(p, q, rays)
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(218, 200, 192), (214, 206, 196), (220, 220, 212)])
    colour = lined(colour, m, (178, 160, 146), 0.50)
    front, _ = polyline_distance(p, q, [rays[0][0], rays[0][1], rays[1][1]])
    tail = thread("pelvic", p, q)
    colour = np.where(((front < 0.50) | tail)[..., None], HEM, colour) * 0.76     # it looks up into the light, unlike the other fins
    return colour, m.inside & (m.along <= 1 - 0.08 * np.sin(np.pi * np.clip(m.across, 0, 1))) | tail


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(mask, attrs)[mask], True
    for name, plain in (("mouth", (206, 160, 158)), ("gills", (128, 98, 102))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    alpha &= ~(skin & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.60 * tongues))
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
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 18))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over the rocks, as they do in their swarms: the pectoral fins scull by turns, the lyre only trails after.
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
    fold_dorsal(swim, 1.4, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 6, sign * 6))
    fold_dorsal(dart, 4.6, 3.4)
    dart.hold("anal_fin", "position", (0, 1.8 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 6.2 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
