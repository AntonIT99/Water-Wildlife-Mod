"""Barred knifejaw (Oplegnathus fasciatus): model, textures and animations.

    python tools/species/barred_knifejaw.py            writes geometry, animations and both textures
    python tools/species/barred_knifejaw.py --layout   writes a texture that shows the layout instead

A fish of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the
tips of the tail. Everything measured on the fish is written in percent of that length, because it was
read off photographs of fish lying flat: `d` behind the tip of the snout, `v` above the axis, which
runs through the middle of the tail stalk. `at` turns both into the space of the model.

The first texture shows the seven black bars of young fish and females. In old males they dissolve
into steel grey and the mouth turns black, for which anglers call them "kuchiguro"; that is the second.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "barred_knifejaw"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about a millimetre of fish
EYE_DENSITY = 100
LENGTH = 6.4
P = LENGTH / 100    # one percent of the length
BELLY = -17.8
AXIS = 0.2 - BELLY * P
THIN = 0.0085       # half the thickness of a soft ray, a good half texel
THICK = 0.015       # and of a spine


def z(d):
    return d * P - LENGTH / 2


def y_of(v):
    return AXIS + v * P


# Outline of head and trunk in percent: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 3.0, -0.6, 1.05),
    (0.8, 4.0, -1.5, 1.70),
    (2.6, 5.4, -2.8, 2.55),
    (5.0, 7.0, -4.2, 3.35),
    (7.5, 9.6, -5.7, 4.00),
    (9.8, 12.4, -7.2, 4.55),
    (12.0, 14.9, -8.7, 5.05),
    (15.0, 17.9, -10.6, 5.65),
    (18.5, 21.2, -12.6, 6.25),
    (22.0, 24.0, -14.4, 6.75),
    (26.0, 26.1, -16.1, 7.10),
    (31.0, 27.2, -17.4, 7.30),
    (36.5, 27.5, BELLY, 7.25),
    (43.0, 26.9, -17.7, 6.95),
    (49.0, 25.6, -17.2, 6.40),
    (55.5, 23.3, -15.9, 5.50),
    (61.0, 19.2, -13.0, 4.45),
    (67.0, 12.4, -8.3, 3.20),
    (73.0, 6.0, -5.2, 2.10),
    (76.5, 4.8, -4.8, 1.55),
    (80.0, 5.1, -5.1, 0.95),
])
MOUTH_TIP, MOUTH_END, MOUTH_CORNER = 1.2, -0.7, 5.0     # the short mouth slopes down to its corner
JOINTS = (55.5, 73.0, 80.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the high flat flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.34, 0.028), (0.68, 0.115), (0.92, 0.265), (1.00, 0.47), (0.87, 0.71), (0.52, 0.935)]
REAR_SHAPE = [(0.37, 0.04), (0.71, 0.14), (0.93, 0.29), (1.00, 0.48), (0.88, 0.70), (0.54, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.030, 0.040, 0.028, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet."""
    return MOUTH_TIP + d * (MOUTH_END - MOUTH_TIP) / MOUTH_CORNER


def placed(points):
    """Points (half width, v, d) in percent, in the space of the model."""
    w, v, d = np.asarray(points, float).T
    return np.stack([w * P, y_of(v), z(d)], axis=1)


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return placed([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return placed([(w, m, d), (0.90 * w, b + 0.42 * (m - b), d), (0.54 * w, b + 0.10 * (m - b), d), (0, b, d)])


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the beak is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.6], [0.050, 0.0]) * ring[:, 0] / (half_width(d) * P)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded(placed([(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.98, m, d),
                           (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.05, d), (0, m - 0.05, d)]), d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.075), (0.97, 0.20), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([15.0, 15.0, 15.0, 14.6, 14.2, 13.4, 12.0, 10.5], [(0.36, 0.025), (0.70, 0.09), (0.95, 0.225), (1.0, 0.70), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([9.8, 9.8, 9.8, 9.8, 9.8, 9.4, 8.6, 7.8], [(0.38, 0.02), (0.73, 0.075), (0.96, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (9.8 - MOUTH_CORNER) / (14.4 - MOUTH_CORNER)
    gill = section([21.8, 21.8, 21.7, 22.2, 24.0, 23.6, 19.0, 14.6], [(0.35, 0.028), (0.69, 0.115), (0.93, 0.27), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.13, 0.16, 0.20, 0.23, 0.23, 0.20, 0.16, 0.13)
    return [
        snout(0.0, [(0.50, 0.08), (0.84, 0.28), (0.99, 0.62)]),
        snout(0.8, [(0.48, 0.045), (0.82, 0.18), (0.98, 0.48)]),
        snout(2.6, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([31.0, 31.0, 31.0, 31.0, 31.2, 31.2, 30.6, 30.0], BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(67.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=10.0, v=4.9, radius=2.55 * P)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (320, 2), "eye": (466, 160), "jaw": (420, 160), "mouth": (420, 200), "gills": (432, 200),
          "pectoral": (156, 191), "pelvic": (232, 191), "dorsal_1": (2, 191), "dorsal_2": (416, 2), "anal": (320, 140)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 17           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def model_rays(rays):
    """Rays from percent into the plane of the midline, which is (z, y)."""
    return [tuple((z(d), y_of(v)) for d, v in ray) for ray in rays]


def along_path(count, stations):
    """`count` points evenly spread over a line given as (share, d, v)."""
    share, d, v = np.asarray(stations, float).T
    at = np.linspace(0, 1, count)
    return np.stack([np.interp(at, share, d), np.interp(at, share, v)], axis=1)


def dorsal_rays():
    lengths = [3.6, 6.4, 8.8, 10.2, 10.8, 10.8, 10.4, 9.7, 8.9, 8.2, 7.6, 7.2]
    leans = np.radians(np.interp(np.arange(SPINES), [0, 3, 11], [16, 22, 36]))
    rays = [((d, top(d)), (d + n * np.sin(a), top(d) + n * np.cos(a))) for d, n, a in zip(np.linspace(23.4, 54.4, SPINES), lengths, leans)]
    bases = np.linspace(57.0, 72.6, SOFT)
    tips = along_path(SOFT, [(0, 62.6, 31.0), (0.10, 66.2, 33.7), (0.18, 68.6, 34.0), (0.30, 71.0, 31.4), (0.45, 72.8, 25.6), (0.65, 74.0, 17.8), (0.85, 75.0, 11.2), (1, 75.5, 7.6)])
    return model_rays(rays + [((d, top(d)), tuple(tip)) for d, tip in zip(bases, tips)])


def anal_rays():
    spines = [((52.4, bot(52.4)), (54.6, -20.2)), ((54.3, bot(54.3)), (58.0, -22.0)), ((56.2, bot(56.2)), (61.4, -23.0))]
    bases = np.linspace(58.0, 72.4, 12)
    tips = along_path(12, [(0, 64.6, -24.0), (0.12, 68.2, -25.2), (0.22, 70.0, -24.8), (0.40, 71.6, -20.4), (0.65, 72.9, -14.0), (1, 74.8, -7.0)])
    return model_rays(spines + [((d, bot(d)), tuple(tip)) for d, tip in zip(bases, tips)])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (z, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 0.94, 1.0], [96.0, 96.6, 98.2, 99.7, 100.25, 99.7])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 5.1, 9.9, 13.2, 14.8, 15.6])
    caudal = model_rays([((79.8 + 0.4 * (1 - abs(t)), 4.7 * t), (d, v)) for t, d, v in zip(spread, far, wide)])

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # a broad rounded paddle, longest above its middle
        length = P * np.interp(t, [-1, -0.7, -0.3, 0.1, 0.45, 0.8, 1], [6.6, 9.2, 12.4, 14.8, 15.6, 14.6, 12.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-40, -9, 16]))
        base = np.array([0.02 * t, 0.115 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = np.array([(14.6, 3.6), (17.4, 2.6), (17.6, 0.6), (16.2, -1.6), (13.6, -3.6), (10.2, -4.8)]) * P
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.105, -0.105, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 8, SPINES]),
        "dorsal_2": Fin(second, [0, 3, 5, 9, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 5, 9, 14]),
        "caudal": Fin(caudal, [0, 3, 9, 15, 18], embed=0.13),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.35 * P, y_of(-4.6), z(26.4)])
PECTORAL_ALONG = unit([0.33, -0.10, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5 * P, y_of(-16.6), z(30.5)])
PELVIC_ALONG = unit([0.24, -0.42, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.83, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y_of((top(d) + bot(d)) / 2)), z(d))
    pivot = float(y_of(4.0))
    model.bone("root", None, (0, pivot, 0))
    body = model.bone("body", "root", (0, pivot, z(37)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y_of(-1.3)), z(5.6)))
    model.bone("dorsal_fin_1", "body", (0, float(y_of(top(23.4))), z(23.4)))
    model.bone("dorsal_fin_2", "rear", (0, float(y_of(top(JOINTS[0]))), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(y_of(bot(JOINTS[0]))), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y_of(MOUTH_END)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / P
        return 0.0, float(y_of((top(d) + min(bot(d), top(d) - 1)) / 2)), z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, y_of(8), z(3.5)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper beak.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.13), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):  # back and belly lie on the pivot's plane and do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.03):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below], d)
    chin = Loft([jaw_ring(0.25, 0.96, tongue=0.003), jaw_ring(1.4), jaw_ring(3.2, 1.01), jaw_ring(5.4, 1.015) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y_of(MOUTH_END)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            behind = np.mean([p[2] for p in points])
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y_of(mouth((behind + LENGTH / 2) / P)) - 0.014, behind), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y_of(EYE["v"]), z(EYE["d"])])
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

    foot, rim, dome = circle(SOCKET, -0.012), circle(EYE_RIM, 0.014), circle(0.66, 0.036)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.25, 0.03)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, in percent as above, and paints
# either the barred fish or, with `male`, the old male. The bars depend on that place alone, so they
# run on without a step from bone to bone and from the body into the fins.

GIRTH = [0.00, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.00]
WHITE = [(178, 189, 204), (200, 211, 226), (219, 228, 241), (236, 243, 252), (244, 250, 255), (249, 252, 255), (249, 252, 255), (253, 254, 253)]
STEEL = [(92, 101, 117), (112, 122, 139), (142, 154, 172), (174, 186, 203), (194, 204, 217), (204, 210, 219), (210, 212, 216), (214, 213, 212)]
INK = (27, 25, 31)          # the bars
SOOT = (24, 24, 30)         # the mouth of the old male
TOOTH = (232, 222, 196)     # the beak
LATERAL_LINE = ([23.5, 28, 35, 42, 49, 55.5, 61, 67, 73, 80], [10.6, 13.2, 14.6, 14.4, 13.2, 11.2, 8.4, 4.4, 1.2, 0.2])

# The seven bars: at the given heights the front and the hind edge.
BARS = [
    [(20, 11.4, 15.2), (14, 10.4, 14.7), (9, 8.6, 13.6), (5, 8.0, 12.9), (0, 8.9, 12.5), (-5, 10.3, 14.0), (-10, 12.6, 15.8)],
    [(27, 22.2, 29.2), (20, 21.4, 28.8), (10, 20.4, 28.4), (0, 21.0, 29.2), (-5, 23.2, 30.2), (-10, 24.6, 31.8), (-15, 26.4, 34.0), (-18, 28.6, 35.4)],
    [(27, 36.7, 44.7), (10, 36.0, 43.8), (0, 36.0, 43.5), (-5, 36.4, 43.8), (-10, 37.9, 44.8), (-15, 40.4, 46.2), (-18, 42.0, 47.2)],
    [(25, 51.2, 57.2), (20, 51.8, 57.8), (10, 52.0, 58.5), (0, 52.0, 58.5), (-5, 52.4, 58.3), (-10, 53.4, 58.4), (-18, 55.0, 59.2)],
    [(26, 60.4, 63.4), (20, 61.9, 65.4), (15, 62.6, 66.6), (10, 63.4, 68.1), (5, 64.0, 68.8), (0, 64.2, 68.7), (-5, 64.0, 67.8), (-10, 63.8, 66.6), (-16, 64.4, 67.0)],
    [(6, 71.6, 75.1), (0, 72.3, 75.4), (-6, 71.4, 74.9)],
    [(6, 78.4, 81.0), (0, 79.0, 81.2), (-6, 77.9, 80.4)],
]


def bars(d, v, which=range(7), soft=0.13):
    """1 inside a bar, 0 outside; edges are a texel soft and a little uneven, as rows of scales make them."""
    strength = np.zeros_like(d)
    uneven = 0.60 * (noise(d * 0.45, v * 0.45, 21) - 0.5) + 0.10 * (paintkit.cell_random(np.floor(d / 1.0), np.floor(v / 0.8), 22) - 0.5)
    for i in which:
        height, front, hind = np.asarray(BARS[i][::-1], float).T
        inside = np.minimum(d - np.interp(v, height, front), np.interp(v, height, hind) - d) + uneven
        strength = np.maximum(strength, step(-soft, soft, inside))
    return strength


def scales(d, v):
    """Small scales in offset rows, about three texels each: a number per scale and the shade of its hind edge."""
    row = np.floor(v / 0.82)
    along = d / 0.92 + 0.5 * (row % 2)
    column = np.floor(along)
    return paintkit.cell_random(column, row + 90, 5), step(0.55, 0.95, along - column)


def place(attrs):
    x, y, depth, k, ring, t = (attrs[..., i] for i in range(6))
    return (depth + LENGTH / 2) / P, (y - AXIS) / P, k, ring, t


def paint_skin(mask, attrs, male):
    d, v, k, ring, t = place(attrs)
    chance, edge = scales(d, np.where(t > 0.9, BELLY - (t - 0.9) * 30, v))      # rows go on where the belly turns level
    scaled = step(15, 22, d) * step(81.5, 78, d)
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.82, 0.90, 1.0], [0.88, 0.95, 1.0, 1.02, 1.02, 1.0, 0.96, 0.97, 1.0])
    if male:
        colour = ramp(t, GIRTH, STEEL)
        # Cool shine in the middle of the flank, warm clouds below and behind.
        cloud = noise(d * 0.11 + 3, v * 0.13, 31)
        colour = mix(colour, (160, 186, 220), 0.55 * step(0.45, 0.8, cloud) * step(0.85, 0.6, t))
        colour = mix(colour, (208, 196, 190), 0.50 * step(0.50, 0.15, cloud) * step(0.12, 0.35, t))
        colour = mix(colour, (232, 240, 250), 0.50 * np.exp(-((t - 0.42 - 0.03 * np.sin(d * 0.2)) / 0.10) ** 2) * step(20, 30, d) * step(74, 58, d))
        # What is left of the bars: broad shadows, clearest on the tail stalk.
        ghost = bars(d + 2.4 * (noise(d * 0.2, v * 0.2, 34) - 0.5), v, range(1, 7), soft=2.2) * np.interp(d, [20, 34, 50, 62, 70, 82], [0.16, 0.10, 0.12, 0.20, 0.40, 0.46])
        ghost *= np.interp(d, [66, 72], [0, 1]) + np.interp(d, [66, 72], [1, 0]) * 1.5 * step(0.30, 0.75, noise(d * 0.16, v * 0.13, 33))
        colour = mix(colour, (52, 57, 68), ghost)
        colour *= (1 + scaled * (0.11 * (chance - 0.5) - 0.13 * edge))[..., None]
        freckle = scaled * (chance > 0.90) * step(0.62, 0.40, t) * (edge < 0.5)
        colour = mix(colour, (84, 92, 106), 0.30 * freckle)
    else:
        colour = ramp(t, GIRTH, WHITE)
        tint = noise(d * 0.14, v * 0.12, 32)
        colour = mix(colour, (218, 233, 255), 0.55 * step(0.5, 0.85, tint) * step(0.85, 0.6, t))
        colour = mix(colour, (255, 249, 238), 0.55 * step(0.5, 0.15, tint) * step(0.10, 0.4, t))
        colour *= (1 + scaled * (0.045 * (chance - 0.5) - 0.050 * edge))[..., None]
        dark = ramp(t, [0.0, 0.2, 0.5, 0.85, 1.0], [(26, 26, 33), (34, 32, 39), (35, 32, 37), (46, 41, 43), (58, 52, 52)])
        dark = dark * (1 + scaled * (0.34 * (chance - 0.5) + 0.30 * (0.4 - edge)))[..., None]
        band = bars(d, v)
    colour *= form[..., None]
    height = v - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.16) & (d > 24) & (d < 80) & ((d / 1.2) % 1 < 0.72)
    colour = mix(colour, (92, 100, 114) if male else (178, 186, 198), 0.45 * line)
    head = paint_head(d, v, k, ring, t, male)
    head *= (1 + step(10, 17, d) * step(0.92, 0.8, t) * ((0.09 if male else 0.04) * (chance - 0.5) - (0.09 if male else 0.035) * edge))[..., None]
    onto = np.maximum(step(14.5, 7.5, v), step(18, 12, d))      # no seam where the nape runs into the back
    colour = np.where((ring <= GILL_RING)[..., None], mix(colour, head, onto), colour)
    if not male:
        dark = mix(dark, (66, 60, 68), 0.45 * line)
        colour = mix(colour, dark, band)
    if male:
        colour *= 0.90      # steel, not white, also where the light falls on it fully
    # On the old male the scales of the tail take on the colour of the fin before they end.
    if male:
        colour = mix(colour, (110, 119, 133), step(77.5, 80.0, d))
    # shadow behind the gill cover
    colour *= (1 - (0.22 if male else 0.10) * step(GILL_RING + 1.18, GILL_RING + 1.0, ring) * (k > 3.2) * (k < 6.6) * (ring >= GILL_RING + 1))[..., None]
    # the black root of the pectoral fin and the black skin at the upper corner of the gill opening
    root = np.hypot((d - 26.0) / 1.5, (v + 4.6) / 2.6)
    colour = mix(colour, SOOT if male else INK, (0.75 if male else 0.9) * step(1.15, 0.75, root))
    corner_spot = np.hypot((d - 23.2) / 1.3, (v - 6.6) / 1.9)
    colour = mix(colour, SOOT if male else (16, 15, 20), (0.85 if male else 0.8) * step(1.15, 0.80, corner_spot))
    colour = finish_head(colour, d, v, k, ring, t, male)
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.02) * (d > 23) * (d < 73) - 0.10 * (t > 0.985) * (d > 52) * (d < 73))[..., None]
    return colour


HEAD_GIRTH = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]


def cheek_edge(v):
    """The hind edge of the cheek bone, a clear crease on a living fish."""
    return np.interp(v, [-9.0, -7.6, -5.5, -2.0, 2.0, 5.5, 8.0], [11.5, 14.0, 15.6, 16.6, 17.2, 17.3, 17.0])


def paint_head(d, v, k, ring, t, male):
    """Ground colour of the head and its relief, below the bars."""
    ground = [(80, 88, 102), (98, 107, 122), (128, 138, 153), (166, 176, 191), (182, 188, 197), (190, 194, 199), (198, 199, 201)] if male else \
             [(184, 193, 206), (206, 214, 226), (226, 232, 242), (244, 248, 253), (249, 251, 255), (250, 252, 255), (253, 253, 251)]
    head = ramp(t, HEAD_GIRTH, ground)
    fleck = noise(d * 0.9, v * 0.9, 2)
    head *= (1 + (0.12 if male else 0.05) * (fleck - 0.5))[..., None]
    sides = step(0.92, 0.80, t)
    behind = d > cheek_edge(v)
    # cheek with a rosy or warm breath, gill cover with a cool shine
    head = mix(head, (214, 202, 196) if male else (255, 242, 238), 0.45 * sides * ~behind * step(5.5, 1.0, np.hypot(d - 14.5, (v + 1) * 0.8)))
    head = mix(head, (178, 200, 226) if male else (224, 234, 250), 0.60 * sides * behind * step(0.35, 0.7, noise(d * 0.5, v * 0.45, 4)))
    return head


def finish_head(colour, d, v, k, ring, t, male):
    """What lies over the bars: creases, mask, beak, nostrils."""
    on_head = ring <= GILL_RING
    sides = step(0.92, 0.80, t)
    if male:    # the black mouth: from the beak to the eye, up over the forehead and back along the throat
        limit = np.interp(v, [-11, -8, -5, -1.5, 1.5, 4, 8, 12, 15], [12.8, 12.0, 10.9, 10.3, 9.9, 9.8, 12.6, 13.4, 13.0]) + 1.1 * (noise(d * 0.6, v * 0.6, 35) - 0.5)
        mask = step(0.55, -0.25, d - limit) * on_head
        soot = ramp(noise(d * 0.8, v * 0.8, 36), [0.2, 0.8], [(21, 21, 27), (40, 41, 50)])
        colour = mix(colour, soot, 0.96 * mask)
        speck = (paintkit.cell_random(np.floor(d / 0.55), np.floor(v / 0.55), 37) > 0.74) & (np.hypot((d - 6.6) / 2.0, (v - 2.0) / 1.3) < 1)
        colour = mix(colour, (120, 124, 134), 0.45 * speck)
    else:       # the dusky snout before the eye
        dusk = step(7.8, 3.6, d) * step(0.62, 0.30, t) * on_head
        colour = mix(colour, (128, 126, 138), 0.62 * dusk)
    offset = d - cheek_edge(v)
    crease = on_head * sides * (v < 8.0) * (v > -9.0) * step(0.32, 0.12, np.abs(offset))
    colour = mix(colour, (48, 50, 58) if male else (96, 94, 104), (0.80 if male else 0.62) * crease)
    colour = mix(colour, (212, 216, 222) if male else (255, 255, 255), 0.45 * on_head * sides * (v < 7.5) * (v > -8.5) * step(0.55, 0.30, np.abs(offset - 0.75)) * (1 - bars(d, v) * (not male)))
    # black membrane along the edge of the gill cover, pale again on the throat
    rim_width = np.interp(v, [-12, -9, -4, 2, 8, 10.5], [0.03, 0.05, 0.08, 0.10, 0.09, 0.0])
    colour = mix(colour, SOOT if male else INK, 0.88 * on_head * (ring > GILL_RING - rim_width) * (k > 3.0))
    # its glint keeps the gill cover readable where the second bar crosses it
    colour = mix(colour, (232, 238, 246) if male else (92, 88, 100), 0.55 * on_head * (np.abs(ring - GILL_RING + rim_width + 0.05) < 0.045) * (k > 3.0) * (v > -8) * (v < 3 if male else bars(d, v, [1])))
    # Lips, and between them the fused teeth: a pale beak at the very front.
    cleft = mouth(d)
    lip = on_head & (d < 5.4) & (v > cleft - 0.4) & (v < cleft + np.interp(d, [0, 1.5, 5.4], [2.4, 1.7, 0.6]))
    colour = mix(colour, (30, 30, 37) if male else (150, 142, 152), 0.80 * lip)
    fold = on_head & ~lip & (d < 5.6) & (v > cleft - 0.4) & (v < cleft + np.interp(d, [0, 1.5, 5.4], [2.75, 2.05, 0.95])) & (d > 0.8)
    colour = mix(colour, (12, 12, 16) if male else (92, 88, 100), 0.60 * fold)
    tooth = on_head & (d < 2.6) & (v > cleft - 0.4) & (v < cleft + np.interp(d, [0, 1.2, 2.6], [1.05, 0.85, 0.35]))
    colour = mix(colour, TOOTH, 0.95 * tooth)
    colour = mix(colour, (60, 48, 52) if not male else (16, 15, 19), 0.85 * on_head * (d > 2.4) * (d < 5.6) * (v > cleft - 0.5) * (v < cleft + 0.24))
    for at in ((5.7, 5.2), (6.5, 5.9)):
        colour = mix(colour, (8, 8, 12) if male else (52, 50, 60), 0.85 * on_head * (np.hypot(d - at[0], v - at[1]) < 0.30))
    return colour


def paint_jaw(attrs, male):
    d, v, k, ring, t = place(attrs)
    shades = [(34, 34, 41), (28, 28, 34), (24, 24, 30), (32, 32, 39), (38, 38, 45)] if male else [(166, 160, 168), (186, 182, 188), (218, 217, 220), (238, 237, 236), (244, 242, 236)]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], shades)
    colour *= (1 + 0.06 * (noise(d * 1.1, k * 5, 6) - 0.5))[..., None]
    below = mouth(d) - v
    colour = mix(colour, (14, 14, 18) if male else (112, 106, 116), 0.5 * (np.abs(below - np.interp(d, [0, 5], [1.7, 0.9])) < 0.16) * (d > 1.0) * (k < 2.6))
    tooth = (d < 2.4) & (below < np.interp(d, [0, 1.2, 2.4], [1.0, 0.8, 0.3])) & (k < 2.2)
    colour = mix(colour, TOOTH, 0.95 * tooth)
    return mix(colour, (70, 58, 62) if not male else (16, 15, 19), 0.6 * (below < 0.22) * (k < 1.6))


def paint_eye(attrs, male):
    """A small dark eye: brown iris with a thin golden ring around the pupil, one highlight. The skin
    around it belongs to the first bar, or to the edge of the male's mask."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.2, 0.4, 0.9], [(92, 74, 60), (74, 58, 50), (52, 42, 42), (34, 30, 34)])
    colour = np.where(((radius > 0.53) & (radius < 0.63))[..., None], (172, 138, 84), colour)
    colour = np.where((radius <= 0.53)[..., None], (10, 10, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (14, 13, 18), colour)
    if male:
        rim = ramp(a / EYE["radius"], [-0.2, 0.9], [(27, 27, 33), (138, 146, 158)])
    else:
        rim = ramp(up, [-1.3, 0.0, 1.3], [(44, 40, 46), (36, 34, 41), (52, 52, 62)])
        d, v = EYE["d"] + a / P, EYE["v"] + b / P
        outside = 1 - bars(d, v, [0])
        rim = mix(rim, (214, 218, 228), 0.95 * outside * step(1.08, 1.16, radius))
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.045), np.abs(b - 0.048)) < 0.0160)[..., None], (248, 250, 252), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def paint_dorsal(m, d, v, first, last, male):
    """The whole fin, of which each part shows the membranes from `first` to `last`. The bars run up
    into the membranes between the spines and into the foot of the soft lobe, whose margin is black."""
    whole = np.array(dorsal_rays())
    foot = np.interp(m.cell + m.across, np.arange(len(whole)), (whole[:, 0, 0] + LENGTH / 2) / P)
    soft = m.cell + m.across >= SPINES - 0.5
    if male:
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(82, 89, 102), (58, 63, 75), (32, 33, 41)])
        colour = mix(colour, (104, 110, 122), 0.35 * ~soft * step(0.7, 0.2, m.along) * step(0.4, 0.7, noise(foot * 0.35, m.along * 2, 41)))
        spine_shades = [(116, 124, 138), (104, 111, 124), (62, 66, 76)]
    else:
        band = bars(np.where(soft, d, foot), np.where(soft, v, 26.0))
        pale = ramp(m.along, [0.0, 0.55, 0.85, 1.0], [(224, 230, 240), (184, 188, 198), (98, 97, 106), (38, 36, 43)])
        lobe = ramp(m.along, [0.0, 0.22, 0.50, 0.78, 1.0], [(246, 250, 255), (214, 222, 234), (150, 157, 171), (58, 58, 68), (22, 21, 27)])
        colour = np.where(soft[..., None], lobe, pale)
        colour = mix(colour, (33, 30, 36), band * np.where(soft, step(0.85, 0.40, m.along), 1.0))
        spine_shades = [(150, 150, 158), (140, 138, 146), (60, 58, 66)]
    colour *= (1 + 0.14 * (noise(m.position * 70, m.along * 4, 7) - 0.5) - 0.12 * step(0.14, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (92, 98, 112) if male else (92, 94, 106), 0.38, first=SPINES), colour)
    spine = (m.ray < THICK) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], mix(colour, ramp(m.along, [0.0, 0.7, 1.0], spine_shades), 0.75), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 4, SPINES - 2, SPINES - 1], [0.46, 0.34, 0.30, 0.10])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.6)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(m.cell >= SPINES, THIN, THICK)) & (m.along <= 1.03))


def paint_anal(m, d, v, male):
    if male:
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(86, 92, 104), (56, 60, 71), (29, 30, 38)])
    else:
        colour = ramp(m.along, [0.0, 0.18, 0.45, 0.75, 1.0], [(250, 252, 254), (200, 206, 217), (112, 115, 128), (40, 39, 47), (20, 19, 25)])
        colour = mix(colour, (33, 30, 36), bars(d, v) * step(0.65, 0.20, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 44, m.along * 4, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 98, 112) if male else (96, 98, 110), 0.38, first=3)
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 2.5))[..., None], (112, 118, 130) if male else (168, 170, 180), colour)
    limit = 1 - np.where(m.cell < 3, 0.24, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02)


def paint_pelvic(m, d, v, male):
    """Black in both, with a blue gloss along the rays."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(44, 46, 55), (30, 31, 39), (20, 20, 26)])
    colour *= (1 + 0.14 * (noise(m.position * 30, m.along * 4, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (76, 88, 110), 0.62, first=0)
    limit = 1 - 0.07 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0)


def paint_caudal(m, d, v, male):
    """Grey with fine streaks along the rays, black towards the hind edge and along both outer rays."""
    shades = [(136, 145, 160), (98, 106, 120), (66, 71, 83), (32, 33, 41)] if male else [(250, 252, 254), (206, 214, 226), (146, 153, 168), (50, 50, 59)]
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.92], shades)
    outer = np.abs(m.position * 2 - 1)
    streak = paintkit.cell_random(np.floor(m.position * 54), 3, 13) - 0.5
    colour *= (1 + 0.16 * streak * step(0.05, 0.25, m.along))[..., None]
    colour = rays_of(m, colour, (76, 82, 95) if male else (112, 118, 134), 0.40)
    start = 0.86 - 0.10 * outer
    colour = mix(colour, (22, 22, 28), 0.88 * step(start - 0.06, start + 0.08, m.along))
    colour = mix(colour, (28, 28, 35), 0.72 * step(0.86, 0.95, outer) * step(0.05, 0.30, m.along))
    band = bars(d, v, [6])
    colour = mix(colour, (46, 50, 60) if male else (33, 30, 36), band * (0.45 if male else 1.0))
    limit = 1 - 0.015 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0)


def paint_pectoral(m, d, v, male):
    """Smoky and nearly clear on the barred fish; dark with shining rays on the old male."""
    shades = [(30, 31, 38), (58, 63, 74), (74, 81, 94), (46, 49, 59)] if male else [(48, 46, 54), (158, 163, 175), (206, 212, 224), (178, 185, 200)]
    colour = ramp(m.along, [0.02, 0.20, 0.60, 1.0], shades)
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 4, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (116, 126, 144) if male else (134, 140, 156), 0.38, branch=0.62)
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 0.45))[..., None], (36, 37, 45) if male else (84, 86, 98), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.0)


def paint(model, parts, male=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, attrs, male)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, male)[mask]
        alpha |= mask
    for name, plain in (("mouth", (104, 74, 76)), ("gills", (24, 23, 28))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    beyond[LAYOUT["dorsal_1"][1] - 2:] = False
    alpha &= ~(beyond & ~skin)
    alpha &= ~(ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *m: paint_dorsal(*m, 0, SHARED, male), "dorsal_2": lambda *m: paint_dorsal(*m, SHARED, len(whole), male),
                "anal": lambda *m: paint_anal(*m, male), "pelvic": lambda *m: paint_pelvic(*m, male),
                "caudal": lambda *m: paint_caudal(*m, male), "pectoral": lambda *m: paint_pectoral(*m, male)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rows_shown, columns_shown = np.nonzero(mask)
        box = np.s_[rows_shown.min():rows_shown.max() + 1, columns_shown.min():columns_shown.max() + 1]     # the rest of the texture costs time only
        mask, attrs = mask[box], attrs[box]
        p, q = attrs[..., 0], attrs[..., 1]
        fan = paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays)
        fan.along[~fan.inside] = 0.95       # the outer half of the first and last ray, beyond the fan: dark like the margin
        fin_colour, fin_alpha = painter(fan, (p + LENGTH / 2) / P, (q - AXIS) / P)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 23.4) * P
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering beside a rock: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 16 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: strong, steady beats, a little under two a second. The deep front stays stiff and the
    # drive comes from the tail stalk; the pectoral fins row along with every beat.
    swim = animkit.Clip(0.55, 12)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.0, 50), ("tail", 11.0, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 9 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 4))
    fold_dorsal(swim, 0.24, 0.08)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 12, sign * 8))
    fold_dorsal(dart, 0.52, 0.22)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = -float(y_of(4.0) - 7.3 * P)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.32 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, old in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, old)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
