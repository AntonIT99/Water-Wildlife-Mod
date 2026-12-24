"""Gilthead seabream (Sparus aurata): model, texture and animations.

    python tools/species/gilthead_seabream.py            writes the three asset files
    python tools/species/gilthead_seabream.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the
tips of the tail. Proportions are measured from photographs of living fish exactly from the side, on a
grid of percents of the total length: `d` behind the tip of the snout, `p` above the front of the mouth.
Shapes and marks are written down in that grid, so that they can be compared with a photograph; `u` and
`h` turn them into units. The scales end at 80 %, the tail is forked to 91 %, the body is 30 % deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "gilthead_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 mm of fish
EYE_DENSITY = 126
LENGTH = 5.6
PERCENT = LENGTH / 100
BELLY = 0.2         # height of the lowest point of the belly
DEEPER = 1.065      # the fish of the main photograph is slimmer than most others: 28 % instead of 30 %
LOWEST = -10.4      # of the outline, in the grid


def z(d):
    return d - LENGTH / 2


def u(d):
    """Percents of the length in units."""
    return np.asarray(d, float) * PERCENT


def h(p):
    """Height in the grid of the photograph, as height above the entity's origin."""
    return BELLY + (np.asarray(p, float) - LOWEST) * DEEPER * PERCENT


# Outline of head and trunk in percents: back and belly, half width.
STATIONS = np.array([
    (0.0, 0.7, -1.4, 1.50),
    (1.2, 3.3, -2.6, 2.35),
    (3.2, 6.4, -4.0, 3.30),
    (5.6, 9.0, -5.2, 4.15),
    (8.3, 11.1, -6.3, 4.90),
    (11.5, 13.2, -7.3, 5.65),
    (17.3, 15.9, -8.9, 6.70),
    (23.5, 17.3, -10.0, 7.35),
    (28.0, 17.6, -10.4, 7.50),
    (33.0, 17.5, -10.4, 7.45),
    (42.0, 16.7, -10.35, 7.10),
    (52.0, 14.5, -10.0, 6.05),
    (57.0, 12.8, -9.2, 5.35),
    (62.0, 10.6, -7.5, 4.45),
    (66.5, 8.2, -5.4, 3.45),
    (71.0, 6.3, -3.3, 2.45),
    (75.5, 5.4, -1.9, 1.65),
    (79.5, 5.4, -1.6, 0.95),
])
OUTLINE = Profile(("top", "bot", "w"), np.stack([u(STATIONS[:, 0]), h(STATIONS[:, 1]), h(STATIONS[:, 2]), u(STATIONS[:, 3])], axis=1))
CORNER = 8.3                      # of the mouth
MOUTH_CORNER = float(u(CORNER))
JOINTS = tuple(float(v) for v in u([52.0, 71.0, 79.5]))      # body | rear | tail | caudal fin
AXIS = float(h(1.9))              # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.36, 0.032), (0.70, 0.125), (0.92, 0.275), (1.00, 0.46), (0.88, 0.69), (0.55, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.026, 0.044, 0.032, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low, sloping down to below the front of the eye."""
    return h(-0.4) - d * float(h(-0.4) - h(-3.4)) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.90 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.003, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.005, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.11], [0.042, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    # In front of the eye the ring at the corner of the mouth leans forward, so that the whole eye finds
    # room on the flat cheek behind it.
    corner = section(u([5.4, 5.5, 5.7, 6.2, CORNER, CORNER, CORNER, CORNER]), [(0.42, 0.018), (0.78, 0.062), (0.98, 0.15), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section(u([17.3, 17.3, 17.0, 16.8, 16.8, 16.2, 14.2, 12.2]), [(0.38, 0.025), (0.72, 0.09), (0.95, 0.225), (1.0, 0.68), (0.86, 0.85), (0.50, 0.955)])
    eye = section(u([11.2, 11.2, 11.2, 11.2, 11.2, 11.4, 10.6, 9.9]), [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):    # between these points the cheek stays flat
        eye[k] = corner[k] + (cheek[k] - corner[k]) * 0.47
    gill = section(u([23.2, 23.2, 23.2, 23.3, 24.0, 23.8, 19.8, 15.4]), [(0.36, 0.03), (0.70, 0.115), (0.92, 0.27), (1.0, 0.49), (0.90, 0.70), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.14, 0.17, 0.21, 0.25, 0.25, 0.21, 0.17, 0.14)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(u(1.3), [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, h(1.55), z(u(0.45))), (u(0.85), h(1.45), z(u(0.55))), (u(1.55), h(1.15), z(u(0.85))), (u(2.2), mouth(u(1.3)) + u(1.35), z(u(1.35)))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(u(3.2), [(0.45, 0.03), (0.80, 0.12), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(u([32.5, 32.5, 32.5, 32.5, 32.8, 33.0, 31.5, 29.5]), BODY_SHAPE),
        section(u(42.0), BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(u(62.0), REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(u(75.5), TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=float(u(10.6)), y=float(h(4.5)), radius=float(u(2.45)))
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (394, 2), "eye": (335, 2), "jaw": (389, 114), "mouth": (396, 4), "gills": (396, 14),
          "pectoral": (258, 217), "pelvic": (412, 208), "dorsal_1": (2, 184), "dorsal_2": (140, 172), "anal": (426, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 13           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = u([4.2, 6.6, 7.9, 8.2, 8.0, 7.6, 7.1, 6.6, 6.2, 5.9, 5.7])
    soft = u([5.7, 5.7, 5.7, 5.65, 5.6, 5.5, 5.4, 5.25, 5.05, 4.8, 4.45, 4.0, 3.4])
    bases = np.concatenate([np.linspace(u(24.5), u(50.3), SPINES), np.linspace(u(52.0), u(70.0), SOFT)])
    return lean(bases, [*spines, *soft], np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 23], [16, 36, 46, 52, 66]))


def anal_rays():
    lengths = u([2.2, 3.6, 4.6, 5.1, 5.2, 5.15, 5.05, 4.9, 4.75, 4.55, 4.3, 4.0, 3.6, 3.1])
    bases = np.concatenate([u([56.5, 57.7, 58.9]), np.linspace(u(60.0), u(69.8), 11)])
    return lean(bases, lengths, np.interp(np.arange(14), [0, 3, 13], [40, 50, 68]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = u(np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [90.6, 91.2, 93.6, 97.1, 99.4, 100.4, 100.0]))     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * u(np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 1.4, 4.0, 7.8, 10.7, 12.2, 13.0]))
    caudal = [((u(79.2) + 0.05 * (1 - abs(t)), AXIS + 0.205 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach four times as far as the lowest
        length = u(np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.0, 8.0, 13.0, 19.0, 25.0, 29.0, 27.5]))
        angle = np.radians(np.interp(t, [-1, 0, 1], [-17, -6, 2]))
        base = np.array([0.02 * t, 0.088 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = u([(12.4, 4.6), (14.8, 3.4), (14.8, 1.2), (13.6, -0.9), (11.6, -2.6), (9.0, -3.6)])
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.07, -0.07, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES]),
        "dorsal_2": Fin(second, [0, 5, 10, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 8, 13]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.14),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.07),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.362, float(h(-4.2)), z(u(25.6))])
PECTORAL_ALONG = unit([0.23, -0.13, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.135, float(h(-9.7)), z(u(28.5))])
PELVIC_ALONG = unit([0.28, -0.40, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.00, 0))
    body = model.bone("body", "root", (0, 1.00, z(u(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(-4.6)), z(u(9.0))))
    model.bone("dorsal_fin_1", "body", (0, float(top(u(24.5))), z(u(24.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(u(56.5))), z(u(56.5))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.06)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, float(h(5)), z(u(5))), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.14), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):  # back and belly of the slender tail do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.035):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(u(0.3), 0.96, tongue=0.003), jaw_ring(u(1.6)), jaw_ring(u(4.2)), jaw_ring(u(9.1), 1.015) - (0, 0.016, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(h(-3.5)), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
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

    foot, rim, dome = circle(SOCKET, -0.009), circle(EYE_RIM, 0.016), circle(0.66, 0.040)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, turned
# into the grid of the photographs.

BLACK = (30, 29, 34)
GOLD = (214, 172, 74)
# An olive-grey back over silver. Silver is light and nearly neutral, and its brightest place is the flank: grey would come from dark tones there.
BACK_TO_BELLY = ([0.00, 0.07, 0.17, 0.30, 0.45, 0.62, 0.80, 1.00],
                 [(92, 97, 88), (117, 122, 111), (164, 169, 160), (208, 213, 209), (231, 235, 234), (241, 244, 244), (246, 248, 248), (250, 251, 250)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.24, 0.42, 0.60, 0.78, 1.00],
                  [(91, 96, 90), (114, 120, 112), (162, 168, 162), (207, 212, 211), (224, 229, 231), (236, 240, 241), (248, 249, 248)])
LATERAL_LINE = ([22.0, 25.0, 30.0, 35.0, 45.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0],
                [5.6, 6.9, 7.5, 7.2, 6.1, 4.4, 3.4, 2.4, 1.8, 1.7, 1.9])
ROWS_ABOVE = 7      # lines between the lateral line and the back
ROW = 1.40          # distance of the lines below it, in percents of the length
SCALE_LENGTH = 1.25

# The black smudge from the start of the lateral line down over the edge of the gill cover: middle and
# half width by height.
SMUDGE = ([-3.0, -1.0, 1.5, 4.0, 6.0, 7.5, 9.0], [23.9, 23.5, 22.9, 22.7, 22.6, 22.0, 21.0], [0.45, 0.9, 1.25, 1.75, 2.2, 2.0, 1.1])
# The golden band between the eyes: its middle and half width by the share of the girth.
BAND = ([0.0, 0.06, 0.12, 0.18, 0.24], [6.0, 6.2, 6.8, 7.7, 8.3], [0.62, 0.65, 0.70, 0.66, 0.45])


def grid(d, y):
    """A place on the fish in percents, as on the photographs."""
    return d / PERCENT, (y - BELLY) / (DEEPER * PERCENT) + LOWEST


def smudge(d, p):
    """Strength 0..1 of the black smudge, with an edge as ragged as the scales there."""
    ragged = 1.4 * (noise(d * 0.45, p * 0.45, 21) - 0.5) + 0.55 * (paintkit.cell_random(np.floor(d * 1.3), np.floor(p * 1.1), 22) - 0.5)
    heights, middle, half = SMUDGE
    off = np.abs(d - np.interp(p, heights, middle)) - np.interp(p, heights, half) + ragged
    grain = 0.90 + 0.10 * paintkit.cell_random(np.floor(d * 1.6), np.floor(p * 1.6), 24)
    return step(0.35, -0.35, off) * step(-3.2, -2.0, p) * step(9.4, 8.6, p + ragged) * grain


def rows(d, p, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it, where the rows
    run parallel to the back; below it they follow the lateral line and level out."""
    half = rings()
    at_line = []
    for points in half:
        share = Loft.share(points)
        line = h(np.interp((points[:, 2] + LENGTH / 2) / PERCENT, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
    line = np.interp(ring, np.arange(len(half)), at_line)
    below = np.interp(d, *LATERAL_LINE) - p
    narrow = np.interp(d, [25, 45, 60, 72, 80], [1.0, 1.0, 0.86, 0.62, 0.55])
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / (ROW * narrow))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, p = grid(d + LENGTH / 2, y)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Trunk: silver from back to belly, and the dark lines along the rows of scales.
    colour = ramp(t, *BACK_TO_BELLY)
    row = rows(d, p, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.80, t) * step(79.5, 76.0, d)
    colour *= (1 + scaled * (0.04 * step(0.75, 0.2, np.hypot((cx - 0.45) * 1.6, across)) - 0.05 * step(0.16, 0.04, np.abs(cx - 0.98 + 0.42 * across ** 2)) + 0.03 * (chance - 0.5)))[..., None]
    # Single scales and whole patches flash, as polished silver does.
    flash = noise(d * 0.16, p * 0.30, 8)
    colour = mix(colour, (250, 252, 253), scaled * (0.22 * (chance > 0.80) * (across < 0.65) + 0.22 * step(0.52, 0.80, flash)) * step(0.12, 0.28, t))
    lines = np.interp(row, [-7, -5.5, -0.6, 0.6, 4.0, 7.0, 10.0], [0.55, 0.74, 0.72, 0.62, 0.40, 0.16, 0.0]) * step(79, 70, d) * step(18.5, 27, d + 3.0 * (paintkit.cell_random(number, 3, 27) - 0.5))
    broken = 0.80 + 0.20 * (cx < 0.72) - 0.25 * step(0.55, 0.85, noise(d * 0.22, number * 1.7, 9))
    colour = mix(colour, ramp(t, [0.0, 0.2, 0.5], [(70, 66, 46), (106, 97, 66), (142, 131, 98)]), lines * broken * step(0.45, 0.75, across))
    colour = mix(colour, (222, 212, 168), 0.07 * step(0.12, 0.25, t) * step(0.55, 0.40, t))     # a breath of gold
    # lateral line: a thin row of dashes, one to a scale, below a pale edge
    height = p - np.interp(d, *LATERAL_LINE)
    on_trunk = (d > 23.5) & (d < 79.5)
    colour = mix(colour, (86, 82, 66), 0.72 * ((np.abs(height) < 0.11) & on_trunk) * (cx < 0.70))
    colour = mix(colour, (246, 249, 250), 0.45 * ((height > 0.11) & (height < 0.34) & on_trunk))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.92, 1.0, 1.04, 1.02, 0.99, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: a dusky veil towards the fin
    colour = mix(colour, (182, 190, 192), 0.70 * step(74, 81, d))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.02) * (d > 24.5) * (d < 70.5) - 0.06 * (t > 0.985) * (d > 56) * (d < 70.5))[..., None]
    # shadow behind the gill cover, pale bare skin around the root of the pectoral fin
    colour *= (1 - 0.26 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    root = np.hypot((d - 25.6) / 1.9, (p + 4.2) / 2.2)
    colour = mix(colour, (232, 232, 226), 0.6 * step(1.05, 0.85, root))
    colour = mix(colour, (104, 88, 82), 0.55 * step(0.55, 0.30, np.hypot((d - 25.8) / 1.6, (p + 2.6) / 1.0)))
    colour = mix(colour, BLACK, 0.94 * smudge(d, p))
    head = paint_head(mask, d, p, k, ring, t, xs, ys)
    # On the nape nothing separates head and trunk: the scales and their lines begin little by little.
    nape = step(17.0, 25.0, d + 2.0 * (noise(d * 0.8, t * 30, 28) - 0.5)) * step(0.36, 0.30, t)
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), mix(head, colour, np.maximum(nape, t > 0.33)))


def paint_head(mask, d, p, k, ring, t, xs, ys):
    """Silver without lines; its shapes are the bones under the skin. Mottling comes in clusters of
    2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.85, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    head = mix(head, (118, 123, 122), 0.60 * step(8.5, 3.0, d) * step(0.62, 0.25, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.96, 1.03, 1.0, 0.99, 0.96, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(17.6, 9.0), (17.9, 4.0), (17.7, 0.0), (16.9, -3.4), (14.6, -5.6), (11.2, -6.0)]
    cheek_line, _ = paintkit.polyline_distance(d, p, edge)
    behind = (d > np.interp(p, [-6.0, -5.6, -3.4, 0.0, 4.0, 9.0], [11.2, 14.6, 16.9, 17.7, 17.9, 17.6])) & (p < 9.0)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 8.6) & (p < 4.5) & (p > -6.2)
    head *= (1 + cheek * sides * (0.07 * step(4.6, 0.6, np.hypot(d - 13.4, (p + 1.4) * 1.2)) - 0.12 * step(1.5, 0.25, cheek_line)))[..., None]
    head = mix(head, (236, 242, 246), 0.40 * behind * sides * step(0.3, 0.8, cheek_line) * step(2.4, 1.1, cheek_line))
    head = mix(head, (118, 124, 134), 0.55 * sides * (cheek_line < 0.18) * step(9.0, 6.5, p))
    # scales on cheek, gill cover and nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(12.5, 15.0, d) * step(0.88, 0.78, t) * (0.03 - 0.07 * rim))[..., None]

    # The rusty patch on the gill cover, below and in front of the black.
    speck = paintkit.cell_random(xs // 2, ys // 2, 26)
    rust = np.abs(d - np.interp(p, [-7, -4, 0, 4], [18.8, 20.6, 21.0, 20.6])) / np.interp(p, [-7, -4.5, -1, 3, 5.5], [0.9, 2.1, 2.0, 1.3, 0.6]) + 0.7 * (fleck - 0.5) + 0.25 * (speck - 0.5)
    rust = step(1.15, 0.65, rust) * step(-7.2, -5.6, p) * behind
    head = mix(head, (150, 122, 112), 0.62 * rust * step(6.0, 3.5, p))
    head = mix(head, (214, 126, 84), 0.72 * rust * step(1.6, -0.6, p + 1.5 * (fleck - 0.5)) * (0.72 + 0.28 * (speck > 0.4)))
    head = mix(head, BLACK, 0.94 * smudge(d, p))
    # pale membrane along the lower edge of the gill cover, folds of the throat
    head = mix(head, (238, 238, 234), 0.55 * (ring > GILL_RING - 0.09) * (k > 5.2) * (k < 6.6))
    head *= (1 - 0.06 * step(0.84, 0.88, t) * step(10, 13, d) * ((t * 26) % 1 < 0.3))[..., None]

    # The golden band between the eyes, bordered by dark in front and behind.
    shares, middle, half = BAND
    off = d - np.interp(t, shares, middle)
    wide = np.interp(t, shares, half)
    border = step(0.275, 0.225, t)
    head = mix(head, (56, 58, 56), 0.76 * border * step(wide + 1.7, wide + 0.5, np.abs(off - 0.15)))
    head = mix(head, GOLD, 0.94 * step(0.262, 0.240, t) * step(wide + 0.22, wide - 0.16, np.abs(off)))
    head = mix(head, (230, 194, 104), 0.45 * step(0.20, 0.16, t) * (np.abs(off + 0.1) < 0.42 * wide))
    # a paler golden spot behind the eye
    head = mix(head, (208, 178, 92), 0.50 * step(1.0, 0.55, np.hypot((d - 14.6) / 0.9, (p - 4.6 - 0.5 * (d - 14.6)) / 1.7)))

    # Thick pale lips, a fold behind them, two nostrils in front of the eye.
    cleft = grid(0.0, mouth(d * PERCENT))[1]
    height = np.interp(d, [1.3, 3.2, 5.5, 8.6], [1.75, 1.55, 1.25, 0.55])
    front = (p > cleft - 0.3) & (d < 8.8)
    lip = front & ((ring < 1) | (p < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (p < cleft + height + 0.32))
    head = mix(head, ramp(d, [0.8, 2.6], [(196, 200, 208), (234, 236, 241)]), 0.90 * lip)
    head = mix(head, (100, 110, 126), 0.66 * fold)
    head = mix(head, (92, 82, 88), 0.8 * step(9.0, 8.0, d) * (p > cleft - 0.4) * (p < cleft + 0.24))
    for at in ((5.9, 5.0), (6.75, 5.5)):
        head = mix(head, (50, 54, 64), 0.85 * (np.hypot(d - at[0], p - at[1]) < 0.27))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / PERCENT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 238, 242), (234, 236, 240), (222, 227, 232), (238, 241, 243), (248, 249, 248)])
    colour = mix(colour, (124, 130, 142), 0.42 * (np.abs(k - 1.72) < 0.13) * step(1.2, 2.4, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 0.8, k * 5, 6) - 0.5) - 0.20 * step(2.6, 1.0, d))[..., None]     # the tip looks forward and gets more light
    return mix(colour, (112, 100, 104), 0.35 * (k < 1.09))


def paint_eye(attrs):
    """Pale silver iris with a touch of gold, a bright ring around the large dark pupil, one highlight;
    around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], [(212, 212, 204), (228, 227, 216), (222, 212, 178), (178, 160, 118)])
    colour = mix(colour, (120, 112, 100), 0.50 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.61))[..., None], (248, 240, 212), colour)
    colour = np.where((radius <= 0.50)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (70, 74, 82), colour)
    rim = ramp(up, [-1.3, -0.4, 0.5, 1.3], [(208, 214, 219), (184, 192, 200), (142, 150, 160), (96, 104, 114)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.030), np.abs(b - 0.030)) < 0.0125)[..., None], (250, 250, 248), colour)
    return colour, radius <= SOCKET


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: bluish grey with a
    dusky line along its middle and a dark edge."""
    colour = ramp(m.along, [0.0, 0.40, 1.0], [(182, 192, 202), (170, 181, 192), (156, 168, 181)])
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.16 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (132, 143, 157), 0.0065, 0.55, first=SPINES), colour)
    colour = mix(colour, (72, 78, 90), 0.62 * step(0.13, 0.06, np.abs(m.along - 0.47 + 0.10 * (m.across - 0.5))))
    colour = mix(colour, (52, 56, 66), 0.72 * step(0.86, 0.95, m.along) * (m.cell >= 2))
    spine = (m.ray < 0.0125) & (m.cell + m.across < SPINES - 0.5)
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(206, 212, 216), (190, 198, 204), (146, 154, 164)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 7, SPINES], [0.30, 0.18, 0.05])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, 0.0065, 0.0125)) & (m.along <= 1.04))


def paint_anal(m):
    """Pale bluish grey, dusky towards the edge."""
    colour = ramp(m.along, [0.0, 0.5, 0.85, 1.0], [(196, 203, 208), (174, 183, 192), (138, 147, 160), (108, 116, 130)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (134, 143, 156), 0.0065, 0.5, first=3)
    colour = np.where(((m.ray < 0.012) & (m.cell + m.across < 2.5))[..., None], (216, 220, 222), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.04) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0065)


def paint_pelvic(m):
    """Pale bluish grey with a paler spine. These fins look upwards and get far more light than the flank,
    so they are painted darker than they are, or they would glare."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(118, 121, 121), (104, 109, 112), (92, 98, 105), (102, 109, 116)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (80, 87, 95), 0.0070, 0.6, first=1)
    colour = np.where(((m.ray < 0.014) & (m.cell == 0) & (m.across < 0.5))[..., None], (126, 130, 133), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0065)


def paint_caudal(m):
    """Grey with a clearly black rear edge, broadest at the tips."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(182, 190, 192), (180, 188, 189), (170, 178, 181), (154, 161, 166)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (212, 219, 224), 0.45 * step(0.84, 0.96, outer))
    colour *= (1 + 0.06 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < 0.0065) | ((np.abs(m.across - 0.5) * m.gap < 0.0065) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.15 * step(0.15, 0.45, m.along))[..., None], colour)
    black = np.interp(outer, [0.0, 0.5, 0.85, 1.0], [0.87, 0.89, 0.85, 0.81])
    colour = mix(colour, (92, 97, 104), 0.55 * step(black - 0.12, black - 0.05, m.along))
    colour = mix(colour, (28, 28, 34), 0.95 * step(black - 0.02, black + 0.03, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0065)


def paint_pectoral(m):
    """Pale grey with a warm tinge, close to the colour of the flank, so that it reads as translucent."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(204, 200, 188), (226, 226, 218), (232, 235, 233), (222, 229, 233)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (194, 197, 194), 0.0065, 0.55, branch=0.62)
    colour = np.where(((m.ray < 0.013) & (m.cell + m.across < 0.45))[..., None], (160, 164, 164), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < 0.0065)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (120, 84, 84)), ("gills", (92, 88, 94))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(mask)
    beyond[:LAYOUT["jaw"][1], int(np.nonzero(mask)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~mask)
    alpha &= ~(attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - float(u(24.5))
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the long pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 3.0, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths per second: two tail beats a second, the deep front almost stiff, the
    # drive from the rear, the dorsal fin half laid down as on most fish that divers meet.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.6, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.17, 0.07)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 12, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.33, 0.16)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.57 + 0.35 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.06)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
