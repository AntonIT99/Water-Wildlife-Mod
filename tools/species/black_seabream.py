"""Black seabream (Spondyliosoma cantharus): model, textures and animations.

    python tools/species/black_seabream.py            writes geometry, animations and both textures
    python tools/species/black_seabream.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of two fish
from the side: the scales end at 81 % of the total length, the tail is forked to 90 %, and the body
is a third of the total length deep. The forehead is hollow above the eye and the nape rises steeply.

The second texture is the male in breeding dress, slate to blue-black with pale bars and blue gloss.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "black_seabream"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.75 millimetres of fish
EYE_DENSITY = 140
LENGTH = 4.8
THIN = 0.0063       # half the thickness of a soft ray, a good half texel
THICK = 0.0115      # and of a spine


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.915, 0.822, 0.062),
    (0.05, 0.965, 0.775, 0.102),
    (0.125, 1.010, 0.720, 0.142),
    (0.25, 1.068, 0.640, 0.186),
    (0.46, 1.215, 0.522, 0.232),
    (0.60, 1.375, 0.462, 0.258),
    (0.74, 1.510, 0.410, 0.280),
    (0.98, 1.672, 0.330, 0.308),
    (1.20, 1.755, 0.268, 0.324),
    (1.45, 1.805, 0.218, 0.332),
    (1.70, 1.815, 0.200, 0.330),
    (1.95, 1.792, 0.200, 0.318),
    (2.20, 1.738, 0.206, 0.300),
    (2.50, 1.638, 0.238, 0.268),
    (2.75, 1.522, 0.305, 0.232),
    (2.98, 1.385, 0.405, 0.194),
    (3.25, 1.190, 0.545, 0.146),
    (3.45, 1.075, 0.632, 0.110),
    (3.66, 1.022, 0.678, 0.078),
    (3.88, 1.032, 0.668, 0.046),
])
MOUTH_CORNER = 0.25
JOINTS = (2.50, 3.45, 3.88)       # body | rear | tail | caudal fin
AXIS = 0.85                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face; the
# widest point lies a little above half height.
BODY_SHAPE = [(0.36, 0.032), (0.70, 0.125), (0.92, 0.275), (1.00, 0.46), (0.88, 0.69), (0.55, 0.93)]
REAR_SHAPE = [(0.38, 0.04), (0.72, 0.14), (0.93, 0.29), (1.00, 0.47), (0.89, 0.69), (0.55, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.016, 0.028, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth that slopes down towards its corner."""
    return 0.866 - d * (0.866 - 0.755) / MOUTH_CORNER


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
                     (0.6 * w, m - 0.002, z(d)), (0.3 * w, m - 0.003, z(d)), (0, m - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.08], [0.028, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.065), (0.97, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([0.74, 0.74, 0.73, 0.70, 0.69, 0.66, 0.58, 0.49], [(0.38, 0.025), (0.72, 0.09), (0.95, 0.225), (1.0, 0.70), (0.86, 0.85), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([0.46, 0.46, 0.46, 0.46, 0.46, 0.44, 0.40, 0.36], [(0.40, 0.02), (0.75, 0.075), (0.96, 0.2), (1.0, 0.7), (0.88, 0.85), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (0.46 - MOUTH_CORNER) / (0.70 - MOUTH_CORNER)
    gill = section([0.99, 0.99, 0.985, 0.985, 1.010, 1.010, 0.86, 0.66], [(0.36, 0.03), (0.70, 0.115), (0.92, 0.27), (1.0, 0.47), (0.90, 0.69), (0.54, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.11, 0.13, 0.17, 0.20, 0.20, 0.17, 0.13, 0.11)
    # The upper lip is a low collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(0.05, [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, 0.958, z(0.020)), (0.050, 0.952, z(0.024)), (0.083, 0.938, z(0.034)), (0.101, mouth(0.05) + 0.052, z(0.051))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(0.125, [(0.45, 0.035), (0.80, 0.13), (0.97, 0.36)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([1.42, 1.42, 1.42, 1.42, 1.43, 1.44, 1.40, 1.34], BODY_SHAPE),
        section(1.95, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.98, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(3.66, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14
EYE = dict(d=0.440, y=0.955, radius=0.146)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.27    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (351, 2), "eye": (450, 2), "jaw": (452, 62), "mouth": (486, 64), "gills": (497, 64),
          "pectoral": (356, 136), "pelvic": (356, 190), "dorsal_1": (2, 184), "dorsal_2": (152, 175), "anal": (250, 178)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 11, 12           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    spines = [0.19, 0.29, 0.36, 0.385, 0.385, 0.375, 0.36, 0.345, 0.33, 0.315, 0.305]
    soft = [0.31, 0.315, 0.318, 0.316, 0.31, 0.302, 0.29, 0.276, 0.258, 0.236, 0.21, 0.18]
    bases = np.concatenate([np.linspace(1.08, 2.42, SPINES), np.linspace(2.50, 3.23, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 11, 22], [20, 36, 44, 50, 64]))


def anal_rays():
    lengths = [0.12, 0.20, 0.25, 0.285, 0.295, 0.295, 0.288, 0.278, 0.264, 0.248, 0.228, 0.205, 0.178]
    bases = np.concatenate([[2.55, 2.61, 2.67], np.linspace(2.73, 3.36, 10)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 3, 12], [38, 46, 64]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    far = np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [4.31, 4.33, 4.43, 4.60, 4.73, LENGTH + 0.02, 4.78])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0], [0, 0.07, 0.205, 0.405, 0.555, 0.628, 0.668])
    caudal = [((3.87 + 0.03 * (1 - abs(t)), AXIS + 0.180 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed: the upper rays reach three times as far as the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.22, 0.37, 0.59, 0.80, 0.99, 1.12, 1.07])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -9, 2]))
        base = np.array([0.017 * t, 0.064 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.47, 0.165), (0.60, 0.125), (0.59, 0.04), (0.54, -0.035), (0.46, -0.095), (0.36, -0.135)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.052, -0.052, 6), pelvic_tips)]
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, 8, SPINES]),
        "dorsal_2": Fin(second, [0, 4, 9, len(second) - 1]),
        "anal": Fin(anal, [0, 3, 8, 12]),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.258, 0.625, z(1.20)])
PECTORAL_ALONG = unit([0.31, -0.09, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.105, 0.258, z(1.46)])
PELVIC_ALONG = unit([0.26, -0.29, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.0, 0))
    body = model.bone("body", "root", (0, 1.0, z(1.70)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.715, z(0.28)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.08)), z(1.08)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(2.55)), z(2.55)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, 1.1, z(0.17)), island="mouth")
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
        sleeve = Loft([(ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 0.09), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1) if index == FIRST_REAR else range(1, POINTS - 2)):  # back and belly of the slender tail do not open
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.022):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.06), jaw_ring(0.135), jaw_ring(0.275, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(np.mean([p[2] for p in points]) + LENGTH / 2) - 0.010, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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

    foot, rim, dome = circle(SOCKET, -0.006), circle(EYE_RIM, 0.011), circle(0.66, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.25, 0.02)[::2]]     # wide enough to show the whole iris


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and
# paints either the silver fish or, with `male`, the breeding dress.

BLACK = (24, 24, 29)
GOLD = (200, 164, 66)
SHINE = (232, 243, 250)     # the bright scales
BLUE = (70, 146, 236)       # the gloss of the breeding male
GIRTH = [0.00, 0.08, 0.20, 0.36, 0.52, 0.70, 0.86, 1.00]
SILVER = [(94, 102, 106), (126, 136, 141), (163, 174, 180), (192, 204, 211), (212, 224, 231), (228, 236, 241), (240, 245, 247), (247, 249, 249)]
SLATE = [(30, 34, 45), (36, 41, 54), (43, 50, 66), (49, 58, 77), (53, 63, 84), (55, 64, 84), (59, 67, 85), (70, 78, 94)]
HEAD_SILVER = [(74, 80, 81), (98, 106, 107), (144, 154, 157), (186, 197, 203), (212, 223, 230), (229, 236, 241), (244, 247, 247)]
HEAD_SLATE = [(28, 32, 44), (33, 39, 53), (41, 48, 65), (48, 56, 76), (52, 60, 80), (56, 63, 80), (68, 74, 88)]
HEAD_GIRTH = [0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00]
LATERAL_LINE = ([0.96, 1.20, 1.44, 1.70, 1.95, 2.20, 2.50, 2.75, 2.98, 3.25, 3.45, 3.88],
                [1.085, 1.190, 1.245, 1.262, 1.250, 1.218, 1.158, 1.092, 1.018, 0.925, 0.872, 0.852])
ROWS_ABOVE = 8      # lines between the lateral line and the back
ROW = 0.094         # distance of the golden lines below it at the shoulder
SCALE_LENGTH = 0.060

# The faint upright bars of the silver fish: place, strength, half width.
BARS = [(1.08, 0.75, 0.105), (1.56, 0.80, 0.105), (2.02, 1.00, 0.110), (2.46, 0.85, 0.100), (2.88, 0.80, 0.090), (3.27, 0.65, 0.075), (3.66, 0.60, 0.065)]
# The pale bars of the breeding male; they lean back a little towards the belly.
PALE_BARS = [(1.70, 0.40, 0.040), (2.13, 1.00, 0.062), (2.52, 0.50, 0.042)]


def bars(d, y, t):
    """Strength 0..1 of the faint bars, which are broken up along the rows of scales."""
    strength = np.zeros_like(d)
    for at, power, wide in BARS:
        middle = at + 0.06 * (noise(y * 5, np.full_like(y, at * 7), 26) - 0.5)
        strength = np.maximum(strength, power * step(wide + 0.055, wide - 0.045, np.abs(d - middle)))
    broken = 0.60 + 0.40 * paintkit.cell_random(np.floor(d / SCALE_LENGTH), np.floor(y * 22), 27)
    return strength * broken * np.interp(t, [0.0, 0.10, 0.60, 0.80], [0.45, 0.9, 1.0, 0.0])


def pale_bars(d, y):
    strength = np.zeros_like(d)
    for at, power, wide in PALE_BARS:
        middle = at + 0.16 * (1.0 - y) + 0.05 * (noise(y * 7, np.full_like(y, at * 7), 28) - 0.5)
        ends = step(0.42, 0.62, y) * step(1.46, 1.22, y)
        strength = np.maximum(strength, power * ends * step(wide + 0.030, wide - 0.020, np.abs(d - middle)))
    return strength * (0.55 + 0.45 * step(0.25, 0.55, paintkit.cell_random(np.floor(d / SCALE_LENGTH), np.floor(y * 21), 29)))


def rows(d, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it. Lines run
    between the rows: parallel to the back above the lateral line, nearly level below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = np.interp(points[:, 2] + LENGTH / 2, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [1.6, 2.5, 3.45], [1.0, 0.90, 0.62])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.55 * step(0.05, 0.75, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t, GIRTH, SLATE if male else SILVER)
    row = rows(d, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 on the line
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.97, 0.84, t) * step(3.84, 3.66, d)
    colour = mix(colour, (44, 66, 104) if male else (214, 232, 243), 0.55 * step(0.26, 0.0, np.abs(t - 0.50)) * step(3.4, 2.8, d))
    # Scales: a bright middle, a shaded hind edge.
    colour *= (1 + scaled * (0.05 * step(0.8, 0.2, np.hypot((cx - 0.45) * 1.6, across)) - 0.07 * step(0.20, 0.05, np.abs(cx - 0.96 + 0.40 * across ** 2)) + 0.045 * (chance - 0.5)))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.0, 1.04, 1.03, 1.0, 0.95, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 5, t * 7, 1) - 0.5))[..., None]
    if male:
        colour = mix(colour, (176, 204, 230), 0.80 * pale_bars(d, y))
    else:
        colour = mix(colour, (80, 82, 88), 0.42 * bars(d, y, t))

    # Below the lateral line golden lines, interrupted here and there, take turns with rows of
    # bluish white dashes, one to a scale. The lines are strongest in the middle of the flank.
    between = np.floor(row)
    reach = step(1.10, 1.45, d) * step(3.45, 2.95, d) * step(6.9, 5.2, row) * (row > 0.3)
    whole = step(0.24, 0.46, noise(d * 3.4, between * 7.3, 9))
    colour = mix(colour, (96, 110, 128) if male else GOLD, (0.22 if male else 0.66) * reach * whole * step(0.50, 0.80, across))
    dash = (across < 0.42) * (cx > 0.18) * (cx < 0.80) * step(0.25, 0.55, chance)
    colour = mix(colour, (86, 142, 214) if male else SHINE, (0.26 if male else 0.75) * dash * step(0.95, 1.3, d) * step(3.75, 3.3, d) * (row > 0.5) * step(0.92, 0.80, t))
    colour = mix(colour, (70, 88, 122) if male else (196, 206, 206), 0.35 * scaled * (row < -0.5) * (chance > 0.62) * (across < 0.6) * step(0.05, 0.2, t))
    # lateral line: a row of pale dashes with a hint of shadow below
    height = y - np.interp(d, *LATERAL_LINE)
    line = (np.abs(height) < 0.0095) & (d > 1.03) & (d < 3.90)
    colour = mix(colour, (112, 128, 152) if male else (244, 243, 232), 0.85 * line * (cx < 0.70))
    colour = mix(colour, (26, 30, 40) if male else (108, 112, 112), 0.35 * (height < -0.0095) * (height > -0.0215) * (d > 1.03) * (d < 3.6))
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > 1.08) * (d < 3.26) - 0.08 * (t > 0.985) * (d > 2.55) * (d < 3.38))[..., None]
    # shadow behind the gill cover, the dusky root of the pectoral fin
    colour *= (1 - 0.28 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 3.6) * (k < 6.5))[..., None]
    root = np.hypot((d - 1.20) / 0.075, (y - 0.665) / 0.080)
    colour = mix(colour, (26, 28, 36) if male else (112, 100, 84), 0.65 * step(1.15, 0.75, root))
    # the stain that runs down from the beginning of the lateral line behind the gill cover
    stain = np.hypot((d - 1.05) / 0.060, (y - 1.02) / 0.20)
    colour = mix(colour, BLACK if male else (104, 92, 74), 0.50 * step(1.15, 0.6, stain))
    head = paint_head(mask, y, d, k, ring, t, xs, ys, male)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, male):
    """Silver without lines, dark between the eyes; its shapes are the bones under the skin. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 13, block(t) * 13, 2)
    trunk = ramp(t, GIRTH, SLATE if male else SILVER)
    head = mix(ramp(t, HEAD_GIRTH, HEAD_SLATE if male else HEAD_SILVER), trunk, step(0.62, 0.95, d))    # no seam at the nape
    head = mix(head, (38, 44, 58) if male else (118, 124, 122), 0.55 * step(0.42, 0.08, d) * step(0.60, 0.30, t))     # the darker snout
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.88, 0.95, 1.03, 1.0, 0.99, 0.95, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(0.690, 1.18), (0.712, 1.00), (0.708, 0.80), (0.675, 0.665), (0.59, 0.575), (0.46, 0.560)]
    cheek_line, _ = paintkit.polyline_distance(d, y, edge)
    behind = (d > np.interp(y, [0.555, 0.575, 0.665, 0.80, 1.00, 1.18], [0.47, 0.59, 0.675, 0.708, 0.712, 0.690])) & (y < 1.18)
    sides = step(0.90, 0.78, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 0.28) & (y < 1.0) & (y > 0.55)
    head *= (1 + cheek * sides * (0.07 * step(0.20, 0.02, np.hypot(d - 0.56, (y - 0.72) * 1.2)) - 0.11 * step(0.060, 0.009, cheek_line)))[..., None]
    head = mix(head, (66, 90, 130) if male else (238, 243, 247), 0.45 * behind * sides * step(0.012, 0.03, cheek_line) * step(0.11, 0.04, cheek_line))
    sheen = np.round(step(0.40, 0.75, noise(block(d) * 7, block(y) * 8, 4)) * 3) / 3
    head = mix(head, (58, 92, 148) if male else (206, 222, 238), 0.45 * behind * sheen)
    head = mix(head, (22, 26, 36) if male else (116, 122, 126), 0.55 * sides * (cheek_line < 0.0088) * step(1.18, 1.04, y))
    # scales on the gill cover and the nape
    scale_row = np.floor(ys / 4.0)
    scale_along = xs / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.42, 0.75, np.hypot(scale_along - np.floor(scale_along) - 0.62, (ys / 4.0 - scale_row - 0.5) * 0.9))
    head *= (1 + step(0.60, 0.74, d) * step(0.90, 0.80, t) * (0.03 - 0.07 * rim))[..., None]
    if male:    # bright blue between the eyes and in short streaks before and below them
        band = step(0.085, 0.045, np.abs(d - 0.455 - 0.03 * (fleck - 0.5))) * step(0.30, 0.20, t)
        second = 0.65 * step(0.045, 0.020, np.abs(d - 0.255)) * step(0.32, 0.18, t)
        head = mix(head, BLUE, 0.85 * np.maximum(band, second) * (0.70 + 0.30 * (paintkit.cell_random(xs // 2, ys // 2, 33) > 0.35)))
        streak = np.minimum(paintkit.polyline_distance(d, y, [(0.27, 0.865), (0.36, 0.735), (0.50, 0.700)])[0], paintkit.polyline_distance(d, y, [(0.655, 1.03), (0.665, 0.90)])[0])
        head = mix(head, BLUE, 0.60 * step(0.020, 0.009, streak))
    else:
        head = mix(head, (62, 64, 64), 0.42 * step(0.17, 0.05, np.abs(d - 0.47)) * step(0.24, 0.10, t))      # the dark mark between the eyes
        head = mix(head, (80, 82, 88), 0.32 * bars(d, y, t))
    # pale membrane along the lower edge of the gill cover, the dark stain at its upper corner, folds of the throat
    head = mix(head, (84, 98, 120) if male else (238, 240, 238), 0.55 * (ring > GILL_RING - 0.09) * (k > 5.0) * (k < 6.6))
    rim_width = np.interp(y, [0.72, 0.84, 1.00, 1.16], [0.03, 0.11, 0.15, 0.0])
    head = mix(head, BLACK if male else (72, 62, 54), 0.80 * (ring > GILL_RING - rim_width) * (y > 0.72) * (y < 1.16))
    head *= (1 - 0.06 * step(0.84, 0.88, t) * step(0.41, 0.52, d) * ((t * 26) % 1 < 0.3))[..., None]

    # Lips around a small mouth, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.05, 0.125, 0.20, 0.27], [0.056, 0.047, 0.034, 0.015])   # the whole first ring, then a strip that narrows to the corner
    front = (y > cleft - 0.013) & (d < 0.27)
    lip = front & ((ring < 1) | (y < cleft + height))
    fold = front & ~lip & ((ring < 1.16) | (y < cleft + height + 0.013))
    head = mix(head, (78, 86, 104) if male else (196, 198, 198), 0.88 * lip)
    head = mix(head, (22, 26, 36) if male else (104, 108, 110), 0.55 * fold)
    head = mix(head, (30, 28, 36) if male else (84, 74, 78), 0.8 * step(0.28, 0.245, d) * (y > cleft - 0.022) * (y < cleft + 0.0105))
    for at in ((0.225, 0.985), (0.262, 1.012)):
        head = mix(head, (14, 16, 22) if male else (50, 52, 54), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.0140))
    return head


def paint_jaw(attrs, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    shades = [(76, 84, 102), (72, 80, 98), (52, 60, 78), (60, 67, 84), (68, 74, 88)] if male else [(192, 194, 195), (190, 193, 195), (196, 203, 207), (220, 225, 227), (232, 236, 236)]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], shades)
    colour = mix(colour, (24, 28, 38) if male else (112, 116, 124), 0.42 * (np.abs(k - 1.72) < 0.14) * step(0.03, 0.06, d))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 14, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (30, 28, 36) if male else (104, 92, 96), 0.35 * (k < 1.09))


def paint_eye(attrs, male):
    """Bronze iris with a golden ring around the large pupil, one highlight; around it the raised rim
    of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    shades = [(120, 100, 82), (128, 104, 78), (110, 88, 66), (74, 62, 54)] if male else [(204, 192, 168), (206, 184, 144), (184, 154, 108), (128, 106, 80)]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], shades)
    colour = mix(colour, (84, 66, 50), 0.40 * step(0.70, 0.92, radius))
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (198, 160, 92) if male else (240, 206, 130), colour)
    colour = np.where((radius <= 0.50)[..., None], (13, 13, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (30, 32, 42) if male else (76, 74, 72), colour)
    skin = [(56, 64, 82), (52, 60, 80), (44, 52, 70), (36, 42, 56)] if male else [(212, 219, 222), (184, 192, 196), (146, 153, 154), (106, 112, 111)]
    colour = np.where((radius > 1.03)[..., None], ramp(up, [-1.3, -0.4, 0.5, 1.3], skin), colour)
    if male:    # the blue between the eyes begins at the rim of the socket
        colour = mix(colour, BLUE, 0.70 * (radius > 1.03) * step(0.75, 1.0, up))
    return np.where((np.maximum(np.abs(a + 0.032), np.abs(b - 0.032)) < 0.0112)[..., None], (250, 250, 248), colour)


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the soft rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def specks(m, seed, steps=5):
    """Small pale spots on the membrane between the rays, in uneven rows."""
    place = m.along * steps + 0.5 * (m.cell % 2)
    drop = np.hypot((place - np.floor(place) - 0.5) * 1.1, m.across - 0.5) < 0.36
    return drop * (paintkit.cell_random(m.cell, np.floor(place), seed) > 0.52) * (m.along > 0.12) * (m.along < 0.88)


def paint_dorsal(m, first, last, male):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky between
    pale pointed spines, with pale specks between the soft rays."""
    shades = [(44, 50, 64), (40, 46, 62), (32, 37, 52), (26, 30, 44)] if male else [(146, 151, 150), (138, 143, 144), (112, 116, 120), (74, 77, 84)]
    colour = ramp(m.along, [0.0, 0.45, 0.80, 1.0], shades)
    colour *= (1 + 0.10 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.18 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES
    colour = np.where(soft[..., None], rays_of(m, colour, (66, 76, 98) if male else (148, 151, 148), 0.45, first=SPINES), colour)
    colour = mix(colour, (76, 146, 226) if male else (176, 188, 194), (0.62 if male else 0.38) * soft * specks(m, 41))
    if male:
        colour = mix(colour, BLUE, 0.55 * ~soft * step(0.62, 0.70, m.along) * step(0.86, 0.76, m.along))
    spine = (m.ray < THICK) & (m.cell + m.across < SPINES - 0.5)
    pale = [(92, 102, 124), (112, 126, 152), (120, 146, 186)] if male else [(206, 208, 200), (220, 220, 210), (206, 206, 200)]
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.7, 1.0], pale), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 7, SPINES], [0.34, 0.24, 0.06])
    limit = np.where(soft, 1 - 0.04 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, THICK)) & (m.along <= 1.04))


def paint_anal(m, male):
    """Dusky, darker towards the margin, with pale specks and a thin bluish white edge."""
    shades = [(46, 53, 70), (38, 44, 60), (26, 30, 44)] if male else [(142, 146, 146), (108, 112, 116), (70, 73, 82)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], shades)
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (66, 78, 102) if male else (146, 150, 152), 0.4, first=3)
    colour = mix(colour, (76, 146, 226) if male else (176, 190, 200), (0.62 if male else 0.40) * specks(m, 42, 4) * (m.cell >= 2))
    colour = np.where(((m.ray < THICK) & (m.cell + m.across < 2.5))[..., None], (116, 142, 182) if male else (206, 214, 220), colour)
    colour = mix(colour, BLUE if male else (186, 212, 238), 0.80 * step(0.88, 0.94, m.along))
    limit = 1 - np.where(m.cell < 3, 0.18, 0.04) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pelvic(m, male):
    """Dusky with paler rays; the spine and the outer edge are bluish white."""
    shades = [(50, 58, 76), (40, 47, 64), (30, 35, 50), (24, 28, 42)] if male else [(166, 168, 160), (128, 131, 126), (96, 100, 103), (72, 76, 86)]
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], shades)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (72, 86, 112) if male else (164, 164, 150), 0.50, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.40))[..., None], (92, 140, 208) if male else (212, 224, 234), colour)
    colour = mix(colour, BLUE if male else (190, 212, 234), 0.70 * step(0.90, 0.95, m.along))
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_caudal(m, male):
    """Dusky grey, washed with blue on the lobes, with a dark rear margin and pale blue tips."""
    shades = [(52, 60, 78), (42, 49, 66), (34, 40, 56)] if male else [(186, 193, 197), (152, 160, 167), (118, 127, 139)]
    colour = ramp(m.along, [0.0, 0.30, 0.70], shades)
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (44, 82, 150) if male else (104, 134, 178), 0.45 * step(0.25, 0.7, outer) * step(0.30, 0.65, m.along))
    lines = (m.ray < THIN) | ((np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.5))
    colour = np.where(lines[..., None], colour * (1 - 0.13 * step(0.15, 0.45, m.along))[..., None], colour)
    colour = mix(colour, (84, 152, 232) if male else (170, 196, 222), (0.55 if male else 0.28) * specks(m, 43, 9) * step(0.35, 0.5, m.along) * (outer > 0.3))
    start = np.interp(outer, [0.0, 0.3, 0.7, 1.0], [0.80, 0.85, 0.89, 0.91]) - 0.04 * lines      # reaches further in along the rays
    colour = mix(colour, (20, 24, 38) if male else (48, 52, 66), 0.85 * step(start - 0.06, start + 0.10, m.along))
    colour = mix(colour, BLUE if male else (150, 190, 232), 0.75 * (outer > 0.92) * step(0.35, 0.60, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


def paint_pectoral(m, male):
    """Clear: close to the colour of the flank, so that it reads as translucent, with a dusky upper edge."""
    shades = [(40, 46, 60), (52, 61, 80), (60, 71, 94), (66, 79, 104)] if male else [(168, 158, 136), (206, 208, 200), (218, 225, 226), (226, 233, 236)]
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], shades)
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (44, 52, 70) if male else (190, 193, 186), 0.6, branch=0.62)
    colour = np.where(((m.ray < 0.0135) & (m.cell + m.across < 0.45))[..., None], (34, 40, 54) if male else (158, 156, 146), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN)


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
    for name, plain in (("mouth", (120, 84, 84)), ("gills", (32, 34, 42) if male else (82, 78, 80))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED, male), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole), male),
                "anal": lambda m: paint_anal(m, male), "pelvic": lambda m: paint_pelvic(m, male),
                "caudal": lambda m: paint_caudal(m, male), "pectoral": lambda m: paint_pectoral(m, male)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rows_shown, columns_shown = np.nonzero(mask)
        box = np.s_[rows_shown.min():rows_shown.max() + 1, columns_shown.min():columns_shown.max() + 1]     # the rest of the texture costs time only
        mask, attrs = mask[box], attrs[box]
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 1.08
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second. The deep front stays stiff and the drive comes from the
    # rear; the pectoral fins row along with every beat.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 11.0, 105), ("caudal_fin", 15.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 8 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (9, 0, sign * 5))
    fold_dorsal(swim, 0.15, 0.05)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.30, 0.15)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.665 + 0.25 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, breeding in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, breeding)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
