"""Bluegill (Lepomis macrochirus): model, textures of both sexes and animations.

    python tools/species/bluegill.py            writes the asset files
    python tools/species/bluegill.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the
tips of the tail. All measures below are in PERCENT OF THE TOTAL LENGTH, as read off photographs taken
exactly from the side: `d` behind the tip of the snout, `h` above it. `at(d, h)` turns them into units.
The body is 43 % of the length deep but only 15 % wide, the scales end at 86 %, the ear flap is black
to its edge, and the pointed pectoral fin reaches beyond the middle of the fish. Large breeding males
have a texture of their own, with a copper breast on a body of dark blue and violet.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bluegill"
WIDTH, HEIGHT = 512, 256
DENSITY = 130       # texels per unit
EYE_DENSITY = 170
LENGTH = 2.88
PC = LENGTH / 100   # one percent of the length in units
SNOUT = 0.2 + 17.4 * PC     # height of the snout; the lowest point of the belly is at 0.2


def z(d):
    return d * PC - LENGTH / 2


def y(h):
    return SNOUT + h * PC


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.3, -1.9, 1.8),
    (2.0, 4.8, -3.5, 2.6),
    (4.6, 7.4, -5.3, 3.4),
    (10.0, 12.5, -8.4, 4.6),
    (15.0, 16.9, -10.8, 5.5),
    (20.0, 20.2, -13.2, 6.3),
    (25.0, 23.3, -15.4, 6.9),
    (30.0, 25.2, -16.9, 7.3),
    (35.0, 25.9, -17.4, 7.6),
    (40.0, 25.9, -17.3, 7.7),
    (45.0, 25.4, -16.9, 7.5),
    (50.0, 24.4, -16.4, 7.0),
    (55.0, 22.8, -15.6, 6.4),
    (60.0, 20.4, -13.9, 5.6),
    (65.0, 17.0, -11.0, 4.7),
    (70.0, 13.0, -7.4, 3.8),
    (76.0, 9.7, -4.7, 3.0),
    (84.0, 8.3, -4.1, 1.8),
    (90.0, 8.8, -4.6, 1.2),
])
MOUTH_CORNER = 4.6
JOINTS = (52.5, 69.5, 84.0)       # body | rear | tail | caudal fin
AXIS = 2.1                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Narrow on the back and sharp on the
# belly, as in a plate, but with seven facets a side that each look a clearly different way.
BODY_SHAPE = [(0.32, 0.030), (0.64, 0.130), (0.89, 0.290), (1.00, 0.49), (0.88, 0.73), (0.43, 0.975)]
REAR_SHAPE = [(0.36, 0.040), (0.70, 0.150), (0.93, 0.310), (1.00, 0.50), (0.86, 0.73), (0.43, 0.970)]
TAIL_SHAPE = [(0.62, 0.090), (0.62, 0.090), (0.96, 0.310), (1.00, 0.52), (0.60, 0.94), (0.60, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.018, 0.022, 0.015, 0.0)  # how far the gill cover stands out from the shoulder, in units


def top(d):
    return y(OUTLINE("top", d))


def bot(d):
    return y(OUTLINE("bot", d))


def half_width(d):
    return OUTLINE("w", d) * PC


def mouth(d):
    """Height of the line where the jaws meet: tiny and steeply oblique, its corner well in front of the eye."""
    return y(0.75 - d * 2.75 / MOUTH_CORNER)


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.88 * w, b + 0.42 * (m - b), z(d)), (0.54 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m - 0.0015, z(d))
    return rounded(np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle]), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.4], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.78, 0.075), (0.96, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([18.4, 18.4, 18.2, 18.0, 18.0, 17.4, 14.6, 11.4], [(0.34, 0.025), (0.68, 0.10), (0.92, 0.225), (1.0, 0.68), (0.87, 0.85), (0.44, 0.975)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    middle = 10.8
    eye = section([middle, middle, middle, middle, middle, 10.6, 9.5, 8.0], [(0.40, 0.02), (0.75, 0.08), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.46, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (middle - MOUTH_CORNER) / (18.0 - MOUTH_CORNER)
    gill = section([27.8, 27.8, 27.6, 27.8, 28.0, 26.0, 20.5, 13.6], [(0.32, 0.03), (0.65, 0.125), (0.90, 0.285), (1.0, 0.49), (0.90, 0.73), (0.46, 0.970)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.96
    fork[:, 2] += (0.070, 0.095, 0.095, 0.110, 0.110, 0.095, 0.095, 0.070)
    return [
        snout(0.25, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(2.0, [(0.46, 0.05), (0.82, 0.18), (0.98, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([39.5, 39.5, 39.5, 39.5, 39.5, 39.2, 38.2, 37.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 12
EYE = dict(d=9.6, h=4.5, radius=0.094)
SOCKET = 1.28    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# The ear flap, a broad round tongue that the gill cover runs out into, black to its very edge: where its
# middle lies by length, and half its height. Its front belongs to the skin of the head, the rear is a sheet.
FLAP = ([20.5, 23.0, 25.0, 27.0, 29.0, 30.3, 31.3, 31.9], [8.6, 8.5, 8.3, 8.1, 7.9, 7.8, 7.7, 7.6], [1.0, 2.2, 2.8, 3.1, 3.0, 2.5, 1.7, 0.4])
FLAP_BOX = (25.0, 32.4, 4.2, 12.0)     # the sheet: front, rear, lower and upper edge

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (333, 2), "anal": (408, 2), "pelvic": (410, 88), "eye": (336, 138), "jaw": (384, 138), "flap": (420, 128), "mouth": (454, 128), "gills": (464, 128),
          "stalk": (474, 128), "dorsal_2": (404, 164), "dorsal_1": (2, 192), "pectoral": (142, 198)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the end of the tail stalk

SPINES, SOFT = 10, 11           # rays of the dorsal fin
SHARED = SPINES - 1             # both parts show the membrane behind the last spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright, in units."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        base = bot(d) if down else top(d)
        rays.append(((d * PC, base), ((d + length * np.sin(angle)) * PC, base + length * PC * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """Stout spines, then without any notch the soft rays of a higher lobe, drawn out to a blunt corner."""
    spines = [5.4, 7.6, 8.9, 9.6, 9.9, 9.9, 9.8, 9.7, 9.7, 9.9]
    soft = [10.8, 11.9, 12.9, 13.8, 14.4, 14.5, 14.0, 13.0, 11.6, 9.8, 7.6]
    bases = np.concatenate([np.linspace(30.5, 54.0, SPINES), np.linspace(55.8, 69.6, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 2, 5, 9, 13, 16, 20], [22, 32, 38, 43, 51, 61, 80]))


def anal_rays():
    """Three spines, each longer than the one before, and a round lobe opposite the soft dorsal fin."""
    lengths = [3.6, 5.8, 7.6, 9.8, 11.2, 12.2, 12.8, 13.0, 12.7, 11.9, 10.6, 8.8, 6.8]
    bases = np.concatenate([[52.8, 54.8, 56.8], np.linspace(58.6, 70.4, 10)])
    return lean(bases, lengths, np.interp(np.arange(13), [0, 2, 7, 12], [32, 40, 56, 80]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, height), in units."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.11, 0.33, 0.56, 0.78, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [95.4, 95.7, 97.2, 99.0, 100.15, 99.6, 97.2])     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 2.0, 6.0, 10.0, 13.4, 15.2, 15.6])
    caudal = [(((84.3 + 0.8 * (1 - abs(t))) * PC, y(AXIS + 5.9 * t)), (d * PC, y(AXIS + 0.3 + h))) for t, d, h in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # long and pointed like a sickle: the upper rays reach far past the lowest
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 7.4, 12.0, 17.4, 24.0, 26.6, 20.5]) * PC
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-42, -16, -3, 3]))
        base = np.array([0.4 * t, 2.2 * t]) * PC
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = np.array([(15.4, 3.2), (17.0, 1.8), (15.0, -0.6), (12.6, -2.4), (10.2, -3.6), (7.8, -4.4)]) * PC
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.35, -1.35, 6) * PC, pelvic_tips)]
    more = dict(pad=0.016, embed=0.035)
    first, second = dorsal[:SPINES + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPINES], **more),
        "dorsal_2": Fin(second, [0, 4, 7, 9, len(second) - 1], **more),
        "anal": Fin(anal, [0, 3, 7, 10, 12], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 15, 18], pad=0.014, embed=0.06),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], **more),
        "pelvic": Fin(pelvic, [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.185, y(-3.6), z(29.0)])
PECTORAL_ALONG = unit([0.27, -0.05, 0.96])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.060, y(-15.7), z(31.5)])
PELVIC_ALONG = unit([0.20, -0.46, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.76, 0))
    body = model.bone("body", "root", (0, 0.76, z(37.5)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, y(-3.4), z(5.0)))
    model.bone("dorsal_fin_1", "body", (0, float(top(30.5)), z(30.5)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(52.8)), z(52.8)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / PC
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.04)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, SNOUT + 0.2, z(3.2)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j], -uv[1] / DENSITY) for j, uv in zip(corners, flat)], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.065)
        flats = [Loft.unroll(loft, inner), loft.flat[index]]
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 4, 5, 7]     # the slender tail has five facets
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], patch("stalk", 4), outward=(0, 0, 1), island="stalk")

    # Lower jaw: a wedge of its own, so that the mouth can open. It juts out a hair beyond the upper one.
    def jaw_ring(d, scale=1.0, tongue=0.014):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.97, tongue=0.001), jaw_ring(2.2), jaw_ring(5.1, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.05, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)
    add_flaps(body)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "flap"), without=("jaw",), tolerance=0.02)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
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

    foot, dome = circle(SOCKET, -0.006), circle(0.80, 0.027)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(SOCKET, 0.010)[::2]]


def add_flaps(body):
    """The ear flaps: a sheet each side that lies on the gill cover in front and stands off behind."""
    front, rear, low, high = FLAP_BOX
    u, v = LAYOUT["flap"]
    corners = [(front, high), (rear, high), (rear, low), (front, low)]
    for side in (1, -1):
        body.add([(side * (half_width(d) - 0.004 if d == front else half_width(d) + 0.026) * (0.975 if h == high else 1.0), y(h), z(d)) for d, h in corners],
                 [(u + (d - front) * PC * DENSITY, v + (high - h) * PC * DENSITY) for d, h in corners], outward=(side, 0, 0), island="flap", attrs=corners, mirrored=side < 0)

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as rich as they should.

INK = (20, 23, 34)              # the ear flap
GIRTH = [0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.80, 0.90, 1.00]


class Usual:
    """Females and most males: olive back, bluish silver flank with dusky bars, pale yellow breast."""
    skin = [(66, 70, 42), (80, 86, 50), (114, 122, 76), (154, 164, 122), (182, 194, 168), (198, 208, 190), (222, 218, 168), (246, 228, 146), (250, 234, 160)]
    tail = [(76, 74, 40), (88, 86, 44), (118, 112, 56), (150, 140, 74), (170, 158, 88), (182, 170, 104), (196, 184, 124), (210, 198, 142), (216, 206, 152)]
    shine, shining = (158, 192, 224), 0.55          # the blue on the flank, and how strong it is
    light, lit = (240, 234, 160), 0.60              # the bright middles of the scales
    edge, edged = (74, 78, 58), 0.42                # their dark rims
    bar, barred = (62, 66, 44), 0.64
    breast, breasted = (255, 222, 96), 0.75
    head = [(72, 74, 46), (82, 86, 54), (108, 116, 78), (146, 158, 132), (168, 188, 188), (184, 204, 214), (214, 216, 204), (240, 224, 164)]
    cheek, cheeks = (176, 184, 230), 0.60           # lilac sheen of cheek and gill cover
    jaw, jaws = (138, 206, 226), 0.55               # turquoise along the lower edge of the gill cover
    speckle, speckled = (96, 100, 118), 0.35
    lip = (158, 158, 138)
    fin = [(116, 114, 74), (126, 124, 86), (112, 112, 86), (94, 96, 80)]
    ray, rim = (164, 160, 112), (150, 150, 118)
    blotch = (26, 28, 38)
    anal = [(168, 164, 116), (160, 156, 116), (132, 132, 108), (108, 110, 98)]
    pelvic = [(176, 172, 132), (152, 150, 124), (122, 124, 112)]
    pectoral, veiled = (206, 184, 84), 0.62
    caudal = [(134, 126, 70), (128, 126, 78), (104, 106, 78), (84, 86, 72)]
    iris = [(146, 88, 50), (88, 58, 40)]


class Male(Usual):
    """A large breeding male: dark blue and violet, the breast bright copper, the fins nearly black."""
    skin = [(44, 50, 54), (52, 60, 68), (72, 86, 102), (98, 116, 146), (114, 130, 168), (126, 134, 172), (146, 130, 150), (168, 122, 106), (180, 124, 90)]
    tail = [(54, 56, 46), (64, 66, 52), (90, 92, 74), (118, 118, 104), (132, 132, 124), (140, 136, 132), (146, 136, 132), (150, 136, 126), (154, 138, 122)]
    shine, shining = (116, 148, 222), 0.55
    light, lit = (184, 196, 214), 0.45
    edge, edged = (34, 38, 58), 0.55
    bar, barred = (30, 36, 54), 0.50
    breast, breasted = (255, 124, 30), 0.96
    head = [(44, 50, 54), (54, 62, 70), (76, 88, 104), (102, 112, 148), (124, 128, 180), (136, 136, 192), (130, 136, 176), (140, 128, 140)]
    cheek, cheeks = (172, 146, 220), 0.60
    jaw, jaws = (72, 208, 236), 0.90
    speckle, speckled = (44, 44, 72), 0.55
    lip = (120, 128, 150)
    fin = [(70, 74, 80), (72, 76, 86), (62, 64, 76), (54, 54, 64)]
    ray, rim = (92, 98, 112), (166, 108, 62)
    blotch = (14, 15, 24)
    anal = [(70, 72, 82), (58, 62, 76), (46, 50, 64), (40, 42, 54)]
    pelvic = [(66, 68, 80), (50, 54, 68), (40, 42, 56)]
    pectoral, veiled = (166, 128, 60), 0.62
    caudal = [(82, 82, 72), (76, 78, 74), (62, 62, 64), (52, 50, 56)]
    iris = [(160, 58, 38), (92, 36, 32)]


# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another.
ROW_ZERO = ([25, 37, 52, 67, 84], [4.2, 4.4, 4.0, 2.6, 2.1])
ROW_WIDTH = ([25, 40, 52, 60, 70, 78, 86], [1.85, 1.85, 1.75, 1.60, 1.40, 1.25, 1.20])
SCALE_LENGTH = ([0, 25, 52, 68, 86], [1.70, 1.70, 1.62, 1.45, 1.30])
_AT = np.linspace(0, 92, 1101)
_COLUMNS = np.concatenate([[0], np.cumsum((_AT[1] - _AT[0]) / np.interp(_AT[1:], *SCALE_LENGTH))])
LATERAL_LINE = ([28, 36, 44, 52, 60, 68, 75, 85], [11.5, 14.6, 15.3, 13.8, 10.2, 5.6, 3.2, 2.2])
BARS = [(33.0, 1.5), (39.6, 1.7), (46.2, 1.7), (52.8, 1.7), (59.4, 1.6), (66.0, 1.5), (72.6, 1.3), (79.0, 1.2)]    # middle and half width


def scales(d, h):
    """The scale a place lies on, by row and column, how the place lies on it, along and across from its
    middle, and how near the edge to the next scale is, 0 on the edge. Every other row is shifted by half
    a scale, so that the edges meet as they do in chain mail and not as in a wall of bricks."""
    row = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    found = []
    for near_row in (-1, 0, 1):
        r = np.round(row) + near_row
        shift = 0.5 * (r % 2)
        for near_column in (-1, 0, 1):
            c = np.floor(along + shift) + near_column
            u, v = along - (c + 0.5 - shift), row - r
            found.append((np.hypot(u, v * 1.05), r, c, u, v))
    away = np.stack([f[0] for f in found])
    best = away.argmin(axis=0)
    r, c, u, v = (np.take_along_axis(np.stack([f[i] for f in found]), best[None], axis=0)[0] for i in (1, 2, 3, 4))
    two = np.partition(away, 1, axis=0)
    return r, c, u, v, two[1] - two[0]


def bars(d, h, t):
    """The dusky bars, uneven like links of a chain; they fade out towards the belly."""
    place = d + 0.9 * (noise(d * 0.10, h * 0.42, 25) - 0.5)
    found = np.zeros(d.shape)
    for index, (middle, half) in enumerate(BARS):
        # each bar leans a little and parts in the middle of the flank
        width = half * (0.72 + 0.62 * noise(h * 0.35 + 9 * index, 0 * d, 26))
        found = np.maximum(found, step(width + 0.55, width - 0.35, np.abs(place - middle)))
    return found * np.interp(t, [0.0, 0.10, 0.50, 0.70, 0.86], [0.55, 1.0, 0.85, 0.45, 0.0])


def flank(d, h, t, look):
    """Skin with its scales behind the head: `d` and unrolled height `h` in percent, `t` the way round the girth."""
    colour = mix(ramp(t, GIRTH, look.skin), ramp(t, GIRTH, look.tail), step(50, 74, d))
    blue = step(66, 46, d) * np.interp(t, [0.22, 0.42, 0.66, 0.84], [0, 1, 1, 0]) * (0.55 + 0.45 * noise(d * 0.14, h * 0.20, 21))
    colour = mix(colour, look.shine, look.shining * blue)
    bar = bars(d, h, t)
    colour = mix(colour, look.bar, look.barred * bar)

    shown = np.interp(t, [0.01, 0.05, 0.80, 0.95], [0, 1, 1, 0.25])
    r, c, u, v, edge = scales(d, h)
    chance = paintkit.cell_random(c, r + 40, 5)
    # A bright patch in the front of each scale and a dark hind rim, which the next one casts.
    patch = (np.hypot((u + 0.06) / 0.34, v / 0.40) < 1) * np.interp(t, [0.05, 0.25, 0.60, 0.85], [0.35, 0.85, 1.0, 0.55])
    colour = mix(colour, look.light, look.lit * shown * patch * (0.30 + 0.70 * chance) * (1 - 0.62 * bar))
    rim = (edge < 0.20) & (u > -0.10)
    colour = mix(colour, look.edge, look.edged * shown * rim * np.interp(t, [0.1, 0.5, 0.9], [1.0, 0.62, 0.35]))
    # On nape and shoulder each scale has a dark spot instead.
    nape = step(46, 30, d) * step(0.40, 0.22, t) * shown
    spot = np.hypot((u - 0.02) / 0.30, v / 0.34) < 1
    return mix(colour, look.bar, 0.55 * nape * spot)


def breast(d, h, look):
    """How much of the colour of the breast shows: under the throat and up to the root of the pectoral fin."""
    ragged = 2.6 * (noise(d * 0.30, h * 0.34, 33) - 0.5)
    front = step(10.5, 14.5, d + ragged) * step(47, 27, d + 2 * ragged)
    return look.breasted * front * step(-3.8, -8.6, h + ragged - 0.10 * (d - 28))


def paint_skin(attrs, look):
    x, height, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, height, h = (d + LENGTH / 2) / PC, (height - SNOUT) / PC, (h - SNOUT) / PC

    colour = flank(d, h, t, look)
    warm = mix(np.zeros((*d.shape, 3)) + look.breast, colour, 0.28)
    colour = mix(colour, warm, breast(d, height, look))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.02, 1.06, 1.04, 1.0, 0.96, 0.97, 0.98])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.2, t * 6, 1) - 0.5))[..., None]
    line = np.abs(height - np.interp(d, *LATERAL_LINE)) < 0.22
    colour = mix(colour, look.light, 0.34 * line * ((np.interp(d, _AT, _COLUMNS) % 1) < 0.6) * (d > 29.5) * (d < 84) * (t < 0.7))
    # the last scales take on the tone of the fin they end on
    colour = mix(colour, look.caudal[0], 0.50 * step(80.5, 86.5, d))
    colour *= (1 - 0.20 * (t < 0.025) * (d > 30) * (d < 70))[..., None]     # a dark line where the fins stand on the body
    # the fleshy root of the pectoral fin, and the shadow behind the gill cover
    colour = mix(colour, mix(np.array(look.pectoral, float), look.breast, 0.35), 0.70 * step(1.1, 0.7, np.hypot((d - 29.6) / 1.9, (height + 3.6) / 3.0)))
    colour *= (1 - 0.36 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(height, d, k, ring, t, h, look), colour)


PREOPERCLE = [(17.0, 8.0), (17.3, 3.5), (17.2, -1.5), (16.2, -5.0), (13.6, -6.8), (11.0, -6.6)]


def paint_head(height, d, k, ring, t, h, look):
    """Olive or slate above, a bluish cheek with a lilac sheen, turquoise along jaw and gill cover."""
    head = ramp(t, [0.00, 0.10, 0.26, 0.42, 0.56, 0.72, 0.86, 1.00], look.head)
    head = mix(head, look.head[1], 0.55 * step(6.5, 1.0, d) * step(0.70, 0.35, t))     # the darker snout
    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    lilac = np.exp(-((d - 21) / 5.5) ** 2 - ((height - 1.5) / 5.0) ** 2) + 0.55 * np.exp(-((d - 13) / 3.5) ** 2 - ((height + 2.0) / 2.8) ** 2)
    head = mix(head, look.cheek, look.cheeks * np.clip(lilac, 0, 1) * (0.60 + 0.40 * noise(d * 0.5, height * 0.5, 27)) * sides)
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.84, 0.94, 1.03, 1.03, 1.0, 0.97, 0.98])[..., None]
    head *= (1 + 0.10 * (noise(d * 0.6, h * 0.55, 2) - 0.5))[..., None]

    # Scales of the nape run on from the back.
    nape = step(10.5, 17.0, d + 2.5 * (noise(d * 0.5, h * 0.5, 23) - 0.5)) * step(9.5, 11.5, height) * step(0.015, 0.04, t)
    head = mix(head, flank(d, h, t, look), nape)
    clear = np.hypot(d - EYE["d"], height - EYE["h"]) > EYE["radius"] / PC * 1.2

    # Loose dusky flecks on the gill cover, as if the scales there were smudged.
    fleck = step(0.56, 0.64, noise(d * 0.95 + 3, height * 1.15, 9) * 0.75 + noise(d * 2.1, height * 2.1, 11) * 0.25)
    head = mix(head, look.speckle, look.speckled * fleck * sides * clear * step(11.5, 16.0, d) * step(-6.0, -3.0, height) * step(11.0, 8.5, height))

    # Relief from soft light and shade: the edge of the preopercle and the gill cover behind it.
    line, _ = paintkit.polyline_distance(d, height, PREOPERCLE)
    behind = (d > np.interp(height, [-6.8, -5.0, -1.5, 3.5, 8.0], [13.6, 16.2, 17.2, 17.3, 17.0])) & (height < 9)
    head *= (1 - 0.15 * sides * (~behind) * (d > 6) * (height < 8) * step(1.3, 0.2, line))[..., None]
    head = mix(head, (232, 236, 240), 0.28 * behind * sides * step(0.25, 0.7, line) * step(2.4, 0.9, line))
    head = mix(head, look.head[1], 0.50 * sides * (line < 0.20) * step(7.8, 5.5, height))

    # The turquoise band from the corner of the mouth along the lower edge of head and gill cover.
    band, _ = paintkit.polyline_distance(d, height, [(5.2, -2.9), (8.5, -4.8), (12.0, -6.9), (16.0, -8.0), (20.0, -6.6), (23.5, -3.4)])
    ragged = band + 1.0 * (noise(d * 0.9, height * 0.9, 41) - 0.5)
    head = mix(head, look.jaw, look.jaws * sides * step(1.55, 0.75, ragged) * clear)

    # The breast begins on the throat, in front of the lower edge of the gill cover.
    head = mix(head, look.breast, breast(d, height, look) * 0.45 * step(0.88, 0.97, t))

    # A pale membrane edges the gill cover; its hindmost corner is the ear flap, whose root lies here.
    head = mix(head, look.jaw, 0.45 * (ring > GILL_RING - 0.05) * (k > 4.2) * (k < 6.7))
    head = mix(head, INK, step(21.5, 23.6, d) * step(-0.45, 0.2, flap_shape(d, height)))

    # Lips around a tiny mouth, a fold behind them, two nostrils in front of the eye.
    cleft = (mouth(d) - SNOUT) / PC
    thick = np.interp(d, [0.0, 2.2, 3.6, 5.0], [1.35, 1.20, 1.0, 0.45])
    front = (height > cleft - 0.35) & (d < 5.0)
    lip = front & (height < cleft + thick)
    head = mix(head, look.lip, 0.85 * lip)
    head = mix(head, look.head[0], 0.55 * (front & ~lip & (height < cleft + thick + 0.32)))
    head = mix(head, (54, 42, 42), 0.85 * step(5.2, 4.7, d) * (height > cleft - 0.55) * (height < cleft + 0.25))
    for place in ((4.6, 5.0), (5.6, 5.9)):
        head = mix(head, (40, 40, 34), 0.80 * (np.hypot(d - place[0], height - place[1]) < 0.30))
    return head


def flap_shape(d, h):
    """How far inside the edge of the ear flap a place lies, in percent; negative outside."""
    places, middle, half = FLAP
    return np.minimum(np.interp(d, places, half) - np.abs(h - np.interp(d, places, middle)), 1.4 * (places[-1] - d))


def paint_flap(attrs):
    """Black to its very edge, with no more than a breath of blue in the middle."""
    d, h = attrs[..., 0], attrs[..., 1]
    inside = flap_shape(d, h)
    return ramp(inside, [0.0, 2.8], [INK, (34, 42, 62)]), inside > 0


def paint_jaw(attrs, look):
    d, k, ring = (attrs[..., 2] + LENGTH / 2) / PC, attrs[..., 3], attrs[..., 4]
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [look.lip, look.head[4], mix(np.array(look.head[5], float), look.jaw, 0.4), look.head[6], look.head[7]])
    colour *= (1 + 0.07 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, look.head[1], 0.40 * (np.abs(k - 1.72) < 0.17) * step(0.8, 1.8, d))      # fold under the lower lip
    colour = mix(colour, mix(np.array(look.lip, float), (220, 220, 214), 0.25), 0.8 * step(0.35, 0.0, ring) * (k < 2.2))      # the lip
    return mix(colour, (70, 54, 54), 0.55 * (k < 1.10))


def paint_eye(attrs, look):
    """Large dark pupil with a thin bright ring, a red-brown iris darker above, one highlight;
    around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.8], look.iris)
    colour = np.where((radius > 0.88)[..., None], ramp(b, [-0.9, 0.9], [(150, 132, 92), (84, 78, 62)]), colour)
    colour = np.where((radius < 0.66)[..., None], ramp(b, [-0.6, 0.6], [(214, 176, 104), (168, 120, 70)]), colour)
    colour = np.where((radius < 0.58)[..., None], (13, 14, 22), colour)
    rim = ramp(b, [-1.3, -0.3, 0.5, 1.3], [look.head[4], look.head[3], look.head[2], look.head[2]])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.97) & (radius <= 1.06))[..., None], look.head[0], colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (244, 246, 246), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 / DENSITY, 3.2 / DENSITY, m.gap))


THIN = 0.0042   # half a ray, a little more than half a texel


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def paint_dorsal(m, first, last, look):
    """The whole fin, of which each part shows the membranes from `first` to `last`: dusky olive, with the
    mark of the species, a dark blotch low in the last soft rays."""
    place = m.cell + m.across
    rays = dorsal_rays()
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], look.fin)
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.14 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell >= SPINES - 1
    colour = np.where(soft[..., None], rays_of(m, colour, look.ray, THIN, 0.45, first=SPINES), colour)
    colour = np.where(((m.ray < 0.0056) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [look.ray, look.ray, (206, 204, 176)]), colour)
    mark = np.hypot((place - 17.9) / 2.9, (m.along - 0.36) / 0.38) + 0.75 * (noise(place * 2.0, m.along * 3, 17) - 0.5)
    colour = mix(colour, look.blotch, (0.86 - 0.30 * (np.abs(m.across - 0.5) > 0.36)) * step(1.15, 0.60, mark))
    # behind each spine the membrane falls away from its tip: the saw-toothed edge of the front part
    notch = np.interp(m.cell, [0, 4, SPINES - 2], [0.38, 0.30, 0.18])
    limit = np.where(soft, 1 - 0.035 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.8)
    colour = mix(colour, look.rim, np.where(soft, 0.75, 0.0) * (from_edge(m, rays) - (1 - limit) * 0.3 < 0.014))
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, THIN, 0.0056)) & (m.along <= 1.02))


def paint_anal(m, look):
    rays = anal_rays()
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], look.anal)
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, look.fin[3], 0.40 * step(0.62, 0.92, m.position))       # duskier behind
    colour = rays_of(m, colour, look.ray, THIN, 0.42, first=3)
    limit = np.where(m.cell < 3, 1 - 0.30 * np.clip(m.across, 0, 1) ** 0.8, 1 - 0.035 * np.sin(np.pi * np.clip(m.across, 0, 1)))
    colour = mix(colour, look.rim, 0.75 * (m.cell >= 2) * (from_edge(m, rays) - (1 - limit) * 0.3 < 0.014))
    colour = np.where(((m.ray < 0.0056) & (m.cell + m.across < 2.4))[..., None], mix(np.array(look.ray, float), (214, 214, 200), 0.4), colour)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02)


def paint_pelvic(m, look):
    """Whitish or black, with a paler spine in front."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], look.pelvic)
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, look.fin[3], THIN, 0.35, first=1)
    colour = mix(colour, look.ray, 0.70 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(m, rays, look):
    """Plain and dusky, darker towards the hind edge; no spots."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], look.caudal)
    colour *= (1 + 0.10 * (noise(m.position * 36, m.along * 6, 13) - 0.5) - 0.08 * step(0.75, 1.0, outer))[..., None]
    colour = rays_of(m, colour, look.ray, THIN, 0.38, branch=0.45)
    colour = mix(colour, look.rim, 0.60 * (from_edge(m, rays) < 0.015))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(m, attrs, look):
    """Clear in life: the flank behind it shows softly through a yellow veil with soft rays."""
    p, q = attrs[..., 0], attrs[..., 1]
    spot = PECTORAL_ORIGIN + p[..., None] * PECTORAL_ALONG + q[..., None] * PECTORAL_ACROSS
    d, h = (spot[..., 2] + LENGTH / 2) / PC, (spot[..., 1] - SNOUT) / PC
    t = np.interp(h, [-16.0, -11.0, -5.0, 3.0], [0.92, 0.80, 0.67, 0.52])
    colour = mix(flank(d, h, t, look), look.pectoral, look.veiled * np.interp(m.along, [0.0, 0.3, 1.0], [1.3, 1.0, 0.62]))
    colour = rays_of(m, colour, mix(np.array(look.pectoral, float), (60, 56, 30), 0.62), THIN, 0.45, branch=2.0)
    colour = mix(colour, mix(np.array(look.pectoral, float), (50, 48, 30), 0.55), 0.55 * (m.position < 0.05))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


def paint(model, parts, look):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs, look)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, look)[mask], True
    for name, plain in (("mouth", (176, 120, 112)), ("gills", (112, 82, 70)), ("stalk", look.caudal[0])):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_1"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED, look), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole), look),
                "anal": lambda m: paint_anal(m, look), "pelvic": lambda m: paint_pelvic(m, look),
                "caudal": lambda m: paint_caudal(m, parts["caudal"].rays, look), "pectoral": lambda m: paint_pectoral(m, attrs, look)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "flap", WIDTH, HEIGHT)
    flap_colour, flap_alpha = paint_flap(attrs)
    colour[mask], alpha[mask] = flap_colour[mask], flap_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 30.5) * PC
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering, as sunfish do between plants: large slow strokes of the pectoral fins in turn, while
    # the soft dorsal, the anal and the tail fin ripple against each other to hold the fish in place.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 7.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-24 + 26 * animkit.sine(phase, 2, l)), s * 16 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * animkit.sine(phase, 1, l), 0, s * (-5 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.5 * animkit.sine(phase, 2, 40), 2.5 * animkit.sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -2.5 * animkit.sine(phase, 2, 70), 4.0 * animkit.sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two unhurried tail beats a second, carried by the rear body, the pectoral fins still rowing.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.5, 50), ("tail", 9.5, 100), ("caudal_fin", 15.0, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 18 * animkit.sine(phase, 2, l)), s * 10 * animkit.sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 5))
    fold_dorsal(swim, 0.055, 0.028)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 8.5, 50), ("tail", 16.0, 100), ("caudal_fin", 20.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, sign * 8))
    fold_dorsal(dart, 0.150, 0.100)
    dart.hold("anal_fin", "position", (0, 0.045, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.540 + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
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
    for suffix, look in (("", Usual), ("_male", Male)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, look)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
