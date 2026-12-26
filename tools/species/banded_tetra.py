"""Banded tetra (Astyanax aeneus): model, texture and animations.

    python tools/species/banded_tetra.py            writes the three asset files
    python tools/species/banded_tetra.py --layout   writes a texture that shows the layout instead

A fish of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `h` the height above it. The outline is measured from living fish exactly
from the side: deepest just before the dorsal fin, 30 % of the total and 37 % of the standard length, and
two fifths as wide as deep.

Its mark is the black rhomboid at the end of the tail stalk, which runs out through the middle rays of the tail.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "banded_tetra"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.92
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent, so a texel is 0.3 mm of fish
EYE_DENSITY = 5.6
SNOUT = 25.3            # height of the snout, which puts the belly at y = 0.2
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.9, -1.5, 1.75),
    (3.6, 4.4, -4.4, 3.30),
    (7.8, 6.8, -7.5, 4.30),
    (13.0, 9.3, -10.4, 5.05),
    (19.0, 11.7, -12.8, 5.65),
    (24.0, 13.2, -14.1, 5.95),
    (30.0, 14.5, -14.8, 6.10),
    (39.0, 15.4, -14.7, 6.05),
    (45.0, 14.7, -13.6, 5.70),
    (51.5, 13.0, -11.9, 5.05),
    (59.0, 11.1, -8.6, 4.00),
    (67.0, 9.5, -4.7, 2.95),
    (74.5, 8.1, -1.9, 2.05),
    (79.0, 7.5, -1.4, 1.60),
    (82.0, 7.5, -1.4, 1.35),
    (85.6, 8.0, -1.8, 1.10),
])
MOUTH_CORNER = 3.6
JOINTS = (51.5, 74.5, 82.0)       # body | rear | tail | caudal fin: between dorsal and anal fin, and behind both
AXIS = 3.05                       # height of the middle of the tail above the snout
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Seven facets a side, each looking a clearly different way.
# The widest point lies low: what hangs below it gets no light from above, and there the fish is brightest.
BODY_SHAPE = [(0.31, 0.024), (0.61, 0.098), (0.86, 0.270), (1.00, 0.665), (0.90, 0.850), (0.53, 0.962)]
JOINT_SHAPE = [(0.32, 0.026), (0.62, 0.105), (0.86, 0.280), (1.00, 0.655), (0.84, 0.835), (0.45, 0.948)]
KEEL_SHAPE = [(0.34, 0.032), (0.65, 0.120), (0.87, 0.295), (1.00, 0.630), (0.77, 0.805), (0.38, 0.925)]    # above the anal fin
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.92, 0.330), (1.00, 0.590), (0.84, 0.790), (0.48, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.20, 0.55, 0.70, 0.42, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the very tip and slanting upwards."""
    return SNOUT + 0.35 - np.asarray(d) * 2.1 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge
    of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.48 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, m, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), middle, middle, middle], d)


EYE = dict(d=7.6, h=1.15, radius=2.85)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.77, 0.085), (0.96, 0.230), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([13.0, 13.0, 13.0, 12.9, 12.6, 12.0, 10.6, 9.0], [(0.35, 0.024), (0.68, 0.095), (0.92, 0.235), (1.0, 0.72), (0.85, 0.86), (0.46, 0.962)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 7.8
    eye = section([at, at, at, at, at, 7.6, 7.0, 6.2], [(0.38, 0.022), (0.73, 0.090), (0.96, 0.23), (1.0, 0.7), (0.87, 0.85), (0.47, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek[k][2] - corner[k][2])
    gill = section([17.6, 17.6, 17.9, 18.8, 19.9, 19.0, 16.4, 13.4], [(0.32, 0.024), (0.63, 0.100), (0.86, 0.265), (1.0, 0.675), (0.90, 0.852), (0.53, 0.962)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = SNOUT + AXIS + (fork[:, 1] - SNOUT - AXIS) * 1.02
    fork[:, 2] += (1.8, 2.4, 2.8, 3.4, 3.6, 2.8, 2.4, 1.8)
    return [
        snout(0.0, [(0.48, 0.10), (0.82, 0.34), (0.99, 0.68)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.0, 28.0, 28.0, 27.0, 25.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], JOINT_SHAPE),
        section(59.5, KEEL_SHAPE),
        section(67.0, KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 11, 12
EYE_RIM = 1.04   # the eye itself ends here
SOCKET = 1.22    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (354, 2), "eye": (440, 2), "jaw": (486, 2), "mouth": (486, 44), "gills": (496, 44),
          "dorsal": (2, 150), "anal": (78, 150), "adipose": (198, 150), "pectoral": (232, 150), "pelvic": (304, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE, ANAL_BASE, ADIPOSE_BASE = (40.0, 51.0), (52.6, 75.4), (68.4, 71.4)


def dorsal_rays():
    """High and pointed: two short rays lean on the longest, and the rear edge falls almost upright from the tip."""
    bases = np.concatenate([[DORSAL_BASE[0], 40.8], np.linspace(41.8, DORSAL_BASE[1], 9)])
    tips = [(45.4, 21.4), (49.6, 25.4), (53.2, 28.6), (54.3, 27.9), (54.6, 25.8), (54.4, 23.6), (54.2, 21.6), (54.1, 19.8), (54.1, 18.2), (54.2, 16.8), (54.4, 15.4)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def anal_rays():
    """Long at its base, with 24 rays: a lobe in front, then a hollow edge that runs close along the body."""
    bases = np.concatenate([[ANAL_BASE[0], 53.4], np.linspace(54.3, ANAL_BASE[1], 22)])
    tips = np.concatenate([[(56.0, -15.6), (58.8, -18.0)], [(61.6, -19.7), (63.2, -19.5), (64.2, -18.0), (65.0, -16.4)],
                           spread([(65.0, -16.4), (67.6, -12.6), (71.4, -8.8), (75.4, -5.9), (79.4, -4.0)], 19)[1:]])
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, tips)]


def adipose_rays():
    """A tiny flap without rays, free at its rounded rear end."""
    tips = [(69.8, 10.7), (71.6, 11.5), (73.2, 11.5), (74.2, 10.4), (73.4, 9.1)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ADIPOSE_BASE, 5), tips)]


def caudal_rays():
    """Deeply forked, with broad, bluntly pointed lobes, the lower one a little broader."""
    rays = []
    share = [0, 0.12, 0.35, 0.60, 0.80, 0.92, 1.0]
    for t in np.linspace(-1, 1, 19):
        s = abs(t)
        far = np.interp(s, share, [89.4, 92.0, 96.4, 99.0, 100.0, 99.8, 97.8])
        high = np.interp(s, share, [0, 2.0, 5.4, 9.0, 11.7, 13.2, 13.6]) * (np.sign(t) if t > 0 else -1.05)
        rays.append(((82.6 + 1.0 * (1 - s), SNOUT + AXIS + 4.4 * t), (far - 0.8 * (t < 0) * s, SNOUT + AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(14.0, 1.2), (14.8, 0.5), (14.2, -0.8), (12.0, -2.3), (9.0, -3.4), (6.0, -3.6)], 11)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.15, -1.15, 11), tips)]


def pelvic_rays():
    tips = spread([(11.0, 2.4), (11.8, 1.5), (11.2, -0.4), (9.2, -2.2), (6.4, -3.1)], 8)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.15, -1.15, 8), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.55, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 10], pad=0.5, embed=1.7),
        "anal": Fin(anal_rays(), [0, 2, 5, 12, 23], pad=0.5, embed=1.7),
        "adipose": Fin(adipose_rays(), [0, 2, 4], pad=0.4, embed=1.0),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 12, 15, 18], pad=0.5, embed=2.4),
        "pectoral": Fin(pectoral_rays(), [0, 4, 10], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2, 7], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.3, SNOUT - 9.3, z(20.0)])
PECTORAL_ALONG = unit([0.38, -0.13, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.60, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 14.0, z(38.0)])
PELVIC_ALONG = unit([0.28, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.84, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER + 0.3))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90, 1, 1) + (0, 0.1 if j == WIDEST else 0.2, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, SNOUT + 6, z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 4, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It narrows no more than it must, or it would catch another light than the skin and show as a pale line.
    for index, mesh, narrow in ((FIRST_REAR, rear, 0.91), (FIRST_TAIL, tail, 0.82), (FIRST_CAUDAL, caudal, 0.74)):
        chosen = [0, 1, 3, 4, 5, 7] if index == FIRST_REAR else [0, 2, 4, 5, 7]     # fewer facets are enough where hardly anybody looks
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.94, 1) + centre - (0, 0, 1.2 + 0.40 * ring[:, 0].max())
        reach = (ring[0, 2] - inner[0, 2]) * DENSITY
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (reach, 0), flat[k], flat[k + 1], flat[k + 1] - (reach, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. It ends a hair before the upper one.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.97, tongue=0.05) - (0, 0, 0.45), jaw_ring(MOUTH_CORNER + 0.3, 1.012) - (0, 0.08, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in js], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in js], outward=(0, 0, -1), island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.013)
    return to_size(model), parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], float(z(EYE["d"]))])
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

    foot, dome = circle(SOCKET, -0.25), circle(0.80, 0.80)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.55)[::2]]


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, and half of white is grey. So the silver
# is painted as light as it goes, and never neutral: violet above, turquoise along the middle, a trace of
# gold between the scales. The dark back beside it does the rest.

# From the back (0) to the belly (1): the scales themselves, and the net of their edges.
PLATE = ([0.00, 0.06, 0.12, 0.19, 0.27, 0.40, 0.55, 0.72, 0.86, 1.00],
         [(92, 90, 48), (106, 104, 58), (140, 142, 92), (186, 196, 176), (214, 232, 236), (222, 244, 250), (228, 248, 255), (238, 252, 255), (255, 254, 236), (255, 243, 210)])
NET = ([0.00, 0.06, 0.12, 0.19, 0.27, 0.40, 0.55, 0.72, 0.86, 1.00],
       [(66, 64, 34), (72, 72, 38), (86, 88, 50), (112, 116, 78), (138, 148, 118), (156, 172, 146), (172, 192, 172), (196, 212, 196), (238, 234, 212), (248, 238, 214)])
VIOLET, TURQUOISE, BLUE, GOLD, WHITE = (212, 212, 255), (130, 226, 246), (70, 172, 250), (246, 234, 168), (255, 255, 255)
LATERAL_LINE = ([17.0, 20.0, 25.0, 32.0, 42.0, 52.0, 62.0, 72.0, 82.0],
                [3.4, 1.4, -0.6, -2.0, -2.3, -1.3, 0.4, 2.0, 2.9])
FIRST_SCALE = 16.0                              # where the columns of scales are counted from
COLUMNS = ((26, 7), (17, 6))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([18, 40, 57, 72, 82], [2.15, 2.30, 1.95, 1.50, 1.35])   # distance of the rows of scales
INK = (30, 30, 30)


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = SNOUT + np.interp(points[:, 2] + 50, *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def tail_mark(d, h):
    """How black the rhomboid at the root of the tail is at a place: it tapers forwards into the band along the
    flank and backwards into the middle rays."""
    half = np.interp(d, [73.0, 76.0, 80.6, 83.0, 85.5, 92.0], [0.0, 0.55, 2.95, 1.95, 1.10, 0.90])
    return step(0.55, -0.45, np.abs(h - AXIS - 0.05) - half) * step(73.0, 77.5, d)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(np.mgrid[0:HEIGHT, 0:WIDTH][1], row)
    chance = cell_random(i, j + 40, 5)

    plate, net = ramp(t, *PLATE), ramp(t, *NET)
    # Mother-of-pearl in broad patches: violet on the upper flank, turquoise and at last blue along the middle.
    axis = np.interp(d, [18, 40, 60, 82], [3.0, 2.2, 2.6, AXIS])      # middle of the band along the flank
    upper = step(0.15, 0.22, t) * step(0.8, 2.6, h - axis)
    middle = step(3.6, 1.0, np.abs(h - axis + 1.6))
    plate = mix(plate, VIOLET, 0.70 * upper * step(0.30, 0.62, noise(d * 0.10, h * 0.16, 8) + 0.30 * (chance - 0.5)))
    plate = mix(plate, TURQUOISE, 0.85 * middle * step(0.40, 0.60, noise(d * 0.13, h * 0.13, 19) + 0.80 * (chance - 0.5)) * step(24, 32, d))
    plate = mix(plate, BLUE, 0.90 * step(3.0, 1.4, np.abs(h - axis)) * step(54, 70, d) * step(0.30, 0.55, chance + 0.35 * step(62, 76, d)))
    plate = mix(plate, GOLD, 0.60 * step(0.12, 0.2, t) * step(0.90, 0.75, t) * step(0.50, 0.75, noise(d * 0.12 + 7, h * 0.14, 27) + 0.60 * (chance - 0.5)))
    plate = plate * (1 + 0.08 * (chance - 0.5) * step(0.98, 0.8, t))[..., None]
    # Each scale carries a bright glint towards its rear edge, and whole ones flash up.
    glint = step(0.15, 0.45, u) * step(0.52, 0.28, v) * step(0.13, 0.24, t)
    icy = step(0.12, 0.30, t) * step(0.92, 0.78, t) * step(20, 27, d) * step(0.35, 0.60, noise(d * 0.10 + 3, h * 0.11, 33) + 0.5 * (cell_random(i, j + 40, 61) - 0.5))
    plate = mix(plate, (232, 226, 190), 0.38 * step(0.70, 0.35, u) * step(0.16, 0.26, t) * step(0.85, 0.70, t))     # the duller root of each scale
    plate = mix(plate, mix(np.zeros_like(plate) + WHITE, (150, 232, 255), 0.85 * icy), np.maximum(0.22 + 0.68 * (chance > 0.66), 0.80 * icy) * glint)

    # The faint dusky band along the flank, which grows out of nothing and ends in the mark on the tail.
    band = step(2.0, 0.5, np.abs(h - axis - 0.3)) * np.interp(d, [22, 30, 50, 66, 76], [0.0, 0.26, 0.34, 0.38, 0.30])
    plate, net = mix(plate, (122, 142, 132), band), mix(net, (92, 104, 88), band)

    wide = np.maximum(np.where(rim <= 1.0, 1.0, 0.45 * (rim <= 2.0)), 0.6 * step(0.40, 0.54, v)) * step(0.36, 0.16, t)
    fine = 0.62 * (rim <= 1.0) * step(0.97, 0.86, t)
    colour = mix(plate, net, np.maximum(0.72 * wide, fine) * step(18.5, 21.0, d))
    # lateral line: a small dash on each scale of its row
    colour = mix(colour, (138, 150, 138), 0.55 * ((j == 0) & (v < 0.16) & (u > 0.30) & (u < 0.85) & (d > 20) & (d < 78)))

    # The dark spot behind the gill cover, higher than long, with a faint wisp below it.
    spot = np.hypot((d - 24.4 + 0.12 * (h - 4.6)) / 1.9, (h - 4.7) / 3.5) + 0.55 * (noise(d * 1.1, h * 1.1, 51) - 0.5) + 0.35 * (chance - 0.5)
    colour = mix(colour, (44, 46, 42), 0.60 * step(1.25, 0.95, spot) + 0.28 * step(0.75, 0.45, spot))
    wisp = np.hypot((d - 23.9) / 1.3, (h + 0.6) / 3.4)
    colour = mix(colour, (96, 104, 92), 0.40 * step(1.1, 0.4, wisp))
    # The black mark on the tail stalk, its edge broken up into single scales.
    colour = mix(colour, INK, 0.92 * step(0.30, 0.70, tail_mark(d + 1.4 * (chance - 0.5), h + 0.7 * (chance - 0.5))))
    # a yellow breath on the stalk of the tail and where the anal fin stands
    warm = step(74, 83, d) * step(2.4, 3.4, np.abs(h - AXIS))
    colour = mix(colour, (240, 216, 108), 0.60 * warm)
    colour = mix(colour, (255, 206, 160), 0.45 * step(0.93, 0.99, t) * step(51, 54, d) * step(80, 74, d))
    # root of the pectoral fin
    colour = mix(colour, (255, 186, 130), 0.55 * step(1.1, 0.6, np.hypot((d - 20.6) / 1.4, (h + 9.3) / 1.8)))
    # shadow behind the gill cover
    behind = (ring - GILL_RING - 1) * 8.4      # about how far behind the edge
    colour = mix(colour, (140, 150, 134), 0.60 * (ring > GILL_RING + 0.9) * step(1.5, 0.2, behind) * step(0.12, 0.2, t) * step(0.96, 0.88, t))
    # the end of the tail stalk slants backwards into the light
    colour = colour * (1 - 0.13 * step(FIRST_CAUDAL - 0.02, FIRST_CAUDAL + 0.04, ring))[..., None]
    # eases the steps in the light between the facets
    colour = colour * np.interp(k, [0.0, 2.96, 3.04, 3.5, 3.96, 4.04, 7.0], [1, 0.97, 1, 1, 0.96, 1, 1])[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: an olive crown, cheek and gill cover of polished silver, a white throat."""
    colour = ramp(k + 0.25 * (noise(d * 0.6, t * 13, 2) - 0.5), [0.0, 1.0, 1.7, 2.25, 2.8, 4.0, 5.2, 7.0],
                  [(92, 88, 48), (104, 100, 56), (138, 136, 84), (190, 194, 154), (224, 236, 226), (228, 246, 250), (246, 252, 246), (255, 247, 226)])
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: each plate with its own sheen, a crease between.
    heights = [-8.6, -7.2, -5.0, -2.0, 1.0, 4.4]
    lengths = [8.6, 11.2, 12.9, 13.6, 13.7, 13.3]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 6.0)
    fade = step(6.0, 4.2, h) * sides
    away = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    cheek = ~behind * step(1.1, 1.5, away) * step(4.0, 5.5, d) * step(3.2, 2.0, h) * sides
    colour = mix(colour, (156, 166, 164), 0.70 * cheek * step(3.6, 1.2, np.hypot((d - 11.2) / 0.9, h + 1.8)))      # the dusky hollow of the cheek
    colour = mix(colour, WHITE, 0.75 * cheek * step(1.9, 0.8, crease) * step(0.25, 0.7, crease))
    sheen = noise(d * 0.45, h * 0.34, 4)
    colour = mix(colour, (176, 190, 190), 0.70 * fade * behind * step(0.40, 0.66, sheen) * step(-7.6, -5.8, h))
    colour = mix(colour, (190, 238, 236), 0.60 * fade * behind * step(0.52, 0.34, sheen))
    colour = mix(colour, WHITE, 0.85 * fade * behind * step(0.3, 0.7, crease) * step(2.3, 1.2, crease))
    # the gills shine dusky through the plate, with a golden bar in front of them and gold on its upper corner
    dusk = np.hypot((d - 16.9 - 0.05 * h) / 1.75, (h + 1.6) / 4.3)
    colour = mix(colour, (150, 158, 156), 0.62 * fade * behind * step(1.15, 0.70, dusk))
    colour = mix(colour, (255, 226, 130), 0.62 * fade * behind * step(0.25, 0.55, crease) * step(1.5, 0.8, crease) * step(-6.5, -4.0, h))
    colour = mix(colour, (246, 226, 130), 0.75 * step(1.15, 0.55, np.hypot((d - 14.8) / 3.0, (h - 4.7) / 1.7)))
    colour = mix(colour, (112, 120, 104), 0.68 * sides * (crease < 0.20) * step(5.0, 3.8, h))
    # seam between gill cover and the bone below it, pale skin along the free edge
    seam, _ = polyline_distance(d, h, [(11.8, -7.6), (15.0, -9.6), (18.4, -9.6)])
    colour = mix(colour, (164, 172, 160), 0.55 * (seam < 0.18) * sides)
    colour = mix(colour, WHITE, 0.70 * (ring > GILL_RING - 0.10) * (k > 2.9) * (k < 6.7))
    colour = mix(colour, (132, 142, 130), 0.55 * (np.abs(ring - GILL_RING + 0.13) < 0.026) * (k > 2.9) * (k < 6.5))
    # the socket, a shade darker above the eye
    colour = mix(colour, (120, 118, 78), 0.50 * step(1.40, 1.15, away) * step(-0.5, 1.5, h - EYE["h"]))
    # Snout and lips, a nostril in front of the eye.
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (142, 132, 90), 0.60 * step(4.4, 1.0, d) * step(0.6, 1.6, h - cleft))
    lip = (h > cleft - 0.4) & (d < 4.0) & (h < cleft + np.interp(d, [0, 3.8], [1.1, 0.6]))
    colour = mix(colour, (214, 200, 170), 0.70 * lip)
    colour = mix(colour, (72, 62, 44), 0.85 * (d < 3.7) * (np.abs(h - cleft) < 0.27))
    return mix(colour, (46, 44, 30), 0.80 * (np.hypot((d - 3.3) / 0.50, (h - 2.9) / 0.36) < 1))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.4, 4.0], [(204, 194, 156), (226, 222, 196), (244, 242, 224), (255, 247, 226)])
    colour = mix(colour, (148, 136, 102), 0.85 * step(2.0, 0.2, d))
    return mix(colour, (72, 62, 44), 0.65 * (k < 1.12))


def paint_eye(attrs):
    """A big eye: the iris silver below and yellow above, reddish at its upper edge, with a pale ring around
    the round pupil and one highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.25, 0.10, 0.50, 0.92], [(248, 252, 246), (240, 246, 226), (255, 232, 92), (255, 212, 40), (236, 128, 36)])
    colour = np.where((radius < 0.60)[..., None], ramp(b, [-0.5, 0.0, 0.5], [(250, 253, 250), (252, 250, 214), (255, 238, 130)]), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 14, 20), colour)
    rim = ramp(b, [-1.2, -0.4, 0.3, 0.8, 1.2], [(238, 245, 240), (222, 230, 218), (184, 186, 152), (130, 126, 84), (110, 106, 66)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (92, 92, 66), np.interp(b, [-1.0, 0.2, 1.0], [0.28, 0.50, 0.80]) * (radius > 0.92) * (radius <= 1.04))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (250, 252, 252), colour)


THIN = 0.15   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first) & (m.gap > 1.2)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(0.45, 0.80, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


# Clear fins cannot be drawn see-through; an upright sheet gets little light, so they are painted pale and strong.
def paint_dorsal(m, p, q):
    """Almost clear, a breath of yellow, dusky towards the front edge and the tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(214, 206, 134), (238, 236, 184), (242, 240, 204), (226, 220, 178)])
    colour = mix(colour, (252, 206, 130), 0.35 * step(0.55, 0.95, m.along) * step(0.3, 0.7, m.position))
    colour = rays_of(m, colour, (136, 136, 104), 0.55, first=2)
    return mix(colour, (112, 112, 82), 0.75 * ((m.ray < 0.26) & (m.cell + m.across < 2.4))), cut(m)


def paint_anal(m, p, q):
    """Clear at the root, orange-red on the lobe and along the edge, fading backwards; the front edge milky."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(248, 236, 206), (252, 240, 216), (246, 232, 204), (240, 218, 184)])
    red = step(0.18, 0.62, m.along + 0.10 * (noise(p * 0.5, q * 0.5, 41) - 0.5)) * np.interp(m.position, [0.0, 0.25, 0.55, 1.0], [1.0, 1.0, 0.85, 0.35])
    colour = mix(colour, ramp(m.position, [0.0, 0.3, 0.7, 1.0], [(255, 104, 48), (255, 112, 48), (255, 140, 66), (255, 176, 104)]), red)
    colour = rays_of(m, colour, ramp(m.along, [0.2, 0.7], [(178, 164, 130), (206, 58, 22)]), 0.50, branch=0.6, first=2)
    return mix(colour, (255, 236, 214), 0.85 * ((m.ray < 0.26) & (m.cell + m.across < 2.4))), cut(m)


def paint_adipose(m, p, q):
    return mix(np.zeros((*m.along.shape, 3)) + (236, 206, 92), (156, 146, 72), 0.8 * step(0.6, 0.1, m.along)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q):
    """Yellow, turning orange-red in the inner half of both lobes; the black mark runs out through the middle rays."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(248, 226, 112), (255, 232, 92), (255, 218, 78), (255, 196, 80)])
    red = step(0.30, 0.75, m.along + 0.12 * (noise(p * 0.4, q * 0.4, 13) - 0.5)) * np.interp(outer, [0.05, 0.25, 0.60, 0.85], [0.55, 1.0, 0.85, 0.15])
    colour = mix(colour, (255, 112, 40), 0.85 * red)
    colour = mix(colour, (206, 196, 128), 0.60 * step(0.78, 0.95, outer))
    colour = rays_of(m, colour, mix(np.zeros_like(colour) + (176, 146, 52), (212, 76, 28), 0.8 * red), 0.50, branch=0.50)
    colour = mix(colour, (122, 114, 72), 0.75 * ((outer > 0.90) & (m.ray < 0.28)))
    middle = np.abs(q - SNOUT - AXIS)
    black = step(0.35, -0.35, middle - np.interp(p, [84.0, 86.5, 91.0], [1.9, 1.10, 0.9]))
    colour = mix(colour, INK, 0.94 * black)
    # and thins out in dark streaks between the rays beside them
    streak = (m.ray < 0.30) & (middle < np.interp(p, [84.0, 88.5], [3.2, 1.6])) & (p < 88.5)
    return mix(colour, (52, 46, 30), 0.70 * streak * (1 - black)), cut(m, 0.02)


def paint_pectoral(m, p, q):
    """They face upwards and get more light than the flank."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(224, 168, 112), (216, 184, 138), (206, 190, 154), (194, 188, 160)])
    colour = rays_of(m, colour, (176, 128, 74), 0.45, branch=0.60, first=1)
    return mix(colour, (176, 138, 88), 0.70 * ((m.ray < 0.24) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_pelvic(m, p, q):
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(226, 202, 164), (228, 176, 126), (224, 116, 62), (216, 92, 44)])
    colour = mix(colour, (236, 196, 150), 0.50 * step(0.6, 1.0, m.position))
    colour = rays_of(m, colour, (184, 78, 34), 0.45, branch=0.60, first=1)
    return mix(colour, (250, 232, 210), 0.85 * ((m.ray < 0.26) & (m.cell + m.across < 0.5))), cut(m, 0.03)


PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"mouth": (206, 142, 126), "gills": (118, 106, 90)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering among the others of the shoal: the pectoral fins scull in turn, the tail barely moves.
    idle = animkit.Clip(2.4, 72)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.7, 50), ("tail", 3.0, 100), ("caudal_fin", 4.6, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 14 * sine(phase, 6, l)), s * 8 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: two beats a second, the wave growing towards the tail.
    swim = animkit.Clip(0.5, 24)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.6, 50), ("tail", 8.4, 105), ("caudal_fin", 11.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 3 * sine(phase, 1, l)), s * 3 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (10 + 2 * sine(phase, 1, l), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the same wave wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 14.5, 105), ("caudal_fin", 18.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 11, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 9, 0))
    dart.hold("dorsal_fin_1", "rotation", (-26, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.9 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (7, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.4 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
