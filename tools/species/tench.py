"""Tench (Tinca tinca): model, texture and animations.

    python tools/species/tench.py            writes the three asset files
    python tools/species/tench.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the
end of the tail. Proportions are measured from photographs of living fish exactly from the side and stand
here as they were measured, in hundredths of the total length: `d` counts from the tip of the snout, `h`
from the lowest point of the belly, which lies 0.2 units above the entity's origin. The body is 28 deep,
the tail stalk 13, nearly half of it; the scales end at 86, and no fin has a point.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tench"
WIDTH, HEIGHT = 512, 256
DENSITY = 70        # texels per unit: a texel is a little less than a millimetre of fish
EYE_DENSITY = 144
LENGTH = 6.4
U = LENGTH / 100    # a hundredth of the length, in units
GROUND = 0.2


def z(d):
    return d * U - LENGTH / 2


def y(h):
    return GROUND + h * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 11.5, 8.8, 1.55),
    (1.3, 12.7, 7.4, 2.45),
    (3.2, 14.1, 5.9, 3.30),
    (6.2, 16.2, 4.5, 4.30),
    (9.0, 18.0, 3.6, 5.05),
    (12.6, 20.2, 2.8, 5.85),
    (18.0, 23.0, 1.9, 6.90),
    (24.0, 25.6, 0.8, 7.70),
    (30.0, 27.3, 0.1, 8.05),
    (36.0, 28.1, 0.0, 8.05),
    (43.0, 27.9, 0.5, 7.60),
    (50.0, 26.7, 1.4, 6.80),
    (58.5, 24.1, 2.7, 5.50),
    (65.0, 22.0, 4.6, 4.35),
    (71.0, 20.5, 6.0, 3.40),
    (77.0, 19.6, 6.6, 2.80),
    (82.5, 19.3, 6.4, 1.75),
    (88.0, 19.3, 6.4, 1.10),
])
MOUTH_CORNER = 3.2
JOINTS = (58.5, 71.0, 82.5)       # body | rear | tail | caudal fin
AXIS = 12.9                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way: a tench is round all over, without the flat sides of a roach.
BODY_SHAPE = [(0.40, 0.035), (0.72, 0.135), (0.93, 0.305), (1.00, 0.52), (0.88, 0.745), (0.53, 0.94)]
REAR_SHAPE = [(0.42, 0.040), (0.74, 0.145), (0.94, 0.315), (1.00, 0.52), (0.89, 0.735), (0.55, 0.93)]
TAIL_SHAPE = [(0.50, 0.05), (0.81, 0.17), (0.97, 0.33), (1.00, 0.51), (0.93, 0.70), (0.62, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.28, 0.42, 0.46, 0.28, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the end of the snout, falling towards its corner."""
    return 10.1 - d * (10.1 - 8.3) / MOUTH_CORNER


def place(points):
    """From (half width, h, d) in hundredths of the length to the space of the model."""
    points = np.array(points, float)
    return np.stack([points[:, 0] * U, y(points[:, 1]), z(points[:, 2])], axis=1)


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return place([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.88 * w, b + 0.42 * (m - b), d), (0.52 * w, b + 0.10 * (m - b), d), (0, b, d)]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = [(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.99, m, d), (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.06, d), (0, m - 0.06, d)]
    return rounded(place(ring), d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.3, 2.6], [1.15, 0.75, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.02), (0.80, 0.09), (0.98, 0.24), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = place(chin_points(MOUTH_CORNER))
    cheek = section([12.4, 12.4, 12.4, 12.4, 12.2, 11.6, 10.4, 9.2], [(0.42, 0.030), (0.76, 0.105), (0.95, 0.235), (1.0, 0.62), (0.86, 0.81), (0.50, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([6.4, 6.4, 6.4, 6.4, 6.4, 6.2, 5.8, 5.4], [(0.44, 0.025), (0.79, 0.095), (0.97, 0.235), (1.0, 0.62), (0.88, 0.80), (0.50, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (6.4 - MOUTH_CORNER) / (12.4 - MOUTH_CORNER)
    gill = section([14.6, 14.6, 15.2, 17.2, 18.9, 18.4, 15.6, 13.2], [(0.42, 0.034), (0.75, 0.125), (0.94, 0.28), (1.0, 0.52), (0.88, 0.745), (0.52, 0.94)])
    shoulder = gill - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.96
    fork[:, 2] += np.array((0.7, 2.0, 3.5, 4.5, 4.7, 3.8, 2.2, 0.7)) * U
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.34), (1.00, 0.68)]),
        snout(1.3, [(0.46, 0.06), (0.81, 0.22), (0.98, 0.55)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([24.0, 24.0, 24.2, 24.8, 25.4, 25.2, 24.0, 23.0], BODY_SHAPE),
        section(31.0, BODY_SHAPE),
        section(38.0, BODY_SHAPE),
        section(47.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(65.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 14
EYE = dict(d=6.4, h=13.35, radius=1.08 * U)
EYE_RIM = 1.10   # the dome reaches this far beyond the eye itself
SOCKET = 1.34    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (408, 146), "jaw": (440, 146), "mouth": (468, 146), "gills": (478, 146), "barbel": (488, 146),
          "dorsal": (2, 174), "anal": (106, 174), "pectoral": (182, 174), "pelvic": (272, 174)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 44.0, 58.3
ANAL_START, ANAL_END = 61.5, 69.5


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        h = bot(d) if down else top(d)
        rays.append(((z(d), y(h)), (z(d + length * np.sin(angle)), y(h + length * np.cos(angle) * (-1 if down else 1)))))
    return rays


def fan(count, lengths, angles, base):
    """Rays of a paired fin, from the leading edge to the hind one: p runs along the fin, q across it."""
    rays = []
    for t in np.linspace(0, 1, count):
        length = np.interp(t, np.linspace(0, 1, len(lengths)), lengths) * U
        angle = np.radians(np.interp(t, [0, 1], angles))
        root = np.array([0.0, base * (1 - 2 * t)]) * U
        rays.append((tuple(root), tuple(root + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (z, y) of the model."""
    # Three unbranched rays lean on each other in front; the longest are the branched ones behind them,
    # and from there the edge comes round in one even curve.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 10)])
    dorsal = lean(bases, [5.0, 9.8, 13.6, 15.5, 16.2, 16.1, 15.6, 14.8, 13.5, 12.0, 10.1, 7.6],
                  np.interp(np.arange(12), [0, 3, 11], [46, 50, 58]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.2, ANAL_END, 8)])
    anal = lean(bases, [4.0, 8.4, 12.2, 14.0, 14.4, 13.8, 12.6, 11.0, 9.1, 7.0],
                np.interp(np.arange(10), [0, 2, 9], [36, 40, 62]), down=True)

    # Tail fin: broad, nearly straight behind with the least of notches, both corners round.
    spread = np.linspace(-1, 1, 19)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.45, 0.66, 0.80, 0.90, 1.0], [98.7, 99.0, 99.7, 100.0, 99.2, 97.2, 93.2])
    wide = np.interp(share, [0, 0.2, 0.45, 0.66, 0.80, 0.90, 1.0], [0, 2.5, 5.8, 8.9, 10.9, 11.9, 11.5])
    caudal = [((z(82.6 + 0.8 * (1 - s)), y(AXIS + 6.2 * t)), (z(d), y(AXIS + np.sign(t) * h))) for t, s, d, h in zip(spread, share, far, wide)]

    pectoral = fan(16, [13.6, 16.2, 17.2, 17.0, 16.0, 14.4, 12.2, 9.4], (7, -31), 1.5)
    pelvic = fan(10, [12.6, 14.8, 15.4, 15.0, 14.0, 12.4, 10.4, 7.8], (9, -29), 1.25)
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7, 11], embed=0.10),
        "anal": Fin(anal, [0, 2, 4, 6, 9], embed=0.10),
        "caudal": Fin(caudal, [0, 2, 5, 13, 16, 18], embed=0.16),
        "pectoral": Fin(pectoral, [0, 3, 7, 11, 15], embed=0.09),
        "pelvic": Fin(pelvic, [0, 2, 5, 9], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place([(5.6, 6.0, 20.2)])[0]
PECTORAL_ALONG = unit([0.46, -0.34, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.70, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place([(3.2, 1.25, 40.5)])[0]
PELVIC_ALONG = unit([0.34, -0.36, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), z(d))
    model.bone("root", None, (0, y(13), 0))
    body = model.bone("body", "root", (0, y(13), z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, y(8.0), z(3.8)))
    # The whole fin stands on the front part of the body and has to bend with that.
    model.bone("dorsal_fin_2", "body", (0, float(y(top(DORSAL_START))), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY

    def patch(name, count=4):
        px, py = LAYOUT[name]
        return [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.06 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.5, lift=-0.06):
        lip, *below = chin_points(d, scale)
        return rounded(place([(0, lip[1] - tongue, d), (lip[0], lip[1] + lift, d), *below]), d)
    chin = Loft([jaw_ring(0.12, 0.98, tongue=-0.08, lift=0.08), jaw_ring(1.4, lift=0.0), jaw_ring(3.4, 1.05) - (0, 0.17 * U, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(8.2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 7, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_barbels(body)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(plainer(loft), corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0085)
    return model, parts


def plainer(loft):
    """The skin for afar. Every facet round the body is needed there, or the back would catch the light in one
    broad band; to pay for that, the rings that add least are laid straight between their neighbours, and
    `add_far` then leaves them out."""
    plain = Loft(loft.rings, DENSITY, anchor=WIDEST)
    plain.flat = loft.flat
    for before, after in ((CORNER_RING, GILL_RING), (9, FIRST_REAR)):
        a, b = loft.rings[before], loft.rings[after]
        for i in range(before + 1, after):
            share = (loft.rings[i][0, 2] - a[0, 2]) / (b[0, 2] - a[0, 2])
            plain.rings[i] = a + share * (b - a)
    return plain


def add_barbels(body):
    """The single tiny barbel at each corner of the mouth: a thorn of three faces."""
    root = place([(3.15, 8.15, 3.3)])[0]
    end = root + np.array([0.75, -2.1, 1.5]) * U
    way = unit(end - root)
    out = unit(np.cross(way, [0, 0.3, 1]))
    base = [root + 0.42 * U * (np.cos(a) * out + np.sin(a) * np.cross(way, out)) - 0.4 * U * way for a in np.radians([90, 210, 330])]
    px, py = LAYOUT["barbel"]
    for side in (1, -1):
        for j in range(3):
            body.add([p * (side, 1, 1) for p in (base[j], base[(j + 1) % 3], end)], [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH / 2, py + 2 * PATCH - 1.5)],
                     inside=root * (side, 1, 1), island="barbel")


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.010), circle(EYE_RIM, 0.013), circle(0.66, 0.028)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Olive bronze above, golden olive on the flank, brassy yellow below. The flank is painted lighter than it
# looks, because one that faces east or west shows only half of its brightness in the game.
BACK_TO_BELLY = ([0.00, 0.07, 0.16, 0.27, 0.40, 0.55, 0.70, 0.84, 1.00],
                 [(66, 69, 34), (76, 79, 36), (102, 104, 44), (146, 145, 58), (186, 180, 74), (212, 201, 86), (232, 212, 100), (242, 217, 118), (242, 217, 132)])
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0],
                  [(68, 70, 38), (74, 76, 40), (92, 92, 46), (140, 136, 58), (176, 164, 72), (202, 178, 78), (222, 182, 82), (222, 178, 90), (224, 184, 104)])
LATERAL_LINE = ([17.0, 21.0, 26.0, 33.0, 42.0, 52.0, 62.0, 74.0, 86.0],
                [17.6, 16.4, 15.3, 14.4, 13.8, 13.3, 13.0, 12.9, 12.9])
FIRST_SCALE = 17.0                              # where the lateral line starts
ROW = ([17, 40, 60, 86], [0.70, 0.73, 0.70, 0.62])   # distance of the rows of scales
COLUMN = 3                                      # length of a scale in texels


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp(points[:, 2] / U + 50, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def form(t):
    """Roundness painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.14, 0.26, 0.42, 0.62, 0.78, 0.90, 1.0], [0.86, 0.94, 1.02, 1.06, 1.04, 1.01, 0.98, 0.97, 0.98])


def paint_skin(mask, attrs):
    d, h, k, ring, t = attrs[..., 2] / U + 50, (attrs[..., 1] - GROUND) / U, attrs[..., 3], attrs[..., 4], attrs[..., 5]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    j = np.floor(row + 0.5)
    v = np.abs(row - j)
    along = xs + COLUMN // 2 * (j % 2)
    i, u = along // COLUMN, along % COLUMN      # u counts the texels of a scale from front to rear
    chance = paintkit.cell_random(i, j + 60, 5)

    colour = ramp(t + 0.035 * (noise(d * 0.22, t * 5, 21) - 0.5), *BACK_TO_BELLY)
    # A golden sheen lies on the upper and the lower flank in broad soft patches, olive clouds between them.
    sheen = step(0.20, 0.36, t) * step(0.86, 0.66, t)
    colour = mix(colour, (232, 204, 92), 0.34 * sheen * step(0.40, 0.85, noise(d * 0.13 + 3, t * 4.2, 9)))
    colour = mix(colour, (112, 122, 50), 0.40 * step(0.08, 0.22, t) * step(0.80, 0.55, t) * step(0.50, 0.90, noise(d * 0.17 + 9, t * 4.6, 12)))
    # The tail stalk is paler and greener than the trunk.
    colour = mix(colour, (164, 166, 98), 0.28 * step(64, 82, d) * step(0.12, 0.30, t))
    # Scales so small that they only make the slime glitter: one in three catches the light a little more.
    strength = step(0.02, 0.18, t) * step(0.96, 0.70, t) * step(17, 21, d)
    patches = step(0.25, 0.75, noise(d * 0.3 + 5, t * 9, 17))
    colour = mix(colour, (255, 236, 116), (0.06 + 0.29 * (0.35 + 0.65 * patches) * step(0.40, 1.0, chance)) * strength * (u >= 1) * (v < 0.34))
    colour *= (1 - 0.085 * (chance < 0.6) * (u == 0) * strength)[..., None]
    # Lateral line: fine and dark.
    thin = np.abs(h - np.interp(d, *LATERAL_LINE)) * U * DENSITY
    colour *= (1 - 0.23 * (thin < 0.6) * (d > 19.4) * (d < 85.5) * (0.65 + 0.35 * (u != 0)))[..., None]
    colour *= form(t)[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.5, t * 9, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.03) * (d > DORSAL_START) * (d < DORSAL_END) - 0.12 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the reddish skin at the root of the pectoral fin
    colour *= (1 - 0.34 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    root = np.hypot((d - 20.6) / 1.9, (h - 6.0) / 2.1)
    colour = mix(colour, (196, 128, 70), 0.55 * step(1.1, 0.6, root))
    # skin runs out onto the rays of the tail
    colour = mix(colour, (104, 98, 58), 0.45 * step(84.6, 87.2, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, d, h, k, ring, t, xs, ys), colour)


def paint_head(mask, d, h, k, ring, t, xs, ys):
    """Naked and smooth: a dark olive crown, golden cheeks and gill covers, orange-yellow lips and throat."""
    head = ramp(k + 0.5 * (noise(d * 0.55, t * 8, 2) - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (98, 92, 46), 0.45 * step(6.5, 1.5, d) * (h > mouth(d) + 1.0))     # the darker snout
    head *= (1 + 0.08 * (noise(d * 1.6, t * 22, 3) - 0.5))[..., None]

    # The crown runs into the back without a border.
    nape = step(5.0, 14.0, d) * step(3.4, 2.6, k)
    head = mix(head, ramp(t, *BACK_TO_BELLY) * form(t)[..., None], nape)

    sides = step(0.95, 0.86, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(11.4, 17.0), (12.3, 14.4), (12.4, 11.6), (11.7, 9.0), (10.0, 6.9), (7.6, 5.7)]
    crease, _ = paintkit.polyline_distance(d, h, edge)
    behind = (d > np.interp(h, [5.7, 6.9, 9.0, 11.6, 14.4, 17.0], [7.6, 10.0, 11.7, 12.4, 12.3, 11.4])) & (h < 18.0)
    cheek = ~behind & (d > 4.6) & (h < 14.5)
    head *= (1 + cheek * sides * (0.10 * step(3.2, 0.6, np.hypot(d - 9.6, h - 10.2)) - 0.17 * step(1.15, 0.2, crease)))[..., None]
    fade = step(18.0, 15.8, h)
    head = mix(head, (244, 214, 118), 0.42 * fade * behind * sides * step(0.25, 0.6, crease) * step(2.0, 0.9, crease))
    # the gill cover bulges: lightest in its middle, darker towards its edge
    bulge = np.hypot((d - 15.4) / 2.6, (h - 12.0) / 4.6)
    head = mix(head, (240, 208, 104), 0.34 * behind * sides * step(1.0, 0.25, bulge))
    head = mix(head, (116, 118, 54), 0.26 * behind * sides * step(0.45, 0.85, noise(d * 0.6, h * 0.5, 4)))
    head = mix(head, (76, 68, 36), 0.55 * sides * (crease < 0.17) * step(17.0, 15.4, h))
    # seam between gill cover and the bones below it
    seam, _ = paintkit.polyline_distance(d, h, [(12.0, 8.0), (14.4, 6.6), (17.2, 7.2)])
    head = mix(head, (128, 104, 50), 0.40 * (seam < 0.17) * sides)
    # the free edge of the gill cover: a dark skin fold with a light line before it
    head = mix(head, (232, 200, 112), 0.35 * (ring > GILL_RING - 0.26) * (ring < GILL_RING - 0.13) * (k > 1.8) * (k < 6.7))
    head = mix(head, (92, 84, 44), 0.60 * (ring >= GILL_RING - 0.13) * (k > 1.4) * (k < 6.7))

    # Thick lips around a small mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.0, 2.6, 3.6, 4.0], [1.45, 1.30, 0.80, 0.2])
    front = (h > cleft - 0.4) & (d < 4.0)
    lip = front & (h < cleft + height)
    fold = front & ~lip & (h < cleft + height + 0.32)
    head = mix(head, (226, 164, 84), 0.88 * lip)
    head = mix(head, (240, 188, 112), 0.55 * lip * (h > cleft + 0.55 * height))
    head = mix(head, (70, 58, 32), 0.55 * fold)
    head = mix(head, (98, 52, 34), 0.85 * (d < 3.6) * (h > cleft - 0.7) * (h < cleft + 0.22))
    head = mix(head, (34, 34, 20), 0.62 * (np.abs(d - 3.75) < 0.36) * (np.abs(h - 13.35) < 0.26))
    return head


def paint_jaw(attrs):
    d, k = attrs[..., 2] / U + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 180, 100), (226, 164, 82), (216, 164, 78), (220, 174, 88), (224, 182, 100)])
    colour = mix(colour, (134, 92, 46), 0.45 * (np.abs(k - 1.66) < 0.12))      # fold under the lower lip
    colour *= (1 + 0.06 * (noise(d * 1.2, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (120, 66, 42), 0.40 * (k < 1.10))


def paint_eye(attrs):
    """The small red eye: orange-red all around, deepest at its rim, a thin golden ring around the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.3, 0.9], [(236, 118, 44), (232, 88, 32), (214, 62, 24), (176, 42, 18)])
    colour = mix(colour, (126, 30, 16), 0.55 * step(0.74, 0.96, radius))
    colour = np.where(((radius > 0.44) & (radius < 0.56))[..., None], (250, 200, 92), colour)
    colour = np.where((radius <= 0.44)[..., None], (12, 12, 14), colour)
    colour = np.where((radius > 0.96)[..., None], (50, 42, 26), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.3], [(196, 172, 88), (168, 152, 76), (120, 114, 58), (92, 90, 48)])
    colour = np.where((radius > 1.10)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.014), np.abs(b - 0.016)) < 0.0072)[..., None], (246, 244, 232), colour)


THIN = 0.0085   # half the thickness of a drawn ray


def cut(m):
    """Outline of a fin: an even curve through the tips of the rays, for a tench has thick fleshy fins."""
    return m.inside & (m.along <= 1)


def dark_fin(m, seed, first=2, glow=0.5, light=1.0):
    """What all fins share: slate-brown to black, with lighter rays, darkest towards the edge, and near the
    root some of the bronze of the body."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 0.80, 1.0], [(116, 101, 62), (95, 85, 61), (77, 74, 63), (61, 61, 60), (47, 48, 50)])
    colour = mix(colour, (164, 116, 58), glow * step(0.42, 0.0, m.along))
    colour *= (1 + 0.12 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    # Soft rays: light where they are bundled near the root, spreading and fading towards the edge.
    colour = mix(colour, (140, 126, 92), 0.42 * (m.ray < THIN) * step(1.05, 0.45, m.along))
    colour = mix(colour, (36, 36, 36), 0.30 * (np.abs(m.across - 0.5) * m.gap < THIN) * step(0.35, 0.7, m.along) * (m.cell >= first))
    # the stout unbranched rays in front
    colour = mix(colour, (70, 62, 46), 0.75 * (m.cell + m.across < max(first, 0.4) + 0.25))
    return colour * light


def paint_dorsal(m):
    return dark_fin(m, 7, glow=0.15), cut(m)


def paint_anal(m):
    return dark_fin(m, 11, glow=0.30), cut(m)


def paint_pelvic(m):
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return dark_fin(m, 12, first=1, glow=0.55, light=0.80), cut(m)


def paint_pectoral(m):
    return dark_fin(m, 14, first=0, glow=0.65, light=0.80), cut(m)


def paint_caudal(m):
    colour = dark_fin(m, 13, first=0, glow=0.15)
    outer = np.abs(m.position * 2 - 1)
    return mix(colour, (56, 52, 44), 0.45 * step(0.80, 0.98, outer)), cut(m)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain, height in (("mouth", (140, 84, 70), PATCH), ("gills", (62, 48, 30), PATCH), ("barbel", (206, 158, 88), 2 * PATCH)):
        px, py = LAYOUT[name]
        colour[py:py + height, px:px + PATCH], alpha[py:py + height, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    beyond[LAYOUT["eye"][1] - 1:] = False
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.74 + 0.24 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering above the mud, unhurried: the big pectoral fins scull in turn, the tail sways, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 13 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 1.5 * animkit.sine(phase, 1, 60)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: slow for its size, with soft beats of the whole rear half and the broad tail.
    swim = animkit.Clip(0.6, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 50), ("tail", 10.0, 105), ("caudal_fin", 13.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 10)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 18.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 22, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 12, sign * 10))
    fold_dorsal(dart, 26, 0.05)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, half_width(33) * U - y(13) + 0.36 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
