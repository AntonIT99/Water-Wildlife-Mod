"""Cuckoo catfish (Synodontis multipunctatus): model, texture and animations.

    python tools/species/cuckoo_catfish.py            writes the three asset files
    python tools/species/cuckoo_catfish.py --layout   writes a texture that shows the layout instead

A fish of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the tips of the
tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance behind
the tip of the snout, `h` the height above it, `y` the height above the entity's origin.

Proportions from side photos of living fish in Lake Tanganyika, checked against Boulenger's plate: a back that rises in one
line to the spine of the dorsal fin, a flat belly, a very large eye high on the head, a long low adipose fin and a
deeply forked tail. Three pairs of white barbels surround the small mouth below the snout: the long plain ones of the
upper jaw belong to the body, the two short pairs on the chin are branched, which the alpha of the texture cuts out.
Males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, segment_distance, step

NAME = "cuckoo_catfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.4
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent, so a texel is not quite half a millimetre of fish
EYE_DENSITY = 5.0
SNOUT = 17.4            # height of the snout: the belly lies 0.2 units above the origin
MIDDLE = SNOUT + 2.5    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -2.0, 2.3),
    (0.9, 2.7, -2.7, 3.7),
    (2.4, 4.6, -3.6, 4.9),
    (4.8, 6.4, -4.7, 6.1),
    (8.0, 8.0, -5.7, 7.3),
    (12.5, 9.9, -6.8, 8.3),
    (19.5, 12.2, -8.0, 9.1),
    (30.0, 14.3, -8.9, 8.6),
    (37.0, 13.9, -9.1, 7.8),
    (45.0, 12.5, -8.7, 6.6),
    (56.0, 9.9, -6.9, 4.7),
    (66.0, 6.8, -4.2, 3.0),
    (72.0, 5.3, -3.0, 2.2),
    (76.0, 5.0, -3.0, 1.6),
    (79.6, 5.5, -3.6, 0.0),
])
MOUTH_CORNER = 4.8
JOINTS = (45.0, 66.0, 76.0)       # body | rear | tail | caudal fin; the adipose fin ends shortly behind the second
AXIS = SNOUT + 1.0                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
HEAD_SHAPE = [(0.50, 0.030), (0.78, 0.145), (0.97, 0.400), (1.00, 0.640), (0.68, 0.920)]
BODY_SHAPE = [(0.34, 0.035), (0.72, 0.170), (0.96, 0.400), (1.00, 0.640), (0.66, 0.920)]
REAR_SHAPE = [(0.40, 0.045), (0.76, 0.190), (0.97, 0.430), (1.00, 0.640), (0.62, 0.920)]
TAIL_SHAPE = [(0.78, 0.140), (0.78, 0.140), (1.00, 0.520), (1.00, 0.520), (0.72, 0.890)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return SNOUT - 1.5 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.22 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=2.0):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 19.5
EYE = dict(d=10.6, y=SNOUT + 4.4, radius=2.75)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIDES = 8
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.04), (0.78, 0.15), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT] * 5 + [18.5, 17.0], HEAD_SHAPE)
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], HEAD_SHAPE)
    for ring in (corner, cheek):
        ring[3] = (ring[2] + ring[4]) / 2
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(79.6, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.0, -0.8, -0.8, 0.0, 0.0, -0.8, -1.0)
    tip = snout(0.0, [(0.46, 0.08), (0.82, 0.30), (0.95, 0.65)])
    tip[3:, 2] += (0.4, 0.8, 0.8, 0.8)      # the snout hangs over the mouth
    return [
        tip,
        snout(0.9, [(0.47, 0.07), (0.82, 0.28), (0.95, 0.65)]),
        snout(2.4, [(0.48, 0.05), (0.82, 0.22), (0.95, 0.60)]),
        corner,
        eye,
        cheek,
        section(30.0, BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (332, 2), "dorsal": (332, 136), "adipose": (230, 206), "anal": (420, 136), "pectoral": (2, 144), "pelvic": (104, 144),
          "eye": (176, 144), "jaw": (216, 144), "mouth": (250, 144), "barbel": (2, 204), "chin_outer": (120, 196), "chin_inner": (184, 196)}
PATCH = 6  # side of the plain patch for the inside of the mouth

DORSAL_BASE = (30.0, 42.0)
ANAL_BASE = (58.0, 66.6)
ADIPOSE_BASE = (50.0, 70.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A tall pointed triangle behind a stout spine: one spine, seven rays that soon become shorter."""
    tips = spread([(44.0, 31.0), (44.8, 28.2), (45.4, 25.0), (46.6, 21.0), (48.2, 16.6)], 8)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 8), tips)]


def adipose_rays():
    """A long low fin of flesh, highest behind its middle, with a rounded hind corner. It has no rays; these give the outline only."""
    tips = [(51.4, 11.4), (55.4, 12.1), (59.8, 12.0), (64.2, 11.0), (68.2, 9.4), (71.4, 7.6), (72.4, 6.0)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ADIPOSE_BASE, 7), tips)]


def anal_rays():
    tips = spread([(65.0, -11.8), (68.4, -12.8), (71.2, -11.6), (72.6, -9.0), (71.8, -5.8)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked to two thirds of its length, with two equal, slender, pointed lobes."""
    rays = []
    share = [0, 0.2, 0.45, 0.7, 0.88, 1.0]
    for t in np.linspace(-1, 1, 15):
        s = abs(t)
        far = np.interp(s, share, [84.6, 86.8, 91.2, 95.8, 99.0, 100.0])
        high = np.interp(s, share, [0, 1.6, 4.8, 9.2, 13.0, 15.2]) * np.sign(t)
        rays.append(((76.4, AXIS + 3.9 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge with the spine at +q."""
    tips = spread([(20.6, 0.4), (18.0, -2.0), (14.4, -4.2), (10.4, -5.6), (7.0, -5.6)], 8)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 8), tips)]


def pelvic_rays():
    tips = spread([(10.6, 2.0), (11.0, 0.4), (10.0, -2.0), (8.2, -3.4), (6.0, -3.6)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.2, -1.2, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 7], pad=0.4, embed=1.7),
        "adipose": Fin(adipose_rays(), [0, 2, 4, 6], pad=0.3, embed=1.2),
        "anal": Fin(anal_rays(), [0, 3, 6], **more),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 2, 7], **more),
        "pelvic": Fin(pelvic_rays(), [0, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.9, SNOUT - 4.6, z(20.0)])
PECTORAL_ALONG = unit([0.60, -0.20, 0.77])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 0.55, -0.45]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.6, SNOUT - 7.8, z(45.6)])
PELVIC_ALONG = unit([0.42, -0.42, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.60, -0.55]), PELVIC_ALONG))

# The long barbel of the right upper jaw, from the root to the tip: length, distance from the middle, height, its width
# there, and the direction of that width. It turns on its way, so that some part of it shows from every side.
BARBEL = [((3.2, 4.2, -1.2), 1.7, (0.0, 0.80, 0.55)), ((4.8, 9.0, -3.8), 1.45, (0.2, 0.80, 0.50)),
          ((10.4, 12.6, -8.4), 1.15, (0.2, 0.75, 0.60)), ((19.0, 13.8, -13.4), 0.65, (0.0, 0.80, 0.60))]
# The two branched barbels of the right half of the chin: root and tip as above, half the width of the strip that holds the
# branches, and how many branches it has.
CHIN_BARBELS = {"chin_outer": ((2.8, 2.7, -3.2), (9.6, 7.8, -11.4), 1.9, 2), "chin_inner": ((3.2, 1.2, -3.9), (8.4, 3.0, -11.0), 1.6, 2)}
CHIN_DENSITY = 4.0


def add_barbel(mesh, side, mirrored, stations=(0, 1, 2, 3), wide=1.0):
    points = np.array([(x, SNOUT + h, z(d)) for (d, x, h), _, _ in BARBEL])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    left, row, rows = LAYOUT["barbel"][0] + 1, LAYOUT["barbel"][1] + 4, []
    for i in stations:
        half, across = BARBEL[i][1] / 2 * wide, unit(BARBEL[i][2])
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, row + 1.8 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, e) in zip(rows, rows[1:]):
        quad = [a, c, e, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, -0.3), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def add_chin_barbel(mesh, name, side):
    """One flat strip; stem and branches are what the texture leaves of it. Its corners know the place along and across it."""
    root, tip, half, _ = CHIN_BARBELS[name]
    a, b = (np.array([x, SNOUT + h, z(d)]) for d, x, h in (root, tip))
    along = unit(b - a)
    across = unit(np.cross(np.cross(along, [0.45, 0.8, 0.2]), along))
    length = np.linalg.norm(b - a)
    left, middle = LAYOUT[name][0] + 1, LAYOUT[name][1] + 1 + half * CHIN_DENSITY
    corners = [(p, q) for p, q in ((0, -half), (length, -half), (length, half), (0, half))]
    mesh.add([(a + p * along + q * across) * (side, 1, 1) for p, q in corners], [(left + p * CHIN_DENSITY, middle - q * CHIN_DENSITY) for p, q in corners],
             outward=(side, 0.5, 0), island=name, attrs=[(p / length, q / half) for p, q in corners], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(ADIPOSE_BASE[0])), float(z(ADIPOSE_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch():
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CHEEK_RING and k in (2, 3):   # the flat side of the head: one face from point 2 to point 4
            if k == 3:
                continue
            corners = [(i, 2), (i + 1, 2), (i + 1, 4), (i, 4)]
            points, flat = [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners]
            attrs = [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners]
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, tip[6]], patch()[:3], outward=(0, -1, 0), island="mouth")
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 3.0 if index == FIRST_REAR else 2.0)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, lift=-0.05):
        return rounded([p + np.array((0, lift, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.9, 0.92, lift=0.25), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(3.0)), float(z(3.6))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)
        for name in CHIN_BARBELS:
            add_chin_barbel(jaw, name, side)

    eye = add_eyes(body, loft)
    for side in (1, -1):
        add_barbel(body, side, mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
    close_far_snout(model, loft, corner)
    for side in (1, -1):    # from afar two faces are enough for a barbel, a little wider
        add_barbel(model.far["body"], side, mirrored=True, stations=(0, 1, 3), wide=1.3)
    return to_size(model), parts


def close_far_snout(model, loft, corner):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: an eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], float(z(EYE["d"]))])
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

    foot, dome = circle(EYE_RIM, -0.40), circle(0.78, 0.85)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the flank is painted brighter than it shall look.

# Colours of the clear skin from the middle of the back (0) round to the middle of the belly (1).
AROUND = [0.0, 0.14, 0.30, 0.46, 0.58, 0.68, 0.82, 1.0]
GROUND = [(180, 146, 104), (212, 174, 124), (244, 208, 154), (254, 226, 182), (255, 239, 214), (252, 246, 238), (240, 243, 246), (222, 228, 234)]
SPOT = (36, 29, 29)


def girth(ring):
    lengths = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) for points in rings()]
    return np.interp(ring, np.arange(len(lengths)), lengths)


def girth_at(d):
    """Half the way round the body at a distance from the snout, from the middle of the back to the middle of the belly."""
    sections = rings()[CORNER_RING:]
    return np.interp(d, [ring[WIDEST, 2] + 50 for ring in sections], [np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in sections])


def scatter():
    """The spots: distance from the snout, way round from the middle of the back, half length and half height, slope. Small and
    dense on the head, large and round on the flank, where now and then two have run together. None on the belly."""
    chance, placed = np.random.default_rng(23), []
    for attempt in range(9000):
        d = 3.4 + 70.6 * chance.random()
        size = np.interp(d, [2, 9, 17, 25, 34, 58, 74], [0.56, 0.62, 0.80, 1.15, 1.62, 1.75, 1.45]) * (0.82 + 0.36 * chance.random())
        a = girth_at(d) * np.interp(d, [2, 20, 30, 74], [0.72, 0.70, 0.66, 0.66]) * chance.random()
        long = 1.55 if d > 24 and chance.random() < 0.20 else 1.0 + 0.16 * chance.random()
        slope = 0.5 * (chance.random() - 0.5)
        if d < 6.4 and a > 3.6:     # where the head widens this quickly, paint_face places the dots
            continue
        # Both sides of the fish show the same texels: a spot lies on the middle of the back or clear of it.
        if a < 0.7 * size:
            a = 0.0
        elif a < 1.35 * size:
            continue
        gap = np.interp(d, [2, 17, 30], [0.42, 0.55, 1.05])
        if all(np.hypot((d - other[0]) / (0.5 * (long + other[2] / other[3])), a - other[1]) > size + other[3] + gap for other in placed):
            placed.append((d, a, size * long, size, slope))
    return placed


def spotted(d, a):
    """How far inside a spot each place lies, in percent of the length: positive inside, negative between the spots."""
    d, a = d + 0.5 * (noise(d * 0.5, a * 0.5, 5) - 0.5), a + 0.5 * (noise(d * 0.5 + 9, a * 0.5, 6) - 0.5)
    deep = np.full(np.shape(d), -9.0)
    for at, way, long, high, slope in scatter():
        p, q = d - at, a - way
        p, q = p + slope * q, q - slope * p
        deep = np.maximum(deep, (1 - np.hypot(p / long, q / high)) * high)
    return deep


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    a = t * girth(ring)
    grain = paintkit.cell_random(np.floor(d * DENSITY), np.floor(a * DENSITY), 9)
    soft = noise(d * 0.35, a * 0.35, 33)

    colour = ramp(t, AROUND, GROUND)
    # The head is greyer above, golden on the cheek; the throat is white.
    colour = mix(colour, ramp(t, [0.0, 0.2, 0.45, 0.62, 0.75, 1.0], [(158, 134, 104), (190, 156, 112), (244, 200, 136), (252, 222, 176), (246, 238, 226), (226, 230, 234)]),
                 step(24.0, 13.0, d))
    colour = colour * (1 + 0.10 * (soft - 0.5) + 0.035 * (grain - 0.5))[..., None]
    # the lateral line, a fine pale thread
    lateral = np.interp(d, [22.0, 34.0, 60.0, 78.0], [4.6, 3.4, 1.6, 1.0])
    colour = mix(colour, (255, 246, 226), 0.5 * (np.abs(h - lateral) < 0.16) * (d > 23) * (d < 77) * (t > 0.2) * (t < 0.8))
    colour = shoulder(colour, d, h, t)

    deep = spotted(d, a)
    # Where the tail begins, the spots join to a dark bar, from which the stripes of both lobes start.
    bar = np.minimum(d - 75.6 - 2.4 * np.exp(-((h - 1.1) / 1.0) ** 2) - 0.8 * noise(a * 0.7, 2.0, 14), 3.3 - np.abs(h - 1.0))
    deep = np.maximum(deep, bar)
    spot = np.array(SPOT, float) * (1 + 0.20 * (noise(d * 0.7, a * 0.7, 35) - 0.5))[..., None]
    colour = mix(colour, mix(colour, spot, 0.45), step(-0.24, -0.06, deep))     # a soft brown rim
    colour = mix(colour, spot, 0.96 * step(-0.02, 0.12, deep))

    # The nape in front of the dorsal fin and its foot are dark.
    foot = (d > DORSAL_BASE[0] - 0.8) * (d < DORSAL_BASE[1] - 1.0) * step(0.8, 0.5, a)
    colour = mix(colour, spot, foot)
    return paint_face(colour, d, h, t)


def shoulder(colour, d, h, t):
    """The bone that points backwards from the gill opening above the pectoral fin, and the gill opening itself."""
    side = (t > 0.25) * (t < 0.85)
    low, high = np.interp(d, [19.6, 31.0], [-3.0, -1.6]), np.interp(d, [19.6, 24.0, 31.0], [1.2, 0.8, -1.0])
    bone = side * (d > 19.6) * (d < 31.0) * step(low - 0.35, low + 0.15, h) * step(high + 0.35, high - 0.15, h)
    colour = mix(colour, (255, 236, 200), 0.45 * bone)
    colour = mix(colour, (112, 82, 62), 0.55 * side * (d > 19.6) * (d < 31.6) * step(0.45, 0.10, np.abs(h - low + 0.35)))
    slit, _ = polyline_distance(d, h, [(17.6, 3.6), (18.9, 0.8), (18.7, -2.8), (17.0, -5.6)])
    colour = mix(colour, (255, 232, 190), 0.35 * side * step(1.5, 0.7, slit) * (slit > 0.5))
    return mix(colour, (86, 62, 50), 0.70 * side * step(0.55, 0.18, slit))


def paint_face(colour, d, h, t):
    """Eye socket, nostrils and lips."""
    sides = t < 0.80
    socket = np.hypot(d - EYE["d"], h + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (228, 178, 112), 0.65 * sides * step(1.42, 1.22, socket))
    colour = mix(colour, (136, 102, 74), 0.45 * sides * step(1.24, 1.12, socket))
    for at, height in ((3.4, 0.7), (4.2, 2.6), (4.9, 1.2), (5.9, 2.6), (6.2, 0.6), (5.6, -0.5)):
        colour = mix(colour, SPOT, 0.92 * sides * (np.hypot(d - at, (h - height) * 0.9) < 0.44))
    for at, height in ((4.8, 4.3), (2.4, 2.2)):
        colour = mix(colour, (236, 206, 164), 0.7 * sides * (np.hypot((d - at) / 0.80, (h - height) / 0.70) < 1))
        colour = mix(colour, (40, 30, 28), 0.85 * sides * (np.hypot((d - at) / 0.42, (h - height) / 0.38) < 1))
    colour = mix(colour, (232, 206, 172), 0.7 * step(2.6, 1.2, d))      # the rounded tip of the snout
    line = h - (mouth(d) - SNOUT)
    colour = mix(colour, (252, 228, 204), 0.92 * (d < 5.2) * (line > -0.1) * (line < 1.3))
    return mix(colour, (120, 78, 66), 0.75 * (d < 5.0) * (np.abs(line) < 0.20))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(252, 228, 204), (248, 230, 208), (238, 234, 226), (226, 230, 234)])
    return mix(colour, (120, 78, 66), 0.50 * (k < 0.12) * (d > 1.4))


BARBEL_ROOT, BARBEL_LIGHT, BARBEL_TIP = (240, 222, 200), (252, 250, 246), (232, 240, 248)


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.2, 1.0], [BARBEL_ROOT, BARBEL_LIGHT, BARBEL_TIP])


def paint_chin_barbel(name, attrs):
    """Colour and alpha of a branched barbel: a stem that becomes thin, and branches that leave it backwards, by turns to both sides."""
    root, tip, half, count = CHIN_BARBELS[name]
    length = np.linalg.norm(np.subtract(tip, root))
    p, q = attrs[..., 0] * length, attrs[..., 1] * half
    inside = np.abs(q) < np.interp(p, [0, length], [0.50, 0.20])
    for i in range(count):
        for sign in (1, -1):
            start = (0.20 + 0.62 * (i + 0.5 * (sign > 0)) / count) * length
            long = half * (1.0 - 0.30 * i / count)
            away, _ = segment_distance(p, q, (start, 0.0), (start + 1.3 * long, sign * long))
            inside |= away < 0.18
    return ramp(attrs[..., 0], [0.0, 1.0], [BARBEL_ROOT, BARBEL_LIGHT]), inside


def paint_eye(attrs):
    """A large black pupil with a fine golden ring in a copper iris, dark above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    socket = ramp(height, [-0.9, 0.0, 0.7], [(206, 160, 104), (150, 112, 76), (110, 84, 62)])
    iris = ramp(height, [-0.8, 0.0, 0.5, 0.8], [(248, 194, 112), (232, 160, 84), (178, 112, 62), (112, 74, 50)])
    colour = np.where((radius < 0.99)[..., None], (66, 48, 42), socket)
    colour = np.where((radius < 0.88)[..., None], iris, colour)
    colour = np.where((radius < 0.60)[..., None], (255, 214, 132), colour)
    colour = np.where((radius < 0.52)[..., None], (12, 13, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.65)) < 0.27)[..., None], (232, 238, 244), colour)


# The fins are white with a slight blue, their rays a little darker, and black where the pattern wants it.
WHITE, GREY, BLACK = (246, 250, 255), (190, 204, 220), (30, 28, 34)


def membrane(m, dark):
    """White membrane with fine grey rays; `dark` says how far inside the black each place lies, in percent of the length."""
    near = np.minimum(m.across, 1 - m.across) * m.gap
    lines = (near < 0.17) * (m.gap > 0.9)
    colour = mix(np.zeros((*np.shape(m.along), 3)) + WHITE, GREY, 0.75 * lines)
    black = mix(np.zeros((*np.shape(m.along), 3)) + BLACK, (62, 58, 66), 0.6 * lines)
    return mix(colour, black, step(-0.12, 0.12, dark))


def lead(p, q, rays, index):
    """Distance from a ray, and how far along it."""
    return segment_distance(p, q, *rays[index])


def paint_dorsal(m, p, q, rays):
    """Black, with a fine white front of the spine near its tip, and a white hind part that reaches in between the rays."""
    streak = 0.10 * (np.abs(m.across - 0.5) < 0.28)
    limit = np.interp(m.position, [0.0, 0.12, 0.35, 0.7, 1.0], [0.97, 0.88, 0.64, 0.45, 0.28])
    return membrane(m, 12 * (limit - m.along + streak))


def paint_adipose(m, p, q, rays):
    """Flesh, coloured as the back it grows from, with some dark spots and a white edge that is widest at the hind corner."""
    colour = ramp(m.along, [0.0, 1.0], [GROUND[1], GROUND[3]])
    deep = np.full(np.shape(p), -9.0)
    for d, up, long, high in ((54.6, 0.30, 1.7, 0.9), (59.6, 0.30, 1.9, 1.2), (64.4, 0.24, 1.5, 0.9)):
        middle = float(top(d)) + up * 3.2
        deep = np.maximum(deep, 1 - np.hypot((p - d) / long, (q - middle + 0.28 * (p - d)) / high))
    colour = mix(colour, SPOT, 0.96 * step(-0.06, 0.08, deep))
    edge = np.interp(m.position, [0, 0.45, 1.0], [0.84, 0.74, 0.45])
    return mix(colour, WHITE, step(edge - 0.05, edge + 0.05, m.along))


def paint_anal(m, p, q, rays):
    """A black wedge from the base, framed in white in front and behind."""
    front, _ = lead(p, q, rays, 0)
    return membrane(m, np.minimum(front - 1.0, 9 * (np.interp(m.position, [0, 0.3, 0.6, 1.0], [0.80, 0.74, 0.46, 0.12]) - m.along)))


def paint_caudal(m, p, q, rays):
    """A black stripe through each lobe from the bar on the tail to the tip; white outside of it, and widely so inside."""
    away = np.minimum(lead(p, q, rays, 0)[0], lead(p, q, rays, -1)[0])
    width = np.interp(p, [77.0, 84.0, 92.0, 98.4], [4.4, 4.5, 3.9, 1.7])
    stripe = np.minimum(np.minimum(away - np.interp(p, [77.0, 82.0], [0.5, 1.15]), width - away), 98.4 - p)
    root = 80.0 - p
    return membrane(m, np.maximum(stripe, root))


def paint_paired(m, p, q, rays, spine, reach):
    """Black with a white first ray and a white hem behind."""
    front, _ = lead(p, q, rays, 0)
    colour = membrane(m, np.minimum(front - spine, 14 * (np.interp(m.position, [0, 0.4, 1.0], reach) - m.along)))
    return mix(colour, (198, 206, 216), 0.6 * (m.cell == 0) * (np.abs(front - spine + 0.15) < 0.12))


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda *fin: paint_paired(*fin, 0.95, [0.96, 0.84, 0.62]), "pelvic": lambda *fin: paint_paired(*fin, 0.8, [0.86, 0.74, 0.40])}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (196, 140, 124), True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(place, attrs[..., 0], attrs[..., 1], parts[name].rays)[mask], (place.inside & (place.along <= 1))[mask]
    for name in CHIN_BARBELS:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        shade, inside = paint_chin_barbel(name, attrs)
        colour[mask], alpha[mask] = shade[mask], inside[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over the rocks: the pectoral fins scull by turns, the chin barbels tremble with each breath.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 45), ("tail", 2.8, 95), ("caudal_fin", 4.5, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l - 90), s * 9 * sine(phase, 2, l), s * (2 + 11 * sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, s * 3 * sine(phase, 1, l), s * (2 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 4)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 3 * sine(phase, 1, 60), 0))
    idle.track("root", "position", lambda phase: (0, (0.5 + 0.5 * sine(phase, 1, 30)) * UNIT, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats a second. The shield keeps the front stiff, the tail does the work.
    # The dorsal fin is half lowered, as on fish that travel in a school.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.5, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 4 * sine(phase, 1, l)), s * (4 + 5 * sine(phase, 1, l + 80))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 + 2 * sine(phase, 1, l), s * 4, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-10, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 2 * sine(phase, 1, 90), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 12.0, 50), ("tail", 16.0, 100), ("caudal_fin", 18.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (8, sign * 18, sign * 4))
    dart.hold("dorsal_fin_1", "rotation", (-34, 0, 0)).hold("dorsal_fin_1", "position", (0, -1.0 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch. The spines stay locked open, as they do on a caught one.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 9.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (34 + 4 * max(0.0, curl(phase))), s * 6))
        flop.hold(f"pelvic_{side}", "rotation", (8, sign * 18, sign * 4))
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
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(bone).faces) for bone in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {simple} of them replace {replaced}")
    assert simple * 2 < replaced, "the simple skin must have fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
