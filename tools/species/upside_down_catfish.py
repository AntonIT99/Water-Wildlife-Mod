"""Blotched upside-down catfish (Synodontis nigriventris): model, texture and animations.

    python tools/species/upside_down_catfish.py            writes the three asset files
    python tools/species/upside_down_catfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the tips
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `h` the height above it, `y` the height above the entity's origin.

The model stands the right way up, as every other fish. The animations turn the bone root by half a turn, for
this catfish spends its life belly up. That is why its belly is as dark as its back, or darker.

A bony shield covers the broad head as far as the spine of the dorsal fin, the eyes are large, and three pairs of
barbels surround the small mouth below the snout: the long plain ones of the upper jaw have bones of their own,
the two short pairs on the chin are branched, which the alpha of the texture cuts out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "upside_down_catfish"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 10.2            # height of the snout: the belly lies just above the origin, the tips of the fins on it
MIDDLE = SNOUT + 4.3    # height about which the whole fish turns
DORSAL_TIP = 34.0       # height of the tip of the dorsal fin over the snout


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.6, -2.4, 2.7),
    (2.2, 5.2, -3.8, 4.3),
    (4.8, 8.2, -4.9, 5.7),
    (8.0, 10.6, -5.8, 7.0),
    (12.5, 12.5, -6.5, 8.2),
    (19.5, 14.3, -7.0, 9.1),
    (30.0, 16.0, -7.0, 8.6),
    (37.0, 15.7, -6.9, 7.7),
    (45.0, 14.0, -6.3, 6.3),
    (56.0, 10.4, -4.6, 4.2),
    (66.0, 6.6, -2.7, 2.4),
    (72.0, 5.4, -2.4, 1.8),
    (76.0, 5.5, -2.7, 1.4),
    (79.6, 5.9, -3.1, 0.0),
])
MOUTH_CORNER = 4.8
JOINTS = (45.0, 66.0, 76.0)       # body | rear | tail | caudal fin; the adipose fin ends shortly behind the second
AXIS = SNOUT + 1.4                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
HEAD_SHAPE = [(0.50, 0.030), (0.84, 0.140), (0.97, 0.400), (1.00, 0.640), (0.68, 0.920)]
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
EYE = dict(d=12.0, y=SNOUT + 5.7, radius=2.95)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIDES = 8
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.50, 0.04), (0.82, 0.16), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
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
    return [
        snout(0.0, [(0.46, 0.08), (0.82, 0.30), (0.95, 0.65)]),
        snout(2.2, [(0.48, 0.05), (0.82, 0.22), (0.95, 0.60)]),
        corner,
        eye,
        cheek,
        section(30.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 8, 9

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 112), "dorsal": (90, 112), "pectoral": (2, 194), "pelvic": (86, 194), "anal": (144, 194), "adipose": (164, 146),
          "eye": (222, 112), "jaw": (184, 112), "mouth": (210, 112), "barbel": (2, 226), "chin_outer": (202, 188), "chin_inner": (202, 214)}
PATCH = 6  # side of the plain patch for the inside of the mouth

DORSAL_BASE = (30.2, 42.0)
ANAL_BASE = (57.0, 65.4)
ADIPOSE_BASE = (49.0, 67.5)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A tall pointed triangle behind a stout spine: one spine, seven rays that soon become shorter."""
    tips = spread([(47.0, DORSAL_TIP), (47.6, 30.6), (48.0, 27.4), (49.2, 23.6), (51.0, 19.4)], 8)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 8), tips)]


def adipose_rays():
    """A long low fin of flesh, highest far back, with a rounded hind corner that hangs free. It has no rays; these give the outline only."""
    tips = [(50.0, 13.0), (54.6, 14.2), (59.4, 14.5), (63.6, 14.0), (67.4, 12.4), (70.4, 9.9), (71.4, 7.4)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ADIPOSE_BASE, 7), tips)]


def anal_rays():
    tips = spread([(62.4, -8.6), (66.0, -10.0), (69.4, -9.6), (71.4, -7.6), (71.2, -5.2)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked to more than half of its length, with two equal, pointed lobes."""
    rays = []
    share = [0, 0.2, 0.45, 0.7, 0.88, 1.0]
    for t in np.linspace(-1, 1, 15):
        s = abs(t)
        far = np.interp(s, share, [87.0, 88.6, 92.2, 96.4, 99.4, 100.0])
        high = np.interp(s, share, [0, 2.4, 5.8, 9.0, 11.0, 11.8]) * np.sign(t)
        rays.append(((76.4, AXIS + 4.4 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge with the spine at +q."""
    tips = spread([(24.5, 0.6), (21.4, -1.6), (17.0, -3.6), (12.4, -5.2), (8.4, -5.4)], 8)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 8), tips)]


def pelvic_rays():
    tips = spread([(12.6, 2.6), (13.2, 1.0), (12.2, -1.6), (10.0, -3.4), (7.6, -3.8)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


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
PECTORAL_ORIGIN = np.array([7.9, SNOUT - 3.9, z(20.5)])
PECTORAL_ALONG = unit([0.62, -0.17, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 0.55, -0.45]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.4, SNOUT - 6.0, z(42.4)])
PELVIC_ALONG = unit([0.50, -0.20, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.45, -0.55]), PELVIC_ALONG))

# The long barbel of the right upper jaw, from the root to the tip: length, distance from the middle, height, its width
# there, and the direction of that width. It turns on its way, so that some part of it shows from every side.
BARBEL = [((3.4, 3.4, -1.3), 1.5, (0.0, 0.85, -0.5)), ((5.6, 9.6, -1.6), 1.25, (0.2, 0.75, -0.6)),
          ((13.6, 16.6, -3.6), 0.95, (0.4, 0.6, -0.6)), ((27.0, 20.6, -7.0), 0.45, (0.6, 0.6, -0.4))]
# The two branched barbels of the right half of the chin: root and tip as above, half the width of the strip that holds the
# branches, and how many branches it has.
CHIN_BARBELS = {"chin_outer": ((2.8, 2.7, -3.0), (11.8, 8.4, -8.2), 2.4, 4), "chin_inner": ((3.2, 1.2, -3.7), (11.0, 3.4, -9.0), 1.9, 3)}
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
    (d, x, h), _, _ = BARBEL[0]
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN), ("barbel", np.array([x, SNOUT + h, float(z(d))]))):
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
    for side, name in ((1, "barbel_right"), (-1, "barbel_left")):
        add_barbel(model.mesh(name), side, mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their lower side, which is the upper one of a fish that swims belly up
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(-0.2, -1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
    close_far_snout(model, loft, corner)
    for side, name in ((1, "barbel_right"), (-1, "barbel_left")):    # from afar two faces are enough for a barbel, a little wider
        model.far[name] = Mesh()
        add_barbel(model.far[name], side, mirrored=True, stations=(0, 2), wide=1.3)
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
# The game halves the light on a flank that faces east or west, so the flank is painted brighter than it shall look. The
# belly faces the light when the fish swims, and is painted as dark as it shall look.

# Colours of the skin from the middle of the back (0) round to the middle of the belly (1): the cream between the
# blotches, and the blotches.
AROUND = [0.0, 0.14, 0.32, 0.52, 0.68, 0.82, 1.0]
CREAM = [(206, 170, 126), (234, 198, 150), (250, 214, 166), (246, 206, 160), (216, 172, 130), (160, 118, 88), (132, 95, 71)]
BLOTCH = [(90, 61, 43), (108, 74, 51), (126, 87, 60), (122, 83, 58), (98, 66, 47), (70, 46, 35), (58, 39, 31)]
RIM = (72, 46, 34)      # fine darker edge of a blotch


def girth(ring):
    lengths = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) for points in rings()]
    return np.interp(ring, np.arange(len(lengths)), lengths)


def spots(x, y, seed, spacing=1.0):
    """How deep each place lies in an irregular spot: 1 in its middle, 0 on its edge, below 0 between the spots. One spot
    of its own size to each cell of the grid."""
    x, y = x / spacing, y / spacing
    ix, iy, best = np.floor(x), np.floor(y), np.full(np.shape(x), -9.0)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cx, cy = ix + i, iy + j
            at = [cell + 0.5 + 0.62 * (paintkit.cell_random(cx, cy, seed + n) - 0.5) for n, cell in enumerate((cx, cy))]
            size = 0.36 + 0.34 * paintkit.cell_random(cx, cy, seed + 2)
            best = np.maximum(best, 1 - np.hypot(x - at[0], y - at[1]) / size)
    return best


def blotches(d, a, t):
    """How deep in a blotch: positive inside. `a` is the way round the body from the middle of the back, `t` its share."""
    wx, wy = d + 4.2 * (noise(d * 0.40, a * 0.40, 5) - 0.5), a + 4.2 * (noise(d * 0.40 + 9, a * 0.40, 6) - 0.5)
    large = spots(wx, wy, 41, 6.6) + 0.02
    small = spots(wx + 3, wy + 1, 57, 3.4) - 0.30
    # Dark clouds in which the blotches run together, and clearer places between them.
    deep = np.maximum(large, small) + np.clip(1.3 * (noise(d * 0.15 + 2.0, a * 0.20 + 1.0, 71) - 0.50), -0.30, 0.22) - 0.16
    # On the tail they join to bars, with clear bands between them, which are nowhere equally wide.
    wave = 5.0 * (noise(a * 0.30, 3.0 + d * 0.06, 12) - 0.5) + 1.6 * (noise(a * 0.8, d * 0.3, 13) - 0.5)
    for start, end, strength in ((52.6, 59.4, 0.8), (60.6, 66.4, 1.0), (69.0, 80.0, 1.3)):
        deep = np.maximum(deep, strength * (np.minimum(d - start, end - d) + 0.7 * wave) / 3.0)
    for at, half, off in ((51.2, 0.7, 0.0), (60.2, 0.3, 0.9), (67.6, 1.3, 0.4)):
        deep = np.minimum(deep, (np.abs(d + wave * (1 - 0.6 * (at > 65)) - at) - half - 1.8 * (noise(a * 0.5, at, 14) - 0.5) + off * (t > 0.60) * (at < 65)) / 1.4)
    # A pale saddle at the foot of the spine of the dorsal fin.
    saddle = np.hypot((d - 28.0 + 0.25 * a) / 2.2, (a - 1.0) / 6.0) - 1.0 + 1.1 * (noise(d * 0.6, a * 0.6, 15) - 0.5)
    return np.minimum(deep, saddle)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    a = t * girth(ring)
    grain = paintkit.cell_random(np.floor(d * DENSITY), np.floor(a * DENSITY), 9)
    soft = noise(d * 0.8, a * 0.8, 33)

    cream, blotch = ramp(t, AROUND, CREAM), ramp(t, AROUND, BLOTCH)
    cream = cream * (1 + 0.14 * (soft - 0.5) + 0.05 * (grain - 0.5))[..., None]
    deep = blotches(d, a, t)
    blotch = mix(blotch, RIM, 0.35 * step(0.26, 0.04, deep)) * (1 + 0.16 * (noise(d * 1.1, a * 1.1, 35) - 0.5) + 0.08 * (grain - 0.5))[..., None]
    # Inside, dark cores lie in a warmer brown.
    cloud = 0.6 * noise(d * 0.34, a * 0.40, 61) + 0.4 * noise(d * 0.9, a * 0.9, 62)
    blotch = mix(blotch, mix(blotch, cream, 0.26), step(0.50, 0.58, cloud) * step(0.08, 0.16, deep))
    colour = mix(cream, blotch, step(-0.05, 0.04, deep))
    # Fine dark dust in the clear skin, and pale dots in the blotches: the skin is velvety with tiny warts.
    colour = mix(colour, blotch, 0.22 * (grain > 0.86) * (deep < 0))
    colour = mix(colour, cream, 0.20 * (grain < 0.05) * (deep > 0.1))
    # A shadow in the groove along the foot of the dorsal fin.
    colour *= (1 - 0.18 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    colour = mix(colour, paint_head(d, h, k, t, a, grain, cream, blotch), step(21.6, 20.4, d + 0.25 * h + 3.0 * (noise(d * 0.6, a * 0.6, 63) - 0.5)) * step(0.88, 0.80, t + 0.1 * (noise(d * 0.6, a * 0.6, 64) - 0.5)))
    return shoulder(colour, d, h, t)


def shoulder(colour, d, h, t):
    """The bone that points backwards from the gill opening above the pectoral fin, and the gill opening itself."""
    side = (t > 0.25) * (t < 0.80)
    low, high = np.interp(d, [20.0, 33.0], [-1.6, 0.2]), np.interp(d, [20.0, 25.0, 33.0], [3.4, 2.6, 0.9])
    bone = side * (d > 20.0) * (d < 33.0) * step(low - 0.35, low + 0.15, h) * step(high + 0.35, high - 0.15, h)
    colour = mix(colour, (222, 176, 126), 0.42 * bone)
    colour = mix(colour, (66, 44, 33), 0.55 * side * (d > 20.0) * (d < 33.6) * step(0.55, 0.10, np.abs(h - low + 0.45)))
    slit, _ = polyline_distance(d, h, [(18.8, 4.6), (19.9, 1.8), (19.7, -1.8), (18.0, -4.6)])
    return mix(colour, (60, 40, 32), 0.70 * side * step(0.62, 0.18, slit))


def paint_head(d, h, k, t, a, grain, cream, blotch):
    """Bony skin, finely mottled: a dark crown and cheek, clearer smudges on snout and nape and behind the eye."""
    base = mix(blotch, cream, 0.30)
    mottle = 0.62 * noise(d * 0.42 + 3, a * 0.42, 81) + 0.38 * noise(d * 1.0, a * 1.0, 82)
    head = mix(base, cream, 0.75 * step(0.53, 0.58, mottle))
    head = mix(head, blotch, 0.80 * step(0.45, 0.41, mottle))
    head *= (1 + 0.10 * (grain - 0.5))[..., None]
    sides = t < 0.78
    # a clear streak from the eye down to the corner of the mouth, another behind the eye
    streak, _ = polyline_distance(d, h, [(8.6, 2.4), (6.2, 0.4)])
    behind, _ = polyline_distance(d, h, [(15.8, 2.6), (17.4, 0.0), (16.6, -2.4)])
    head = mix(head, cream, 0.75 * sides * np.maximum(step(1.3, 0.6, streak), 0.8 * step(1.0, 0.4, behind)))
    socket = np.hypot(d - EYE["d"], y_over_eye(h)) / EYE["radius"]
    head = mix(head, blotch * 0.82, 0.60 * sides * step(1.55, 1.20, socket))
    # the nostrils, with their pale rims
    for at, height in ((5.0, 5.6), (2.9, 3.0)):
        head = mix(head, (214, 172, 122), 0.7 * sides * (np.hypot((d - at) / 0.85, (h - height) / 0.75) < 1))
        head = mix(head, (44, 30, 25), 0.85 * sides * (np.hypot((d - at) / 0.45, (h - height) / 0.40) < 1))
    # thick clear lips
    line = h - (mouth(d) - SNOUT)
    head = mix(head, (226, 178, 132), 0.80 * (d < 5.4) * (line > -0.1) * (line < 1.5))
    return mix(head, (84, 50, 40), 0.75 * (d < 5.2) * (np.abs(line) < 0.24))


def y_over_eye(h):
    return h + SNOUT - EYE["y"]


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(230, 184, 138), (214, 166, 122), (164, 122, 90), (136, 98, 73)])
    colour = mix(colour, (96, 66, 50), 0.45 * step(0.52, 0.62, noise(d * 0.9, k * 3, 84)) * (k > 0.5))
    return mix(colour, (84, 50, 40), 0.55 * (k < 0.16) * (d > 1.4))


BARBEL_LIGHT, BARBEL_DARK = (222, 172, 100), (140, 96, 58)


def paint_barbel(attrs):
    """Yellowish brown, with faint darker rings."""
    along = attrs[..., 0]
    colour = ramp(along, [0.0, 0.2, 1.0], [(188, 138, 86), BARBEL_LIGHT, (170, 122, 74)])
    return mix(colour, BARBEL_DARK, 0.55 * (np.mod(along * 9 + 0.2, 1) < 0.36))


def paint_chin_barbel(name, attrs):
    """Colour and alpha of a branched barbel: a stem that becomes thin, and branches that leave it backwards, by turns to both sides."""
    root, tip, half, count = CHIN_BARBELS[name]
    length = np.linalg.norm(np.subtract(tip, root))
    p, q = attrs[..., 0] * length, attrs[..., 1] * half
    inside = np.abs(q) < np.interp(p, [0, length], [0.55, 0.22])
    for i in range(count):
        for sign in (1, -1):
            start = (0.20 + 0.62 * (i + 0.5 * (sign > 0)) / count) * length
            long = half * (1.0 - 0.30 * i / count)
            away, _ = paintkit.segment_distance(p, q, (start, 0.0), (start + 0.9 * long, sign * long))
            inside |= away < 0.15
    return ramp(attrs[..., 0], [0.0, 1.0], [BARBEL_LIGHT, (204, 160, 108)]), inside


def paint_eye(attrs):
    """A large black pupil in a copper iris with a dark outer ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    socket = ramp(height, [-0.9, 0.0, 0.7], [(140, 100, 72), (112, 78, 56), (92, 64, 47)])
    iris = ramp(height, [-0.8, 0.0, 0.8], [(204, 158, 124), (186, 138, 108), (150, 108, 84)])
    colour = np.where((radius < 0.98)[..., None], (74, 52, 44), socket)
    colour = np.where((radius < 0.86)[..., None], iris, colour)
    colour = np.where((radius < 0.62)[..., None], (232, 196, 150), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 13, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.72)) < 0.27)[..., None], (232, 238, 244), colour)


# The fins are clear to yellowish, with their rays and rows of dark spots across them.
CLEAR, RAY, SPOT = (208, 200, 164), (232, 206, 140), (92, 64, 46)


def membrane(m, seed, rows, fill=0.55, root=(150, 108, 76), clear=CLEAR, spot=SPOT, dark_root=0.16):
    """`rows` are the shares of the rays' length at which the spots lie; `fill` is how many rays bear one there."""
    colour = ramp(m.along, [0.0, dark_root, dark_root + 0.04, 1.0], [root, root, clear, mix(np.array(clear, float), (236, 236, 214), 0.5)])
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, RAY, 0.60 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.04))
    nearest = m.cell + (m.across > 0.5)
    for n, at in enumerate(rows):
        shift = 0.05 * (paintkit.cell_random(nearest, n, seed) - 0.5)
        there = paintkit.cell_random(nearest, n, seed + 1) < fill
        colour = mix(colour, spot, 0.88 * there * (np.abs(m.along - at - shift) < 0.055) * (near < np.minimum(0.62, 0.40 * m.gap)))
    return colour


def spined(colour, m, width, bands, phase=0.0, light=(238, 196, 132)):
    """The stout first ray, cream and brown by turns."""
    spine = (m.cell == 0) * (m.across * m.gap < width)
    banded = np.where((np.mod(m.along * bands + phase, 1) < 0.5)[..., None], (118, 78, 50), light)
    return np.where(spine[..., None], banded, colour)


def paint_dorsal(m):
    colour = membrane(m, 7, (0.36, 0.52, 0.68, 0.84), fill=0.60, dark_root=0.18, root=(112, 78, 55))
    # The front of the fin, right behind the spine, is darkest.
    colour = mix(colour, (108, 76, 54), 0.60 * step(0.24, 0.12, m.position) * (np.mod(m.along * 5 + 0.3, 1) < 0.6))
    return spined(colour, m, 1.05, 5.5)


def paint_adipose(m):
    """Flesh, coloured as the back it grows from, with a clear edge that is widest at the free hind corner."""
    d, up = m.position * 21 + 49, m.along
    cream, blotch = np.array(CREAM[1], float), np.array(BLOTCH[1], float)
    deep = spots(d + 1.5 * noise(d * 0.6, up * 3, 91), up * 5.5 + 0.8, 93, 4.0) + 0.45 * step(0.5, 0.0, up)
    colour = mix(np.zeros((*np.shape(d), 3)) + cream, blotch, step(-0.05, 0.08, deep))
    edge = step(np.interp(m.position, [0, 0.45, 1.0], [0.92, 0.74, 0.34]) - 0.06, np.interp(m.position, [0, 0.45, 1.0], [0.92, 0.74, 0.34]) + 0.06, up)
    return mix(colour, (216, 212, 182), 0.92 * edge)


def paint_anal(m):
    return membrane(m, 11, (0.42, 0.66, 0.88), fill=0.60, dark_root=0.14)


def paint_caudal(m):
    """Clear in the fork, with rows of spots; the outer rays of both lobes are yellowish with brown bands."""
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(m, 13, (0.34, 0.50, 0.66, 0.82), fill=0.55, dark_root=0.10, root=(118, 82, 57))
    lobe = step(0.62, 0.72, outer)
    band = np.mod(m.along * 4.6 + 0.35 + 0.4 * (1 - outer), 1) < 0.48
    colour = mix(colour, (232, 190, 122), 0.70 * lobe * (m.along > 0.12))
    return mix(colour, (112, 76, 52), 0.85 * lobe * band * (m.along > 0.10))


def paint_paired(m, seed, bands):
    """They face the light when the fish swims belly up, so they are painted darker."""
    colour = membrane(m, seed, (0.34, 0.54, 0.74, 0.90), fill=0.62, clear=(178, 164, 124), root=(116, 80, 56), spot=(78, 54, 40)) * 0.94
    return spined(colour, m, 0.95, bands, 0.2, light=(212, 164, 102))


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 17, 5.5), "pelvic": lambda m: paint_paired(m, 19, 3.5)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (166, 104, 88), True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(place)[mask], (place.inside & (place.along <= 1))[mask]
    for name in CHIN_BARBELS:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        shade, inside = paint_chin_barbel(name, attrs)
        colour[mask], alpha[mask] = shade[mask], inside[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. In the water the bone root holds half a turn about the length of the fish, and a rise that brings the tip of
# the dorsal fin, now the lowest point, to the origin. Everything below root is written for the fish the right way up.
TURNED = (0, 0, 180)
RISE = DORSAL_TIP + 1.0 + SNOUT - 2 * MIDDLE


def animations():
    clips = {}
    sine = animkit.sine

    # Hanging below a leaf: the pectoral fins scull by turns, the long barbels feel about, the gills breathe.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 45), ("tail", 2.8, 95), ("caudal_fin", 4.5, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l - 90), s * 9 * sine(phase, 2, l), s * (2 + 11 * sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, s * 3 * sine(phase, 1, l), s * (2 + 4 * sine(phase, 1, l + 60))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 8 * sine(phase, 1, l)), s * (1 + 5 * sine(phase, 1, l + 70))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 4)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 3 * sine(phase, 1, 60), 0))
    idle.hold("root", "rotation", TURNED)
    idle.track("root", "position", lambda phase: (0, (RISE + 0.5 + 0.5 * sine(phase, 1, 30)) * UNIT, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats a second. The shield keeps the front stiff, the tail does the work.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.5, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 4 * sine(phase, 1, l)), s * (4 + 5 * sine(phase, 1, l + 80))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 + 2 * sine(phase, 1, l), s * 4, s * 3))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 3 * sine(phase, 1, l + 60)), s * 2 * sine(phase, 1, l)))
    swim.hold("dorsal_fin_1", "rotation", (-8, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 2 * sine(phase, 1, 90), 0))
    swim.hold("root", "rotation", TURNED).hold("root", "position", (0, RISE * UNIT, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins and barbels pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 12.0, 50), ("tail", 16.0, 100), ("caudal_fin", 18.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (8, sign * 22, sign * 4))
        dart.hold(f"barbel_{side}", "rotation", (0, sign * 26, 0))
    dart.hold("dorsal_fin_1", "rotation", (-30, 0, 0)).hold("dorsal_fin_1", "position", (0, -1.0 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    dart.hold("root", "rotation", TURNED).hold("root", "position", (0, RISE * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch. The spines stay locked open, as they do on a caught one.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 9.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (34 + 4 * max(0.0, curl(phase))), s * 6))
        flop.hold(f"pelvic_{side}", "rotation", (8, sign * 22, sign * 4))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * (32 + 4 * curl(phase)), 0))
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
