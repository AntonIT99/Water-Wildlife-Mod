"""Clown loach (Chromobotia macracanthus): model, texture and animations.

    python tools/species/clown_loach.py            writes the three asset files
    python tools/species/clown_loach.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the tips of the
tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance behind
the tip of the snout, heights are measured from that tip, which lies SNOUT above the entity's origin. Outline, fins
and bands are measured from a photograph of a living fish exactly from the side, widths from one from above.

A loach that rests on its fins: the back rises to the front of the dorsal fin and falls from there to the tail, the belly
is nearly level. Its skin is smooth, so the three black bands and the depth of the orange carry the picture. They are
painted by their place on the fish, which is why they run on without a break over the joints and into the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "clown_loach"
WIDTH, HEIGHT = 448, 256
LENGTH = 3.2
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 4.0           # texels per percent, so a texel is half a millimetre of fish
EYE_DENSITY = 6.0
SNOUT = 15.8            # height of the snout: the anal fin just clears the ground, the belly lies at 5.5
MIDDLE = SNOUT + 2.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -1.5, 2.1),
    (1.6, 3.2, -2.4, 3.0),
    (3.6, 5.2, -3.0, 3.9),
    (6.0, 7.4, -3.5, 4.7),
    (10.0, 10.1, -4.3, 5.7),
    (14.0, 12.2, -5.1, 6.4),
    (18.5, 14.1, -6.3, 7.0),
    (23.0, 15.4, -7.8, 7.5),
    (29.0, 16.6, -9.4, 7.8),
    (35.0, 17.1, -10.1, 7.8),
    (41.5, 17.0, -10.4, 7.4),
    (49.0, 13.6, -10.3, 6.4),
    (56.0, 11.7, -9.8, 5.1),
    (62.0, 10.2, -8.5, 3.9),
    (67.0, 8.5, -7.3, 2.9),
    (71.0, 7.4, -6.6, 2.2),
    (75.0, 7.2, -6.3, 1.5),
    (79.5, 7.6, -6.5, 0.0),
])
MOUTH_CORNER = 3.6
JOINTS = (56.0, 67.0, 75.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 0.5                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Flat sides, a broad level belly.
BODY_SHAPE = [(0.42, 0.040), (0.78, 0.160), (0.97, 0.370), (1.00, 0.620), (0.72, 0.900)]
REAR_SHAPE = [(0.42, 0.045), (0.78, 0.170), (0.98, 0.370), (0.98, 0.620), (0.68, 0.895)]
TAIL_SHAPE = [(0.46, 0.055), (0.80, 0.180), (1.00, 0.390), (0.98, 0.620), (0.66, 0.880)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.42, 0.45, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return SNOUT - 0.35 - np.asarray(d) * 0.46


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.68 * w, b + 0.20 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.5):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 18.0
EYE = dict(d=12.9, y=SNOUT + 3.5, radius=2.0)
EYE_RIM = 1.18      # the dome's foot, the fold of skin around the eye, reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.035), (0.78, 0.17), (0.94, 0.50), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT] * 5 + [17.0, 15.0], [(0.42, 0.035), (0.77, 0.150), (0.94, 0.40), (1.0, 0.70), (0.70, 0.93)])
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section([10.5] * 5 + [10.2, 9.5], [(0.42, 0.035), (0.77, 0.15), (0.94, 0.4), (1.0, 0.70), (0.70, 0.93)])
    for ring in (corner, cheek):
        ring[3] = (ring[2] + ring[4]) / 2
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (10.5 - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([21.4, 21.4, 21.6, 22.4, 22.6, 21.0, 18.5], [(0.42, 0.036), (0.77, 0.155), (0.98, 0.380), (1.03, 0.640), (0.72, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    end = section(79.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, 0.0, -0.9, -1.6, -1.4, 0.0, 0.6)
    return [
        snout(0.0, [(0.46, 0.10), (0.84, 0.36), (0.98, 0.70)]),
        snout(1.6, [(0.44, 0.06), (0.80, 0.26), (0.97, 0.62)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(27.5, BODY_SHAPE),
        section(34.0, BODY_SHAPE),
        section(41.0, BODY_SHAPE),
        section(49.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 12, 13

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (326, 2), "eye": (326, 128), "jaw": (362, 128), "mouth": (390, 128), "gills": (400, 128), "barbel": (362, 149),
          "dorsal": (2, 168), "anal": (97, 168), "pectoral": (152, 168), "pelvic": (236, 168)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (41.6, 60.0)
ANAL_BASE = (56.8, 65.4)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A short triangle that leans back, its point a little rounded and its rear edge almost upright."""
    tips = spread([(47.4, 20.6), (52.4, 23.4), (56.6, 24.8), (60.0, 24.0), (61.4, 20.6), (61.8, 17.0), (61.8, 13.2)], 11)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 11), tips)]


def anal_rays():
    tips = spread([(61.2, -14.0), (64.0, -15.8), (66.2, -15.3), (67.2, -13.2), (67.6, -10.0)], 8)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 8), tips)]


def caudal_rays():
    """Deeply forked, with two long pointed lobes, the upper one a little longer."""
    rays = []
    share = [0, 0.12, 0.30, 0.50, 0.70, 0.89, 1.0]
    for t in np.linspace(-1, 1, 19):
        s = abs(t)
        far = np.interp(s, share, [83.2, 85.4, 89.4, 93.6, 97.2, 99.8, 91.6]) - (1.6 if t < 0 else 0) * step(0.3, 0.9, s)
        high = np.interp(s, share, [0, 1.1, 3.4, 6.8, 10.5, 14.2, 13.2]) * np.sign(t) * (1 if t > 0 else 0.95)
        rays.append(((75.4, AXIS + 6.4 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(12.6, 3.4), (14.8, 2.4), (15.2, 0.4), (13.6, -2.8), (10.6, -5.0), (6.4, -5.4)], 9)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.7, -1.7, 9), tips)]


def pelvic_rays():
    tips = spread([(9.0, 2.6), (10.8, 1.6), (10.8, -0.4), (9.2, -2.8), (6.4, -3.8)], 7)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 7), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.3, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 5, 7, 10], pad=0.3, embed=1.8),
        "anal": Fin(anal_rays(), [0, 2, 4, 7], **more),
        "caudal": Fin(caudal_rays(), [0, 1, 5, 9, 13, 17, 18], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The loach stands on them:
# both reach out to the sides and down to the ground.
PECTORAL_ORIGIN = np.array([5.6, SNOUT - 6.4, z(22.6)])
PECTORAL_ALONG = unit([0.62, -0.42, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.66, -0.62]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.4, SNOUT - 9.7, z(43.6)])
PELVIC_ALONG = unit([0.52, -0.36, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, 0.66, -0.62]), PELVIC_ALONG))

# The barbels at the right side of the mouth, from the root to the tip: length, distance from the middle, height, and
# their width there. The two pairs at the tip of the snout are one sheet each, the pair at the corner hangs lower.
BARBELS = [[(0.6, 0.8, 0.0, 0.62), (-0.9, 1.3, -1.0, 0.50), (-1.5, 1.7, -2.6, 0.28)],
           [(1.3, 2.0, -0.6, 0.62), (0.1, 2.9, -1.9, 0.50), (-0.1, 3.4, -3.6, 0.28)],
           [(3.2, 3.4, -1.7, 0.66), (3.0, 4.2, -3.3, 0.52), (3.7, 4.6, -5.2, 0.28)]]


def add_barbel(mesh, index, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as in front."""
    points = np.array([(x, SNOUT + h, z(d)) for d, x, h, _ in BARBELS[index]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.66, 0.0, 0.75])
    left, row, rows = LAYOUT["barbel"][0] + 1, LAYOUT["barbel"][1] + 2 + 6 * index, []
    for i in stations:
        half = BARBELS[index][i][3] / 2 * wide
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, row + 1.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, e) in zip(rows, rows[1:]):
        quad = [a, c, e, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, -0.5), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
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
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, second, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate, in two pieces because the lip is curved, and back of the mouth.
    for a, b in ((tip, second), (second, hinge)):
        body.add([a[4], a[4] * flip, b[4] * flip, b[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.6 if index == FIRST_REAR else 1.8)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (6, 0), flat[k], flat[k + 1], flat[k + 1] - (6, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.7, 0.88), jaw_ring(MOUTH_CORNER + 0.2, 1.015)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(2.4)), float(z(2.8))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)
    for side in (1, -1):
        for index in range(len(BARBELS)):
            add_barbel(body, index, side, mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.013)
    close_far_snout(model, loft, corner)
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

    foot, dome = circle(EYE_RIM, -0.30), circle(0.80, 0.62)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Burnt orange above, glowing orange to golden yellow on the flank, pale gold below. The flank is painted brighter
# than it looks, because one that faces east or west shows only half of its brightness in the game.
ORANGE = ([0.00, 0.08, 0.18, 0.32, 0.48, 0.64, 0.78, 0.90, 1.00],
          [(196, 88, 26), (214, 100, 28), (238, 126, 34), (252, 142, 40), (255, 156, 48), (255, 168, 60), (255, 173, 72), (253, 188, 106), (246, 204, 142)])
# A blue-black that keeps some light on the upper flank, or the bands would look like holes.
BLACK = ([0.00, 0.12, 0.28, 0.50, 0.75, 1.00], [(30, 30, 42), (38, 39, 56), (52, 54, 78), (42, 43, 62), (32, 32, 46), (28, 27, 36)])

# The edges of the three bands: height above the snout against the length, front and rear.
BANDS = [([(17.0, 11.6), (10.5, 11.2), (6.0, 10.6), (2.0, 9.7), (-1.5, 9.2), (-3.4, 10.2), (-4.6, 11.8)],
          [(17.0, 20.6), (14.4, 20.0), (9.5, 18.6), (5.5, 17.2), (2.0, 15.4), (-2.0, 14.4), (-4.0, 13.2), (-4.9, 12.2)]),
         ([(17.0, 23.2), (15.6, 23.8), (12.5, 25.6), (9.0, 27.0), (4.5, 28.5), (0.0, 29.3), (-5.0, 29.6), (-11.0, 30.2)],
          [(17.2, 40.8), (13.0, 41.5), (6.0, 42.3), (1.0, 42.0), (-3.0, 41.0), (-6.5, 39.4), (-9.0, 37.4), (-10.6, 35.2)]),
         ([(24.6, 45.0), (18.0, 45.4), (16.0, 46.2), (14.0, 48.6), (12.0, 51.4), (9.0, 53.0), (5.0, 54.7), (0.0, 56.2), (-5.0, 57.2), (-10.0, 58.6), (-13.0, 60.2), (-16.0, 61.4)],
          [(9.0, 69.4), (7.4, 70.2), (3.0, 70.8), (0.0, 70.6), (-3.0, 69.9), (-5.0, 69.0), (-7.0, 67.8)])]
LATERAL_LINE = ([22.0, 30.0, 45.0, 60.0, 76.0], [1.6, 1.0, 0.2, -0.1, 0.4])


def band_depth(d, h):
    """How deep a place lies inside the nearest black band, in percent of the length; negative outside."""
    depth = np.full(np.shape(d), -99.0)
    for front, rear in BANDS:
        edges = [np.interp(h, *np.array(sorted(edge)).T) for edge in (front, rear)]
        depth = np.maximum(depth, np.minimum(d - edges[0], edges[1] - d))
    return depth


def form(t):
    """Roundness painted softly and the same on both sides, because the game lights each facet flat."""
    return np.interp(t, [0.0, 0.05, 0.14, 0.28, 0.44, 0.62, 0.78, 0.90, 1.0], [0.88, 0.94, 1.01, 1.05, 1.03, 1.00, 0.97, 0.95, 0.96])


def paint_skin(attrs):
    d, h, k, ring, t = attrs[..., 2] + 50, attrs[..., 1] - SNOUT, attrs[..., 3], attrs[..., 4], attrs[..., 5]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs, ys, 5)

    orange = ramp(t + 0.05 * (noise(d * 0.20, t * 4, 21) - 0.5), *ORANGE)
    # Deeper orange lies in broad soft clouds on the upper flank, and a golden glow in the middle of each field.
    orange = mix(orange, (232, 116, 30), 0.34 * step(0.62, 0.30, t) * step(0.42, 0.85, noise(d * 0.14 + 3, t * 3.6, 9)))
    orange = mix(orange, (255, 196, 86), 0.34 * step(0.30, 0.55, t) * step(0.95, 0.70, t) * step(0.45, 0.90, noise(d * 0.17 + 9, t * 4.2, 12)))
    # Tail stalk: from gold into the red of the fin.
    orange = mix(orange, (244, 124, 48), 0.90 * step(71.5, 77.5, d))
    # The tiny scales lie hidden in the skin; they only make it glitter.
    orange = orange * (1 + 0.055 * (grain - 0.5) + 0.05 * (grain > 0.86) * step(0.1, 0.3, t))[..., None]
    head = paint_head(orange, d, h, k, ring, t)
    colour = np.where((ring <= GILL_RING)[..., None], head, orange)

    depth = band_depth(d, h)
    # The orange is lightest just beside a band, as on the grown fish.
    colour = mix(colour, (255, 206, 122), 0.36 * step(-1.0, -0.35, depth) * step(0.06, 0.20, t) * (depth < 0))
    black = ramp(t + 0.04 * (noise(d * 0.25, t * 5, 31) - 0.5), *BLACK)
    black = mix(black, (66, 70, 100), 0.34 * step(0.12, 0.30, t) * step(0.75, 0.50, t) * step(0.45, 0.90, noise(d * 0.18 + 4, t * 4, 17)))
    black = black * (1 + 0.10 * (grain - 0.5))[..., None]
    colour = np.where((depth >= 0)[..., None], black, colour)

    colour = colour * form(t)[..., None]
    # Lateral line: a fine row of pores.
    thin = np.abs(h - np.interp(d, *LATERAL_LINE)) * DENSITY < 0.55
    colour = colour * (1 - np.where(depth >= 0, 0.24, 0.13) * thin * (d > 24.5) * (d < 75) * (xs % 3 != 0))[..., None]
    # Shadow behind the gill cover, and where the dorsal fin stands.
    colour = colour * (1 - 0.20 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.2) * (k < 5.6))[..., None]
    # The red root of the pectoral fin.
    root = np.hypot((d - 23.6) / 1.9, (h + 6.2) / 1.7)
    return mix(colour, (236, 104, 46), 0.45 * step(1.15, 0.5, root) * (ring > GILL_RING))


def paint_head(colour, d, h, k, ring, t):
    """A dusky ridge along the snout, rosy lips and cheeks, a softly swollen gill cover."""
    sides = step(0.96, 0.88, t)      # on the level throat a height says nothing about the place
    colour = mix(colour, (222, 104, 42), 0.45 * step(11.0, 2.0, d) * (k < 4.4))
    colour = mix(colour, (112, 56, 44), 0.62 * step(1.55, 0.5, k) * step(12.5, 9.0, d))
    colour = mix(colour, (246, 178, 112), 0.55 * step(9.4, 5.0, d) * step(0.55, 0.80, t))
    # Cheek and gill cover: relief from soft light and shade along the edge of the preopercle.
    crease, _ = polyline_distance(d, h, [(17.6, 5.0), (18.4, 2.0), (18.0, -1.2), (16.2, -3.6)])
    colour = colour * (1 - 0.09 * sides * step(1.1, 0.1, crease))[..., None]
    bulge = np.hypot((d - 20.2) / 2.0, (h + 0.6) / 4.6)
    colour = mix(colour, (255, 206, 112), 0.42 * sides * step(1.0, 0.2, bulge))
    colour = mix(colour, (186, 90, 42), 0.55 * (ring > GILL_RING - 0.13) * (k > 2.3) * (k < 5.6))
    # The fold before the eye that hides the spine this fish is named macracanthus for, and the nostril.
    fold, _ = polyline_distance(d, h, [(6.8, 0.9), (8.0, 1.6), (9.6, 1.5)])
    colour = mix(colour, (178, 84, 36), 0.45 * (fold < 0.15))
    nostril = np.hypot(d - 6.0, h - 4.2)
    colour = mix(colour, (250, 176, 120), 0.45 * (nostril < 0.75))
    colour = mix(colour, (70, 32, 28), 0.75 * (nostril < 0.32))
    # Thick pale lip above the mouth.
    above = h + SNOUT - mouth(d)
    lip = (d < 4.2) & (above < 1.0) & (above > -0.3)
    colour = mix(colour, (252, 190, 158), 0.85 * lip)
    colour = mix(colour, (164, 74, 52), 0.55 * (d < 4.4) * (above >= 1.0) * (above < 1.35))
    return mix(colour, (112, 44, 38), 0.75 * (d < 3.7) * (above > -0.6) * (above < 0.2))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(250, 184, 152), (248, 184, 138), (248, 188, 126), (246, 200, 138)])
    return mix(colour, (120, 48, 40), 0.55 * (k < 0.14) * (d > 1.2))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.35, 1.0], [(244, 170, 138), (240, 172, 152), (222, 150, 142)])


def paint_eye(attrs):
    """A dark eye: slate iris with a paler outer ring, and a fine golden ring around the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.8], [(74, 80, 108), (54, 58, 84), (36, 38, 56)])
    colour = np.where((radius > 0.84)[..., None], ramp(height, [-0.9, 0.0, 0.9], [(142, 154, 190), (112, 122, 160), (70, 76, 106)]), iris)
    colour = np.where((radius > 1.0)[..., None], (30, 29, 40), colour)
    colour = np.where((radius < 0.58)[..., None], ramp(height, [-0.5, 0.5], [(236, 206, 128), (206, 170, 92)]), colour)
    colour = np.where((radius < 0.45)[..., None], (9, 9, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.72)) < 0.20)[..., None], (240, 244, 252), colour)


def rays(colour, m, dark, light, strength=0.5):
    """What all fins share: darker rays, split in two towards the edge, with lighter membrane between them."""
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, light, 0.28 * step(0.20, 0.55, near) * step(0.1, 0.5, m.along))
    colour = mix(colour, dark, strength * (near < 0.17) * (m.gap > 0.7))
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, dark, 0.7 * strength * (twig < 0.15) * (m.gap > 1.0) * (m.along > 0.40))


NIGHT = np.array((38, 36, 50), float)


def paint_dorsal(m):
    """The third band runs up into it; only the front of the base and the margin are orange."""
    orange = rays(ramp(m.along, [0.0, 0.6, 1.0], [(228, 112, 36), (214, 98, 38), (176, 82, 44)]), m, (150, 62, 30), (246, 146, 62))
    black = rays(ramp(m.along, [0.0, 0.5, 1.0], [(40, 40, 56), (46, 44, 60), (58, 50, 58)]), m, (22, 21, 30), (70, 66, 84), 0.6)
    band = m.p >= np.interp(m.q - SNOUT, *np.array(sorted(BANDS[2][0])).T)
    colour = np.where(band[..., None], black, orange)
    # the outer ends of the rays let the light through
    margin = step(0.80, 0.97, m.along + 0.10 * (paintkit.cell_random(m.cell, 0, 3) - 0.5))
    colour = mix(colour, (196, 110, 58), 0.75 * margin)
    colour = mix(colour, (170, 84, 44), 0.70 * step(0.17, 0.06, m.position))
    return mix(colour, (120, 58, 38), 0.55 * (m.cell == 0) * (m.across * m.gap < 0.35))


def paint_anal(m):
    orange = rays(ramp(m.along, [0.0, 0.6, 1.0], [(248, 190, 122), (246, 160, 92), (236, 128, 70)]), m, (204, 96, 52), (255, 214, 160))
    black = rays(ramp(m.along, [0.0, 0.6, 1.0], [(36, 34, 46), (42, 38, 50), (62, 44, 48)]), m, (22, 20, 28), (68, 60, 74), 0.6)
    colour = np.where((m.position > 0.20)[..., None], black, orange)      # where the band ends on the belly
    return mix(colour, (206, 88, 48), 0.70 * step(0.84, 0.98, m.along))


def paint_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(248, 134, 50), (244, 112, 42), (226, 78, 32), (190, 56, 30)])
    colour = mix(colour, (252, 166, 62), 0.40 * step(0.75, 0.30, outer) * step(0.15, 0.40, m.along))
    colour = rays(colour, m, (166, 50, 26), (255, 158, 70), 0.38)
    return mix(colour, (104, 44, 40), 0.60 * step(0.86, 0.98, outer))


def paint_paired(m, seed):
    """Red-orange with a smoky middle. They face upwards and get more light than the flank, so they are painted darker."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(226, 96, 42), (218, 74, 34), (206, 62, 32), (188, 62, 40)])
    colour = rays(colour, m, (136, 40, 28), (240, 116, 56), 0.42)
    smoke = step(0.30, 0.52, m.position) * step(0.10, 0.30, m.along) * step(0.98, 0.74, m.along)
    colour = mix(colour, NIGHT + 14, (0.62 if seed else 0.46) * smoke * (0.75 + 0.5 * (noise(m.position * 7, m.along * 3, 17 + seed) - 0.5)))
    return mix(colour, (246, 150, 92), 0.55 * (m.cell == 0) * (m.across * m.gap < 0.45))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": lambda m: paint_paired(m, 0), "pelvic": lambda m: paint_paired(m, 1)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (190, 92, 78)), ("gills", (150, 72, 36))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q = attrs[..., 0], attrs[..., 1]
        colour[mask], alpha[mask] = painter(place)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Searching the ground: nearly still, the snout low so that the barbels feel over it, the paired fins propped out.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.4, 45), ("tail", 2.4, 95), ("caudal_fin", 3.6, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 7 * sine(phase, 3, l), s * (3 + 5 * sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 3 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (8.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("root", lambda phase: (6.5 + 1.0 * sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats a second, the whole hind half swings.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 7.0, 50), ("tail", 9.5, 100), ("caudal_fin", 12.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 5 * sine(phase, 1, l)), s * (10 + 4 * sine(phase, 1, l + 80))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (5 + 2 * sine(phase, 1, l), s * 6, s * 6))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 50), ("tail", 15.0, 100), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, sign * 16))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 24, sign * 8))
    dart.hold("dorsal_fin_1", "rotation", (-14, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (10, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground
    # and slap back, then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.1, 44)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.9 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (40 + 4 * max(0.0, curl(phase))), s * 16))
        flop.hold(f"pelvic_{side}", "rotation", (10, sign * 30, sign * 8))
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


def check_far(model):
    """The far version must have fewer than half of the faces it replaces."""
    far, replaced = sum(len(mesh.faces) for mesh in model.far.values()), sum(len(model.mesh(name).faces) for name in model.far)
    print(f"{len(model.faces())} faces, {model.far_faces()} from afar; {far} faces replace {replaced}")
    assert far * 2 < replaced, "the far version is not simple enough"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
    check_far(fish)
