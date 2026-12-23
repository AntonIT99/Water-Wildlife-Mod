"""Bronze corydoras (Corydoras aeneus, now also Osteogaster aenea): model, texture and animations.

    python tools/species/bronze_corydoras.py            writes the three asset files
    python tools/species/bronze_corydoras.py --layout   writes a texture that shows the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the tips
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `y` the height above the entity's origin, and the tip of the snout
lies at SNOUT. Outline and fins are measured from two photographs of whole fish exactly from the side.

A short armoured catfish: the forehead climbs in one arch to the spine of the dorsal fin, the belly is flat, for
the fish rests on it. Two rows of tall narrow plates cover the flank and meet in a zigzag seam; they are
painted, as are gill cover and fin rays. The faces go to the arched, broad front, the eyes and the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "bronze_corydoras"
WIDTH, HEIGHT = 384, 160
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a fifth of a millimetre of fish
EYE_DENSITY = 4.5
SNOUT = 15.2            # height of the snout, which leaves room for the paired fins it props itself up with
MIDDLE = SNOUT + 2.5    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.8, -2.5, 2.8),
    (2.0, 4.6, -3.8, 4.7),
    (5.0, 7.7, -5.5, 6.1),
    (9.0, 10.5, -7.2, 7.4),
    (12.5, 12.6, -8.6, 8.3),
    (18.0, 15.9, -10.2, 9.3),
    (23.5, 18.2, -10.9, 9.8),
    (29.0, 19.8, -11.0, 9.8),
    (35.5, 20.9, -11.0, 9.3),
    (42.0, 17.9, -11.0, 8.3),
    (51.0, 14.0, -10.6, 6.6),
    (59.0, 11.9, -8.6, 4.9),
    (67.5, 9.4, -5.0, 3.1),
    (75.0, 8.1, -3.4, 1.9),
    (79.0, 8.4, -3.7, 0.0),
])
MOUTH_CORNER = 5.0
JOINTS = (51.0, 67.5, 75.0)       # body | rear | tail | caudal fin; the dorsal fin ends before the first
AXIS = SNOUT + 2.3                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Widest low down, with a level belly.
BODY_SHAPE = [(0.36, 0.045), (0.73, 0.190), (0.96, 0.430), (1.00, 0.700), (0.74, 0.955)]
REAR_SHAPE = [(0.40, 0.045), (0.76, 0.190), (0.97, 0.430), (1.00, 0.660), (0.70, 0.940)]
TAIL_SHAPE = [(0.80, 0.130), (0.80, 0.130), (1.00, 0.520), (1.00, 0.520), (0.76, 0.900)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.45, 0.55, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return SNOUT - 1.5 - np.asarray(d) * 2.0 / MOUTH_CORNER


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


CHEEK_AT = 18.0
EYE = dict(d=12.6, y=SNOUT + 6.5, radius=2.65)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.03), (0.80, 0.12), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT] * 5 + [17.0, 15.5], [(0.42, 0.030), (0.80, 0.125), (0.95, 0.42), (1.0, 0.68), (0.72, 0.94)])
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.030), (0.80, 0.12), (0.95, 0.4), (1.0, 0.66), (0.72, 0.92)])
    for ring in (corner, cheek):
        ring[3] = (ring[2] + ring[4]) / 2
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([23.0, 23.0, 22.6, 23.2, 23.0, 21.0, 19.0], [(0.38, 0.035), (0.76, 0.155), (0.98, 0.400), (1.04, 0.700), (0.74, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(79.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-0.4, -0.8, -0.8, -1.0, -1.0, -0.8, -0.4)
    return [
        snout(0.0, [(0.46, 0.08), (0.82, 0.30), (0.95, 0.65)]),
        snout(2.0, [(0.45, 0.05), (0.82, 0.22), (0.95, 0.60)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(35.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 8, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (250, 2), "dorsal": (250, 92), "eye": (340, 2), "jaw": (340, 36), "mouth": (340, 58), "gills": (350, 58), "barbel": (340, 70),
          "adipose": (320, 92), "anal": (2, 131), "pectoral": (66, 131), "pelvic": (130, 131)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (35.6, 47.6)
ANAL_BASE = (56.6, 64.0)
ADIPOSE_BASE = (62.8, 67.3)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A tall triangle behind a stout spine, with a rounded tip and an almost upright rear edge: one spine, seven rays."""
    tips = spread([(43.8, 30.6), (46.4, 32.6), (49.2, 32.4), (51.8, 30.2), (53.4, 26.8), (54.0, 23.0), (53.4, 18.8)], 8)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 8), tips)]


def adipose_rays():
    """A small sail behind a spine of its own."""
    tips = [(70.0, 14.8), (71.0, 12.2), (69.6, 9.3)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ADIPOSE_BASE, 3), tips)]


def anal_rays():
    tips = spread([(64.8, -13.4), (68.0, -14.0), (70.8, -12.6), (72.2, -10.0), (71.6, -7.2)], 7)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 7), tips)]


def caudal_rays():
    """Forked to a third of its length, with two equal, bluntly pointed lobes."""
    rays = []
    share = [0, 0.2, 0.45, 0.7, 0.88, 1.0]
    for t in np.linspace(-1, 1, 15):
        s = abs(t)
        far = np.interp(s, share, [90.6, 92.0, 95.0, 98.2, 100.0, 98.6])
        high = np.interp(s, share, [0, 2.6, 6.2, 9.8, 12.2, 13.2]) * np.sign(t)
        rays.append(((75.6, AXIS + 5.2 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge with the spine at +q."""
    tips = spread([(15.6, 1.6), (15.8, 0.0), (13.6, -2.6), (10.4, -4.6), (7.0, -5.0)], 7)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 7), tips)]


def pelvic_rays():
    tips = spread([(9.8, 3.0), (11.0, 1.6), (10.6, -0.8), (9.0, -2.8), (7.0, -3.6)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 4, 7], pad=0.4, embed=1.7),
        "adipose": Fin(adipose_rays(), [0, 2], pad=0.4, embed=1.0),
        "anal": Fin(anal_rays(), [0, 3, 6], **more),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6], **more),
        "pelvic": Fin(pelvic_rays(), [0, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish props itself up
# with them: the pectorals reach out and down to the ground, the pelvic fins lie flat on it.
PECTORAL_ORIGIN = np.array([8.9, SNOUT - 6.4, z(25.0)])
PECTORAL_ALONG = unit([0.62, -0.44, 0.65])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.80, -0.45]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([4.6, SNOUT - 10.0, z(39.6)])
PELVIC_ALONG = unit([0.60, -0.28, 0.75])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.45, -0.55]), PELVIC_ALONG))

# The two barbels at the right corner of the mouth, from the root to the tip: length, distance from the middle,
# height, and their width there.
BARBELS = [[(3.0, 5.0, -2.5, 1.15), (1.2, 6.2, -6.8, 0.95), (0.6, 6.5, -11.8, 0.50)],
           [(4.5, 5.7, -3.2, 1.10), (4.0, 7.2, -7.4, 0.90), (5.8, 8.0, -12.4, 0.50)]]


def add_barbel(mesh, index, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as in front."""
    points = np.array([(x, SNOUT + h, z(d)) for d, x, h, _ in BARBELS[index]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.62, 0.0, 0.78])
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
    # Palate, in three pieces because the lip is curved, and back of the mouth.
    body.add([tip[4], tip[4] * flip, tip[6]], patch("mouth")[:3], outward=(0, -1, 0), island="mouth")
    for a, b in ((tip, second), (second, hinge)):
        body.add([a[4], a[4] * flip, b[4] * flip, b[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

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
    chin = Loft([jaw_ring(1.0, 0.90, lift=0.32), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(3.0)), float(z(3.6))), island="jaw", attrs=attrs, mirrored=side < 0)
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.018)
    close_far_snout(model, loft, corner)
    for side in (1, -1):    # from afar one face is enough for a barbel, a little wider
        add_barbel(model.far["body"], 0, side, mirrored=True, stations=(0, 2), wide=1.5)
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
# The game halves the light on a flank that faces east or west, and brown in half light is mud: so the metallic
# green of the flank is painted much brighter and purer than it shall look.

# Lengths of the plates in texels, from the shoulder to the tail stalk: twenty in each row.
PLATES = np.concatenate([[8] * 6, [7] * 6, [6] * 9])
FIRST_PLATE = 29.0          # where the row above the seam begins, on the seam
SEAM = ([20.0, 30.0, 45.0, 60.0, 76.0], [4.2, 3.8, 3.0, 2.5, 2.4])      # height of the zigzag where the two rows meet


def around(d, ring, t):
    """Height over the seam, measured round the body in percent of the length."""
    at_seam, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = SNOUT + np.interp(points[:, 2] + 50, *SEAM)
        at_seam.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (np.interp(ring, index, at_seam) - t) * np.interp(ring, index, girth)


def plates(d, above):
    """The plate each texel belongs to: its number, its row (1 above the seam, 0 below) and the place 0..1 from its
    front to its rear edge. Both rows run backwards away from the seam, so that they form arrows that point to the
    head, and the rows are half a plate apart, so that they interlock."""
    upper = above > 0
    lean = np.where(upper, 3.4 * (1 - np.exp(-np.abs(above) / 6.0)), 2.6 * (1 - np.exp(-np.abs(above) / 6.0)))
    x = np.floor((d - lean - FIRST_PLATE) * DENSITY) + np.where(upper, 0, 3)
    edges = np.concatenate([[0], np.cumsum(PLATES)])
    place = np.interp(x + 0.5, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / PLATES[0], place)
    return np.floor(place), upper, place - np.floor(place)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    above = around(d, ring, t)
    number, upper, u = plates(d, above)
    chance = paintkit.cell_random(number, upper, 5)
    grain = paintkit.cell_random(np.floor(d * DENSITY), np.floor(above * DENSITY), 9)

    # The bright middle of the plates and their dark edges, from the belly over the seam (0) to the back: bronze
    # with an olive green sheen, no pure green.
    heights = [-22.0, -12.0, -8.0, -5.0, -2.0, 0.0, 4.0, 8.0, 11.5, 15.0, 20.0]
    bright = ramp(above, heights, [(255, 212, 186), (255, 188, 150), (252, 188, 144), (236, 190, 134), (212, 196, 122), (204, 204, 106), (184, 192, 96), (156, 154, 76), (126, 112, 64), (108, 88, 54), (102, 80, 50)])
    dark = ramp(above, heights, [(248, 198, 170), (236, 162, 124), (224, 152, 112), (188, 136, 96), (128, 118, 78), (94, 102, 68), (78, 90, 60), (76, 76, 50), (78, 68, 44), (80, 64, 41), (82, 64, 41)])
    # Towards the tail the green gives way to bronze.
    late = step(50, 74, d)
    bright = mix(bright, ramp(above, heights, [(255, 208, 180), (255, 186, 146), (252, 180, 134), (240, 178, 124), (222, 178, 114), (208, 178, 106), (184, 158, 90), (150, 126, 72), (124, 100, 58), (108, 84, 50), (102, 80, 50)]), 0.85 * late)
    dark = mix(dark, ramp(above, heights, [(246, 194, 164), (232, 158, 118), (218, 142, 102), (190, 126, 88), (154, 112, 74), (132, 104, 66), (110, 88, 54), (92, 72, 46), (84, 66, 43), (80, 62, 39), (78, 60, 39)]), 0.85 * late)
    # The dark patch on the side of the body behind the gill cover: blue-green to black, and still shining.
    patch = step(1.25, 0.30, np.hypot((d - 38.0 - 0.25 * above) / 12.0, (above - 2.6) / 9.2) + 0.30 * (noise(d * 0.5, above * 0.5, 17) - 0.5))
    bright = mix(bright, (108, 142, 104), 0.68 * patch)
    dark = mix(dark, (34, 50, 50), 0.88 * patch)

    bright *= (1 + 0.10 * (chance - 0.5) + 0.10 * (grain - 0.5))[..., None]
    shine = step(0.34, 0.62, u) * step(1.0, 0.78, u)
    edge = np.clip(1 - shine, 0, 1)
    # Below the seam the edges soon become fine lines.
    fine = step(-2.0, -7.0, above)
    edge = edge * (1 - fine) + fine * 0.65 * (u < 0.18)
    # No two plates are marked equally strongly, and all of them pale towards back, belly and tail.
    strength = (0.66 + 0.34 * chance) * (0.78 + 0.44 * (noise(d * 0.22, above * 0.30, 31) - 0.5))
    strength *= np.interp(above, [-16, -8, -1, 7, 12, 17], [0.45, 0.70, 1.0, 1.0, 0.62, 0.35]) * np.interp(d, [55, 75], [1.0, 0.50])
    armour = step(27.0, 30.5, d - 0.22 * above) * step(77.5, 74.0, d)
    plain = mix(bright, dark, 0.45)
    colour = mix(plain, mix(bright, dark, edge), np.clip(strength, 0, 1) * armour)
    # the bare bones of the nape before the first plates
    colour = mix(colour, ramp(above, [4.0, 9.0, 13.0], [(172, 148, 88), (118, 96, 58), (102, 82, 52)]), (1 - armour) * step(3, 8, above) * step(70, 60, d))
    # A broad metallic sheen lies over the plates above the seam, and single texels of them glitter.
    sheen = np.exp(-((above - 3.0) / 3.0) ** 2) * step(28, 33, d) * step(78, 62, d) * (0.5 + 0.5 * noise(d * 0.3, 2, 12))
    colour = mix(colour, (222, 222, 158), 0.24 * sheen * (0.35 + 0.65 * shine))
    colour = mix(colour, (240, 236, 170), 0.34 * (grain > 0.87) * shine * step(-6, -2, above) * step(12, 7, above) * (1 - 0.6 * late) * (1 - 0.3 * patch))
    # the seam itself: a fine dark zigzag
    colour = mix(colour, (44, 62, 48), 0.22 * (np.abs(above) < 0.34) * step(28, 31, d) * step(76, 70, d) * (1 - late))

    # The bare shoulder plate behind the gill cover, golden green, over the root of the pectoral fin.
    low, high = -6.2, 4.6
    front, back = np.interp(h, [low, high], [22.0, 22.0]), np.interp(h, [low, 0.0, high], [31.6, 30.4, 27.2])
    plate = step(low - 1.4, low + 2.4, h) * step(high + 1.6, high - 1.6, h) * step(back + 1.0, back - 1.2, d) * (d > front) * (k < 5.0)
    gold = ramp(h, [low, -1.0, high], [(246, 196, 130), (222, 212, 116), (178, 178, 96)]) * (1 + 0.22 * (grain - 0.5))[..., None]
    gold = mix(gold, (246, 244, 178), 0.42 * (grain > 0.84))
    colour = mix(colour, gold, 0.78 * plate)
    rim = plate * step(1.2, 0.2, np.abs(d - back + 0.2))
    colour = mix(colour, (120, 92, 52), 0.35 * rim * (h > -5.0))

    # The rusty patch on the nape, before the dorsal fin.
    nape = nape_patch(d, above)
    colour = mix(colour, mix(np.zeros_like(colour) + (156, 96, 54), (206, 136, 80), step(13, 6, above)), 0.66 * nape)
    # Form, painted softly and alike on both sides.
    colour *= (1 - 0.30 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 5.2))[..., None]
    colour *= (1 - 0.18 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    root = np.hypot((d - 25.4) / 2.0, (h + 6.6) / 1.7)
    colour = mix(colour, (240, 160, 82), 0.75 * step(1.1, 0.6, root))
    # the reddish end of the tail stalk
    colour = mix(colour, (214, 132, 84), 0.60 * step(68.0, 76.5, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, h, k, ring, t, grain, above), colour)


def nape_patch(d, above):
    """A slanting bar from the ridge of the back down to the upper edge of the gill opening."""
    centre = np.interp(above, [5.0, 16.0], [24.6, 30.0])
    return step(1.35, 0.05, np.abs(d - centre) / 4.6 + 0.30 * (noise(d * 0.6, above * 0.6, 23) - 0.5)) * step(3.0, 8.0, above) * step(20.0, 13.0, above)


def paint_head(d, h, k, ring, t, grain, above):
    """Smooth bony skin: a dark bronze crown, a pinkish cream cheek and throat, and metallic green spots."""
    head = ramp(k + 0.25 * (noise(d * 0.6, t * 12, 3) - 0.5), [0.0, 1.0, 2.0, 2.6, 3.2, 4.0, 5.0, 6.0],
                [(96, 76, 48), (100, 80, 50), (122, 98, 58), (172, 134, 78), (222, 170, 108), (250, 192, 146), (255, 204, 172), (255, 214, 190)])
    head = head * (1 + 0.10 * (grain - 0.5))[..., None]
    sides = step(0.90, 0.80, t)     # on the level throat a height says nothing about the place
    # dark smudges on snout and crown
    head = mix(head, (62, 50, 34), 0.30 * step(0.45, 0.80, noise(d * 0.5 + 4, t * 13, 8)) * step(3.2, 2.2, k))
    head = mix(head, (156, 96, 54), 0.62 * nape_patch(d, above))

    # One soft metallic sheen: strong on the gill cover, running out over the cheek below the eye.
    def glow(at, height, long, tall):
        return np.exp(-1.2 * (np.hypot((d - at) / long, (h - height) / tall) + 0.35 * (noise(d * 0.7, h * 0.7, 27) - 0.5)) ** 2) * sides
    metal = mix(np.zeros_like(head) + (206, 212, 112), (248, 246, 176), 0.60 * (grain > 0.76))
    # the edge of the cheek before the gill cover
    crease, _ = polyline_distance(d, h, [(16.6, 5.2), (17.0, 2.0), (16.0, -2.0), (13.0, -5.2)])
    head = mix(head, (124, 82, 54), 0.40 * sides * step(0.60, 0.10, crease))
    head = mix(head, metal, np.clip(np.maximum(0.92 * glow(19.2, 0.2, 3.4, 4.6), 0.36 * glow(10.5, 0.4, 5.0, 2.2)), 0, 1))
    head = mix(head, (222, 128, 92), 0.30 * glow(21.0, 5.0, 1.8, 2.0))          # reddish skin over the gills
    # the free edge of the gill cover: orange skin before a dark line
    head = mix(head, (244, 170, 88), 0.50 * step(GILL_RING - 0.32, GILL_RING - 0.12, ring) * (k > 2.0) * (k < 5.0))
    head = mix(head, (116, 72, 44), 0.70 * (ring > GILL_RING - 0.07) * (k > 2.0) * (k < 5.0))
    # a nostril with its pale rim, and the lips around the small mouth below the snout
    head = mix(head, (196, 158, 100), 0.7 * (np.hypot((d - 7.0) / 0.95, (h - 6.2) / 0.80) < 1))
    head = mix(head, (40, 30, 24), 0.85 * (np.hypot((d - 6.9) / 0.50, (h - 6.2) / 0.42) < 1))
    line = h - (mouth(d) - SNOUT)
    head = mix(head, (226, 164, 122), 0.75 * (d < 5.2) * (line > -0.1) * (line < 1.2))
    return mix(head, (108, 62, 46), 0.75 * (d < 5.2) * (np.abs(line) < 0.26))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(236, 176, 138), (246, 196, 158), (255, 206, 174), (255, 214, 190)])
    colour = mix(colour, (164, 112, 86), 0.85 * step(2.4, 1.6, d))      # the front of the lip looks into the light
    return mix(colour, (108, 62, 46), 0.55 * (k < 0.16) * (d > 1.4))


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(226, 166, 104), (214, 156, 98), (168, 120, 78)])


def paint_eye(attrs):
    """A dark iris that looks almost black, and in it a fine golden ring around the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.7], [(92, 82, 52), (50, 48, 38), (30, 30, 28)])
    socket = ramp(height, [-0.9, -0.1, 0.6], [(226, 200, 116), (172, 138, 78), (112, 90, 54)])
    colour = np.where((radius < 0.94)[..., None], iris, socket)
    colour = np.where((radius < 0.60)[..., None], ramp(height, [-0.6, 0.6], [(255, 236, 150), (240, 204, 104)]), colour)
    colour = np.where((radius < 0.43)[..., None], (10, 11, 15), colour)
    return np.where((np.maximum(np.abs(a + 0.95), np.abs(b - 1.15)) < 0.26)[..., None], (246, 250, 252), colour)


# The fins are clear with an amber tone, without spots; in a cut-out texture they take the amber.
def membrane(m, seed, base=(236, 156, 78), clear=(255, 202, 122), ray=(196, 122, 58), strength=0.66):
    colour = ramp(m.along, [0.0, 0.35, 1.0], [base, clear, mix(np.array(clear, float), (255, 222, 156), 0.5)])
    colour = colour * (1 + 0.06 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, ray, strength * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.04))
    twig = np.abs(m.across - 0.5) * m.gap       # of the split rays, between the others towards the edge
    return mix(colour, ray, 0.36 * strength * (twig < 0.22) * (m.gap > 1.5) * (m.along > 0.50))


SPINE = (150, 88, 42)


def spined(colour, m, width):
    return mix(colour, SPINE, 0.85 * (m.cell == 0) * (m.across * m.gap < width))


def paint_caudal(m):
    outer = np.abs(m.position * 2 - 1)
    return mix(membrane(m, 13), SPINE, 0.45 * step(0.90, 0.99, outer))


def paint_paired(m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    return spined(membrane(m, seed, base=(206, 128, 52), clear=(204, 142, 70), ray=(152, 92, 42)), m, 0.75)


FIN_PAINTERS = {"dorsal": lambda m: spined(membrane(m, 7), m, 0.80), "adipose": lambda m: spined(membrane(m, 9, strength=0.0), m, 0.60),
                "anal": lambda m: spined(membrane(m, 11), m, 0.30), "caudal": paint_caudal,
                "pectoral": lambda m: paint_paired(m, 17), "pelvic": lambda m: paint_paired(m, 19)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (186, 104, 86)), ("gills", (112, 58, 44))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(place)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Resting on the ground, or hanging just above it: almost still, the pectoral fins fan slowly, the gills breathe.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.3, 0), ("rear", 1.2, 45), ("tail", 2.2, 95), ("caudal_fin", 3.6, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 6 * sine(phase, 2, l), s * (4 + 4 * sine(phase, 2, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (2 + 2 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, sine(phase, 4)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.004 + 0.004 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats a second. The armour keeps the front stiff, the tail does the work.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.0, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 4 * sine(phase, 1, l)), s * (12 + 4 * sine(phase, 1, l + 80))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 2 * sine(phase, 1, l), 0, s * 6))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 50), ("tail", 16.0, 100), ("caudal_fin", 18.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 46, sign * 18))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 26, sign * 8))
    dart.hold("dorsal_fin_1", "rotation", (-30, 0, 0)).hold("dorsal_fin_1", "position", (0, -1.2 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch. The spines stay locked open, as they do on a caught one.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 10.4 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (30 + 4 * max(0.0, curl(phase))), s * 16))
        flop.hold(f"pelvic_{side}", "rotation", (10, sign * 20, sign * 6))
    clips["flop"] = flop

    # Taking a gulp of air at the surface, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (32, 0, 0))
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
