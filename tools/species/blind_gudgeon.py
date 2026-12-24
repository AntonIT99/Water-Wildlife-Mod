"""Blind gudgeon (Milyeringa veritas) of the flooded caves of Cape Range: model, texture and animations.

    python tools/species/blind_gudgeon.py            writes the three asset files
    python tools/species/blind_gudgeon.py --layout   writes a texture that shows the layout instead

A fish of 5 cm total length at real size: 16 units to the block, so 0.8 units from the snout to the tip of the
tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance behind the
tip of the snout, `h` the height above the lowest point of the belly. The outline from the side and the breadth from above
are measured from photographs of living fish: greatest depth 17 %, head 20 % broad, tail stalk 9 % deep, first dorsal fin
from 36 to 46 %, second from 52 to 64 %, anal fin below it.

It has neither eyes nor pigment. The back is bluish white, the flank clear enough to show the flesh, and the gills shine
through their cover as a red patch. Unlike in true gobies the pelvic fins are separate, without a sucker.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "blind_gudgeon"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.8
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.6           # texels per percent, so a texel is a fifth of a millimetre of fish
BELLY = 3.8             # height of the belly above the ground: the anal and pelvic fins just reach the ground
MIDDLE = BELLY + 7.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk: back, belly, half width. The snout is a flat bill, behind which the nape rises.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 9.7, 7.0, 4.10),
    (1.0, 10.6, 6.1, 4.70),
    (3.5, 11.9, 4.5, 6.00),
    (8.0, 12.2, 2.4, 7.50),
    (15.0, 13.8, 0.7, 9.10),
    (22.5, 15.7, 0.2, 9.95),
    (29.5, 16.6, 0.0, 9.35),
    (33.0, 16.8, 0.0, 8.40),
    (38.0, 16.5, 0.0, 7.30),
    (48.0, 14.8, 0.2, 5.90),
    (58.0, 12.5, 1.0, 4.70),
    (68.0, 11.0, 1.6, 3.40),
    (79.0, 10.6, 1.9, 1.90),
    (83.0, 10.5, 1.9, 0.0),
])
MOUTH_CORNER = 8.0
JOINTS = (48.0, 68.0, 79.0)       # body | rear | tail | caudal fin; second dorsal and anal fin stand on the rear
AXIS = BELLY + 6.2                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
# The widest point lies low, as on a flat-headed bottom fish, so the flank leans back and catches light.
HEAD_SHAPE = [(0.46, 0.030), (0.79, 0.135), (0.93, 0.340), (1.00, 0.680), (0.70, 0.930)]    # flat above and below
BODY_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.350), (1.00, 0.690), (0.64, 0.930)]
TAIL_SHAPE = [(0.74, 0.130), (0.74, 0.130), (1.00, 0.520), (1.00, 0.520), (0.72, 0.890)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point, where the line of the mouth runs out: the texture is anchored there
STEP = (0.0, 0.0, 0.30, 0.80, 0.80, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return BELLY + OUTLINE("top", d)


def bot(d):
    return BELLY + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: oblique, falling from the tip of the snout to its corner."""
    return BELLY + 8.0 - np.asarray(d) * 2.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.16 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the mouth is a horseshoe when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.5, MOUTH_CORNER], [2.3, 1.5, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


LIPS = (0.0, 3.5)       # the front of the upper lip, and a second ring that rounds the snout


def rings():
    front = []
    for d in LIPS:
        w, m, t = half_width(d), mouth(d), top(d)
        front.append(rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in ((0.46, 0.05), (0.80, 0.22), (0.97, 0.60))),
                              (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d))
    front[0][:4, 2] += (1.0, 0.9, 0.6, 0.2)     # the snout slopes, so that light falls on the upper lip
    corner = section(MOUTH_CORNER, HEAD_SHAPE)
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = section([27.0, 27.6, 29.6, 32.0, 32.4, 29.8, 26.0], [(0.45, 0.035), (0.78, 0.140), (0.95, 0.345), (1.03, 0.680), (0.70, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.2, 0)], axis=1)
    end = section(83.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp, rounded edge on the fin
    end[:, 2] += (-2.2, -0.8, -0.8, 0.2, 0.2, -0.8, -2.2)
    return [
        *front,
        corner,
        section(15.0, HEAD_SHAPE),
        section([22.0, 22.2, 22.6, 23.0, 23.0, 22.0, 21.0], HEAD_SHAPE),
        gill,
        shoulder,
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (2, 80), "second": (63, 80), "pectoral": (119, 80), "first": (172, 80), "jaw": (214, 80), "anal": (172, 105), "pelvic": (223, 2),
          "mouth": (240, 80), "gills": (240, 88), "lip": (240, 96)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

FIRST_BASE, SECOND_BASE, ANAL_BASE = (36.0, 45.5), (52.0, 63.5), (53.0, 64.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays of a fin on the midline from places on the outline of the body to the tips, given as (d, h)."""
    return [((d, float(edge(d))), (tip[0], BELLY + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def caudal_rays():
    """A large rounded fan."""
    rays, share = [], [0, 0.3, 0.6, 0.82, 1.0]
    for t in np.linspace(-1, 1, 15):
        far = np.interp(abs(t), share, [100.0, 99.4, 97.2, 94.0, 89.6])
        high = np.interp(abs(t), share, [0, 3.1, 6.2, 8.0, 8.2]) * np.sign(t)
        rays.append(((80.6 + 0.8 * (1 - t * t), AXIS + 3.9 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the upper edge at +q."""
    tips = spread([(9.5, 6.0), (13.0, 5.4), (15.4, 3.0), (15.8, 0.2), (14.4, -3.0), (11.4, -5.4), (7.8, -5.8)], 11)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.4, -2.4, 11), tips)]


def pelvic_rays():
    tips = spread([(6.4, 2.3), (9.4, 1.6), (10.4, 0.2), (9.0, -1.4), (6.0, -2.0)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.8, -0.8, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "first": Fin(standing(FIRST_BASE, top, [(38.2, 20.6), (41.0, 21.5), (44.4, 20.9), (47.0, 19.0), (48.6, 16.6)], 6), [0, 2, 5], pad=0.4, embed=2.2),
        "second": Fin(standing(SECOND_BASE, top, [(55.4, 21.0), (58.6, 21.6), (63.4, 20.2), (67.6, 17.4), (69.6, 14.2)], 9), [0, 3, 8], **more),
        "anal": Fin(standing(ANAL_BASE, bot, [(56.4, -2.8), (59.4, -3.7), (64.0, -3.7), (68.0, -2.6), (70.0, -0.6)], 9), [0, 3, 8], **more),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=1.8),
        "pectoral": Fin(pectoral_rays(), [0, 3, 7, 10], **more),
        "pelvic": Fin(pelvic_rays(), [0, 5], pad=0.4, embed=1.0),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are held wide.
PECTORAL_ORIGIN = np.array([7.6, BELLY + 6.6, z(34.0)])
PECTORAL_ALONG = unit([0.74, -0.06, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 0.86, 0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, BELLY + 0.7, z(31.0)])
PELVIC_ALONG = unit([0.42, -0.34, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.85, 0.50, -0.1]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(FIRST_BASE[0])), float(z(FIRST_BASE[0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(SECOND_BASE[0])), float(z(SECOND_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for i in range(CORNER_RING):
        loft.flat[i][:, 1] += (loft.rings[i][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js, rows in (((0, 1, 5, 6), (0, 0, 1, 1)), ((1, 2, 4, 5), (0, 0, 1, 1)), ((2, 3, 4), (0, 0.5, 1))):
            x, y = LAYOUT["lip"]
            body.add([tip[j] * (side, 1, 1) for j in js], [(x + PATCH / 2, y + 0.5 + v * (PATCH - 1)) for v in rows], outward=(0, 0.3, -1), island="lip")
    # Palate and back of the mouth.
    for a, c in zip(loft.rings[:CORNER_RING], loft.rings[1:]):
        body.add([a[4], a[4] * flip, c[4] * flip, c[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    for points in ([tip[4], tip[5], tip[5] * flip, tip[4] * flip], [tip[5], tip[6], tip[5] * flip]):   # below the arch of the lip
        body.add(points, patch("mouth")[:len(points)], outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.6)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a broad scoop of its own that ends just behind the front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.5), jaw_ring(LIPS[1], 1.01), jaw_ring(MOUTH_CORNER + 0.2, 1.006)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) + (1, 0) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(5.0)), float(z(6.0))), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, c in zip(chin.rings, chin.rings[1:]):
        jaw.add([a[0], a[0] * flip, c[0] * flip, c[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    front = chin.rings[0]
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=(), keep=("caudal",), without=("jaw",), tolerance=0.0145)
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


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it. So the flank is
# painted almost white, the back a little deeper, and every shade is a shift of hue and never grey.

SKIN = ([0.00, 0.12, 0.26, 0.40, 0.50, 0.62, 0.80, 1.00],
        [(206, 218, 240), (216, 226, 246), (232, 238, 254), (244, 244, 255), (255, 243, 242), (255, 236, 234), (255, 236, 230), (255, 242, 236)])
BLOOD, ROSE, MAUVE, PALE = (232, 62, 76), (252, 176, 176), (206, 158, 192), (255, 255, 252)
# Rows of sensory papillae on the cheek, the gill cover and the flank, as lines of (d, h).
PAPILLAE = [[(5.0, 9.6), (9.0, 9.2), (14.0, 9.4), (19.0, 10.4)], [(9.6, 5.6), (13.0, 5.4), (17.0, 5.0), (21.0, 5.2)], [(10.4, 11.0), (10.8, 8.0)], [(13.6, 8.6), (13.8, 3.2)],
            [(17.0, 9.0), (17.4, 3.4)], [(29.6, 12.8), (30.2, 8.4)], [(41.0, 11.4), (41.4, 6.0)], [(47.0, 10.6), (47.3, 5.6)], [(53.0, 9.8), (53.3, 5.2)],
            [(59.0, 9.2), (59.2, 4.8)], [(65.0, 8.8), (65.2, 4.6)], [(71.0, 8.6), (71.2, 4.4)], [(77.0, 8.6), (77.2, 4.4)]]


def blob(d, h, at, size):
    """1 in the middle of an oval spot, softly down to 0 at its edge."""
    return step(1.0, 0.25, np.hypot((d - at[0]) / size[0], (h - at[1]) / size[1]))


def papillae(colour, d, h):
    """Pale dots in rows, every second texel, hardly lighter than the skin."""
    for line in PAPILLAE:
        away, along = polyline_distance(d, h, line)
        length = np.sum(np.hypot(*np.diff(np.array(line), axis=0).T))
        dot = (along * length * DENSITY / 2) % 1 < 0.5
        near = away < 0.21
        colour = mix(colour, PALE, 0.65 * near * dot)
        colour = mix(colour, (232, 178, 186), 0.16 * near * ~dot)
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - BELLY
    head = ring <= GILL_RING
    sides = step(0.88, 0.80, t)     # on the level throat a height says nothing about the place
    colour = ramp(t + 0.05 * (noise(d * 0.22, t * 5, 1) - 0.5), *SKIN)
    # Living tissue is never even: slow drifts between bluish and rosy, and on the back a frosted grain.
    drift = noise(d * 0.18, t * 5, 3) - 0.5
    colour = mix(colour, (255, 210, 206), 0.32 * np.clip(drift, 0, 1) * step(0.2, 0.45, t))
    colour = mix(colour, (220, 230, 252), 0.40 * np.clip(-drift, 0, 1))
    grain = noise(d * 1.1, t * 26, 5) - 0.5
    colour = colour * (1 + 0.075 * grain * step(0.60, 0.35, t))[..., None]

    # The clear flank shows the flesh: the spine as a rosy line, and the oblique walls between the muscles.
    spine = np.interp(d, [34, 48, 68, 82], [7.6, 7.0, 6.3, 6.2])
    trunk = ~head * step(34.0, 41.0, d)
    colour = mix(colour, (250, 186, 184), 0.42 * step(1.0, 0.2, np.abs(h - spine + 0.4) / 1.0) * step(40, 58, d) * ~head)
    slant = (d - 0.75 * np.abs(h - spine)) / 2.3 % 1
    colour = mix(colour, (240, 190, 188), 0.30 * (slant < 0.20) * trunk * step(0.42, 0.50, t) * step(0.94, 0.84, t))
    colour = mix(colour, (208, 218, 242), 0.24 * (slant < 0.20) * trunk * step(0.46, 0.38, t) * step(0.10, 0.20, t))
    # the body cavity, warm, with the dark liver behind the root of the pectoral fin
    cavity = step(1.0, 0.1, np.abs(h - np.interp(d, [28, 40, 54], [3.2, 3.4, 3.4])) / 3.4) * step(56, 38, d) * ~head
    colour = mix(colour, (252, 176, 156), 0.55 * cavity)
    colour = mix(colour, (190, 104, 128), 0.55 * blob(d, h, (37.4, 4.3), (3.0, 2.4)) * ~head)
    colour = mix(colour, (255, 206, 202), 0.32 * step(76.0, 82.0, d) * step(1.0, 0.4, np.abs(h - 5.6) / 3.4))

    # Gills: a deep red patch high under the cover, from which paler red runs down and forward to the throat.
    veil, _ = polyline_distance(d, h, [(26.4, 8.2), (24.6, 6.0), (21.4, 4.4)])
    low, _ = polyline_distance(d, h, [(23.4, 3.6), (30.6, 3.9)])
    patchy = 0.7 + 0.6 * noise(d * 0.6, h * 0.6, 21)
    colour = mix(colour, (244, 132, 132), np.clip(0.66 * patchy * np.maximum(step(3.2, 0.4, veil), 0.8 * step(2.3, 0.2, low)), 0, 1) * head * sides)
    # The patch is a wedge, broad and sharply cut off above, that leans forward and melts away below: a round one would look like an eye.
    middle = np.interp(h, [3.0, 6.0, 11.0], [25.0, 26.6, 28.0])
    wedge = step(1.0, 0.25, np.abs(d - middle) / np.interp(h, [3.0, 7.0, 11.0], [3.4, 2.7, 2.7]))
    colour = mix(colour, BLOOD, 0.72 * wedge * step(11.9, 10.7, h) * step(3.0, 9.0, h) * np.clip(patchy, 0, 1.1) * head)
    colour = mix(colour, (252, 176, 164), 0.50 * step(0.78, 0.90, t) * step(12.0, 20.0, d) * step(34.0, 28.0, d))
    # fine bones that cross it: pale rays of the gill membrane
    for line in ([(17.0, 4.6), (22.0, 3.0), (28.0, 2.7)], [(20.2, 6.6), (23.6, 4.8), (27.6, 4.5), (31.0, 5.2)]):
        colour = mix(colour, (255, 226, 216), 0.50 * sides * head * (polyline_distance(d, h, line)[0] < 0.21))
    # crease of the preopercle, then the free edge of the gill cover: a pale seam before a rosy line
    crease, _ = polyline_distance(d, h, [(20.2, 12.0), (21.6, 10.4), (21.8, 7.6), (20.6, 5.2), (17.6, 3.2)])
    colour = mix(colour, (236, 184, 188), 0.34 * sides * step(0.55, 0.20, crease) * head)
    colour = mix(colour, (255, 242, 236), 0.75 * head * (ring > GILL_RING - 0.20) * (k > 1.6) * (k < 5.4))
    colour = mix(colour, (228, 160, 168), 0.50 * head * (ring > GILL_RING - 0.055) * (k > 1.8) * (k < 5.4))
    colour = mix(colour, (232, 156, 160), 0.45 * ~head * (ring < GILL_RING + 1.10) * (k > 1.8) * (k < 5.4))

    # From above: two pale muscles on the crown, and between and behind them the brain, rosy through the skull.
    crown = step(0.40, 0.30, t)
    colour = mix(colour, (250, 252, 255), 0.75 * crown * step(1.0, 0.45, np.hypot((d - 14.0) / 5.2, (x - 3.9) / 2.1)))
    dusk = step(1.0, 0.35, np.hypot((d - 22.6) / 4.0, (x - 2.6) / 2.2))
    colour = mix(colour, (168, 172, 206), 0.55 * crown * dusk)
    colour = mix(colour, (246, 186, 182), 0.70 * crown * step(1.0, 0.45, np.hypot((d - 22.6) / 3.8, x / 1.7)))
    colour = mix(colour, MAUVE, 0.30 * step(24.0, 29.0, d) * step(42.0, 33.0, d) * step(0.05, 0.10, t) * step(0.32, 0.20, t))
    # The flat snout: a little yellowish, as skin over bone.
    colour = mix(colour, (252, 246, 236), 0.55 * step(11.0, 3.0, d) * step(0.75, 0.40, t))
    colour = papillae(colour, d, np.where(t < 0.92, h, -99))
    # before the place where an eye would be, the nostril
    colour = mix(colour, (214, 162, 166), 0.62 * (np.hypot((d - 4.6) / 0.40, (h - 10.4) / 0.40) < 1))
    # the thick upper lip, the fold above it, and the shaded line of the mouth
    above = h + BELLY - mouth(d)
    gape = (d < MOUTH_CORNER + 0.6) & (k <= WIDEST + 0.3)
    colour = mix(colour, (255, 234, 226), 0.70 * gape * (above > 0.3) * (above < 1.5))
    colour = mix(colour, (232, 186, 188), 0.26 * gape * (above >= 1.5) * (above < 1.9))
    colour = mix(colour, (196, 118, 122), 0.70 * gape * (np.abs(above) < 0.36))
    # root of the pectoral fin
    return mix(colour, (250, 196, 188), 0.55 * step(1.1, 0.5, np.hypot((d - 34.4) / 1.3, (h - 6.6) / 2.9)) * ~head)


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.35, 1.0, 2.0], [(255, 238, 232), (252, 238, 236), (254, 238, 234), (255, 241, 236)])
    colour = mix(colour, (254, 230, 226), 0.60 * step(4.0, 8.0, d) * step(0.3, 1.0, k))
    colour = mix(colour, (224, 176, 178), 0.30 * (k > 0.45) * (k < 0.65) * step(1.8, 3.2, d))    # fold below the lip
    return mix(colour, (196, 118, 122), 0.45 * (k < 0.14) * (d > 2.4))


# The fins are clear, which a cut-out texture cannot show: they take the tone of glass in water, and the rays,
# denser than the membrane, are white threads whose tips stand free.
ROOT, CLEAR, RAY = (255, 238, 236), (200, 214, 236), (255, 255, 255)


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [ROOT, (226, 232, 245), CLEAR, (188, 204, 230)])
    colour = colour * (1 + 0.05 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    return mix(colour, RAY, 0.90 * (thread(m)) * (m.gap > 0.75))


def thread(m):
    """The texels on a ray, half a texel to each side of it."""
    return np.minimum(m.across, 1 - m.across) * m.gap < 0.24


def reach(name, m):
    """How far the fin reaches between two rays."""
    dip = {"caudal": 0.12, "pelvic": 0.16, "first": 0.16}.get(name, 0.13)
    return 1 - dip * ~thread(m)


def joined(shape, start):
    """The texels of a fin that hang together with its root, so that no single one floats beyond the tip of a ray."""
    found = shape & start
    while True:
        wider = paintkit.grow(found, 1) & shape
        if (wider == found).all():
            return found
        found = wider


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (212, 122, 124)), ("gills", (232, 172, 178))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["lip"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = ramp(np.arange(PATCH), [0, 3, 5], [(250, 246, 240), (255, 234, 226), (236, 182, 180)])[:, None], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for seed, name in enumerate(("first", "second", "anal", "caudal", "pectoral", "pelvic")):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask] = membrane(m, seed + 7)[mask]
        alpha[mask] = joined(mask & m.inside & (m.along <= reach(name, m)), m.along < 0.3)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def scull(clip, strokes, middle, swing, lift):
    """The wide pectoral fins beat slowly in turn, each tilting a little as it goes."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, strokes, l + 90), s * (middle + swing * animkit.sine(phase, strokes, l)),
                                                                      s * lift * animkit.sine(phase, strokes, l + 80)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hanging still in the water with the pectoral fins spread, hardly stirring them; it breathes slowly.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.2, 50), ("tail", 2.0, 100), ("caudal_fin", 3.4, 150)])
    scull(idle, 2, -4, 9, 7)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (3 * sine(phase, 1), s * 2 * sine(phase, 1, 60), 0))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 3 * sine(phase, 1, 90), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1, 130), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.008 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.6 lengths a second: small beats of the tail, the pectoral fins held out like wings.
    swim = animkit.Clip(1.2, 36)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 4.0, 50), ("tail", 6.4, 100), ("caudal_fin", 9.0, 150)], cycles=2)
    scull(swim, 1, 4, 8, 5)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4 + 2 * sine(phase, 1), s * 3, 0))
    swim.hold("dorsal_fin_1", "rotation", (-12, 0, 0)).hold("dorsal_fin_2", "rotation", (-4, 0, 0)).hold("anal_fin", "rotation", (3, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 9.5, 50), ("tail", 12.5, 100), ("caudal_fin", 17.0, 150)])
    fold(dart)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 10.2 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    fold(flop)
    clips["flop"] = flop
    return clips


def fold(clip):
    """Dorsal and anal fins laid on, the paired fins pressed to the body."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 46, 0))
        clip.hold(f"pelvic_{side}", "rotation", (16, sign * 20, 0))
    clip.hold("dorsal_fin_1", "rotation", (-26, 0, 0)).hold("dorsal_fin_2", "rotation", (-16, 0, 0)).hold("anal_fin", "rotation", (14, 0, 0))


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
