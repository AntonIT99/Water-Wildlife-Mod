"""Veiled anglemouth (Cyclothone microdon), a bristlemouth of the deep sea: model, texture and animations.

    python tools/species/veiled_anglemouth.py            writes the three asset files
    python tools/species/veiled_anglemouth.py --layout   writes a texture that shows the layout instead

A fish of 5 cm total length at real size: 16 units to the block, so 0.8 units from the tip of the lower jaw to
the tips of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is
the distance behind the tip of the lower jaw, `y` the height above the entity's origin, and the tip of the snout
lies at SNOUT. The outline is measured from two fresh specimens photographed from the side.

It is a few pixels large, so its outline carries it: a head that is mostly mouth, an even dark body and two
fins far back. The long jaw is a mesh of its own, and the black of throat and belly is one large shape.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "veiled_anglemouth"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.8
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.3           # texels per percent
EYE_DENSITY = 4.0
FIN_DENSITY = 3.6       # finer than the skin, for the thin rays
SNOUT = 10.4            # height of the snout, which puts the belly at y = 0.03
MIDDLE = SNOUT - 0.8    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.4, -0.7, 0.45),
    (0.9, 0.7, -1.3, 0.80),
    (4.2, 2.0, -3.0, 1.45),
    (9.0, 3.6, -4.9, 2.25),
    (14.5, 4.7, -6.3, 2.75),
    (19.5, 5.2, -6.6, 2.95),
    (28.0, 5.4, -6.55, 2.95),
    (40.0, 4.9, -6.2, 2.70),
    (50.0, 4.2, -5.7, 2.35),
    (60.0, 3.3, -5.1, 1.95),
    (71.0, 2.5, -4.6, 1.50),
    (82.0, 2.1, -4.2, 1.05),
    (86.0, 2.3, -4.4, 0.80),
    (88.8, 2.6, -4.7, 0.0),
])
UPPER_TIP = 0.9                   # the lower jaw reaches a little further forward than the upper
MOUTH_CORNER = 14.5
JOINTS = (50.0, 71.0, 86.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 1.05               # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
GILL_SHAPE = [(0.46, 0.045), (0.82, 0.22), (1.00, 0.64), (0.68, 0.90)]
BODY_SHAPE = [(0.46, 0.045), (0.80, 0.20), (1.00, 0.56), (0.68, 0.88)]
TAIL_SHAPE = [(0.54, 0.060), (0.86, 0.22), (1.00, 0.54), (0.72, 0.85)]
HEAD_SIDES = [(0.46, 0.07), (0.84, 0.34)]      # above the mouth, of the depth down to it
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: long, straight and oblique, down to far behind the eye."""
    return SNOUT - np.asarray(d) * 4.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.66 * w, b + 0.25 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in HEAD_SIDES), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))])


def rings():
    corner = snout(MOUTH_CORNER)
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    end = section(88.8, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, 0.1, -0.8, -1.2, -0.3, 0.6)
    return [
        snout(UPPER_TIP),
        snout(4.2),
        snout(9.0),
        corner,
        section([19.5, 19.5, 19.8, 20.2, 19.0, 18.0], GILL_SHAPE),
        section(28.0, BODY_SHAPE),
        section(40.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 7, 9, 10
EYE = dict(d=4.3, y=SNOUT + 0.35, radius=0.95)
EYE_RIM = 1.15      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (218, 2), "jaw": (212, 20), "mouth": (236, 2), "caudal": (2, 50),
          "dorsal": (62, 50), "anal": (142, 50), "pectoral": (62, 86), "pelvic": (104, 86)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE = (51.5, 66.0)
ANAL_BASE = (50.6, 71.0)


def dorsal_rays():
    """Highest in front, sloping back to short last rays."""
    tips = spread([(60.2, 8.5), (64.0, 6.9), (67.8, 5.0), (71.2, 3.5)], 11)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 11), tips)]


def anal_rays():
    """The same shape below, on a longer base."""
    tips = spread([(59.4, -9.7), (63.8, -8.4), (69.4, -6.8), (76.2, -5.3)], 15)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 15), tips)]


def caudal_rays():
    """Deeply forked, with two equal pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 15):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [91.8, 92.6, 95.2, 98.4, 100.0, 98.4])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0, 1.5, 3.8, 6.2, 7.6, 8.0]) * np.sign(t)
        rays.append(((86.6, AXIS + 3.3 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Small and narrow."""
    tips = [(8.6, 1.5), (8.4, 0.2), (7.2, -1.0), (5.4, -1.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.8, -0.8, 4), tips)]


def pelvic_rays():
    tips = [(7.0, 1.4), (6.6, 0.0), (5.0, -1.3)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.6, -0.6, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 6, 10], pad=0.4, embed=1.0),
        "anal": Fin(anal_rays(), [0, 4, 9, 14], pad=0.4, embed=1.0),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=1.0),
        "pectoral": Fin(pectoral_rays(), [0, 3], pad=0.4, embed=0.9),
        "pelvic": Fin(pelvic_rays(), [0, 2], pad=0.4, embed=0.9),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([2.45, SNOUT - 4.3, z(20.8)])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.1, SNOUT - 5.7, z(41.0)])
PELVIC_ALONG = unit([0.20, -0.32, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.90, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(32)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), z(DORSAL_BASE[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), z(ANAL_BASE[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        low = mouth(d) if d < MOUTH_CORNER else bot(d)
        return 0.0, float(top(d) + low) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip = loft.rings[0]
    for side in (1, -1):                    # front of the snout
        flat = [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 3)]
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[3], tip[3] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    for a, b in zip(loft.rings[:CORNER_RING], loft.rings[1:]):
        body.add([a[3], a[3] * flip, b[3] * flip, b[3]], patch(), outward=(0, -1, 0), island="mouth")
    hinge = loft.rings[CORNER_RING]
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = [0, 2, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 1.8)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (3.6, 0), flat[k], flat[k + 1], flat[k + 1] - (3.6, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a long thin trough with a mesh of its own.
    def jaw_ring(d, scale=1.0):
        return np.array([p + np.array((0, 0.06 * (d < MOUTH_CORNER), 0)) for p in np.array(chin_points(d, scale))])   # its rim lies just inside the upper jaw
    chin = Loft([jaw_ring(0.0), jaw_ring(5.0, 0.98), jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        d = float(np.mean([p[2] for p in points])) + 50
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(d)), z(d)), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, b in zip(chin.rings, chin.rings[1:]):
        jaw.add([a[0], a[0] * flip, b[0] * flip, b[0]], patch(), outward=(0, 1, 0), island="mouth")
    front = chin.rings[0]
    for side in (1, -1):
        jaw.add([np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))],
                [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=FIN_DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, FIN_DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a tiny six-sided dome on the side of the snout, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((0, 2), (2, 2), (2, 3), (0, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(6) * 60):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_RIM, -0.25), circle(0.80, 0.32)
    faces = [[foot[j], foot[(j + 1) % 6], dome[(j + 1) % 6], dome[j]] for j in range(6)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.15, 0.25, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the brown is painted lighter than it looks.

BLACK = (25, 21, 23)
SKIN = ([0.00, 0.10, 0.30, 0.52, 0.72, 1.00],       # from back to belly
        [(74, 60, 51), (90, 74, 62), (110, 92, 78), (108, 90, 77), (92, 76, 66), (72, 59, 53)])
PALE = (134, 117, 102)
LIGHT = (176, 196, 204)     # a light organ
# The light organs: a row along the lower flank and one beside the middle of the belly, as (d, share of the girth).
ORGANS = [(d, 0.67) for d in np.arange(23.0, 48.0, 3.0)] + [(d, 0.90) for d in np.arange(17.0, 49.0, 2.6)] + [(d, 0.88) for d in np.arange(73.5, 85.0, 2.8)]


def nearest(mask, d, t, places):
    """The one texel closest to each place."""
    hit = np.zeros(mask.shape, bool)
    for at, share in places:
        far = np.where(mask, np.hypot(d - at, (t - share) * 13), np.inf)
        hit[np.unravel_index(np.argmin(far), far.shape)] = True
    return hit


def specks(colour, amount):
    """The star-shaped pigment cells: single darker texels, some in pairs, and a few pale ones between."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    dark = cell_random(xs, ys, 3) < 0.25
    pale = ~dark & (cell_random(xs, ys, 5) < 0.14)
    colour = colour * (1 - 0.22 * dark * amount)[..., None]
    return colour * (1 + 0.10 * pale * amount)[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    colour = ramp(t, *SKIN)
    colour = colour * (0.90 + 0.20 * noise(d * 0.45, t * 7, 2))[..., None]
    # the blocks of muscle show through on the hind body as faint chevrons
    bend = d - 9 * np.abs(t - 0.46)
    colour = colour * (1 - 0.13 * step(54, 64, d) * step(87, 82, d) * (np.mod(bend, 2.9) < 0.9))[..., None]
    colour = specks(colour, step(6, 18, d) * step(1.0, 0.8, t))

    # Black: belly up to the anal fin, its upper edge dissolving into specks.
    edge = np.interp(d, [16, 22, 38, 46, 51], [0.30, 0.50, 0.58, 0.72, 1.02]) + 0.10 * (noise(d * 0.6, y * 0.9, 11) - 0.5)
    colour = mix(colour, BLACK, 0.94 * step(edge - 0.09, edge + 0.09, t) * step(14, 19, d))
    # Black gill cover and cheek, bounded by a curve from the eye over the head to behind the cover.
    crown = np.interp(d, [5, 8, 12, 16, 19.5, 21], [0.6, 2.2, 3.0, 2.8, 1.0, -1.2])
    head = step(0.6, -0.6, y - crown) * step(21.8, 20.6, d)
    colour = mix(colour, (30, 25, 27), 0.92 * head * step(4.6, 8.0, d))
    colour = mix(colour, (72, 58, 50), 0.65 * step(3, 9, d) * step(19, 13, d) * (1 - head))
    # translucent snout, paler than the rest
    colour = mix(colour, PALE, 0.75 * step(7.0, 3.6, d))
    # Relief of the head: the long upper jaw as a rim above the mouth, the rear edge of the gill cover.
    above = y - (mouth(d) - SNOUT)
    front = d < MOUTH_CORNER
    colour = mix(colour, (122, 106, 96), 0.80 * (front & (above > 0.45) & (above < 0.95)) * step(1, 5, d) * step(14.6, 11.5, d))
    colour = mix(colour, (12, 10, 12), 0.95 * (front & (above <= 0.45)))
    bone, _ = polyline_distance(d, y, [(9.5, 1.0), (12.5, 0.4), (15.2, -1.8), (16.2, -4.0)])
    colour = mix(colour, (76, 66, 66), 0.6 * step(0.45, 0.15, bone))
    slit, _ = polyline_distance(d, y, [(18.6, 2.2), (20.6, 0.2), (21.2, -2.4), (19.6, -5.0)])
    colour = mix(colour, (84, 72, 68), 0.65 * step(0.45, 0.15, slit))

    # A row of black dots at the roots of the rays, a line on to the tail, a blotch at the root of the tail fin.
    for (start, end), low, high in ((DORSAL_BASE, 0.0, 0.09), (ANAL_BASE, 0.91, 1.0)):
        root = (t >= low) & (t <= high) & (d > start - 0.8) & (d < end + 0.4)
        colour = mix(colour, (28, 23, 23), root * np.where(np.mod(d - start, 1.75) < 0.9, 0.90, 0.35))
    colour = mix(colour, (36, 30, 29), 0.75 * (t > 0.93) * step(70, 72, d))
    blotch = np.interp(np.abs(t - 0.5), [0, 0.5], [85.4, 84.2])
    colour = mix(colour, (32, 26, 26), 0.90 * step(blotch - 0.9, blotch + 0.7, d))
    return mix(colour, LIGHT, 0.72 * nearest(ring > 0, d, t, ORGANS))


def paint_jaw(attrs):
    y, d, k, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3], attrs[..., 5]
    colour = ramp(k, [0.0, 0.6, 1.2, 2.0], [(104, 88, 80), (90, 76, 69), (62, 52, 49), (42, 35, 35)])
    colour = mix(colour, (132, 115, 101), 0.75 * step(6.5, 1.0, d))
    colour = mix(colour, (30, 25, 27), 0.92 * step(9.5, 14.0, d))     # into the black of the throat
    colour = mix(colour, (12, 10, 12), 0.85 * (k < 0.16))
    return mix(colour, LIGHT, 0.45 * nearest(d > 0.5, d, t, [(at, 0.62) for at in (6.0, 8.6, 11.2, 13.4)]) * (k > 0))


def paint_eye(attrs):
    """Tiny and black, with a dull silver rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(radius, [0.70, 0.80, 1.0, 1.1], [(12, 12, 18), (120, 122, 128), (150, 144, 136), (134, 118, 102)])
    return np.where((np.maximum(np.abs(a + 0.25), np.abs(b - 0.25)) < 0.13)[..., None], (150, 166, 190), colour)


# The membranes are clear in life. Cut out altogether they would leave single pixels that glitter, so they stay
# in a pale dull tone, and only at the edge the tips of the rays stand free.
RAY, MEMBRANE = (50, 42, 40), (110, 104, 100)


def ray_line(m, breadth):
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return near < breadth


def paint_fin(m, web):
    """Colour and what is left standing; `web` is the share of the rays' length that the membrane reaches."""
    line = ray_line(m, 0.17)
    colour = np.where(line[..., None], ramp(m.along, [0, 1], [RAY, (84, 72, 66)]), MEMBRANE)
    colour = mix(colour, RAY, 0.8 * step(0.12, 0.0, m.along))
    return colour, m.inside & (m.along <= 1) & (line | (m.along < web) | (m.gap < 0.45))


WEBS = {"dorsal": 0.84, "anal": 0.84, "caudal": 0.86, "pectoral": 0.85, "pelvic": 0.85}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (34, 26, 28), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, web in WEBS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, standing = paint_fin(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), web)
        colour[mask], alpha[mask] = fin[mask], standing[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hanging in the dark: hardly a movement, only the small pectoral fins scull slowly.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.4, 45), ("tail", 2.4, 95), ("caudal_fin", 3.6, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 11 * sine(phase, 2, l)), s * 7 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 3 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 + 1.5 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: slow beats, from the whole hind body.
    swim = animkit.Clip(1.25, 40)
    animkit.yaw_wave(swim, [("body", 2.2, 0), ("rear", 5.5, 50), ("tail", 8.5, 105), ("caudal_fin", 10.5, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 4 * sine(phase, 2, 40)), 0))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, fins laid back.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 5.0, 0), ("rear", 11.0, 50), ("tail", 14.0, 100), ("caudal_fin", 16.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 8, 0))
    dart.hold("dorsal_fin_2", "rotation", (-16, 0, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its side. Bursts in which head and tail curl up and slap back, then a pause.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 4.2 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 11), ("rear", -18), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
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
