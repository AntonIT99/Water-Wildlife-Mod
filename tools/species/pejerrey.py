"""Pejerrey (Odontesthes bonariensis): model, texture and animations.

    python tools/species/pejerrey.py            writes the three asset files
    python tools/species/pejerrey.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance
behind the tip of the snout, `y` the height above the entity's origin, and the snout lies at SNOUT. Outline, eye,
fins and band are measured from fresh fish exactly from the side, the breadth from fish hanging with their back or
belly to the camera.

A lake fish many times the size of the sand smelts: a long pointed head, a small eye, the spiny first dorsal fin
tiny and just in front of the long anal fin. The silver band fills one facet of the flank, which looks a little
upwards, because the game leaves an upright flank in half shade and silver turns to grey there.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "pejerrey"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.8
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 5.0           # texels per percent, so a texel is 0.6 mm of fish
EYE_DENSITY = 6.0
SNOUT = 12.2            # height of the snout: the belly lies at y = 0.22, the tip of the anal fin just above 0
MIDDLE = SNOUT - 0.2    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.25, -0.60, 1.05),
    (1.4, 1.95, -2.05, 1.75),
    (3.0, 2.60, -3.15, 2.35),
    (6.2, 3.85, -4.60, 3.15),
    (9.5, 4.80, -5.55, 3.75),
    (13.0, 5.60, -6.25, 4.25),
    (17.0, 6.25, -6.80, 4.55),
    (23.0, 6.95, -7.35, 4.70),
    (32.0, 7.35, -7.65, 4.80),
    (42.0, 7.30, -7.50, 4.65),
    (52.0, 6.80, -6.75, 4.20),
    (61.5, 5.85, -5.35, 3.40),
    (71.0, 4.35, -4.10, 2.40),
    (78.0, 3.45, -3.50, 1.75),
    (85.0, 3.15, -3.30, 1.15),
    (89.0, 3.20, -3.35, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (52.0, 71.0, 85.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.1                # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. The facet between the third and the fourth carries the band.
BODY_SHAPE = [(0.37, 0.028), (0.69, 0.115), (0.88, 0.255), (1.00, 0.445), (0.87, 0.725), (0.50, 0.935)]
TAIL_SHAPE = [(0.42, 0.045), (0.72, 0.145), (0.90, 0.290), (1.00, 0.505), (0.88, 0.745), (0.54, 0.920)]
POINTS = 8      # of a half ring
BAND = 3        # index of the point where the band begins
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.08, 0.30, 0.36, 0.36, 0.24, 0.0)   # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and turned up, it opens at the very tip and falls steeply."""
    return SNOUT + 0.55 - np.asarray(d) * 1.65 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.86 * w, b + 0.42 * (m - b), z(d)), (0.50 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.8):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)),
                    (0.7 * w, m, z(d)), (0.35 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.40, 0.02), (0.75, 0.085), (0.95, 0.22), (1.0, 0.0), (0.8, 0.0), (0.5, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    temple = section([9.5, 9.5, 9.5, 9.5, 9.5, 9.3, 8.6, 8.0], [(0.40, 0.025), (0.76, 0.090), (0.94, 0.20), (1.0, 0.53), (0.86, 0.76), (0.50, 0.945)])
    # The ring through the eye bends forehead and throat only; the side of the head between its points 3 and 4
    # stays flat, so that the eye can sit on it.
    eye = section([6.2, 6.2, 6.2, 6.2, 6.2, 6.0, 5.6, 5.2], [(0.40, 0.020), (0.77, 0.080), (0.95, 0.20), (1.0, 0.55), (0.86, 0.77), (0.50, 0.95)])
    for k in (BAND, WIDEST):
        eye[k] = corner[k] + (temple[k] - corner[k]) * (eye[k, 2] - corner[k, 2]) / (temple[k, 2] - corner[k, 2])
    gill = section([15.6, 15.9, 16.5, 17.2, 17.5, 16.9, 14.8, 12.6], [(0.38, 0.028), (0.72, 0.105), (0.91, 0.24), (1.0, 0.46), (0.89, 0.72), (0.52, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.10)], axis=1)
    end = section(89.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (-2.0, -1.4, -0.4, 0.2, 0.5, -0.2, -1.2, -2.0)
    return [
        snout(0.0, [(0.42, 0.06), (0.78, 0.26), (0.97, 0.60)]),
        snout(1.4, [(0.40, 0.03), (0.76, 0.15), (0.96, 0.42)]),
        corner,
        eye,
        temple,
        section([12.8, 12.9, 13.1, 13.4, 13.5, 13.1, 11.8, 10.4], [(0.39, 0.027), (0.74, 0.098), (0.92, 0.22), (1.0, 0.49), (0.88, 0.74), (0.51, 0.94)]),
        gill,
        shoulder,
        section([23, 23, 23, 23, 23, 23, 22, 21], BODY_SHAPE),
        section(32.0, BODY_SHAPE),
        section(42.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.5, (np.array(BODY_SHAPE) + TAIL_SHAPE) / 2),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, TEMPLE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 11, 13, 15
EYE = dict(d=6.3, y=SNOUT + 0.75, radius=2.05)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 122), "anal": (100, 122), "dorsal": (222, 122), "spines": (300, 122), "pectoral": (100, 176),
          "pelvic": (186, 176), "eye": (250, 176), "jaw": (290, 176), "mouth": (340, 176), "gills": (352, 176)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def spines():
    """First dorsal fin: five short thin spines above the front of the anal fin."""
    return lean(np.linspace(46.4, 50.4, 5), [3.2, 3.4, 3.0, 2.3, 1.5], np.linspace(28, 60, 5))


def dorsal_rays():
    """Second dorsal fin: above the hind half of the anal fin, high in front, with a hollow rear edge."""
    return lean(np.linspace(61.5, 70.3, 10), [3.6, 5.7, 5.9, 5.2, 4.4, 3.8, 3.3, 3.0, 2.8, 2.7], np.linspace(28, 60, 10))


def anal_rays():
    """Twice as long at its base as the second dorsal fin, and deeper in front."""
    return lean(np.linspace(52.4, 70.2, 14), [3.6, 6.2, 6.5, 6.0, 5.2, 4.5, 3.9, 3.4, 3.1, 2.8, 2.6, 2.4, 2.3, 2.3], np.linspace(26, 60, 14), down=True)


def caudal_rays():
    """Forked, with two broad pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 21):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.9, 1.0], [92.4, 93.7, 96.6, 99.0, 100.0, 98.9])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.9, 1.0], [0, 2.1, 4.6, 6.6, 7.8, 8.2]) * np.sign(t)
        rays.append(((85.4, AXIS + 3.1 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.8, 2.2), (13.9, 1.5), (13.1, 0.6), (11.3, -0.2), (9.0, -0.9), (6.5, -1.5), (4.2, -1.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


def pelvic_rays():
    tips = [(7.9, 1.7), (8.5, 0.7), (7.7, -0.5), (6.2, -1.5), (4.5, -2.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.8, -0.8, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.25, embed=1.0)
    return {
        "spines": Fin(spines(), [0, 2, 4], pad=0.25, embed=0.8),
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 9], **more),
        "anal": Fin(anal_rays(), [0, 2, 6, 13], **more),
        "caudal": Fin(caudal_rays(), [0, 5, 10, 15, 20], pad=0.25, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 3, 6], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectoral fins sit high,
# at the upper corner of the gill cover, and point up and back.
PECTORAL_ORIGIN = np.array([4.15, SNOUT + 1.3, z(18.9)])
PECTORAL_ALONG = unit([0.36, 0.14, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 7.0, z(35.5)])
PELVIC_ALONG = unit([0.22, -0.20, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.80, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(34)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(46.4)), z(46.4)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(61.5)), z(61.5)))
    model.bone("anal_fin", "rear", (0, float(bot(52.4)), z(52.4)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name="mouth"):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        if i == GILL_RING and k >= 2:       # the edge of the gill cover, a dark step down to the shoulder
            body.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for chosen in ((0, 1, 2), (0, 2, 3, 4)):
            body.add([tip[j] * (side, 1, 1) for j in chosen], [loft.flat[0][j] + corner + (1, 0) for j in chosen], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[4], tip[4] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch(), outward=(0, 0, -1), island="mouth")
    body.add([hinge[5], hinge[5] * flip, hinge[6] * flip, hinge[6]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens
    # when the joint bends. It narrows only a little, so that it is lit as the skin around it.
    for index, mesh, reach in ((FIRST_REAR, rear, 2.4), (FIRST_TAIL, tail, 1.6), (FIRST_CAUDAL, caudal, 1.0)):
        chosen = [0, 1, 2, 3, 4, 5, 7] if index < FIRST_CAUDAL else [0, 2, 3, 4, 5, 7]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.82, 0.95, 1) + centre - (0, 0, reach)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (reach * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (reach * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=0.985):    # it reaches a hair into the upper jaw, or light would show between the lips
        lip, *below = np.array(chin_points(d, scale))
        return rounded([lip + (0, 0.06, 0), *below], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(1.4), jaw_ring(MOUTH_CORNER + 0.15, 1.015)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(2.0)), z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings[0], chin.rings[-1]
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    prow = np.array((0, front[0][1], front[3][2]))
    jaw.add([prow, front[0], front[0] * flip], [chin.flat[0][0] + chin_corner + (1, 0)] * 3, outward=(0, 1, 0), island="jaw", mirrored=True)
    for side in (1, -1):
        points = [prow, *(front * (side, 1, 1))]
        for chosen in ((0, 1, 2), (0, 2, 3, 4)):
            jaw.add([points[j] for j in chosen], [chin.flat[0][max(j - 1, 0)] + chin_corner + (1, 0) for j in chosen], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("spines", "dorsal_fin_1"), ("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0053)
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
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the corners of
    the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, BAND), (TEMPLE_RING, BAND), (TEMPLE_RING, WIDEST), (CORNER_RING, WIDEST))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    foot, dome = circle(EYE_RIM, -0.25), circle(0.74, 0.42)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.35, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game lights the back fully and a flank facing east or west at little more than half, so the silver is painted
# all but white, with a breath of blue, and it shines because what lies around it is darker.

DUSK = (62, 72, 58)


def grid():
    return np.mgrid[0:HEIGHT, 0:WIDTH]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    ys, xs = grid()
    trunk = step(17.5, 20.5, d) * step(88, 84, d)

    # Scales in rows along the fish, every other row shifted; their free edges draw a net.
    row = ys // 4
    along = xs + 3 * (row % 2)
    column, cx, cy = along // 6, along % 6, ys % 4
    chance = cell_random(column, row, 5)
    edge = cx == np.where((cy == 0) | (cy == 3), 3, 4)
    inner = cx == np.where((cy == 0) | (cy == 3), 2, 3)

    # Back: greyish green, darkest on the ridge, bluer and lighter towards the band.
    back = ramp(k, [0.0, 0.6, 1.4, 2.2, 3.0], [(94, 100, 82), (106, 114, 94), (126, 136, 114), (148, 162, 142), (164, 184, 172)])
    back = mix(back, (138, 162, 168), 0.35 * step(1.6, 2.9, k) * step(70, 30, d))
    back = back * (1 + 0.07 * (chance - 0.5) * trunk)[..., None]
    back = mix(back, DUSK, trunk * np.where(edge, 0.46 - 0.05 * k, 0.0))
    back = mix(back, (196, 210, 178), trunk * 0.20 * inner * step(0.5, 1.5, k))

    # Below the band's bright facet comes a dimmer stripe, where the flesh shines through, then the pearly belly.
    flank = ramp(k, [3.0, 3.75, 3.95, 4.25, 4.7, 5.4, 6.2, 7.0],
                 [(244, 253, 255), (252, 255, 255), (226, 238, 244), (206, 220, 222), (222, 233, 236), (236, 244, 247), (243, 249, 251), (244, 249, 249)])
    tint = noise(d / 5.0, k * 1.3, 11)
    flank = mix(flank, (206, 214, 250), 0.30 * step(0.55, 0.85, tint) * step(3.9, 4.6, k) * trunk)
    flank = mix(flank, (252, 232, 214), 0.30 * step(0.45, 0.15, tint) * step(4.0, 4.8, k) * step(56, 44, d) * trunk)
    # the band is a row of small mirrors, each a shade of its own
    mirror = np.where((chance < 0.5)[..., None], (206, 232, 255), (226, 222, 252))
    flank = mix(flank, mirror, trunk * step(3.9, 3.75, k) * (0.45 * (cx == 4) + 0.10 * (chance > 0.6)))
    flank = mix(flank, (176, 190, 202), 0.28 * trunk * edge * step(3.95, 4.2, k) * step(6.3, 5.2, k))
    colour = np.where((k > BAND)[..., None], flank, back)

    # The band is edged above by a line of dark violet blue, strongest on the middle of the body.
    reach = np.maximum(k - BAND, 0) * 2.8 + np.minimum(k - BAND, 0) * 2.2      # roughly in percent
    line = step(0.42, 0.18, np.abs(reach + 0.05)) * step(19, 25, d) * step(88, 80, d)
    colour = mix(colour, np.where((xs % 6 < 4)[..., None], (70, 82, 128), (104, 122, 168)), 0.88 * line)
    colour = mix(colour, (178, 202, 236), 0.6 * step(0.35, 0.10, np.abs(reach - 0.55)) * step(21, 26, d) * step(88, 82, d))
    # a row of small dark dashes under the band, one on each scale
    dash = (np.abs(k - 4.08) < 0.045) & (cx < 2) & (chance > 0.25)
    colour = mix(colour, (126, 140, 156), 0.42 * dash * step(24, 30, d) * step(80, 70, d))
    # dots along the base of the anal fin and dusk where the tail fin begins
    colour = mix(colour, (118, 122, 112), 0.5 * ((cell_random(xs, ys, 7) < 0.30) & (k > 6.52) & (k < 6.66) & (d > 53) & (d < 71)))
    colour = mix(colour, (158, 168, 152), 0.92 * step(82.5, 87.5, d))
    return paint_face(colour, d, y, k, xs, ys)


def paint_face(colour, d, y, k, xs, ys):
    """Glassy snout, olive crown, pearly cheek and gill cover."""
    rear = np.interp(k, range(POINTS), [15.6, 15.9, 16.5, 17.2, 17.5, 16.9, 14.8, 12.6])       # edge of the gill cover, as in rings()
    head = d < rear + 0.05
    face = ramp(k, [0.0, 1.0, 2.0, 2.7, 3.2, 4.0, 5.5, 7.0],
                [(90, 96, 80), (102, 110, 92), (128, 138, 118), (170, 186, 180), (214, 228, 232), (236, 245, 248), (240, 247, 249), (243, 248, 248)])
    # The crown gives way to scales a little before the gill cover ends.
    colour = mix(colour, face, head * np.maximum(step(1.7, 2.4, k), step(15.5, 11.5, d)))
    on = head.astype(float)
    # mother of pearl: blue and violet behind the eye, a spark of gold above
    pearl = np.hypot((d - 11.2) / 2.6, (y - 2.0) / 1.9)
    colour = mix(colour, (150, 176, 232), 0.60 * on * step(1.1, 0.35, pearl))
    colour = mix(colour, (222, 206, 160), 0.60 * on * step(1.0, 0.45, np.hypot((d - 9.6) / 1.1, (y - 2.9) / 0.6)))
    # the dark mark on the upper cheek, and the brain dimly through the crown
    colour = mix(colour, (76, 84, 104), 0.50 * on * step(1.2, 0.3, np.hypot((d - 12.0 + 0.35 * (y - 2.6)) / 0.7, (y - 2.6) / 1.5)))
    colour = mix(colour, (66, 74, 64), 0.40 * step(1.1, 0.5, np.hypot((d - 10.0) / 3.0, k / 1.1)))
    colour = mix(colour, DUSK, 0.45 * ((cell_random(xs, ys, 8) < 0.12) & (k < 2.3) & (d < 14)))
    # snout: glassy, dusky at its tip, a dark line where the jaws meet
    upper = k < WIDEST
    colour = mix(colour, (176, 184, 164), 0.75 * step(5.2, 3.0, d) * upper * step(1.4, 2.6, k))
    colour = mix(colour, (76, 82, 70), 0.72 * step(2.2, 0.5, d) * upper)
    colour = mix(colour, (74, 74, 70), 0.75 * ((d < MOUTH_CORNER + 0.1) & (k > 3.80) & (k <= 4.0)))
    # nostril
    colour = mix(colour, (66, 72, 64), 0.7 * (np.hypot(d - 3.75, y - 1.95) < 0.17))
    # edge of the cheek, bluish mirror on the gill cover
    front, _ = polyline_distance(d, y, [(11.3, 1.5), (12.2, -1.0), (11.6, -3.2), (9.2, -4.6)])
    colour = mix(colour, (150, 166, 182), 0.65 * step(0.34, 0.12, front) * on)
    plate = np.hypot((d - 14.4) / 2.2, (y + 0.7) / 2.7)
    colour = mix(colour, (252, 255, 255), 0.80 * on * step(1.05, 0.6, plate))
    colour = mix(colour, (178, 206, 246), 0.50 * on * step(1.0, 0.5, np.hypot((d - 15.4) / 0.8, (y - 0.4) / 2.0)))
    colour = mix(colour, (142, 156, 168), 0.60 * on * step(0.45, 0.15, rear - d) * (k > 2.0))
    # shade behind the cover, and the dusky root of the pectoral fin
    colour = mix(colour, (128, 138, 142), 0.55 * (~head) * step(0.75, 0.15, d - rear) * (k > 1.6))
    return mix(colour, (112, 122, 126), 0.55 * step(1.0, 0.5, np.hypot((d - 18.9) / 0.7, (y - 1.2) / 1.4)))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0, 3.0], [(206, 214, 206), (230, 236, 234), (242, 245, 242), (244, 245, 242)])
    colour = mix(colour, (130, 136, 118), 0.65 * step(1.7, 0.6, d))
    return mix(colour, (74, 74, 70), 0.6 * (k < 0.16))


def paint_eye(attrs):
    """Silver iris with a breath of yellow around the black pupil, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.70, 0.95], [(248, 250, 244), (246, 248, 238), (226, 230, 212), (152, 160, 146), (96, 106, 98)])
    iris = mix(iris, (250, 238, 186), 0.75 * step(0.68, 0.56, radius))
    colour = np.where((radius < 0.92)[..., None], iris, ramp(height, [-0.6, 0.3], [(232, 238, 238), (158, 168, 156)]))
    colour = np.where((radius < 0.50)[..., None], (12, 13, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.42), np.abs(b - 0.42)) < 0.17)[..., None], (236, 242, 244), colour)


# The fins are clear as glass. A cut-out texture knows no glass, so they are pale thin sheets with fine rays, whose
# edge is notched between the tips of the rays.

def glass(m, tone, ray_colour, closed, thick=0.11):
    """Colour and shape of a clear fin whose membrane reaches up to the share `closed` of its rays."""
    ray = (m.ray < thick) | ((m.cell == 0) & (m.across * m.gap < 0.24))
    colour = np.broadcast_to(np.array(tone, float), (*m.along.shape, 3))
    colour = mix(colour, ray_colour, 0.75 * ray)
    return colour, m.inside & (m.along <= 1) & (ray | (m.along < closed))


def paint_spines(m):
    return glass(m, (220, 230, 216), (170, 182, 164), 0.84)


def paint_dorsal(m):
    colour, shape = glass(m, (222, 232, 212), (178, 192, 168), 0.95)
    return mix(colour, (178, 190, 160), 0.45 * step(0.3, 0.0, m.along)), shape


def paint_anal(m):
    return glass(m, (218, 228, 230), (250, 253, 253), 0.95)


def paint_pectoral(m):
    colour, shape = glass(m, (204, 219, 220), (236, 245, 246), 0.95)
    return mix(colour, (168, 182, 180), 0.6 * (m.position < 0.07)), shape


def paint_pelvic(m):
    """These catch the full light from above and are painted as dark as they are to look."""
    return glass(m, (138, 150, 153), (166, 178, 181), 0.94)


def paint_caudal(m):
    """Greyish olive, with a dusky hind edge that is darkest at the tips of the lobes."""
    outer = np.abs(m.position - 0.5) * 2
    colour, shape = glass(m, (202, 212, 198), (160, 172, 158), 0.985)
    colour = mix(colour, (164, 174, 154), 0.7 * step(0.35, 0.0, m.along))
    colour = mix(colour, (84, 92, 96), step(0.66, 1.0, m.along) * (0.50 + 0.30 * outer))
    return mix(colour, (130, 140, 130), 0.6 * (outer > 0.93)), shape


PAINTERS = {"spines": paint_spines, "dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, tone in (("mouth", (168, 140, 134)), ("gills", (116, 104, 108))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = tone, True
    # From afar the eye is a plain square, whose corners show the head around it.
    x, y = LAYOUT["eye"]
    around = np.zeros((HEIGHT, WIDTH), bool)
    around[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    around &= ~alpha
    height = np.broadcast_to((y + EYE_SIZE / 2 - np.arange(HEIGHT) - 0.5)[:, None] / (EYE["radius"] * EYE_DENSITY), around.shape)
    colour[around] = ramp(height, [0.4, 0.9], [(224, 234, 236), (142, 156, 138)])[around]
    alpha |= around
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, shape = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], shape[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in the shoal: the pectoral fins scull, the tail barely moves.
    idle = animkit.Clip(2.5, 75)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 45), ("tail", 2.8, 95), ("caudal_fin", 5.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 17 * sine(phase, 3, l)), s * 12 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 + 2.0 * sine(phase, 2), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 4 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 2, 60), 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second, the front of the slender body stiff, the wave growing towards the tail.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", 1.3, 0), ("rear", 4.4, 50), ("tail", 7.8, 100), ("caudal_fin", 11.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (10 - 3 * sine(phase, 2, l)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (7, sign * 4, 0))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, wide; the spines folded down, the paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 3.0, 0), ("rear", 9.0, 50), ("tail", 14.0, 100), ("caudal_fin", 18.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 9, 0))
    dart.hold("dorsal_fin_1", "rotation", (-34, 0, 0))
    dart.hold("dorsal_fin_2", "rotation", (-12, 0, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its side. Bursts in which head and tail curl up off the ground and slap back,
    # then a short pause with a twitch.
    flop = animkit.Clip(1.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 5.0 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 10), ("rear", -17), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = grid()
    squares = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * squares[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
