"""Marbled hatchetfish (Carnegiella strigata): model, texture and animations.

    python tools/species/marbled_hatchetfish.py            writes the three asset files
    python tools/species/marbled_hatchetfish.py --layout   writes a texture that shows the layout instead

An adult of 4 cm total length at real size: 16 units to the block, so 0.64 units from the chin to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the foremost point, `y` the height above the tip of the snout, which itself
lies at SNOUT above the entity's origin. Proportions are measured from a photograph of a living fish.

The body is the blade of a hatchet: a nearly straight back, and below it the deep keel that holds the
muscles of the wing-like pectoral fins. So the rings of the skin are not upright but open like a fan
around the breast, which gives its edge a round outline with few faces.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "marbled_hatchetfish"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.64
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.2           # texels per percent
EYE_DENSITY = 3.0
KEEL = -31.4            # the lowest point of the breast
SNOUT = 0.03 / UNIT - KEEL


def z(d):
    return d - 50.0


JOINTS = (47.0, 70.0, 75.5)      # body | rear | tail | caudal fin: where the bones turn
POINTS = 6      # of a half ring
WIDEST = 3      # index of the point the texture is anchored at; on the head the corner of the mouth

# Half rings from the middle of the back to the edge of the keel: (d, height, half width) of each point.
TIP = [(2.1, 2.35, 0), (2.0, 2.25, 0.9), (1.7, 1.8, 1.6), (1.4, 1.0, 1.9), (1.4, 1.0, 0.9), (1.4, 1.0, 0)]
CORNER = [(4.4, 2.75, 0), (4.4, 2.50, 1.6), (4.3, 1.45, 2.9), (4.0, -4.10, 3.3), (3.3, -6.40, 2.0), (2.7, -7.4, 0)]
CHEEK = [(15.5, 4.05, 0), (15.5, 3.55, 2.5), (15.5, 2.0, 4.6), (15.5, -6.0, 5.2), (12.4, -15.5, 3.9), (9.5, -24.6, 0)]
EYE = dict(d=8.6, y=-0.95, radius=3.25)
EYE_RING = [(8.6, 3.35, 0), (8.6, 2.95, 2.1), None, None, (6.6, -11.4, 3.1), (4.9, -14.9, 0)]    # None: on the flat of the cheek
TRUNK = [
    [(24, 4.60, 0), (24, 3.90, 2.8), (24, 0.9, 5.0), (23.5, -7.0, 5.6), (20.5, -19.5, 3.9), (17.5, -30.1, 0)],
    [(33, 4.55, 0), (33, 3.85, 2.7), (33, 0.55, 4.9), (32.5, -7.0, 5.4), (30.0, -19.5, 3.6), (27.5, KEEL, 0)],
    [(42, 4.15, 0), (42, 3.45, 2.5), (42, -0.7, 4.4), (41.5, -7.0, 4.7), (39.5, -18.0, 3.0), (37.5, -28.6, 0)],
    [(50, 3.65, 0), (50, 3.00, 2.1), (50, -2.25, 3.6), (49.0, -7.0, 3.8), (46.5, -15.6, 2.4), (43.8, -23.7, 0)],
    [(55, 3.25, 0), (55.2, 2.50, 1.7), (55.8, -3.4, 2.9), (56.0, -7.0, 3.1), (55.8, -11.6, 2.0), (55.2, -16.3, 0)],
    [(61.8, -0.9, 0), (62, -1.30, 1.2), (62.4, -4.25, 2.2), (62.5, -6.8, 2.35), (62.5, -9.3, 1.5), (62.5, -12.0, 0)],
    [(70, -2.00, 0), (70, -2.35, 1.0), (70, -4.5, 1.75), (70, -6.1, 1.8), (70, -7.5, 1.2), (70, -8.7, 0)],
    [(75.5, -1.60, 0), (75.5, -1.95, 0.7), (75.5, -4.35, 1.25), (75.5, -5.8, 1.3), (75.5, -7.4, 0.8), (75.5, -8.6, 0)],
    [(79.4, -0.6, 0), (78.6, -1.5, 0), (77.8, -3.4, 0), (77.6, -5.0, 0), (78.6, -7.9, 0), (79.4, -9.0, 0)],    # a sharp edge on the fin
]


def ring_of(points):
    return np.array([(w, SNOUT + y, z(d)) for d, y, w in points], float)


def rings():
    corner, cheek = ring_of(CORNER), ring_of(CHEEK)
    eye = ring_of([point or (0, 0, 0) for point in EYE_RING])
    # Between the points 2 and 3 the side of the head stays flat, so that the eye can sit on it.
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - CORNER[k][0]) / (CHEEK[k][0] - CORNER[k][0])
    return [ring_of(TIP), corner, eye, cheek, *map(ring_of, TRUNK)]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 7, 10, 11
BACK = ([p[0][0] for p in (TIP, CORNER, EYE_RING, CHEEK, *TRUNK)], [p[0][1] for p in (TIP, CORNER, EYE_RING, CHEEK, *TRUNK)])
EDGE = ([p[-1][0] for p in (CORNER, EYE_RING, CHEEK, *TRUNK)], [p[-1][1] for p in (CORNER, EYE_RING, CHEEK, *TRUNK)])


def top(d):
    return np.interp(d, *BACK)


def bot(d):
    return np.interp(d, *EDGE)


def mouth(d):
    """Height of the line where the jaws meet: it opens upwards and falls steeply to its corner."""
    return np.interp(d, [TIP[3][0], CORNER[3][0]], [TIP[3][1], CORNER[3][1]])


EYE_RIM = 1.06      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (178, 2), "jaw": (240, 2), "mouth": (240, 30), "anal": (178, 66),
          "pectoral": (2, 97), "dorsal": (92, 97), "eye": (130, 98), "pelvic": (156, 100)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


# The rays are fewer than in life, or there would be no room for the clear membrane between them.

def dorsal_rays():
    """Short and far back, on the slope down to the tail stalk."""
    tips = spread([(65.6, 7.6), (66.9, 5.0), (67.2, 2.0), (66.6, -0.4)], 5)
    return [((d, SNOUT + float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(55.4, 62.0, 5), tips)]


def anal_rays():
    """Long, along the whole rising underside: highest in front, then evenly lower."""
    tips = spread([(51.2, -28.2), (54.0, -26.4), (59.0, -22.2), (64.0, -18.0), (69.0, -14.2), (72.2, -10.8)], 13)
    return [((d, SNOUT + float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(45.6, 70.6, 13), tips)]


def caudal_rays():
    """Deeply forked; the lower lobe is a little longer and rounder."""
    rays = []
    for t in np.linspace(-1, 1, 13):    # from the lower lobe to the upper one
        far = np.interp(t, [-1, -0.8, -0.55, -0.3, 0, 0.3, 0.55, 0.8, 1], [97.0, 100.0, 97.0, 91.6, 86.4, 90.0, 94.0, 97.4, 96.4])
        high = np.interp(t, [-1, -0.8, -0.55, -0.3, 0, 0.3, 0.55, 0.8, 1], [-13.4, -11.0, -7.8, -5.4, -3.4, 0.6, 5.2, 9.6, 10.8])
        rays.append(((77.0, SNOUT - 4.8 + 3.7 * t), (far, SNOUT + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. A pointed wing."""
    tips = spread([(37.0, 0.6), (33.4, -2.6), (27.6, -5.6), (21.0, -7.8), (14.6, -8.4), (9.6, -7.4)], 9)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.7, -1.7, 9), tips)]


def pelvic_rays():
    tips = [(4.4, 1.0), (4.6, -0.6), (3.4, -1.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.7, -0.7, 3), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 4], pad=0.6, embed=1.6),
        "anal": Fin(anal_rays(), [0, 3, 12], pad=0.6, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12], pad=0.6, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 3, 8], pad=0.6, embed=1.6),
        "pelvic": Fin(pelvic_rays(), [0, 2], pad=0.5, embed=0.8),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def across(along, towards):
    """The direction in the plane of a fin that looks most towards a given one."""
    return unit(np.cross(np.cross(along, towards), along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.9, SNOUT - 4.4, z(19.0)])
PECTORAL_ALONG = unit([0.44, 0.52, 0.73])
PECTORAL_ACROSS = across(PECTORAL_ALONG, [0.25, 0.62, -0.60])
PELVIC_ORIGIN = np.array([0.55, SNOUT - 24.4, z(42.2)])
PELVIC_ALONG = unit([0.25, -0.50, 0.80])
PELVIC_ACROSS = across(PELVIC_ALONG, [0.40, -0.90, 0])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, SNOUT + float(top(d) + bot(d)) / 2, z(d))
    model.bone("root", None, (0, SNOUT - 9, 0))
    body = model.bone("body", "root", (0, SNOUT - 9, z(33)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, SNOUT + CORNER[3][1], z(CORNER[3][0])))
    model.bone("dorsal_fin_2", "rear", (0, SNOUT + float(top(55.4)), z(55.4)))
    model.bone("anal_fin", "rear", (0, SNOUT + float(bot(45.6)), z(45.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed behind by larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # a face looks away from the middle plane at the height of the widest part of the body
        heart = (0, SNOUT + (1.0 if i < 1 else np.clip(np.mean([p[1] for p in points]) - SNOUT, *((-12, 0) if i < FIRST_REAR else (-6, -4)))), float(np.mean([p[2] for p in points])))
        mesh.add(points, [uv + corner for uv in flat], inside=heart, island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3, 5) if j != 1], [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in (0, 2, 3, 5)],
                 outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, -0.5), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5]], patch(3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = [0, 2, 3, 4, 5] if index == FIRST_REAR else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), 0])
        inner = (ring - centre) * (0.72, 0.92, 1) + centre - (0, 0, 2.0)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0)], inside=(0, centre[1], ring[:, 2].mean()), island="skin", mirrored=True)

    # Lower jaw: it forms the front of the head and stands ahead of the upper one.
    front = ring_of([(1.3, 0.95, 1.8), (0.4, -0.8, 1.45), (0.0, -1.1, 0)])
    back = (hinge[3:] - hinge[4]) * 1.02 + hinge[4] - (0, 0.05, 0.05)
    chin = Loft([front, back], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.5, z(3.2)), island="jaw", attrs=attrs, mirrored=side < 0)
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0.5), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2] + 0.4)), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, over in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side, whichever way they lean
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, over, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.021)
    # From afar the snout is closed by one face a side. It ends where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    for side in (1, -1):
        model.far["body"].add([p * (side, 1, 1) for p in (tip[0], tip[WIDEST], chin_tip)], [loft.flat[0][0] + corner + (1, 1)] * 3,
                              outward=(0, 0, -1), island="skin", mirrored=True)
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
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["y"], z(EYE["d"])])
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

    foot, dome = circle(EYE_RIM, -0.5), circle(0.78, 0.6)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.16, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

OLIVE = ([0.0, 0.35, 0.75, 1.0], [(112, 100, 52), (136, 122, 62), (150, 134, 70), (172, 152, 84)])   # from the back down to the gold line
GOLD = (252, 222, 134)
DARK = (54, 42, 36)
BROWN = (112, 86, 60)
DUSK = (134, 124, 114)

# Centre and half breadth of the gold line, and of the dark line below it.
LINE_D = [11.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 77.0]
GOLD_Y = [1.7, 1.7, 1.7, 1.7, 1.6, 1.2, 0.5, -0.4, -1.3, -2.3, -3.0, -3.5, -3.5, -3.3]
GOLD_W = [0.55, 0.7, 0.7, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0]
DARK_W = [0.7, 0.75, 0.7, 0.65, 0.65, 0.7, 0.75, 0.8, 0.8, 0.8, 0.85, 0.95, 1.1, 1.2]
# The marbling: dark bands that rise from the keel and lean back, as (places, half breadths, strength).
BANDS = [
    ([(3.9, -7.0), (5.1, -9.6), (5.6, -12.6)], [0.7, 0.7, 0.4], 0.8),
    ([(17.0, -10.2), (13.4, -12.4), (10.2, -16.4), (7.0, -21.0)], [0.6, 1.2, 1.5, 1.5], 1.0),
    ([(26.0, -10.4), (22.0, -10.0), (17.0, -10.2)], [0.5, 0.7, 0.6], 0.8),
    ([(24.5, -6.3), (20.0, -6.4), (15.0, -5.8)], [0.6, 0.8, 0.5], 0.8),
    ([(47.0, -8.0), (38.0, -8.4), (32.0, -11.4), (27.0, -16.6), (22.5, -22.4), (17.0, -28.4), (15.4, -31.0)], [2.0, 1.7, 2.2, 2.6, 2.9, 3.2, 3.2], 1.0),
    ([(41.0, -14.2), (35.0, -17.2), (30.6, -21.6), (25.0, -27.4), (22.0, -31.6)], [0.5, 1.2, 1.5, 1.7, 1.6], 0.95),
    ([(34.0, -4.6), (40.0, -4.9), (46.0, -5.8), (52.0, -6.9)], [0.6, 0.8, 0.8, 0.8], 0.9),
    ([(69.0, -8.2), (62.0, -10.8), (55.0, -14.4), (48.0, -18.8), (42.6, -23.2), (35.6, -29.8)], [0.8, 1.0, 1.1, 1.2, 1.5, 1.7], 1.0),
    ([(77.0, -7.4), (71.0, -7.2), (66.0, -7.0), (58.0, -8.0), (52.0, -9.6), (46.0, -11.8)], [1.6, 1.6, 1.3, 1.9, 1.7, 0.6], 0.8),
]


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales():
    """The free edges of the scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def bands(d, y):
    """How dark the marbling is at each place, 0 to 1. Its edges wander a little, as they are made of spots."""
    ragged = 1.1 * (noise(d * 0.75, y * 0.75, 5) - 0.5)
    dark = np.zeros(np.shape(d))
    for places, breadth, strength in BANDS:
        away, along = polyline_distance(d, y, places)
        half = np.interp(along, np.linspace(0, 1, len(places)), breadth)
        dark = np.maximum(dark, strength * step(0.35, -0.35, away - half - ragged))
    return dark


def paint_skin(attrs):
    _, y, d, _, _, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    edge = scales() & (d > 17)
    # Below the lines the flank is a mirror: white silver, bluer and rosier in broad patches.
    depth = step(-2.0, -30.0, y)
    colour = ramp(depth, [0, 0.3, 0.65, 1.0], [(236, 226, 190), (220, 236, 230), (212, 238, 250), (232, 248, 255)])
    patches = noise(d * 0.16 + y * 0.05, y * 0.13 - d * 0.04, 11) - 0.5
    colour = mix(colour, (156, 204, 244), 1.3 * np.maximum(patches, 0) * step(17, 22, d))
    colour = mix(colour, (255, 236, 222), 1.2 * np.maximum(-patches, 0))
    colour = mix(colour, (184, 178, 166), 0.40 * step(44, 58, d) * (y > -20))
    colour = colour * (1 - 0.055 * edge)[..., None]
    # the marbling
    dark = bands(d, y)
    tone = mix(plain(DARK, d), (72, 66, 72), 0.8 * noise(d * 0.5, y * 0.5, 8))
    colour = mix(colour, BROWN, 0.9 * step(0.0, 0.55, dark))
    colour = mix(colour, tone, step(0.45, 0.9, dark))
    colour = colour * (1 + 0.10 * (edge & (dark > 0.6)))[..., None]
    # back, gold line and dark line, one below the other
    gold, half, under = (np.interp(d, LINE_D, values) for values in (GOLD_Y, GOLD_W, DARK_W))
    back = ramp(step(top(d) + 0.0, gold, y), *OLIVE)
    back = back * (1 - 0.13 * edge)[..., None]
    back = mix(back, (92, 78, 46), 0.55 * step(0.60, 0.72, noise(d * 0.45, y * 0.6, 21)))
    colour = np.where((y > gold)[..., None], back, colour)
    behind = d > 11
    colour = np.where((behind & (y <= gold - half) & (y > gold - half - 2 * under))[..., None], mix(plain(DARK, d), BROWN, 0.35 * edge), colour)
    colour = np.where((behind & (np.abs(y - gold) <= half))[..., None], mix(plain(GOLD, d), (226, 186, 98), 0.55 * edge), colour)
    # the root of the tail fin: dark, with a pale golden patch above and below
    colour = mix(colour, (112, 92, 58), 0.8 * step(75.8, 76.6, d))
    return paint_face(colour, d, y)


def paint_face(colour, d, y):
    """Snout, cheek and gill cover."""
    crown = mix(plain((132, 116, 62), d), (110, 100, 62), step(9, 3, d))
    colour = np.where(((d < 11.5) & (y > 1.3))[..., None], crown, colour)
    snout = (d < 5.4) & (y <= 1.6) & (y > -8)
    colour = np.where(snout[..., None], mix(plain((170, 160, 130), d), (214, 210, 196), step(0.0, -4.0, y)), colour)
    colour = np.where(((d < 2.6) & (y > 0.6))[..., None], (200, 186, 140), colour)     # pale lip
    # cheek: a bright silver plate under the eye, a rosy gill cover behind it, its dark edge
    plate, _ = polyline_distance(d, y, [(6.6, -5.6), (10.0, -5.0), (13.0, -2.6)])
    rosy = (d > 9) & (d < 17.2 - 0.14 * (y + 1) ** 2) & (y < 0.0) & (y > -6.8 - 0.05 * (d - 13))
    colour = np.where(rosy[..., None], mix(plain((206, 146, 128), d), (188, 150, 96), step(-3.5, -0.5, y)), colour)
    colour = mix(colour, (244, 240, 232), step(1.0, 0.6, plate))
    crease, _ = polyline_distance(d, y, [(16.4, 0.4), (17.2, -1.8), (16.4, -4.2), (13.6, -6.6), (9.0, -7.5), (5.6, -7.0)])
    colour = mix(colour, (86, 62, 52), 0.85 * step(0.75, 0.40, crease))
    cleft, _ = polyline_distance(d, y, [(1.4, 1.0), (4.0, -4.1)])
    return mix(colour, (72, 60, 50), 0.75 * (cleft < 0.35))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(step(1.0, -6.5, y), [0.0, 0.2, 0.45, 0.8, 1.0], [(214, 202, 160), (196, 186, 156), (190, 180, 156), (112, 94, 76), (84, 68, 58)])
    return mix(colour, (72, 60, 50), 0.6 * (k < 0.12))


def paint_eye(attrs):
    """Large black pupil in a bright golden ring; the rest of the iris is dusky olive."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.8, -0.2, 0.6], [(196, 178, 134), (142, 120, 76), (92, 80, 48)])
    colour = np.where((radius < 0.80)[..., None], ramp(height, [-0.7, 0.0, 0.7], [(255, 246, 204), (252, 216, 122), (224, 160, 70)]), colour)
    colour = np.where((radius < 0.49)[..., None], (10, 10, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.6), np.abs(b - 0.7)) < 0.36)[..., None], (244, 250, 255), colour)


GLASS = ([0.0, 0.25, 1.0], [(150, 146, 128), (186, 194, 192), (214, 226, 230)])
DULL = ([0.0, 0.25, 1.0], [(140, 138, 124), (150, 156, 154), (166, 176, 180)])      # it lies flat in the light from above
WING = ([0.0, 0.25, 1.0], [(178, 154, 96), (178, 170, 138), (190, 200, 200)])
RAY = 0.50                      # half the breadth of a painted ray
LEAD = 0.95                     # breadth of the ray at the edge of a fin
CLEAR = 0.6                     # least breadth of a gap: a narrower one would fall apart into single texels


def paint_fin(m, colours=GLASS, lead=None, closed=0.45):
    """Pale rays; the membrane is as clear as glass, so towards the edge there is nothing between them. It stays closed
    up to the share `closed` and wherever a gap would be too narrow, a shade darker than the rays."""
    colour = ramp(m.along, *colours)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, colour * (0.78, 0.84, 0.88), near >= RAY)
    front, back = m.cell == 0, m.cell == m.count - 2
    edge = (front & (m.across * m.gap < LEAD)) | (back & ((1 - m.across) * m.gap < LEAD))
    if lead is not None:
        colour = mix(colour, lead, 0.75 * (front & (m.across * m.gap < LEAD)))
    room = m.gap - np.where(front | back, LEAD + RAY, 2 * RAY)
    return colour, m.inside & (m.along <= 1) & ((near < RAY) | (room < CLEAR) | (m.along < closed) | edge)


def paint_caudal(m, p, q):
    colour, alpha = paint_fin(m, closed=0.35)
    root = np.abs(q - SNOUT + 4.8)
    colour = mix(colour, (112, 92, 58), 0.8 * (p < 78.4))
    # a pale golden flame at the root of each lobe
    return np.where(((p > 76.9) & (p < 81.4 - 1.6 * np.abs(root - 3.4)) & (root > 2.0))[..., None], (255, 238, 176), colour), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (138, 98, 92), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, parts[name].rays)
        if name == "caudal":
            fin_colour, fin_alpha = paint_caudal(place, p, q)
        else:
            fin_colour, fin_alpha = paint_fin(place, WING, (128, 104, 62), 0.74) if name == "pectoral" else paint_fin(place, DULL if name == "pelvic" else GLASS)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering below the surface: the long pectoral fins beat all the time, the tail hardly moves.
    idle = animkit.Clip(2.0, 80)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.0, 40), ("tail", 3.5, 90), ("caudal_fin", 7.0, 140)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 30)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (-6 + 6 * sine(phase, 6, l + 80), s * (4 + 5 * sine(phase, 6, l + 60)), s * (-8 + 16 * sine(phase, 6, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.009 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three beats a second. The deep breast stays stiff, only what lies behind it bends.
    swim = animkit.Clip(0.6667, 36)
    animkit.yaw_wave(swim, [("body", 1.8, 0), ("rear", 6.0, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (-12 + 3 * sine(phase, 2, 90), s * 12, s * (-6 + 6 * sine(phase, 2, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: eight beats a second, dorsal fin folded, the wings pressed on.
    dart = animkit.Clip(0.25, 16)
    animkit.yaw_wave(dart, [("body", 3.6, 0), ("rear", 11.0, 50), ("tail", 14.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-30, sign * 30, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 6, 0))
    dart.hold("dorsal_fin_2", "rotation", (-22, 0, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT - 9) + 6.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-30, s * (30 - (12 if s > 0 else 0) * max(0.0, curl(phase))), 0))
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
