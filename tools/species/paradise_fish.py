"""Paradise fish (Macropodus opercularis), the wild form: model, textures and animations.

    python tools/species/paradise_fish.py            writes the model, the animations and both textures
    python tools/species/paradise_fish.py --layout   writes textures that show the layout instead

A male of 7 cm total length with the threads of his tail, at real size: 16 units to the block, so 1.12 units
from the snout to the tips of the tail. Everything below is written in percent of that length and scaled at the
very end: `d` is the distance behind the tip of the snout, `h` the height above it, `y` the height above the
entity's origin, where the snout lies at SNOUT. Outlines are averaged from photographs of three living males
from the side, one with all fins spread; the female's fins from two others.

One model carries two textures. The male is banded in turquoise and rust-red, and his dorsal, anal and tail
fin run out into long points; the female is brownish olive with the same bands hardly visible, and her
shorter fins are cut out of the same sheets.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "paradise_fish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.12
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 27.0            # height of the snout, with which the tips of pelvic and anal fin just clear the ground


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. An oblong fish: the forehead
# rises evenly to a long, almost straight back, the throat falls steeply, and the tail stalk is short and deep.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -0.8, 1.45),
    (1.6, 2.3, -2.9, 2.25),
    (3.4, 3.4, -5.0, 3.05),
    (8.4, 5.7, -9.6, 4.70),
    (15.0, 8.0, -14.0, 5.75),
    (23.0, 9.3, -16.7, 6.10),
    (31.0, 9.7, -17.4, 5.95),
    (38.0, 9.6, -17.1, 5.50),
    (44.0, 9.1, -16.3, 4.95),
    (53.0, 7.3, -14.4, 3.90),
    (60.0, 4.9, -12.5, 2.90),
    (66.0, 2.8, -11.0, 1.75),
    (71.5, 1.8, -10.4, 0.0),
])
MOUTH_CORNER = 3.4
SEAM = 44.0
JOINTS = (SEAM, 60.0, 66.0)       # body | rear | tail | caudal fin
AXIS = -4.4                       # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above and looks dull.
BODY_SHAPE = [(0.46, 0.045), (0.84, 0.190), (1.00, 0.62), (0.70, 0.900)]
REAR_SHAPE = [(0.46, 0.045), (0.82, 0.200), (1.00, 0.61), (0.66, 0.880)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.250), (1.00, 0.59), (0.74, 0.870)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small and turned up, so that it drops steeply from the tip."""
    return SNOUT + 0.4 - np.asarray(d) * 3.0 / MOUTH_CORNER


def section(d, shape):
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.74 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.1):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 15.0
EYE = dict(d=8.3, y=SNOUT + 0.0, radius=2.8)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.54, 0.03), (0.90, 0.18), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section(CHEEK_AT, [(0.48, 0.045), (0.85, 0.185), (1.0, 0.63), (0.70, 0.90)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.54, 0.035), (0.88, 0.15), (1.0, 0.66), (0.70, 0.88)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(71.5, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-3.0, -1.6, 0.0, 0.5, -1.2, -3.0)
    tip = snout(0.0, [(0.50, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [tip, snout(1.6, [(0.50, 0.06), (0.88, 0.30)]), corner, eye, cheek, section(23, BODY_SHAPE), section(33, BODY_SHAPE),
            section(JOINTS[0], REAR_SHAPE), section(53, REAR_SHAPE), section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (262, 2), "eye": (386, 2), "jaw": (420, 2), "mouth": (440, 2), "pectoral": (386, 40),
          "pelvic": (440, 40), "dorsal": (262, 120), "anal": (2, 130)}
PATCH = 6  # side of the plain patch for the inside of the mouth


# The fins on the midline, in (d, h), with the edges of the male. Both begin low, rise slowly along the back and
# the belly, and run out behind into a long point over and under the tail, with a hollow hind edge.
DORSAL_EDGE = [(34.4, 10.4), (37, 12.0), (42, 13.6), (49, 14.6), (57, 15.4), (64, 16.6), (72, 18.6), (80, 20.4), (88, 21.6), (80, 17.0), (73, 12.4), (68, 8.0), (64.6, 4.6)]
ANAL_EDGE = [(28.8, -17.8), (32, -20.0), (38, -21.4), (46, -22.2), (54, -22.8), (62, -23.4), (70, -24.4), (80, -25.6), (91, -26.4), (81, -21.8), (74, -17.8), (69.4, -14.2), (66.6, -11.9)]
# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of a fin meet
# on the upright line through the joint, about which they turn.
DORSAL_1 = [[(32.6, 6.4), (SEAM, 6.0), (SEAM, 15.2), (33.6, 11.6)]]
DORSAL_2 = [[(SEAM, 6.0), (57, 3.0), (60, 17.0), (SEAM, 15.2)], [(57, 3.0), (65.6, 2.0), (74.6, 12.6), (60, 17.0)], [(60, 17.0), (74.6, 12.6), (89.6, 22.4), (77, 21.0)]]
ANAL_1 = [[(27.6, -13.6), (SEAM, -12.6), (SEAM, -23.2), (29.0, -20.4)]]
ANAL_2 = [[(SEAM, -12.6), (58, -9.4), (62, -24.6), (SEAM, -23.2)], [(58, -9.4), (67.4, -9.4), (76, -17.9), (62, -24.6)], [(62, -24.6), (76, -17.9), (92.6, -26.6), (81, -26.8)]]


def smooth(points, rounds=1):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        cut = np.stack([p[:-1] * 0.75 + p[1:] * 0.25, p[:-1] * 0.25 + p[1:] * 0.75], axis=1).reshape(-1, 2)
        p = np.concatenate([p[:1], cut, p[-1:]])
    return p


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def fin_rays(edge, line, start, end, count):
    """Rays from evenly spaced places on the body to places on the edge of the fin, of which one is its point."""
    tip = int(np.argmax([d for d, _ in edge]))
    before = round((count - 1) * 0.70)
    tips = np.concatenate([spread([*smooth(edge[:tip]), edge[tip]], before + 1), spread([edge[tip], *smooth(edge[tip + 1:])], count - before)[1:]])
    return [((d, float(OUTLINE(line, d))), tuple(place)) for d, place in zip(np.linspace(start, end, count), tips)]


# The shorter, blunt fins of the female.
FEMALE_EDGE = {"dorsal": [(34.4, 10.2), (37, 11.4), (42, 12.6), (49, 13.2), (57, 13.6), (64, 13.8), (70, 13.6), (73.4, 12.8), (72.0, 10.4), (68.4, 7.0), (64.6, 4.0)],
               "anal": [(28.8, -17.8), (32, -19.4), (38, -20.4), (46, -20.8), (54, -21.0), (62, -21.2), (69, -21.2), (73.6, -20.4), (73.0, -17.8), (70.0, -14.6), (66.8, -11.6)]}
RAYS = {"dorsal": fin_rays(DORSAL_EDGE, "top", 34.0, 63.6, 14), "anal": fin_rays(ANAL_EDGE, "bot", 28.4, 65.8, 16)}


def caudal_rays():
    """Forked like a lyre: the rays near the outer edges run out into threads."""
    upper = [(77, 6.2), (90, 10.6), (100, 12.0), (93.4, 7.8), (87.0, 2.6), (84.2, -1.0)]
    tips = [*upper, (83.2, AXIS), *((d, 2 * AXIS - h) for d, h in reversed(upper))]
    return [((67.0, h), (a, b)) for h, (a, b) in zip(np.linspace(1.6, -10.4, 13), tips)]


# Its faces reach only a little beyond that outline, so that the threads end where the fish does.
CAUDAL = [[(64.6, 3.0), (89.4, 11.6), (100.4, 12.6), (92.6, 4.4)], [(64.6, 3.0), (92.6, 4.4), (87.0, -1.2), (64.6, -1.8)], [(64.6, -1.8), (87.0, -1.2), (87.0, 2 * AXIS + 1.2), (64.6, 2 * AXIS + 1.8)]]
CAUDAL += [[(d, 2 * AXIS - h) for d, h in face] for face in CAUDAL[:2]]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q. Rounded."""
    tips = [(11.0, 3.4), (12.4, 2.0), (12.8, 0.3), (12.2, -1.5), (10.8, -3.0), (8.6, -4.1), (6.0, -4.5)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


PELVIC_LENGTH = 21.0


def pelvic_rays():
    """A small blade whose first ray is a long thread."""
    return [((0.0, 1.2), (PELVIC_LENGTH, 0.8)), ((0.0, -1.5), (PELVIC_LENGTH - 5, -2.4))]


def fins():
    return {"pectoral": Fin(pectoral_rays(), [0, 3, 6], pad=0.4, embed=1.4),
            "pelvic": Fin(pelvic_rays(), [0, 1], pad=0.4, embed=1.4)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.8, SNOUT - 7.4, z(23.0)])
PECTORAL_ALONG = unit([0.44, -0.12, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8, SNOUT - 15.8, z(23.0)])
PELVIC_ALONG = unit([0.16, -0.50, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.25, 0, -1]), PELVIC_ALONG))


def corner_of(name, faces):
    """Where the origin of a flat part lies on the texture: a whole number of texels."""
    every = np.concatenate(faces)
    return np.array([LAYOUT[name][0] - np.floor(every[:, 0].min() * DENSITY), LAYOUT[name][1] + np.ceil(every[:, 1].max() * DENSITY)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, z(34)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    # Both parts of a long fin turn about the same point on the joint, so they can never part.
    for part, parent in (("dorsal_fin_1", "body"), ("dorsal_fin_2", "rear"), ("anal_fin_2", "body"), ("anal_fin", "rear")):
        model.bone(part, parent, (0, float((bot if "anal" in part else top)(SEAM)), z(SEAM)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        model.bone(f"pelvic_{side}", "body", PELVIC_ORIGIN * (sign, 1, 1))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = model.skin_corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_TAIL else [0, 2, 3, 5] if index < FIRST_CAUDAL else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), 0])
        inner = (ring - centre) * (0.76, 0.90, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.4, 0), flat[k], flat[k + 1], flat[k + 1] - (4.4, 0)], inside=(0, centre[1], ring[k, 2]), island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.9, z(2.8)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins on the midline.
    def flat_part(mesh, name, faces, every):
        start = corner_of(name, every)
        for face in faces:
            mesh.add([(0, SNOUT + h, z(d)) for d, h in face], [start + (d * DENSITY, -h * DENSITY) for d, h in face], outward=(-1, 0, 0), island=name, attrs=face)
    flat_part(model.mesh("dorsal_fin_1"), "dorsal", DORSAL_1, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", DORSAL_2, DORSAL_1 + DORSAL_2)
    flat_part(model.mesh("anal_fin_2"), "anal", ANAL_1, ANAL_1 + ANAL_2)
    flat_part(model.mesh("anal_fin"), "anal", ANAL_2, ANAL_1 + ANAL_2)
    parts = fins()
    flat_part(caudal, "caudal", CAUDAL, CAUDAL)
    for side in ("right", "left"):
        # lit from their upper side: hanging down as they do, the other one would always be dark
        for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name,
                               outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")

    add_far(model, loft, corner, eye)
    return to_size(model), parts


def add_far(model, loft, corner, eye):
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.022)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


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

    foot, dome = circle(EYE_RIM, -0.5), circle(0.78, 0.65)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.06, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; body and fins
# use the same (d, h). The game halves the light on a flank that faces east or west, so the colours are painted
# lighter than in the photographs.

GILL_EDGE = ([-14.0, -11.5, -8.0, -4.0, -0.5, 2.5, 5.5, 9.0], [15.0, 18.6, 21.2, 22.3, 21.9, 20.6, 18.4, 14.0])     # h, d
ROW = 2.0                       # height of a row of scales: six texels
COLUMN = 2.0                    # length of a scale: six texels
BAR_START, BAR_PITCH = 21.4, 4.85
SPOT = (19.2, -3.7)             # the mark on the gill cover


def scale_place(d, h):
    """Row and column of the scale at a place, and where on it that place lies: 0..1 from the front, -1..1 across."""
    row = np.floor(h / ROW)
    across = (h / ROW - row - 0.5) * 2
    along = d / COLUMN + 0.5 * (row % 2) + 0.34 * across ** 2      # hind edges are round
    return row, np.floor(along), along % 1.0, across


def bars(d, h):
    """How much of the turquoise bars is at a place, 0..1: ten upright bars, narrower than the ground between them on
    the front, wider behind. They follow the scales, so that their edges are toothed, and wander a little."""
    row, column, along, across = scale_place(d, h)
    lean = d + 0.10 * (h + 4) + 0.9 * (noise(d * 0.16, h * 0.22, 4) - 0.5)
    phase = (lean + 0.55 * (cell_random(row, np.floor(lean / BAR_PITCH), 7) - 0.5) - BAR_START) / BAR_PITCH
    number, within = np.floor(phase), phase % 1.0
    wide = np.interp(d, [22, 34, 68], [0.40, 0.46, 0.50]) + 0.09 * (1 - 2 * np.abs(across))
    wide = wide + 0.16 * (cell_random(row, column, 15) - 0.5)
    return ((within < wide) & (number >= 0) & (number <= 9)).astype(float), number


def scale_edges(d, h):
    """1 on the round hind edge of a scale, 0 on the scale."""
    _, _, along, across = scale_place(d, h)
    return ((along > 0.80) & (np.abs(across) < 0.95)).astype(float)


def trunk_male(d, h, t):
    bar, number = bars(d, h)
    row, column, along, across = scale_place(d, h)
    edge = scale_edges(d, h)
    ground = ramp(d, [22, 36, 70], [(226, 146, 98), (236, 118, 68), (238, 102, 56)])
    tint = (0.93 + 0.14 * cell_random(row, column, 31))[..., None]
    ground = ground * tint * (1 - 0.15 * edge)[..., None]
    # turquoise, a little greener in front and towards the belly, with a bright heart on every scale
    glow = ramp(d + 0.6 * h, [16, 34, 60], [(126, 226, 196), (100, 228, 220), (92, 214, 244)])
    glow = mix(glow, (186, 255, 250), 0.50 * ((along > 0.20) & (along < 0.66) & (np.abs(across) < 0.55)))
    glow = glow * tint * (1 - 0.22 * edge)[..., None]
    strong = np.interp(d, [21, 27, 33], [0.45, 0.80, 1.0]) * step(1.02, 0.86, t)
    colour = mix(ground, glow, bar * strong)
    # breast and belly before the anal fin are pale and greyish
    breast = step(0.70, 0.90, t + 0.012 * (28 - d)) * step(44, 30, d)
    colour = mix(colour, (212, 188, 176), 0.80 * breast)
    # the back is olive-brown, every scale with a dark edge; the bars fade into it
    back = mix(np.broadcast_to(np.array((158, 134, 92), float), colour.shape), (92, 82, 62), 0.60 * edge)
    back = mix(back, (112, 124, 100), 0.45 * bar)
    return mix(colour, back, step(0.36, 0.17, t + 0.012 * (0.5 - along) - 0.0016 * (d - 40)) * np.interp(d, [50, 62, 71], [1.0, 0.95, 0.70]))


def trunk_female(d, h, t):
    """Brownish olive, paler below, with the male's bars as a slightly greener shade."""
    bar, _ = bars(d, h)
    edge = scale_edges(d, h)
    colour = ramp(t, [0.0, 0.12, 0.28, 0.52, 0.78, 1.0], [(140, 122, 82), (162, 142, 98), (214, 184, 132), (238, 206, 154), (252, 226, 180), (255, 238, 204)])
    colour = mix(colour, (240, 178, 126), 0.40 * step(34, 60, d) * step(0.15, 0.35, t))
    show = step(22, 32, d) * step(0.06, 0.26, t) * step(1.0, 0.84, t)
    colour = mix(colour, (158, 178, 144), 0.66 * bar * show)
    return colour * (1 - np.interp(t, [0, 0.3, 0.6, 1], [0.24, 0.17, 0.10, 0.05]) * edge)[..., None]


def paint_head(form, d, h, t):
    male = form == "male"
    if male:    # olive-brown above, greyish rose on cheek and throat
        colour = ramp(t, [0.0, 0.16, 0.32, 0.50, 0.75, 1.0], [(140, 118, 82), (156, 132, 92), (186, 158, 120), (214, 184, 160), (232, 200, 188), (224, 194, 188)])
    else:
        colour = ramp(t, [0.0, 0.16, 0.32, 0.50, 0.75, 1.0], [(140, 122, 82), (160, 140, 96), (206, 180, 130), (238, 214, 166), (252, 234, 198), (252, 238, 212)])
    colour = colour * (0.95 + 0.10 * noise(d * 0.5, h * 0.5, 21))[..., None]
    # dark speckles on forehead and nape
    speck = step(0.60, 0.68, noise(d * 1.15, t * 34, 12)) * step(0.03, 0.06, t)
    colour = mix(colour, (78, 66, 48), 0.66 * speck * step(0.42, 0.30, t) * step(3.5, 6.5, d))
    away = np.hypot((d - SPOT[0]) / 1.75, (h - SPOT[1]) / 2.25)
    red = (238, 98, 44) if male else (204, 140, 92)
    # the glowing cheek: from behind the eye to the mark, with two dark lines through it
    glow = step(1.0, 0.62, np.hypot((d - 17.0) / 5.0, (h + 3.3) / 4.4))
    colour = mix(colour, red, (0.92 if male else 0.45) * glow)
    dark = (70, 58, 50) if male else (112, 92, 62)
    for line in ([(11.4, 0.6), (14.8, -0.8), (17.4, -2.2)], [(10.6, -3.0), (13.6, -4.4), (16.4, -5.6)]):
        far, along = polyline_distance(d, h, line)
        colour = mix(colour, dark, (0.72 if male else 0.50) * (far < 0.42 + 0.30 * (noise(d * 0.9, h * 0.9, 5) - 0.5) - 0.12 * along))
    # the edge of the preopercle
    plate, _ = polyline_distance(d, h, [(14.6, -2.6), (14.8, -6.4), (13.0, -9.6), (10.0, -11.0)])
    colour = mix(colour, colour * 0.80, 0.8 * step(0.70, 0.15, plate))
    # the mark: dark blue with a lighter heart, and the red edge of the gill cover behind it
    colour = mix(colour, (44, 78, 104) if male else (86, 100, 78), (1.0 if male else 0.80) * (away < 1.0))
    colour = mix(colour, (46, 150, 206) if male else (126, 172, 134), (0.95 if male else 0.7) * (np.hypot((d - SPOT[0] + 0.1) / 1.75, (h - SPOT[1] - 0.2) / 2.25) < 0.68))
    edge = np.interp(h, *GILL_EDGE)
    colour = mix(colour, (250, 122, 58) if male else (222, 170, 122), 0.95 * step(1.8, 0.6, h) * step(-8.4, -7.0, h) * (d > edge - 0.85))
    # a socket around the eye
    ring = np.hypot(d - EYE["d"], h - EYE["y"] + SNOUT) / EYE["radius"]
    colour = mix(colour, (96, 80, 58), 0.55 * step(1.40, 1.14, ring))
    # lips, nostril and mouth
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (184, 160, 150) if male else (190, 164, 124), 0.7 * ((h > cleft + 0.26) & (h < cleft + 1.1) & (d < 3.2)))
    black = (62, 50, 44)
    colour = mix(colour, black, 0.80 * ((np.abs(h - cleft) < 0.26) & (d < 3.6)))
    return mix(colour, black, 0.65 * ((np.abs(d - 4.3) < 0.36) & (np.abs(h - 1.9) < 0.34)))


def paint_skin(form, attrs, height):
    h, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    male = form == "male"
    edge = np.interp(h, *GILL_EDGE)
    trunk = trunk_male(d, height, t) if male else trunk_female(d, height, t)
    # the shadow behind the gill cover
    trunk = mix(trunk, (92, 70, 58) if male else (136, 116, 82), 0.75 * step(1.5, 0.4, d - edge) * step(-14, -11, h) * step(6, 4, h))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, h, t), trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    return colour * np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.95, 0.98, 1.0, 1.0, 1.0, 0.97])[..., None]


def paint_jaw(form, attrs):
    k = attrs[..., 3]
    tones = [(180, 156, 146), (202, 176, 166), (196, 172, 168)] if form == "male" else [(190, 164, 124), (218, 198, 158), (226, 212, 184)]
    return mix(ramp(k, [0.0, 0.8, 2.0], tones), (62, 50, 44), 0.6 * (k < 0.12))


def paint_eye(form, attrs):
    """A large black pupil in a thin golden ring; the iris around it is brown above and pale below."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.9, -0.2, 0.3, 0.9], [(216, 204, 172), (188, 166, 122), (138, 112, 74), (110, 88, 60)])
    colour = np.where((radius < 0.66)[..., None], (250, 206, 92) if form == "male" else (240, 212, 132), colour)
    colour = np.where((radius < 0.52)[..., None], (12, 10, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (84, 70, 52), colour)
    return np.where((np.maximum(np.abs(a + 0.60), np.abs(b - 0.66)) < 0.27)[..., None], (246, 248, 250), colour)


def cut(m, reach=1.0, scallop=0.04):
    """Outline of a fin: the rays stand out a little beyond the skin between them. `reach` shortens it."""
    return m.inside & (m.along <= reach * (1 - scallop * np.sin(np.pi * np.clip(m.across, 0, 1))))


def dots(m, way, pitch, size=0.24):
    """Dots between the rays in arcs across the fin, every second one set off by half a step."""
    place = way / pitch + 0.5 * (m.cell % 2)
    return (np.abs(place % 1.0 - 0.5) < size) & (m.across > 0.25) & (m.across < 0.75)


# What of the length of the male's rays the female's tail fills, from the first ray to the last.
FEMALE_TAIL = (np.arange(13) / 12, [0.95, 0.77, 0.60, 0.74, 0.92, 0.99, 1.0, 0.99, 0.92, 0.74, 0.60, 0.77, 0.95])


def within(d, h, outline):
    """Whether a place lies inside a closed line."""
    inside = np.zeros(np.shape(d), bool)
    for (a, b), (e, f) in zip(outline, [*outline[1:], outline[0]]):
        if b != f:
            inside ^= ((b > h) != (f > h)) & (d < (e - a) * (h - b) / (f - b) + a)
    return inside


def paint_midline(form, name, d, h):
    """Dorsal and anal fin of either sex."""
    upper = name == "dorsal"
    m = FinMap(d, h, RAYS[name])
    way = m.along * np.interp(m.position, [0, 0.3, 0.7, 1.0], [3, 9, 34, 5])
    edge = DORSAL_EDGE if upper else ANAL_EDGE
    if form == "female":
        edge = FEMALE_EDGE[name]
    line = smooth(edge[:-1]) if form == "female" else np.concatenate([smooth(edge[:9]), smooth(edge[8:])[1:]])
    root = (35, 5) if upper else (30, -12)
    alpha = within(d, h, [tuple(p) for p in line] + [(edge[-1][0], root[1] - 4 if upper else root[1] + 4), root])
    hem = polyline_distance(d, h, line)[0]
    if form == "female":
        colour = ramp(np.abs(h - OUTLINE("top" if upper else "bot", d)), [0.0, 4.0, 9.0], [(188, 164, 118), (214, 190, 142), (224, 202, 156)] if upper else [(222, 188, 136), (230, 196, 142), (228, 188, 128)])
        colour = mix(colour, colour * 0.74, 0.75 * (m.ray < 0.22))
        colour = mix(colour, (112, 98, 70), 0.42 * dots(m, way, 3.6) * upper)
        colour = mix(colour, (222, 224, 200), 0.6 * (hem < 0.42))
    else:
        if upper:       # blue-green with rows of dark spots
            colour = ramp(m.along, [0.0, 0.35, 1.0], [(146, 154, 116), (116, 206, 204), (120, 224, 248)])
            colour = mix(colour, (44, 66, 78), 0.80 * dots(m, way, 3.6, 0.25) * (hem > 0.8))
        else:           # blue; behind, rust-red shows between blue rays
            colour = ramp(m.along, [0.0, 0.4, 1.0], [(118, 176, 172), (90, 194, 228), (92, 204, 255)])
            colour = mix(colour, (226, 116, 66), 0.85 * step(0.42, 0.62, m.position) * step(0.98, 0.55, m.along) * (m.ray > 0.34))
            colour = mix(colour, (44, 74, 96), 0.55 * (m.ray > 0.62) * step(0.60, 0.40, m.position) * (m.along > 0.15))
        colour = mix(colour, (150, 224, 240), 0.55 * (m.ray < 0.20))
        colour = mix(colour, (196, 240, 246), 0.90 * (hem < 0.42))
    # below the skin of the body the sheet runs on, so that no gap opens at its root
    inner = (h < OUTLINE("top", np.clip(d, 33, 64)) + 0.5) if upper else (h > OUTLINE("bot", np.clip(d, 28, 66)) - 0.5)
    inner &= (d > (34.0 if upper else 28.6)) & (d < (63.8 if upper else 66.0))
    return colour, alpha | inner


def paint_caudal(form, m):
    if form == "female":
        reach = np.interp(m.position, *FEMALE_TAIL)
        along = m.along / reach
        colour = ramp(along, [0.0, 0.4, 1.0], [(226, 182, 132), (238, 176, 124), (238, 176, 128)])
        colour = mix(colour, colour * 0.76, 0.75 * (m.ray < 0.22))
        return mix(colour, (242, 212, 170), 0.55 * dots(m, m.along * 25, 3.2) * (along < 0.8)), cut(m, reach)
    # rust-red with rows of pale dots between the rays, the edges and the threads blue
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(238, 112, 64), (240, 90, 50), (232, 74, 48)])
    colour = mix(colour, (150, 48, 38), 0.65 * (m.ray < 0.24))
    colour = mix(colour, (250, 208, 150), 0.88 * dots(m, m.along * 24, 2.7, 0.20) * (m.along > 0.12) * (m.along < 0.78) * (np.abs(m.position - 0.5) < 0.36))
    outer = np.abs(m.position * 2 - 1)
    blue = step(0.90, 0.96, outer) * step(0.05, 0.25, m.along) + step(0.84, 0.96, m.along) * step(0.36, 0.60, outer) + 0.75 * (m.along > 0.94)
    return mix(colour, (168, 238, 255), 0.95 * np.clip(blue, 0, 1)), cut(m, scallop=0.03)


def paint_pectoral(form, m):
    """A clear fin: a veil in the colour of the flank at its root, then rays with nothing between them."""
    tones = [(214, 136, 92), (222, 168, 128), (230, 200, 172)] if form == "male" else [(206, 178, 130), (218, 194, 148), (226, 208, 168)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], tones)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, colour * 0.84, near < 0.20), cut(m, scallop=0.12) & ~((near > 0.34) & (m.along > 0.38))


def paint_pelvic(form, p, q):
    """A short blade along the root of a long thread, its first ray."""
    share = p / PELVIC_LENGTH
    lead = np.interp(share, [0.0, 1.0], [1.2, 0.8])
    broad = np.interp(share, [-0.1, 0.0, 0.18, 0.42, 1.0], [2.4, 2.7, 3.0, 0.95, 0.85])
    tones = [(198, 104, 66), (206, 82, 48), (212, 120, 82)] if form == "male" else [(178, 148, 106), (184, 140, 96), (190, 158, 120)]
    colour = ramp(share, [0.0, 0.35, 1.0], tones)
    colour = mix(colour, colour * 0.80, (np.abs(q - lead + 0.45 * broad) < 0.18) & (share < 0.35))
    return colour, (q <= lead + 0.2) & (q >= lead - broad) & (share <= 1)


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    # The widest point of each ring sits on the texture at its true height: that gives the height of every texel.
    height = -(np.mgrid[0:HEIGHT, 0:WIDTH][0] + 0.5 - model.skin_corner[1]) / DENSITY - SNOUT
    colour[mask], alpha[mask] = paint_skin(form, attrs, height)[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (156, 96, 90), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        if name in ("dorsal", "anal"):
            fin_colour, fin_alpha = paint_midline(form, name, p, q)
        elif name == "pelvic":
            fin_colour, fin_alpha = paint_pelvic(form, p, q)
        else:
            fin_colour, fin_alpha = paint_caudal(form, FinMap(p, q, caudal_rays())) if name == "caudal" else paint_pectoral(form, FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering among the plants: the pectoral fins fan, the threads of the pelvic fins feel about.
    idle = animkit.Clip(2.6667, 72)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.5, 45), ("tail", 3.0, 95), ("caudal_fin", 6.0, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 19 * sine(phase, 5, l)), s * 10 * sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 1, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * sine(phase, 1, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * sine(phase, 1, 190), 0))
    idle.track("root", "position", lambda phase: (0, 0.013 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: rowing with the pectoral fins, with a slow, slight wave in the rear half.
    swim = animkit.Clip(1.3333, 48)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 3.0, 45), ("tail", 6.0, 95), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-5 + 20 * sine(phase, 4, l)), s * 10 * sine(phase, 4, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12 + 3 * sine(phase, 2, 90 * s), 0, s * 2))
    for fin, lag in (("dorsal_fin_2", 110), ("anal_fin", 130)):
        swim.rotate(fin, lambda phase, l=lag: (0, 2.6 * sine(phase, 2, l), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the long fins laid down, all paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.5, 45), ("tail", 14.0, 100), ("caudal_fin", 18.0, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 5, 0))
    # The roots of these fins slope: made lower they would leave the body behind, so they are also tilted into it.
    for front, behind, tilt in (("dorsal_fin_1", "dorsal_fin_2", -3.0), ("anal_fin_2", "anal_fin", 3.0)):
        dart.hold(front, "scale", (1, 0.8, 1)).hold(behind, "scale", (1, 0.8, 1))
        dart.hold(front, "rotation", (tilt, 0, 0))
        dart.rotate(behind, lambda phase, x=tilt: (x, -3.0 * sine(phase, 2, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 6.8 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (12, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    # A unit test wants the simple bones to have fewer than half the faces of those they replace.
    replaced, simple = sum(len(fish.mesh(name).faces) for name in fish.far), sum(len(mesh.faces) for mesh in fish.far.values())
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {simple} replace {replaced}")
    assert 2 * simple < replaced, "the version seen from afar has too many faces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
