"""Dwarf gourami (Trichogaster lalius), the wild form: model, textures and animations.

    python tools/species/dwarf_gourami.py            writes the model, the animations and both textures
    python tools/species/dwarf_gourami.py --layout   writes textures that show the layout instead

An adult of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the
hind edge of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `h` the height above it, `y` the height above the
entity's origin, where the snout lies at SNOUT. Outlines are averaged from photographs of four fish
exactly from the side. Two of them are pet breeds, whose shape is that of the wild form; the colours
come only from wild-coloured fish.

One model carries two textures. The male is rusty orange-red with slanting rows of light blue; the female
is silvery beige with faint bars, and her smaller, rounder, clear fins are cut out of the same sheets.

The pelvic fins are two threads with which the fish feels its way. They are cut out by their faces, not by
the alpha of the texture, so they cannot flicker away.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "dwarf_gourami"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.12
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 42.0            # height of the snout, with which the tips of the threads just clear the ground


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. High and flat like a leaf,
# deepest just behind the pelvic fins; from there the belly rises along the whole root of the anal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -0.9, 1.50),
    (1.8, 2.8, -2.8, 2.40),
    (3.8, 4.2, -4.8, 3.25),
    (10.0, 8.2, -9.8, 5.30),
    (17.0, 12.7, -15.2, 6.70),
    (26.0, 16.0, -20.2, 7.30),
    (37.0, 18.3, -22.0, 7.00),
    (50.0, 18.2, -18.4, 5.60),
    (62.0, 15.6, -13.6, 3.90),
    (72.0, 11.0, -8.6, 2.40),
    (79.0, 9.3, -5.7, 1.50),
    (84.5, 8.4, -4.8, 0.0),
])
MOUTH_CORNER = 3.8
SEAM = 50.0
JOINTS = (SEAM, 72.0, 79.0)       # body | rear | tail | caudal fin
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.44, 0.045), (0.82, 0.200), (1.00, 0.56), (0.70, 0.870)]
REAR_SHAPE = [(0.42, 0.050), (0.80, 0.210), (1.00, 0.56), (0.62, 0.800)]      # narrow below, where the anal fin stands on a keel
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.250), (1.00, 0.56), (0.74, 0.860)]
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
    return SNOUT + 0.4 - np.asarray(d) * 2.9 / MOUTH_CORNER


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


CHEEK_AT = 17.0
EYE = dict(d=10.2, y=SNOUT + 0.2, radius=3.1)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.54, 0.03), (0.90, 0.18), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section(CHEEK_AT, [(0.46, 0.045), (0.84, 0.190), (1.0, 0.58), (0.70, 0.87)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.52, 0.035), (0.88, 0.16), (1.0, 0.66), (0.70, 0.88)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(84.5, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-3.0, -1.6, 0.0, 0.5, -1.2, -3.0)
    tip = snout(0.0, [(0.50, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [tip, snout(1.8, [(0.50, 0.06), (0.88, 0.30)]), corner, eye, cheek, section(26, BODY_SHAPE), section(37, BODY_SHAPE),
            section(JOINTS[0], REAR_SHAPE), section(62, REAR_SHAPE), section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (262, 2), "eye": (352, 2), "jaw": (386, 2), "mouth": (406, 2), "pectoral": (352, 40),
          "thread": (352, 76), "dorsal": (262, 110), "anal": (2, 158)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def smooth(points, rounds=2):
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


# The fins on the midline, in (d, h). Their edges are those of the male, whose lobes over and under the root
# of the tail end in a blunt point. Rays run from the skin to the edge.
DORSAL_EDGE = [(32.6, 19.4), (36.5, 22.2), (42, 24.6), (49, 26.0), (57, 26.6), (66, 26.3), (74, 25.2), (81, 23.2), (86, 21.0), (88.8, 19.0), (87.4, 16.4), (84, 13.2), (80.0, 10.4)]
ANAL_EDGE = [(30.6, -21.8), (33, -24.0), (36.5, -26.0), (42, -27.4), (50, -27.8), (59, -26.9), (68, -24.9), (76, -22.4), (81.5, -19.6), (85, -16.4), (85.6, -13.6), (84.4, -10.4), (82.2, -7.2)]
# Faces of these fins, each a little larger than what the outline leaves of it. Both parts of a fin meet
# on the upright line through the joint, about which they turn.
DORSAL_1 = [[(29.5, 14.6), (40, 15.6), (40, 24.8), (31.6, 20.2)], [(40, 15.6), (SEAM, 15), (SEAM, 27.2), (40, 24.8)]]
DORSAL_2 = [[(SEAM, 15), (62, 12.4), (66, 27.4), (SEAM, 27.2)], [(62, 12.4), (73, 7.8), (78, 25.4), (66, 27.4)], [(73, 7.8), (80.8, 9.4), (90, 18.6), (78, 25.4)]]
ANAL_1 = [[(29.4, -18.8), (SEAM, -15.4), (SEAM, -28.8), (32.4, -26.6)]]
ANAL_2 = [[(SEAM, -15.4), (64, -9.4), (66, -26.6), (SEAM, -28.8)], [(64, -9.4), (76, -4.0), (81, -21.6), (66, -26.6)], [(76, -4.0), (81.6, -5.0), (87.2, -13.6), (81, -21.6)]]


def fin_rays(edge, line, start, end, count):
    """Rays from evenly spaced places on the body to evenly spaced places on the edge of the fin."""
    return [((d, float(OUTLINE(line, d))), tuple(tip)) for d, tip in zip(np.linspace(start, end, count), spread(smooth(edge), count))]


RAYS = {"dorsal": fin_rays(DORSAL_EDGE, "top", 31.0, 77.2, 24), "anal": fin_rays(ANAL_EDGE, "bot", 30.0, 80.0, 29)}


def caudal_rays():
    """A short fan with an almost straight hind edge and rounded corners."""
    tips = spread(smooth([(91.6, 12.2), (96.4, 13.4), (98.8, 11.6), (100.2, 6.4), (100.2, 0.4), (99.0, -6.0), (96.6, -11.6), (94.0, -13.6), (89.8, -11.2)]), 13)
    return [((79.4, y + SNOUT), (a, b + SNOUT)) for y, (a, b) in zip(np.linspace(8.4, -5.0, 13), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(13.0, 3.6), (14.2, 2.0), (14.4, 0.3), (13.4, -1.5), (11.6, -3.0), (9.2, -4.1), (6.4, -4.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


def fins():
    return {"caudal": Fin(caudal_rays(), [0, 2, 5, 8, 10, 12], pad=0.4, embed=2.0),
            "pectoral": Fin(pectoral_rays(), [0, 3, 6], pad=0.4, embed=1.4)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.9, SNOUT - 7.2, z(25.5)])
PECTORAL_ALONG = unit([0.44, -0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))

# The threads: middle line and width as d, h, x, width. The left one hangs a little steeper, so that both
# are seen from the side.
THREADS = {"right": [(24.2, -18.4, 1.0, 1.9), (36.0, -28.6, 4.4, 1.7), (54.0, -36.0, 8.2, 1.45), (77.0, -38.8, 10.4, 1.1)],
           "left": [(24.2, -18.4, -1.0, 1.9), (32.4, -30.2, -5.0, 1.7), (45.5, -38.0, -9.4, 1.45), (65.5, -41.0, -12.6, 1.1)]}
THREAD_LONG = 128       # texels


def add_thread(mesh, side, picks=(0, 1, 2, 3), leans=(1, -1), wide=1.0):
    """Two ribbons cross in a thread, so that it is seen from everywhere; both lean over and catch the light from above."""
    line = np.array(THREADS[side])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1))]) / 62
    slope = np.gradient(line[:, :2], axis=0)
    across = np.stack([-slope[:, 1], slope[:, 0]], axis=1) / np.linalg.norm(slope, axis=1)[:, None]
    x, y = LAYOUT["thread"]
    for i, j in zip(picks, picks[1:]):
        for lean in leans:
            points, uvs = [], []
            for a, s in ((i, 1), (j, 1), (j, -1), (i, -1)):
                half = s * wide * line[a, 3] / 2
                points.append((line[a, 2] - lean * half * 0.72, SNOUT + line[a, 1] + 0.70 * half * across[a, 1], z(line[a, 0]) + 0.70 * half * across[a, 0]))
                uvs.append((x + 1 + way[a] * (THREAD_LONG - 3), y + 2 - s * 0.9))
            mesh.add(points, uvs, outward=(lean, 1, 0), island="thread", attrs=[(0, 0)] * 4, mirrored=side == "left" or lean < 0)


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
        d, h, x, _ = THREADS[side][0]
        model.bone(f"pelvic_{side}", "body", (x, SNOUT + h, z(d)))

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
    parts["caudal"].add_to(caudal, (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for side in ("right", "left"):
        # lit from their upper side: hanging down as they do, the other one would always be dark
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")
        add_thread(model.mesh(f"pelvic_{side}"), side)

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
    # The threads are single ribbons there, but broader: at their true width they would break up into dots.
    for side, lean in (("right", 1), ("left", -1)):
        model.far[f"pelvic_{side}"] = Mesh()
        add_thread(model.far[f"pelvic_{side}"], side, picks=(0, 1, 3), leans=(lean,), wide=1.9)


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
# use the same (d, h), so a row runs on from one to the other. The game halves the light on a flank that
# faces east or west, so the colours are painted lighter than in the photographs.

RUST = (222, 96, 46)
RUST_HIND = (210, 76, 40)
HEM = (198, 58, 36)             # the plain edge of the hind fins
BLUE = (156, 218, 244)
OLIVE = (134, 130, 86)          # back and forehead of the male
GILL_EDGE = ([-15.0, -12.5, -8.0, -3.0, 2.0, 6.0, 9.0, 15.0], [17.0, 21.0, 23.6, 24.2, 23.6, 22.0, 20.0, 12.5])     # h, d
SCALE = 2.4                     # height of a row of scales


def stripes(d, h):
    """The narrow slanting bars: 1 where they are, 0 on the ground between. Each scale adds a tooth to the hind
    edge of a bar, which steps a little from one row of scales to the next and is broken here and there, more
    often so towards the tail."""
    row = np.floor(h / SCALE)
    middle = (row + 0.5) * SCALE
    lean = d + 0.22 * middle + 0.0030 * middle ** 2 + 0.45 * (cell_random(row, 0 * row, 5) - 0.5)
    phase = np.interp(lean, [20, 50, 90], [0.0, 6.2, 15.0])
    number = np.floor(phase)
    within = phase - number
    tooth = 1 - np.abs(h / SCALE - row - 0.45) * 2
    wide = 0.31 + 0.13 * tooth + 0.08 * (cell_random(number, row, 9) - 0.5)
    chance = cell_random(number, row, 3)
    return np.where(chance < np.interp(d, [45, 62, 84], [0.0, 0.05, 0.20]), 0.0, within < wide)


def scale_edges(d, h):
    """1 on the round hind edge of a scale, 0 on the scale."""
    row = h / SCALE
    across = (row % 1.0 - 0.5) * 2
    column = d / 2.8 + 0.5 * (np.floor(row) % 2) + 0.42 * across ** 2
    return step(0.62, 0.92, column % 1.0) * step(1.05, 0.75, np.abs(across))


def trunk_male(d, h, t):
    ground = ramp(d, [26, 45, 78], [(222, 128, 66), RUST, RUST_HIND])
    colour = mix(ground, BLUE, stripes(d, h) * np.interp(d, [24, 32, 40], [0.35, 0.80, 1.0]))
    # breast and belly before the anal fin are silver-blue, and the first bars dissolve in them
    breast = step(0.62, 0.80, t + 0.010 * (32 - d)) * step(50, 36, d)
    colour = mix(colour, (164, 198, 222), 0.90 * breast)
    # the back is olive; the bars fade into it
    return mix(colour, OLIVE, step(np.interp(d, [18, 34], [0.44, 0.25]), np.interp(d, [18, 34], [0.20, 0.09]), t) * np.interp(d, [40, 60, 74], [0.92, 0.75, 0.15]))


def trunk_female(d, h, t):
    """Silver running into beige, with narrow bars that are hardly darker."""
    colour = ramp(t, [0.0, 0.10, 0.26, 0.50, 0.75, 1.0], [(146, 134, 104), (172, 160, 126), (210, 206, 182), (228, 230, 220), (238, 242, 238), (242, 244, 238)])
    show = step(28, 40, d) * step(0.10, 0.24, t) * step(1.0, 0.82, t)
    colour = mix(colour, (230, 214, 170), 0.42 * show)
    colour = mix(colour, (164, 176, 182), 0.62 * show * stripes(d, h))
    return mix(colour, (202, 222, 230), 0.60 * step(0.40, 0.65, t) * step(44, 30, d))


def paint_head(form, d, h, t):
    male = form == "male"
    if male:    # olive above, silver-blue below, with a turquoise shine on the gill cover
        colour = ramp(t, [0.0, 0.14, 0.30, 0.45, 0.75, 1.0], [(126, 122, 82), (140, 136, 90), (164, 166, 132), (206, 224, 230), (196, 224, 244), (172, 202, 228)])
    else:
        colour = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.80, 1.0], [(144, 130, 100), (168, 154, 120), (206, 200, 176), (222, 226, 216), (228, 234, 230), (230, 232, 224)])
    # scales on the gill cover, irregular and soft
    patch = noise(d * 0.55, h * 0.55, 21)
    colour = colour * (0.94 + 0.12 * patch)[..., None]
    colour = mix(colour, (124, 212, 214) if male else (206, 232, 236), 0.70 * step(0.20, 0.75, patch) * step(12, 19, d) * step(5, -1, h) * step(-13, -7, h))
    # snout and lips are darker, the female's a little rusty
    colour = mix(colour, (126, 122, 92) if male else (190, 150, 108), 0.60 * step(7.0, 2.0, d) * step(-4.5, -1.0, h))
    # the edge of the preopercle, the shine before the edge of the gill cover
    plate, _ = polyline_distance(d, h, [(16.2, 4.0), (17.0, -1.5), (16.0, -6.5), (12.6, -9.4)])
    colour = mix(colour, colour * 0.80, 0.8 * step(0.75, 0.15, plate))
    edge = np.interp(h, *GILL_EDGE)
    colour = mix(colour, (212, 234, 244) if male else (244, 246, 240), 0.55 * step(6.5, 4.0, h) * step(-14, -12, h) * step(edge - 1.6, edge - 0.9, d))
    # a socket around the eye
    away = np.hypot(d - EYE["d"], h - EYE["y"] + SNOUT) / EYE["radius"]
    colour = mix(colour, (92, 86, 66) if male else (140, 124, 98), 0.60 * step(1.42, 1.16, away))
    # nostril and mouth
    cleft = mouth(d) - SNOUT
    dark = (58, 50, 44) if male else (108, 82, 62)
    colour = mix(colour, dark, 0.80 * ((np.abs(h - cleft) < 0.26) & (d < 3.9)))
    return mix(colour, dark, 0.65 * ((np.abs(d - 5.0) < 0.36) & (np.abs(h - 2.8) < 0.34)))


def paint_skin(form, attrs, height):
    h, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    male = form == "male"
    edge = np.interp(h, *GILL_EDGE)
    trunk = trunk_male(d, height, t) if male else trunk_female(d, height, t)
    trunk = trunk * (1 - 0.10 * scale_edges(d, height))[..., None]
    # the shadow behind the gill cover
    trunk = mix(trunk, (104, 84, 70) if male else (140, 132, 112), 0.75 * step(1.6, 0.4, d - edge) * step(-15, -12, h) * step(9, 7, h))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, h, t), trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    return colour * np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.95, 0.98, 1.0, 1.0, 1.0, 0.97])[..., None]


def paint_jaw(form, attrs):
    k = attrs[..., 3]
    tones = [(126, 122, 92), (158, 176, 184), (152, 184, 214)] if form == "male" else [(190, 152, 112), (220, 212, 192), (230, 232, 224)]
    return mix(ramp(k, [0.0, 0.8, 2.0], tones), (58, 50, 44) if form == "male" else (108, 82, 62), 0.6 * (k < 0.12))


def paint_eye(form, attrs):
    """Large, with a red to amber iris and a thin bright ring around the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        colour = ramp(height, [-0.9, 0.0, 0.9], [(240, 140, 50), (226, 92, 38), (166, 58, 30)])
        ring, rim = (252, 212, 130), (78, 66, 54)
    else:
        colour = ramp(height, [-0.9, 0.0, 0.9], [(232, 186, 104), (214, 148, 72), (158, 100, 52)])
        ring, rim = (248, 226, 164), (112, 92, 68)
    colour = np.where((radius < 0.62)[..., None], ring, colour)
    colour = np.where((radius < 0.50)[..., None], (12, 10, 16), colour)
    colour = np.where((radius > 0.95)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.70)) < 0.27)[..., None], (246, 248, 250), colour)


def cut(m, reach=1.0, scallop=0.05):
    """Outline of a fin: the rays stand out a little beyond the skin between them. `reach` shortens it."""
    return m.inside & (m.along <= reach * (1 - scallop * np.sin(np.pi * np.clip(m.across, 0, 1))))


def dots(m, way, pitch, size=0.21):
    """Dots between the rays in arcs across the fin, every second one set off by half a step."""
    place = way / pitch + 0.5 * (m.cell % 2)
    return (np.abs(place % 1.0 - 0.5) < size) & (m.across > 0.22) & (m.across < 0.78)


def male_web(m, d, way, plain):
    """The hind parts of the male's fins: rust-red, with rows of light blue dots that end before the edge.
    `plain` is the share of the rays from which the fin has no dots."""
    colour = ramp(m.along, [0.0, 0.6, 1.0], [RUST_HIND, (212, 80, 44), HEM])
    colour = mix(colour, (232, 122, 66), 0.45 * (m.ray < 0.24))
    return mix(colour, (164, 216, 242), 0.90 * dots(m, way, 3.4) * (m.along < plain - 0.05 * (m.cell % 2)))


FEMALE_REACH = {"dorsal": ([0.0, 0.3, 0.55, 0.72, 0.85, 1.0], [0.90, 0.90, 0.84, 0.76, 0.84, 1.0]),
                "anal": ([0.0, 0.3, 0.6, 0.75, 0.88, 1.0], [0.92, 0.82, 0.80, 0.80, 0.88, 1.0]),
                "caudal": ([0.0, 0.5, 1.0], [0.95, 0.95, 0.95])}


def female_web(m, way, name):
    """Clear in life, and that means here: as pale as the flank, with rays and weak dots a little darker."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(214, 208, 180), (216, 218, 204), (206, 214, 208)])
    colour = mix(colour, (172, 176, 164), 0.55 * (m.ray < 0.24))
    behind = 1.0 if name == "caudal" else step(0.40, 0.60, m.position)
    colour = mix(colour, (190, 156, 126), 0.30 * dots(m, way, 3.4) * behind)
    return colour, cut(m, np.interp(m.position, *FEMALE_REACH[name]), 0.02 if name == "caudal" else 0.05)


def paint_midline(form, name, d, h):
    """Dorsal and anal fin: in front the spines with a dusky skin between them, behind the soft rays."""
    upper = name == "dorsal"
    m = FinMap(d, h, RAYS[name])
    way = np.abs(h - OUTLINE("top" if upper else "bot", np.minimum(d, 79)))
    way = np.where(d > 74, np.hypot(d - 74, h - (10 if upper else -7)), way)
    if form == "female":
        colour, alpha = female_web(m, way, name)
    else:
        if upper:       # olive, with blue-green dots
            front = mix(np.broadcast_to(np.array((142, 140, 92), float), (*d.shape, 3)), (128, 208, 214), 0.70 * dots(m, way, 3.2, 0.26) * (m.along < 0.80))
            front = mix(front, (176, 166, 112), 0.5 * (m.ray < 0.24))
        else:           # silver-blue with an orange edge
            front = mix(np.broadcast_to(np.array((152, 188, 208), float), (*d.shape, 3)), (192, 218, 228), 0.5 * (m.ray < 0.24))
            front = mix(front, (224, 122, 60), 0.90 * step(0.78, 0.88, m.along))
        turn = step(56, 70, d - (0.9 * np.maximum(h - 14, 0) if upper else 0)) if upper else step(48, 60, d)
        colour = mix(front, male_web(m, d, way, 0.84 if upper else 0.70), turn)
        alpha = cut(m)
    # below the skin of the body the sheet runs on, so that no gap opens at its root
    inner = (h < OUTLINE("top", np.clip(d, 30, 78)) + 0.6) if upper else (h > OUTLINE("bot", np.clip(d, 30, 81)) - 0.6)
    inner &= (d > (31.0 if upper else 30.4)) & (d < (77.4 if upper else 80.4))
    return colour, alpha | inner


def paint_caudal(form, m, d):
    way = m.along * 20
    return female_web(m, way, "caudal") if form == "female" else (male_web(m, d, way, 0.72), cut(m, scallop=0.015))


def paint_pectoral(form, m):
    """A clear fin: a veil in the colour of the flank at its root, then rays with nothing between them."""
    tones = [(196, 150, 106), (210, 168, 124), (216, 186, 148)] if form == "male" else [(206, 208, 192), (220, 222, 208), (226, 228, 216)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], tones)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, colour * 0.84, near < 0.20), cut(m, scallop=0.12) & ~((near > 0.34) & (m.along > 0.38))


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
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (156, 100, 100), True
    # Threads: orange-red in the male, pale in the female, light towards the tip.
    x, y = LAYOUT["thread"]
    tones = [(210, 124, 72), (236, 108, 54), (240, 128, 68), (250, 196, 146)] if form == "male" else [(214, 208, 184), (226, 226, 212), (232, 234, 226), (240, 242, 238)]
    colour[y:y + 4, x:x + THREAD_LONG], alpha[y:y + 4, x:x + THREAD_LONG] = ramp(np.linspace(0, 1, THREAD_LONG), [0.0, 0.15, 0.7, 1.0], tones), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        if name in ("dorsal", "anal"):
            fin_colour, fin_alpha = paint_midline(form, name, p, q)
        elif name == "caudal":
            fin_colour, fin_alpha = paint_caudal(form, FinMap(p, q, parts[name].rays), p)
        else:
            fin_colour, fin_alpha = paint_pectoral(form, FinMap(p, q, parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering among the plants: the pectoral fins fan, and the threads feel forwards in turn, one while
    # the other hangs back.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 45), ("tail", 2.6, 95), ("caudal_fin", 4.5, 145)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 20 * sine(phase, 5, l)), s * 10 * sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-9 + 13 * sine(phase, 1, l), s * 3 * sine(phase, 2, l + 40), s * 4 * sine(phase, 1, l + 90)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.8 * sine(phase, 1, 150), 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.8 * sine(phase, 1, 190), 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: gliding, rowed by the pectoral fins; the body is stiff and only the tail
    # beats, slowly and slightly. The threads trail.
    swim = animkit.Clip(1.6667, 60)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 2.0, 45), ("tail", 5.0, 95), ("caudal_fin", 9.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-5 + 21 * sine(phase, 4, l)), s * 11 * sine(phase, 4, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 2.5 * sine(phase, 1, l), s * -2 + 2 * sine(phase, 2, 120), s * 2))
    for fin, lag in (("dorsal_fin_2", 110), ("anal_fin", 130)):
        swim.rotate(fin, lambda phase, l=lag: (0, 2.2 * sine(phase, 2, l), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the long fins laid down, all paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 7.0, 45), ("tail", 14.0, 100), ("caudal_fin", 18.0, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18 if sign > 0 else 24, sign * 6, 0))
    # The roots of these fins slope: made lower they would leave the body behind, so they are also tilted into it.
    for front, behind, tilt in (("dorsal_fin_1", "dorsal_fin_2", -3.3), ("anal_fin_2", "anal_fin", 4.2)):
        dart.hold(front, "scale", (1, 0.8, 1)).hold(behind, "scale", (1, 0.8, 1))
        dart.hold(front, "rotation", (tilt, 0, 0))
        dart.rotate(behind, lambda phase, x=tilt: (x, -3.0 * sine(phase, 2, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(1.0, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 8.0 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (0, 17 if side == "right" else -8, 0))      # both threads sink to the ground
    clips["flop"] = flop

    # Taking air at the surface, or prey; played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
