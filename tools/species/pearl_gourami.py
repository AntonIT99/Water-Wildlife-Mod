"""Pearl gourami (Trichopodus leerii): model, textures and animations.

    python tools/species/pearl_gourami.py            writes the model, the animations and both textures
    python tools/species/pearl_gourami.py --layout   writes textures that show the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance
behind the tip of the snout, `h` the height above it, `y` the height above the entity's origin, where the snout
lies at SNOUT. Outlines are averaged from photographs of five live fish exactly from the side.

One model carries two textures. The male has an orange-red throat and breast and a long, pointed dorsal fin; the
female is paler and her short dorsal fin is cut out of the same sheet.

The pelvic fins are two threads with which the fish feels its way. They are cut out by their faces, not by
the alpha of the texture, so they cannot flicker away.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import FinMap, cell_random, mix, noise, polyline_distance, ramp, step

NAME = "pearl_gourami"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.6
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 41.0            # height of the snout, with which the tips of the threads just clear the ground


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width. A pointed head with an almost straight
# forehead, highest before the dorsal fin; the belly is deepest behind the pelvic fins and rises along the anal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.0, 1.25),
    (1.8, 1.6, -2.9, 2.10),
    (3.8, 2.4, -4.8, 2.95),
    (10.2, 5.5, -9.8, 4.75),
    (17.0, 9.0, -15.2, 5.90),
    (26.0, 12.2, -19.4, 6.50),
    (36.0, 14.1, -20.2, 6.35),
    (46.0, 14.4, -18.6, 5.60),
    (54.0, 12.8, -15.8, 4.70),
    (62.0, 10.3, -12.0, 3.70),
    (72.0, 7.8, -6.4, 2.35),
    (79.0, 7.0, -4.2, 1.50),
    (84.5, 6.2, -3.6, 0.0),
])
MOUTH_CORNER = 3.8
SEAM = 46.0
JOINTS = (SEAM, 72.0, 79.0)       # body | rear | tail | caudal fin
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way.
BODY_SHAPE = [(0.46, 0.045), (0.84, 0.210), (1.00, 0.56), (0.70, 0.870)]
REAR_SHAPE = [(0.42, 0.050), (0.82, 0.220), (1.00, 0.56), (0.62, 0.810)]      # narrow below, where the anal fin stands on a keel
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
    return SNOUT + 0.2 - np.asarray(d) * 2.7 / MOUTH_CORNER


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
EYE = dict(d=10.2, y=SNOUT - 2.0, radius=3.4)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    corner = section(MOUTH_CORNER, [(0.54, 0.03), (0.90, 0.18), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section(CHEEK_AT, [(0.46, 0.045), (0.84, 0.190), (1.0, 0.64), (0.70, 0.88)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.52, 0.035), (0.88, 0.16), (1.0, 0.66), (0.70, 0.88)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    end = section(84.5, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-3.0, -1.6, 0.0, 0.5, -1.2, -3.0)
    tip = snout(0.0, [(0.50, 0.10), (0.88, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    return [tip, snout(1.8, [(0.50, 0.06), (0.88, 0.30)]), corner, eye, cheek, section(26, BODY_SHAPE), section(36, BODY_SHAPE),
            section(JOINTS[0], REAR_SHAPE), section(54, REAR_SHAPE), section(62, REAR_SHAPE), section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (262, 2), "eye": (352, 2), "jaw": (388, 2), "mouth": (410, 2), "pectoral": (352, 40),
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


# The fins on the midline, in (d, h). The dorsal fin is short, and in the male it runs out into a long point.
DORSAL_EDGE = {"female": [(45.4, 14.8), (48.5, 17.6), (53.0, 20.2), (58.5, 21.8), (64.0, 22.2), (66.6, 21.0), (66.4, 18.0), (64.0, 14.0), (61.4, 11.4)],
               "male": [(45.4, 14.8), (49.0, 18.6), (54.5, 21.8), (62.0, 23.4), (71.0, 23.0), (79.0, 21.2), (87.0, 18.4), (87.0, 18.4), (78.0, 17.0), (70.0, 15.2), (64.5, 12.8), (61.4, 11.0)]}
ANAL_EDGE = [(27.0, -20.4), (29.5, -22.6), (34, -24.4), (42, -25.4), (52, -25.0), (62, -23.2), (70, -20.2), (76, -16.0), (79.8, -11.4), (81.0, -7.6), (80.2, -4.0)]
# Faces of these fins, each a little larger than what the outline leaves of it. The anal fin's two parts meet
# on the upright line through the joint, about which they turn.
DORSAL = [[(43.6, 11.6), (53, 10.6), (55.0, 23.2), (43.6, 15.0)], [(53, 10.6), (62.4, 7.6), (71.0, 24.8), (55.0, 23.2)], [(62.4, 7.6), (68.0, 13.0), (88.8, 18.2), (71.0, 24.8)]]
ANAL_1 = [[(26.0, -16.6), (SEAM, -15.2), (SEAM, -26.6), (28.6, -24.2)]]
ANAL_2 = [[(SEAM, -15.2), (62, -8.6), (64, -24.4), (SEAM, -26.6)], [(62, -8.6), (74, -2.6), (77.4, -17.6), (64, -24.4)], [(74, -2.6), (80.4, -2.4), (82.6, -8.0), (77.4, -17.6)]]


def fin_rays(edge, line, start, end, count):
    """Rays from evenly spaced places on the body to evenly spaced places on the edge of the fin."""
    return [((d, float(OUTLINE(line, d))), tuple(tip)) for d, tip in zip(np.linspace(start, end, count), spread(smooth(edge), count))]


RAYS = {"anal": fin_rays(ANAL_EDGE, "bot", 26.6, 78.6, 30), **{f"dorsal_{form}": fin_rays(edge, "top", 45.0, 60.6, 13) for form, edge in DORSAL_EDGE.items()}}


def caudal_rays():
    """Slightly forked, with rounded lobes; the upper one is a little longer."""
    tips = spread(smooth([(90.4, 12.6), (96.6, 14.6), (100.0, 13.8), (99.0, 9.6), (95.6, 4.6), (93.6, 1.2), (94.8, -2.6), (97.4, -8.0), (98.2, -11.8), (95.0, -12.8), (89.4, -10.4)]), 15)
    return [((79.4, y + SNOUT), (a, b + SNOUT)) for y, (a, b) in zip(np.linspace(6.4, -3.6, 15), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(13.0, 3.6), (14.2, 2.0), (14.4, 0.3), (13.4, -1.5), (11.6, -3.0), (9.2, -4.1), (6.4, -4.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


def fins():
    return {"caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=2.0),
            "pectoral": Fin(pectoral_rays(), [0, 3, 6], pad=0.4, embed=1.4)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.9, SNOUT - 9.0, z(23.2)])
PECTORAL_ALONG = unit([0.44, 0.04, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))

# The threads: middle line and width as d, h, x, width. Laid back they reach the tail. The left one hangs a little
# steeper, so that both are seen from the side.
THREADS = {"right": [(23.6, -17.4, 0.9, 1.45), (32.0, -23.6, 2.9, 1.3), (46.0, -29.4, 5.4, 1.15), (68.0, -33.6, 7.9, 1.0), (96.0, -35.2, 9.6, 0.8)],
           "left": [(23.6, -17.4, -0.9, 1.45), (30.0, -25.4, -3.2, 1.3), (41.0, -32.8, -6.2, 1.15), (58.0, -38.0, -9.4, 1.0), (81.0, -40.4, -11.8, 0.8)]}
THREAD_LONG = 128       # texels


def add_thread(mesh, side, picks=(0, 1, 2, 3, 4), leans=(1, -1), wide=1.0):
    """Two ribbons cross in a thread, so that it is seen from everywhere; both lean over and catch the light from above."""
    line = np.array(THREADS[side])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1))])
    way /= way[-1]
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
    # Both parts of the anal fin turn about the same point on the joint, so they can never part.
    for part, parent in (("dorsal_fin_2", "rear"), ("anal_fin_2", "body"), ("anal_fin", "rear")):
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
    flat_part(model.mesh("dorsal_fin_2"), "dorsal", DORSAL, DORSAL)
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
        add_thread(model.far[f"pelvic_{side}"], side, picks=(0, 2, 4), leans=(lean,), wide=1.6)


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

PEARL = {"female": (246, 240, 218), "male": (240, 244, 240)}
GILL_EDGE = ([-17.0, -14.0, -10.0, -5.0, 0.0, 4.0, 9.0], [15.5, 19.4, 22.0, 23.0, 22.2, 20.0, 15.0])     # h, d
PITCH, ROW = 2.40, 2.05         # from pearl to pearl along the fish, and from row to row
DARK = (40, 28, 30)


def scales(d, h):
    """The nearest scale of each place: how far its middle is, in texels, and a random number of its own. Every
    second row is set off by half a step, and no scale sits quite where it should."""
    best, own = np.full(np.shape(d), np.inf), np.zeros(np.shape(d))
    for down in (-1, 0, 1):
        row = np.floor(h / ROW) + down
        for back in (-1, 0, 1):
            shift = 0.5 * (row % 2)
            column = np.floor(d / PITCH - shift) + back
            middle_d = (column + shift + 0.5 + 0.30 * (cell_random(column, row, 31) - 0.5)) * PITCH
            middle_h = (row + 0.5 + 0.34 * (cell_random(column, row, 32) - 0.5)) * ROW
            away = np.hypot(d - middle_d, h - middle_h) * DENSITY
            own = np.where(away < best, cell_random(column, row, 33), own)
            best = np.minimum(best, away)
    return best, own


def pearls(d, h, size=1.0):
    """The mosaic: one light dot on each scale. 1 in the middle of a dot, falling off softly over about one texel,
    so that it does not flicker from afar; some are smaller and weaker than others."""
    away, own = scales(d, h)
    return np.clip(size * (0.78 + 0.44 * own) + 1.0 - away, 0, 1) * (0.72 + 0.28 * own)


def stripe(d, h):
    """The dark band from the snout to the tail: smooth on the head, then a chain of blotches, one to a scale, which
    gives it its zigzag edges. Behind they shrink and part."""
    course = lambda at: np.interp(at, [0, 10, 22, 45, 62, 74], [-1.0, -2.0, -3.0, -2.8, -1.6, -0.2])
    half = np.interp(d, [0, 5, 14, 24], [0.9, 1.0, 1.1, 1.2])
    band = step(0.18, -0.18, np.abs(h - course(d)) - half) * step(24.5, 23.5, d)
    apart = 1.55
    for beside in (-2, -1, 0, 1, 2):
        number = np.floor(d / apart) + beside
        at = (number + 0.5) * apart
        radius = np.interp(at, [21, 26, 45, 58, 68, 71], [1.25, 1.65, 1.60, 1.25, 0.85, 0.0]) + 0.55 * (cell_random(number, 0 * number, 4) - 0.5)
        lift = np.where(number % 2 == 0, 0.42, -0.42) + 0.5 * (cell_random(number, 0 * number, 8) - 0.5)
        blotch = np.hypot((d - at) * 1.15, h - course(at) - lift)
        band = np.maximum(band, step(0.18, -0.18, blotch - radius) * (at > 21) * (at < 71))
    return band


def tail_spot(d, h):
    return step(2.15, 1.75, np.hypot(d - 75.4, (h - 0.6) * 0.95))


def flame(d, h):
    """How far the orange-red of the male reaches: throat, breast and the front of the belly."""
    behind = np.interp(h, [-24, -20, -16, -12, -8, -4.6], [46, 41, 35.5, 32, 28.5, 24])
    return step(behind + 1.5, behind - 4.5, d) * step(-3.6, -5.4, h)


def trunk(form, d, h, t):
    male = form == "male"
    if male:
        colour = ramp(t, [0.0, 0.12, 0.30, 0.50, 0.75, 1.0], [(92, 68, 62), (112, 84, 76), (138, 106, 98), (156, 126, 126), (164, 138, 146), (160, 136, 140)])
        net = 0.84
    else:
        colour = ramp(t, [0.0, 0.12, 0.30, 0.44, 0.62, 0.80, 1.0], [(122, 94, 68), (148, 114, 82), (174, 140, 108), (186, 160, 138), (204, 188, 178), (214, 204, 198), (220, 212, 206)])
        net = 0.90
    # brassy light above the band, and further back
    colour = mix(colour, (190, 158, 92), (0.30 if male else 0.34) * step(0.10, 0.28, t) * step(0.60, 0.42, t))
    # the skin between the scales is darker
    colour = mix(colour, colour * net, step(2.2, 3.4, scales(d, h)[0]))
    breast = step(0.60, 0.78, t) * step(46, 28, d)      # silver, with hardly any pearls
    if not male:
        colour = mix(colour, (240, 238, 236), 0.85 * breast)
        colour = mix(colour, (218, 192, 146), 0.60 * step(44, 74, d) * step(0.35, 0.55, t))
    # the stalk of the tail takes on the colour of the fin
    colour = mix(colour, (138, 110, 106) if male else (198, 170, 126), 0.85 * step(76, 82, d) * step(0.02, 0.35, t))
    size = np.interp(t, [0.0, 0.2, 0.45, 0.8], [0.35, 0.60, 0.95, 1.15])
    strength = np.interp(t, [0.0, 0.10, 0.25, 0.50, 1.0], [0.20, 0.42, 0.66, 0.84, 0.84] if male else [0.18, 0.36, 0.54, 0.72, 0.72])
    colour = mix(colour, PEARL[form], pearls(d, h, size) * strength * (1 - (0.35 if male else 0.75) * breast))
    if male:
        fire = flame(d, h)
        colour = mix(colour, ramp(fire, [0.0, 0.5, 1.0], [(226, 172, 92), (240, 134, 58), (238, 96, 42)]), 0.95 * step(0.0, 0.55, fire))
        colour = mix(colour, (250, 196, 120), 0.45 * pearls(d, h, 0.7) * step(0.3, 0.8, fire) * step(20, 27, d))
    colour = mix(colour, DARK, 0.92 * stripe(d, h))
    # some pearls sit on the edges of the band and make it a zigzag
    colour = mix(colour, (250, 232, 160) if not male else PEARL[form], 0.55 * pearls(d, h, 0.6) * step(0.02, 0.5, stripe(d, h + 1.2) + stripe(d, h - 1.2)) * (stripe(d, h) < 0.4) * step(24, 28, d))
    return mix(colour, DARK, 0.95 * tail_spot(d, h))


def paint_head(form, d, h, t):
    male = form == "male"
    if male:
        colour = ramp(t, [0.0, 0.15, 0.32, 0.45, 1.0], [(88, 66, 58), (108, 80, 68), (140, 104, 84), (164, 124, 100), (190, 130, 96)])
    else:
        colour = ramp(t, [0.0, 0.14, 0.32, 0.48, 0.70, 1.0], [(120, 92, 68), (146, 112, 82), (178, 146, 114), (206, 184, 164), (224, 212, 204), (232, 226, 222)])
    patch = noise(d * 0.55, h * 0.55, 21)
    colour = colour * (0.94 + 0.12 * patch)[..., None]
    # a brassy shine on the gill cover
    shine = step(0.25, 0.75, patch) * step(13, 18, d) * step(-13, -8, h)
    colour = mix(colour, (222, 186, 110) if not male else (214, 160, 84), 0.50 * shine * step(3, -1, h))
    if male:
        below = step(-3.4, -5.0, h - np.interp(d, [3.0, 8.0], [1.4, 0.0]))
        colour = mix(colour, ramp(t, [0.4, 0.7, 1.0], [(236, 126, 60), (240, 100, 44), (232, 80, 38)]) * (0.95 + 0.10 * patch)[..., None], 0.95 * below)
    # the edge of the preopercle, the shine before the edge of the gill cover
    plate, _ = polyline_distance(d, h, [(16.4, 0.5), (17.0, -4.0), (15.8, -8.6), (12.0, -10.2)])
    colour = mix(colour, colour * 0.80, 0.8 * step(0.75, 0.15, plate))
    edge = np.interp(h, *GILL_EDGE)
    colour = mix(colour, (252, 176, 104) if male else (246, 240, 230), 0.50 * step(5.0, 2.5, h) * step(-16, -14, h) * step(edge - 1.6, edge - 0.9, d))
    # a socket around the eye
    away = np.hypot(d - EYE["d"], h - EYE["y"] + SNOUT) / EYE["radius"]
    colour = mix(colour, (96, 66, 52) if male else (138, 112, 88), 0.55 * step(1.40, 1.16, away))
    colour = mix(colour, DARK, 0.92 * stripe(d, h) * step(1.0, 2.6, d))
    # lips, nostril and mouth
    colour = mix(colour, (84, 60, 52), 0.55 * step(3.0, 1.0, d) * step(-1.6, -0.6, h))
    colour = mix(colour, (62, 40, 38), 0.80 * ((np.abs(h - mouth(d) + SNOUT) < 0.26) & (d < 3.9)))
    return mix(colour, (62, 44, 38), 0.65 * ((np.abs(d - 5.2) < 0.36) & (np.abs(h - 1.6) < 0.34)))


def paint_skin(form, attrs, height):
    h, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    edge = np.interp(h, *GILL_EDGE)
    body = trunk(form, d, height, t)
    # the shadow behind the gill cover
    body = mix(body, body * 0.62, 0.75 * step(1.6, 0.4, d - edge) * step(-17, -14, h) * step(7, 4, h))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, h, t), body)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    return colour * np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.95, 0.98, 1.0, 1.0, 1.0, 0.97])[..., None]


def paint_jaw(form, attrs):
    tones = [(150, 96, 70), (222, 112, 56), (236, 98, 44)] if form == "male" else [(168, 138, 112), (208, 190, 174), (228, 218, 212)]
    return mix(ramp(attrs[..., 3], [0.0, 0.8, 2.0], tones), (62, 40, 38), 0.6 * (attrs[..., 3] < 0.12))


def paint_eye(form, attrs):
    """Large, golden above and silvery below; the dark band of the flank runs on through it."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        colour = ramp(height, [-0.9, -0.2, 0.3, 0.9], [(236, 176, 116), (226, 150, 82), (214, 128, 60), (160, 86, 44)])
    else:
        colour = ramp(height, [-0.9, -0.2, 0.3, 0.9], [(224, 214, 188), (226, 204, 146), (232, 184, 74), (184, 134, 52)])
    colour = mix(colour, (66, 46, 38), 0.80 * step(0.30, 0.20, np.abs(height)))
    colour = np.where((radius < 0.58)[..., None], (246, 214, 130), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 10, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (92, 68, 54), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.70)) < 0.27)[..., None], (246, 248, 250), colour)


def cut(m, scallop=0.05):
    """Outline of a fin: the rays stand out a little beyond the skin between them."""
    return m.inside & (m.along <= 1 - scallop * np.sin(np.pi * np.clip(m.across, 0, 1)))


def whole(alpha):
    """The largest piece of a fin. Between rays that lie close together the outline can leave loose texels."""
    left, best = alpha.copy(), np.zeros_like(alpha)
    while left.any():
        piece = np.zeros_like(alpha)
        piece[tuple(np.argwhere(left)[0])] = True
        while True:
            wider = paintkit.grow(piece, 1) & left
            if (wider == piece).all():
                break
            piece = wider
        left &= ~piece
        best = piece if piece.sum() > best.sum() else best
    return best


def web(form, m, d, h, fade):
    """Skin of the unpaired fins, smoky in the male and amber in the female. The pearls run on from the body and
    end before the edge, at the share `fade` of the rays."""
    if form == "male":
        colour = ramp(m.along, [0.0, 0.6, 1.0], [(138, 110, 106), (126, 98, 92), (112, 84, 78)])
        colour = mix(colour, (94, 70, 66), 0.50 * (m.ray < 0.24))
    else:
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(192, 168, 130), (198, 170, 112), (190, 160, 104)])
        colour = mix(colour, (160, 132, 88), 0.36 * (m.ray < 0.24))
    return mix(colour, PEARL[form], (0.84 if form == "male" else 0.70) * pearls(d, h, 0.85) * step(fade + 0.12, fade - 0.12, m.along))


def paint_midline(form, name, d, h):
    """Dorsal and anal fin."""
    upper = name == "dorsal"
    m = FinMap(d, h, RAYS[f"dorsal_{form}" if upper else name])
    colour = web(form, m, d, h, 0.80)
    if upper:
        # at both ends the rays lie so close that notches between them would leave loose bits
        fan = cut(m, 0.06 * step(0.02, 0.15, m.position) * step(0.72, 0.60, m.position)) & (h < np.interp(d, [45.0, 48.5, 49.5], [14.9, 18.2, 40.0]))
        return colour, fan | ((h < OUTLINE("top", d) + 0.6) & (d > 45.0) & (d < 61.0))
    # In front the anal fin is orange, bright red in the male; its spines and rays stand out like a fringe.
    if form == "male":
        front = ramp(m.along, [0.0, 0.5, 1.0], [(240, 110, 48), (236, 76, 38), (222, 56, 34)])
        colour = mix(colour, front, 0.95 * step(56, 40, d + 0.8 * (h + 22)))
        colour = mix(colour, (218, 74, 42), 0.80 * step(0.70, 0.88, m.along) * step(68, 52, d))
    else:
        colour = mix(colour, ramp(m.along, [0.0, 0.5, 1.0], [(220, 202, 180), (224, 172, 104), (222, 138, 62)]), 0.90 * step(50, 34, d))
        colour = mix(colour, (218, 142, 66), 0.70 * step(0.72, 0.90, m.along) * step(70, 48, d))
    colour = mix(colour, colour * 0.84, 0.7 * (m.ray < 0.22))
    # below the skin of the body the sheet runs on, so that no gap opens at its root
    return colour, cut(m, np.interp(d, [28, 40, 60, 78], [0.30, 0.22, 0.14, 0.10])) | ((h > OUTLINE("bot", d) - 0.6) & (d > 27.0) & (d < 79.4))


def paint_caudal(form, m, d, h):
    colour = web(form, m, d, h, 0.62)
    colour = mix(colour, (92, 70, 70) if form == "male" else (150, 124, 88), 0.45 * step(0.72, 1.0, m.along))
    return colour, cut(m, 0.05)


def paint_pectoral(form, m):
    """A clear fin: a veil in the colour of the flank at its root, then rays with nothing between them."""
    tones = [(232, 126, 62), (232, 156, 92), (226, 182, 134)] if form == "male" else [(206, 172, 116), (220, 194, 144), (228, 210, 172)]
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
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (156, 100, 96), True
    # Threads: yellow-orange in the female, orange-red in the male, light towards the tip.
    x, y = LAYOUT["thread"]
    tones = [(232, 96, 46), (242, 112, 50), (244, 140, 74), (248, 196, 140)] if form == "male" else [(222, 152, 72), (238, 172, 78), (242, 190, 104), (246, 218, 160)]
    colour[y:y + 4, x:x + THREAD_LONG], alpha[y:y + 4, x:x + THREAD_LONG] = ramp(np.linspace(0, 1, THREAD_LONG), [0.0, 0.15, 0.7, 1.0], tones), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("dorsal", "anal", "caudal", "pectoral"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        if name in ("dorsal", "anal"):
            fin_colour, fin_alpha = paint_midline(form, name, p, q)
        elif name == "caudal":
            fin_colour, fin_alpha = paint_caudal(form, FinMap(p, q, parts[name].rays), p, q - SNOUT)
        else:
            fin_colour, fin_alpha = paint_pectoral(form, FinMap(p, q, parts[name].rays))
        if name != "pectoral":
            fin_alpha = whole(fin_alpha & mask)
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
    idle.track("root", "position", lambda phase: (0, 0.020 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: gliding, rowed by the pectoral fins; the body is stiff and only the tail
    # beats, slowly and slightly. The threads trail.
    swim = animkit.Clip(1.25, 60)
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
    for fin, tilt, sway in (("dorsal_fin_2", -4.0, 3.0), ("anal_fin_2", 4.0, 0.0), ("anal_fin", 4.0, 3.0)):
        dart.hold(fin, "scale", (1, 0.8, 1))
        dart.rotate(fin, lambda phase, x=tilt, s=sway: (x, -s * sine(phase, 2, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(1.0, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 7.2 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (0, 17 if side == "right" else -8, 0))      # both threads sink to the ground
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
