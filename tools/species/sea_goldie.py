"""Sea goldie (Pseudanthias squamipinnis): model, two textures and animations.

    python tools/species/sea_goldie.py            writes the four asset files
    python tools/species/sea_goldie.py --layout   writes textures that show the layout instead

A female of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end: `d`
is the distance behind the tip of the snout, heights of outlines are counted from the snout, which lies
at SNOUT above the entity's origin. Proportions are measured from photographs of living fish exactly from
the side, turned until the snout and the middle of the tail stalk lie level.

One model carries two textures: females are orange, males fuchsia with yellow dots. Body and head have the
same outline in both. The sheets of the fins are cut for the male, whose third dorsal spine and tail lobes
run out into threads and whose pelvic fins are larger; the texture of the female leaves those parts out.
The 8 cm are the female's, and the threads of a male's tail reach seven percent beyond them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "sea_goldie"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 336, 240
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 24.9            # height of the snout, which puts the tips of the male's pelvic fins at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.3, 1.7),
    (1.6, 2.9, -2.9, 2.6),
    (4.5, 5.5, -5.4, 3.7),
    (7.0, 7.8, -7.2, 4.4),
    (10.0, 10.1, -8.8, 5.2),
    (16.5, 13.9, -10.5, 6.2),
    (21.0, 15.5, -11.0, 6.6),
    (25.0, 16.4, -11.2, 6.9),
    (32.0, 17.1, -11.2, 6.9),
    (38.0, 16.8, -10.9, 6.8),
    (45.0, 15.5, -10.1, 6.4),
    (52.0, 13.4, -8.8, 5.65),
    (62.0, 9.2, -6.5, 4.1),
    (69.0, 6.4, -5.6, 2.75),
    (74.0, 5.6, -5.7, 1.9),
    (79.0, 6.3, -6.5, 0.0),
])
MOUTH_CORNER = 4.5
JOINTS = (52.0, 69.0, 74.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way. The flank is widest below its middle, as in life, so the coloured upper half leans back
# and gets some of the light from above.
BODY_SHAPE = [(0.34, 0.040), (0.86, 0.360), (1.00, 0.66), (0.74, 0.900)]
REAR_SHAPE = [(0.36, 0.045), (0.85, 0.345), (1.00, 0.63), (0.74, 0.890)]
TAIL_SHAPE = [(0.44, 0.060), (0.84, 0.310), (1.00, 0.58), (0.76, 0.860)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.30, 0.62, 0.55, 0.0)    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth, turned up a little."""
    return SNOUT - 0.3 - np.asarray(d) * 0.42


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.24 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.5], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 16.5


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.04), (0.76, 0.16), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT, CHEEK_AT, CHEEK_AT, CHEEK_AT, 15.5, 14.0], [(0.35, 0.035), (0.78, 0.240), (1.0, 0.710), (0.74, 0.915)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section([EYE["d"]] * 5 + [8.6], [(0.38, 0.035), (0.72, 0.14), (1.0, 0.66), (0.71, 0.905)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    # The edge of the gill cover: rounded, furthest back above the base of the pectoral fin.
    gill = section([24.0, 24.2, 24.8, 25.6, 22.6, 19.5], [(0.34, 0.038), (0.82, 0.295), (1.03, 0.70), (0.78, 0.910)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, 0.15, 0)], axis=1)
    end = section(79.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * (0.82, 0.86, 1, 1, 0.86, 0.82)
    end[:, 2] += (-1.6, -1.3, -1.0, -1.0, -1.3, -1.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.6, 0.4, 0.15)     # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([38, 38, 38, 38, 37, 36], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 8, 10, 11
EYE = dict(d=9.4, y=SNOUT + 1.7, radius=2.95)
EYE_RIM = 1.30      # the foot of the dome, the raised rim of the socket, reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (244, 2), "pectoral": (244, 56), "caudal": (2, 113), "dorsal_1": (114, 113), "anal": (114, 194),
          "pelvic": (246, 113), "eye": (246, 158), "jaw": (284, 158), "mouth": (284, 180), "gills": (294, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 10, 16           # rays of the dorsal fin
SPLIT = 13                      # the ray that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them
DORSAL_BASE = np.concatenate([np.linspace(19.0, 43.6, SPINES), np.linspace(46.2, 71.6, SOFT)])
# Upper edge of the spread fin; the tips of its rays lie on it.
DORSAL_EDGE = {"male": ([22.4, 26.0, 30.0, 34.0, 45.0, 55.0, 63.0, 70.0, 74.0, 76.4], [18.9, 21.2, 22.6, 23.0, 21.6, 18.7, 15.4, 11.8, 9.2, 7.4]),
               "female": ([22.4, 26.0, 30.0, 34.0, 45.0, 55.0, 63.0, 70.0, 74.0, 76.0], [17.4, 19.8, 21.4, 21.9, 20.6, 17.9, 14.7, 11.2, 8.8, 7.2])}
# The third spine of the male, from the edge of the fin to the end of its thread.
THREAD = [(25.0, 17.6), (28.0, 21.5), (31.0, 25.2), (34.2, 28.4), (38.0, 30.9), (42.5, 32.8), (48.6, 34.6)]
THREAD_SHEET = [[(24.4, 19.0), (32.0, 21.0), (37.6, 29.0), (32.6, 29.4)], [(32.6, 29.4), (37.6, 29.0), (49.6, 33.6), (48.9, 36.0)]]


def dorsal_rays(form):
    """Ten spines and sixteen soft rays under one even edge, all leaning back."""
    tips = DORSAL_BASE + np.interp(np.arange(SPINES + SOFT), [0, 3, 9, 20, 25], [3.4, 5.6, 6.4, 6.2, 4.4])
    return [((b, float(top(b)) - 1.1), (t, SNOUT + float(np.interp(t, *DORSAL_EDGE[form])))) for b, t in zip(DORSAL_BASE, tips)]


def anal_rays(form="male"):
    """Three spines and seven soft rays, the hindmost corner pointed."""
    bases = [46.0, 47.8, 49.8, 52.2, 54.6, 57.0, 59.4, 61.8, 64.2, 66.6]
    tips = [(49.0, -12.0), (52.6, -13.2), (56.2, -14.0), (60.0, -14.6), (63.6, -14.9), (67.4, -14.8), (71.4, -13.9), (71.4, -11.4), (70.8, -9.0), (70.0, -6.9)]
    return [((b, float(bot(b)) + 0.9), (p, SNOUT + q)) for b, (p, q) in zip(bases, tips)]


# The lyre of the tail: height of its outer and its inner edge above the middle, at each length.
LYRE = {"male": (([74.0, 80.0, 85.0, 90.0, 96.0, 102.0, 107.0], [5.6, 8.9, 11.2, 13.1, 14.9, 16.1, 16.8]),
                 ([82.0, 83.0, 85.0, 88.0, 92.0, 97.0, 102.0, 107.0], [0.0, 3.4, 6.6, 9.6, 12.1, 14.0, 15.35, 16.3])),
        "female": (([74.0, 80.0, 85.0, 90.0, 95.0, 100.0], [5.6, 9.1, 11.8, 14.1, 16.0, 17.5]),
                   ([82.4, 83.2, 85.0, 88.0, 92.0, 96.0, 100.0], [0.0, 3.4, 7.0, 10.6, 13.6, 15.4, 16.9]))}
LOBE = [[(72.6, 0.0), (72.6, 6.3), (86.0, 13.3), (84.0, 0.0)], [(84.0, 0.0), (86.0, 13.3), (108.0, 20.4), (108.0, 15.6)]]


def pectoral_rays(form="male"):
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    rays = []
    for t in np.linspace(1, -1, 9):     # the upper rays are the longest, which gives a rounded point
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [8.0, 12.0, 16.5, 20.0, 21.3, 19.5])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -12, 4]))
        rays.append(((0.4 * t, 1.9 * t), (0.4 * t + length * np.cos(angle), 1.9 * t + length * np.sin(angle))))
    return rays


def pelvic_rays(form="male"):
    """Hanging fins: the leading edge, lowest in the water, is at +q."""
    tips = {"male": [(17.6, 7.8), (21.8, 6.9), (23.2, 4.2), (22.0, 1.2), (18.6, -1.8), (13.4, -4.0)],
            "female": [(15.0, 2.6), (18.6, 1.6), (19.6, -0.2), (17.6, -1.8), (14.6, -3.0), (11.0, -3.9)]}[form]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 6), tips)]


def fins():
    """The sheets of the fins in their own planes, which for the fins on the midline is (d, y)."""
    dorsal, more = dorsal_rays("male"), dict(pad=0.6, embed=1.6)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 1], [0, 3, 8, SPLIT], pad=0.6, embed=2.2),
        "dorsal_2": Fin(dorsal[SHARED:], [0, 7, SPINES + SOFT - SHARED - 1], pad=0.6, embed=2.2),
        "anal": Fin(anal_rays(), [0, 3, 6, 9], pad=0.6, embed=2.0),
        "pectoral": Fin(pectoral_rays(), [0, 4, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.9, SNOUT - 5.6, z(25.2)])
PECTORAL_ALONG = unit([0.34, 0.04, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.26, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.0, SNOUT - 10.5, z(25.0)])
PELVIC_ALONG = unit([0.24, -0.40, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.90, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 2, 0))
    body = model.bone("body", "root", (0, SNOUT + 2, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, DORSAL_PIVOTS[0], z(DORSAL_BASE[0])))
    model.bone("dorsal_fin_2", "rear", (0, DORSAL_PIVOTS[1], z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(66.6)), z(52.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.floor(np.array(LAYOUT["skin"]) - loft.bounds()[0]) + 0.5
    model.corner = corner

    def patch(name="mouth"):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            body.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            continue
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        # the last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin",
                 attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=side < 0)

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
    for index, mesh, chosen in ((FIRST_REAR, rear, (0, 1, 2, 3, 4, 5)), (FIRST_TAIL, tail, (0, 2, 3, 4, 5)), (FIRST_CAUDAL, caudal, (0, 2, 3, 5))):
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (7, 0), flat[k], flat[k + 1], flat[k + 1] - (7, 0)], inside=centre, island="skin", mirrored=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner
    for k in (1, 2, 3):
        caudal.add([ring[j] * (side, 1, 1) for j, side in ((k, 1), (k + 1, 1), (k + 1, -1), (k, -1))], [flat[j] - (1, 0) for j in (k, k + 1, k + 1, k)],
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a small wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, z(3.0)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)
    parts = add_fins(model)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.019)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), parts


def add_fins(model):
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))

    def sheet(mesh, quads, at, island):
        """Free quads on the midline; `at` is the place on the texture of (0, 0)."""
        for quad in quads:
            mesh.add([(0, q, z(p)) for p, q in quad], [(at[0] + p * DENSITY, at[1] - q * DENSITY) for p, q in quad], outward=(-1, 0, 0), island=island, attrs=quad)

    # The first part has the thread of the third spine on a sheet of its own above the fin. Both parts lie
    # on one grid of texels: where they overlap at the joint they show the same.
    first, high = parts["dorsal_1"], SNOUT + max(q for quad in THREAD_SHEET for _, q in quad)
    x, y = LAYOUT["dorsal_1"]
    at = np.array([np.ceil(x - first.low[0] * DENSITY), np.ceil(y + high * DENSITY)])
    first.add_to(model.mesh("dorsal_fin_1"), corner=at + (first.low[0] * DENSITY, -first.high[1] * DENSITY), island="dorsal_1", **midline)
    sheet(model.mesh("dorsal_fin_1"), [[(p, SNOUT + q) for p, q in quad] for quad in THREAD_SHEET], at, "dorsal_1")
    second = parts["dorsal_2"]
    x, y = LAYOUT["dorsal_2"]
    at = np.array([np.ceil(x - second.low[0] * DENSITY), np.ceil(y + second.high[1] * DENSITY)])
    second.add_to(model.mesh("dorsal_fin_2"), corner=at + (second.low[0] * DENSITY, -second.high[1] * DENSITY), island="dorsal_2", **midline)
    parts["anal"].add_to(model.mesh("anal_fin"), corner=LAYOUT["anal"], island="anal", **midline)

    x, y = LAYOUT["caudal"]
    lobes = [[(p, AXIS + sign * q) for p, q in quad] for sign in (1, -1) for quad in LOBE]
    sheet(model.mesh("caudal_fin"), lobes, (x - 72.6 * DENSITY, y + (AXIS + 20.4) * DENSITY), "caudal")

    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
    return parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome with the rim of the socket, on the flat of the cheek and looking where
    that face looks. Returns the corners of the plain eye that is seen from afar."""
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

    foot, dome = circle(EYE_RIM, -0.25), circle(0.80, 0.70)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.20, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, and an orange at half its light is a brown.
# So the colours are painted as light and yellow as they can be without leaving their hue.

VIOLET = (172, 112, 255)
BLUE = (96, 112, 255)
GOLD = (255, 212, 66)

FEMALE = ([0.00, 0.10, 0.28, 0.50, 0.68, 0.84, 1.00],
          [(255, 148, 28), (255, 152, 34), (255, 158, 44), (255, 170, 58), (255, 182, 72), (255, 204, 110), (255, 216, 136)])
MALE = ([0.00, 0.10, 0.28, 0.46, 0.62, 0.80, 1.00],
        [(240, 98, 112), (244, 106, 122), (250, 138, 154), (255, 180, 194), (255, 210, 222), (255, 232, 242), (252, 226, 242)])

# The rows of scales run level along the flank and close ranks towards the tail; those above meet the
# base of the dorsal fin one after another. Real scales are half as large: these are as fine as the texels allow.
ROW_ZERO = ([25, 52, 66, 80], [SNOUT - 2.6, SNOUT - 1.3, SNOUT - 0.7, SNOUT - 0.4])
ROW_WIDTH = ([25, 48, 62, 72, 80], [1.72, 1.68, 1.38, 1.16, 1.16])
SCALE_LENGTH = ([0, 48, 70, 80], [2.05, 2.0, 1.62, 1.5])
_AT = np.linspace(0, 100, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.1 / np.interp(_AT[1:], *SCALE_LENGTH))])


def scales(d, h, corner):
    """Row and column of the scale at each texel, and how many texels it lies behind and below the scale's
    middle. The middles are moved onto whole texels, so that all scales of a row look the same."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    number = np.round((np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH))
    shift = 0.5 * (number % 2)
    column = np.floor(np.interp(d, _AT, _COLUMNS) + shift)
    centre = np.interp(column + 0.5 - shift, _COLUMNS, _AT)
    height = np.interp(centre, *ROW_ZERO) - number * np.interp(centre, *ROW_WIDTH)
    return number, column, xs - np.floor((centre - 50) * DENSITY + corner[0]), ys - np.floor(-height * DENSITY + corner[1])


def paint_skin(form, attrs, corner):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d = d + 50
    colour = (female_trunk if form == "female" else male_trunk)(d, y - SNOUT, h, t, corner)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.55, 0.75, 0.90, 1.0], [0.88, 0.91, 0.95, 1.0, 1.02, 1.02, 1.0, 1.0])[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.16 * step(GILL_RING + 1.10, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 4.7))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, y - SNOUT, k, ring, t, h), colour)


def female_trunk(d, y, h, t, corner):
    """Orange, yellow towards the tail and along the base of the dorsal fin, with a fine violet pink net."""
    colour = ramp(t, *FEMALE)
    colour = mix(colour, (255, 202, 46), 0.75 * step(44, 66, d) * step(0.62, 0.15, t) + 0.55 * step(60, 74, d) * step(0.15, 0.62, t))
    colour *= (1 + 0.05 * (noise(d * 0.16, h * 0.16, 1) - 0.5))[..., None]
    number, column, dx, dy = scales(d, h, corner)
    net = np.interp(d, [24, 28, 50, 64, 72], [0.35, 1.0, 1.0, 0.45, 0.0]) * np.interp(t, [0.05, 0.14, 0.30, 0.62, 0.84], [0.0, 0.7, 1.0, 0.75, 0.0])
    edge = (dx == 2) & (np.abs(dy) <= 1) | (dx == 1) & (np.abs(dy) == 2)
    colour = mix(colour, (240, 132, 150), 0.52 * net * edge)
    return mix(colour, (255, 184, 62), 0.45 * net * (np.abs(dx) <= 1) * (np.abs(dy) <= 1))


def male_trunk(d, y, h, t, corner):
    """Fuchsia back, whitish pink flanks with a yellow dot on every scale, red tail stalk with orange dots."""
    red = (246, 92, 78)
    colour = ramp(t, *MALE)
    colour = mix(colour, (246, 124, 142), 0.80 * step(33, 25, d) * step(0.90, 0.70, t) * step(0.05, 0.28, t))    # the flank clears up behind the shoulder
    behind = step(54, 71, d + 4 * (noise(d * 0.3, h * 0.3, 3) - 0.5))
    colour = mix(colour, red, 0.92 * behind)
    colour *= (1 + 0.05 * (noise(d * 0.16, h * 0.16, 1) - 0.5))[..., None]
    number, column, dx, dy = scales(d, h, corner)
    shown = np.interp(d, [24.5, 28, 31, 62, 72, 76], [0.0, 0.55, 1.0, 1.0, 0.65, 0.0]) * np.interp(t, [0.07, 0.17, 0.26, 0.74, 0.90], [0.0, 0.55, 1.0, 1.0, 0.0])
    small = d > 60
    body = (np.abs(dx) <= 1) & (np.abs(dy) <= 1)
    core = np.where(small, (dx >= 0) & (dx <= 1) & (np.abs(dy) <= 1), body)
    corners = body & (np.abs(dx) + np.abs(dy) == 2) & ~small
    dot = mix(np.broadcast_to(np.array(GOLD, float), colour.shape), (255, 158, 52), 0.75 * behind)
    colour = mix(colour, (255, 190, 134), 0.16 * shown)      # their glow, which keeps the flank warm when the dots are too small to see
    colour = mix(colour, dot, shown * core * np.where(corners, 0.55, 0.96))
    # the free edge of the scale behind the dot, a shade of pink
    return colour * (1 - 0.055 * ((dx == 2) & (np.abs(dy) <= 1)) * step(26, 32, d) * step(0.88, 0.74, t) * step(0.06, 0.18, t))[..., None]


STREAK = [(11.4, -2.3), (15.0, -4.0), (19.0, -5.4), (23.0, -6.5), (27.6, -7.5)]    # from below the eye to the base of the pectoral fin


def paint_head(form, d, y, k, ring, t, h):
    female = form == "female"
    head = ramp(t, *FEMALE) if female else ramp(t, [0.0, 0.10, 0.30, 0.52, 0.70, 0.85, 1.0],
                                                [(240, 98, 112), (244, 106, 122), (250, 126, 146), (250, 134, 160), (246, 176, 212), (238, 204, 246), (236, 210, 250)])
    if female:
        head = mix(head, (255, 146, 40), 0.35 * step(26, 14, d) * step(0.45, 0.2, t))
        head = mix(head, (226, 118, 140), 0.40 * step(1.0, 0.35, np.hypot((d - 18.8) / 5.0, (y + 0.4) / 4.4)))     # a violet bloom on the cheek
    else:
        head = mix(head, (232, 84, 100), 0.55 * step(9, 2, d) * step(0.45, 0.2, t))
    head *= np.interp(t, [0.0, 0.08, 0.25, 0.70, 0.88, 1.0], [0.88, 0.92, 0.97, 1.02, 1.0, 1.0])[..., None]
    head *= (1 + 0.05 * (noise(d * 0.45, h * 0.45, 2) - 0.5))[..., None]
    sides = step(0.94, 0.82, t)     # on the level throat a height says nothing about the place

    # Edge of the preopercle and a light rim along the gill cover: relief from soft light and shade.
    line, _ = polyline_distance(d, y, [(17.0, 7.4), (18.4, 3.0), (18.4, -2.0), (17.0, -6.0), (13.4, -7.6)])
    shade = (214, 104, 40) if female else (206, 78, 118)
    head = mix(head, shade, 0.34 * sides * step(0.75, 0.25, line))
    rim = step(GILL_RING - 0.30, GILL_RING - 0.05, ring) * step(1.4, 2.4, k) * (k < 4.8)
    head = mix(head, (255, 196, 96) if female else (255, 172, 190), 0.40 * rim)
    head = mix(head, shade, 0.45 * (ring > GILL_RING - 0.07) * step(1.2, 2.2, k) * (k < 4.8))

    # The streak from the eye to the base of the pectoral fin.
    away, along = polyline_distance(d, y, STREAK)
    if female:
        head = mix(head, (255, 128, 34), 0.70 * (away < 1.15) * (d > 11))
        head = mix(head, VIOLET, 0.92 * (away < 0.62) * (d > 11))
    else:
        head = mix(head, (228, 188, 246), 0.80 * sides * step(0.2, 1.2, np.interp(d, *np.transpose(STREAK)) - y) * step(12, 24, d + 4) * (d < 26))
        head = mix(head, (255, 152, 94), 0.95 * (away < np.interp(d, [11, 15, 26], [0.75, 1.10, 1.25])) * (d > 10.6))

    # Lips around a small mouth and a fold behind them.
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0, 1.6, 3.4, 4.8], [2.0, 1.25, 0.9, 0.4])
    front = (y > cleft - 0.4) & (d < 4.8)
    lip = front & (y < cleft + height)
    head = mix(head, (255, 176, 74) if female else (240, 120, 148), 0.75 * lip)
    head = mix(head, shade, 0.40 * (front & ~lip & (y < cleft + height + 0.45)))
    head = mix(head, (190, 82, 30) if female else (168, 60, 90), 0.75 * (y > cleft - 0.6) * (y < cleft + 0.34) * (d < 4.8))
    return mix(head, (176, 84, 30) if female else (156, 54, 78), 0.70 * (np.hypot(d - 4.9, y - 3.4) < 0.36))      # nostril


def paint_jaw(form, attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colours = [(255, 178, 78), (255, 186, 76), (255, 210, 122)] if form == "female" else [(244, 150, 184), (236, 188, 232), (236, 210, 250)]
    colour = ramp(k, [0.0, 0.8, 2.0], colours)
    return mix(colour, (190, 82, 30) if form == "female" else (168, 60, 90), 0.30 * (k < 0.22))


def paint_eye(form, attrs):
    """Female: violet blue iris with a thin golden ring round the pupil. Male: orange yellow iris in a pale ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if form == "female":
        colour = ramp(b, [-0.9, 0.0, 0.9], [(170, 108, 240), (140, 92, 255), (122, 96, 255)])
        colour = np.where((radius < 0.54)[..., None], (255, 214, 92), colour)
        rim = ramp(b, [-1.3, 1.3], [(255, 176, 60), (255, 152, 40)])
        colour = np.where((radius > 0.98)[..., None], (232, 124, 90), colour)
    else:
        colour = ramp(b, [-0.9, 0.9], [(255, 172, 196), (246, 132, 156)])
        colour = np.where((radius < 0.72)[..., None], ramp(b, [-0.7, 0.7], [(255, 200, 48), (255, 160, 32)]), colour)
        rim = ramp(b, [-1.3, 1.3], [(250, 150, 174), (240, 108, 128)])
        colour = np.where((radius > 0.92)[..., None], (214, 88, 112), colour)
    colour = np.where((radius <= (0.42 if form == "female" else 0.47))[..., None], (22, 24, 40), colour)
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (244, 248, 255), colour)


THIN = 0.20     # half a ray: a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0, thickness=THIN):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig) * step(1.5 / DENSITY, 3.0 / DENSITY, m.gap))


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    lengths = np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), lengths)


def paint_dorsal(form, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`. Its base is scaled and
    has the colour of the back."""
    rays = dorsal_rays(form)
    m = paintkit.FinMap(p, q, rays)
    soft = m.cell >= SPINES - 1
    if form == "female":
        colour = ramp(m.along, [0.0, 0.25, 0.55, 1.0], [(255, 154, 38), (255, 164, 42), (255, 188, 54), (255, 204, 80)])
        line, edge = (238, 158, 34), (168, 132, 250)
    else:
        colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(242, 106, 118), (238, 96, 100), (232, 74, 66), (222, 60, 62)])
        line, edge = (200, 52, 56), BLUE
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 4, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, line, 0.45, branch=0.6, first=SPINES)
    # behind each spine the membrane falls away from its tip, most in front
    notch = np.where(soft, 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)), np.interp(m.cell, [0, 3, SPINES], [0.22, 0.14, 0.08]) * np.clip(m.across, 0, 1))
    border = from_edge(m, rays) - notch * 7
    colour = mix(colour, edge, (0.70 if form == "female" else 0.90) * (border < 0.42) * step(0.8, 1.6, m.cell + m.across))
    alpha = m.inside & (border >= 0) & (m.cell >= first) & (m.cell <= last)
    if form == "male":
        away, along = polyline_distance(p, q - SNOUT, THREAD)
        on = (away < np.interp(along, [0.0, 0.25, 0.6, 1.0], [0.70, 1.00, 0.46, 0.26])) & (along > 0.02)
        colour = np.where((on & (first == 0))[..., None], ramp(along, [0.0, 0.3, 1.0], [(236, 88, 92), (244, 92, 72), (255, 150, 92)]), colour)
        alpha |= on & (first == 0)
    return colour, alpha


def paint_anal(form, p, q):
    rays = anal_rays(form)
    m = paintkit.FinMap(p, q, rays)
    border = from_edge(m, rays) - 0.25 * np.sin(np.pi * np.clip(m.across, 0, 1))
    if form == "female":
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(255, 180, 56), (255, 192, 60), (255, 206, 84)])
        colour = rays_of(m, colour, (236, 164, 40), 0.50, first=2)
        colour = mix(colour, (150, 126, 250), 0.75 * (border < 0.42) * (m.cell + m.across < 6.4))
    else:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(255, 206, 214), (252, 222, 226), (232, 224, 246)])
        colour = rays_of(m, colour, (212, 192, 234), 0.45, first=2)
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        speck = ((xs + 3 * (ys // 3 % 2)) % 6 < 2) & (ys % 3 < 2) & (m.along > 0.10) & (border > 0.9)
        colour = mix(colour, (255, 212, 84), 0.65 * speck)
        colour = mix(colour, (255, 206, 60), 0.70 * (m.cell < 2) * (border > 0.5))
        colour = mix(colour, (104, 150, 255), 0.90 * (border < 0.45) * (m.cell + m.across < 6.4))
    return colour, m.inside & (border >= 0)


def paint_caudal(form, p, q):
    """The lyre. Its rays are drawn at even shares of the height of a lobe, so they bend with it."""
    outer, inner = LYRE[form]
    height, high = np.abs(q - AXIS), np.interp(p, *outer)
    low = np.where(p < inner[0][0], -1.0, np.interp(p, *inner))
    share = height / high
    alpha = (height <= high) & (height >= low) & (p <= inner[0][-1])
    along = step(75, 100, p)
    line = (np.abs(share * 6 - np.round(share * 6)) * high / 6 < THIN) & (high > 6.2)
    if form == "female":
        colour = ramp(along, [0.0, 0.25, 1.0], [(255, 178, 46), (255, 192, 54), (255, 206, 80)])
        colour = mix(colour, (240, 162, 40), 0.40 * line * step(75, 78, p))
        rim, hem = (180, 136, 236), (255, 232, 130)
    else:
        colour = ramp(along, [0.0, 0.30, 0.65, 1.0], [(246, 92, 76), (246, 78, 58), (250, 100, 52), (255, 150, 62)])
        colour = mix(colour, (210, 54, 50), 0.40 * line * step(75, 78, p))
        rim, hem = (92, 112, 255), (206, 236, 74)
    # Edges one to two texels wide: blue outside, yellow inside. In the thin tips neither fits.
    room = step(0.9, 1.8, np.where(p < inner[0][0], high, high - low))
    slope = np.interp(p, [74, 100], [1.18, 1.05])
    colour = mix(colour, rim, (0.45 if form == "female" else 0.90) * ((high - height) / slope < 0.48) * room * step(76, 79, p))
    inside = np.minimum(height - low, np.where(height < 4, (np.interp(height, inner[1][:3], inner[0][:3]) - p), 9.0))
    colour = mix(colour, hem, (0.50 if form == "female" else 0.90) * (inside < 0.62) * (p > 80) * room)
    return colour, alpha


def paint_pectoral(form, p, q):
    """Clear in life: close to the tone of the flank behind it, so that it reads as a veil and not as a plate."""
    rays = pectoral_rays(form)
    m = paintkit.FinMap(p, q, rays)
    if form == "female":
        colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], [(255, 158, 44), (255, 178, 56), (255, 196, 78), (255, 212, 112)])
        colour = rays_of(m, colour, (244, 156, 46), 0.45, branch=2)
    else:
        colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(255, 116, 62), (252, 122, 116), (250, 140, 150), (255, 184, 196)])
        colour = rays_of(m, colour, (240, 104, 116), 0.45, branch=2)
        spot = np.hypot((p - 14.6) / 3.7, (q - 1.35 - 0.05 * (p - 14.6)) / 1.25)
        colour = np.where((spot < 1)[..., None], (232, 20, 214), colour)
    colour *= (1 + 0.05 * (noise(m.position * 20, m.along * 4, 14) - 0.5))[..., None]
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, p, q):
    rays = pelvic_rays(form)
    m = paintkit.FinMap(p, q, rays)
    border = from_edge(m, rays)
    if form == "female":
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(255, 184, 54), (255, 204, 62), (255, 224, 92)])
        colour = rays_of(m, colour, (240, 160, 40), 0.45, branch=2)
        colour = mix(colour, (160, 130, 246), 0.60 * (m.ray < 0.42) * (m.cell == 0) * (m.across < 0.4) * (m.along > 0.2))
    else:
        # red in front, orange rays, magenta at the ends, blue along the leading edge
        colour = ramp(m.along, [0.0, 0.35, 0.65, 0.85, 1.0], [(246, 96, 92), (244, 70, 84), (226, 62, 140), (196, 48, 206), (168, 52, 226)])
        colour = mix(colour, (255, 172, 214), 0.45 * step(2.6, 4.6, m.cell + m.across) * step(0.75, 0.5, m.along))
        colour = rays_of(m, colour, (255, 156, 62), 0.80, branch=2)
        colour = mix(colour, (168, 52, 226), 0.70 * step(0.72, 0.90, m.along))
        colour = mix(colour, BLUE, 0.80 * ((m.cell == 0) & (m.across * m.gap < 0.45) & (m.along > 0.1)))
    return colour, m.inside & (m.along <= 1 - 0.022 * np.sin(np.pi * np.clip(m.across, 0, 1))) & (border >= 0)


def paint(form, model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin], alpha[skin] = paint_skin(form, attrs, model.corner)[skin], True
    ring = attrs[..., 4]
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_jaw(form, attrs)[mask], True
    plain = {"mouth": (206, 96, 84), "gills": (214, 112, 44)} if form == "female" else {"mouth": (206, 86, 104), "gills": (206, 88, 118)}
    for name, value in plain.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = value, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(form, attrs)[mask], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[LAYOUT["skin"][1]:LAYOUT["caudal"][1] - 3, int(np.nonzero(skin)[1].max()) - 6:LAYOUT["dorsal_2"][0] - 1] = True
    alpha &= ~(beyond & ~skin) & ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.5 * tongues))
    whole = SPINES + SOFT
    painters = {"dorsal_1": lambda *a: paint_dorsal(*a, 0, SHARED), "dorsal_2": lambda *a: paint_dorsal(*a, SHARED, whole),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

DORSAL_PIVOTS = (SNOUT + 13.4, SNOUT + 5.6)      # heights towards which the two parts of the dorsal fin fold


def fold(clip, front, below):
    """Lowers the dorsal and anal fins to the given shares of their height; the male's thread lies back with them."""
    clip.hold("dorsal_fin_1", "scale", (1, front, 1))
    # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
    high, low = DORSAL_PIVOTS
    tip = dorsal_rays("male")[SPLIT][1][1]
    clip.hold("dorsal_fin_2", "scale", (1, round((high + (tip - high) * front - low) / (tip - low), 3), 1))
    clip.hold("anal_fin", "scale", (1, below, 1))


def animations():
    clips = {}
    sides = (("right", 1, 0), ("left", -1, 1))

    # Hovering above the reef while picking plankton: the pectoral fins scull busily, the body hangs almost
    # still with its head tipping up and down, and the tail only trails after.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.9, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, late in sides:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=150 * late: (0, s * (-20 + 22 * animkit.sine(phase, 6, l)), s * 12 * animkit.sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=150 * late: (4 * animkit.sine(phase, 1, l), 0, s * (-4 + 5 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 1.1 * UNIT * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two tail beats a second, the pectoral fins still rowing at their own pace.
    swim = animkit.Clip(1.0, 30)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 9.0, 105), ("caudal_fin", 14.0, 165)], cycles=2)
    for side, sign, late in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=180 * late: (0, s * (-4 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 4))
    fold(swim, 0.80, 0.90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins folded.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 9.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign, _ in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 17, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 8, sign * 4))
    fold(dart, 0.30, 0.45)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, UNIT * (-(SNOUT + 2) + 6.4 + 6.0 * max(0.0, -curl(phase))), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (16, 0, -sign * 6))
    fold(flop, 0.70, 0.85)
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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish)))
    check_layout(fish)
