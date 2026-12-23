"""Blind cave tetra, the cave form of the Mexican tetra (Astyanax mexicanus): model, texture and animations.

    python tools/species/blind_cave_tetra.py            writes the three asset files
    python tools/species/blind_cave_tetra.py --layout   writes a texture that shows the layout instead

A fish of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the snout, `h` the height above it. The outline is measured from a living fish
exactly from the side: 29.5 % deep just before the dorsal fin, humped behind the head, half as wide as deep.

It has no eye: skin has closed over the socket, which stays as a shallow hollow in front of the silvery plates
of the cheek. It has no pigment either. What colour there is comes from within, the blood at the gills and
along the flank, and from the silver of the scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "blind_cave_tetra"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.36          # texels per percent, so a texel is a quarter of a millimetre of fish
SNOUT = 32.4            # height of the snout, which puts the belly at y = 0.2
MIDDLE = SNOUT + 3.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.3, -1.5, 1.75),
    (3.6, 5.7, -3.5, 3.60),
    (8.0, 8.7, -5.7, 4.90),
    (13.0, 12.0, -7.7, 5.85),
    (20.0, 15.2, -10.0, 6.90),
    (26.0, 16.8, -11.1, 7.15),
    (33.0, 17.7, -11.6, 7.30),
    (42.0, 18.0, -11.1, 6.90),
    (47.0, 17.0, -10.3, 6.40),
    (53.0, 15.2, -8.6, 5.55),
    (60.0, 13.5, -5.4, 4.40),
    (67.0, 11.8, -2.1, 3.30),
    (74.0, 9.7, 0.2, 2.35),
    (79.0, 8.2, 0.1, 1.75),
    (84.0, 7.0, -0.2, 1.25),
    (87.0, 6.7, 0.2, 0.20),
])
MOUTH_CORNER = 3.6
JOINTS = (53.0, 74.0, 84.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 3.4                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above, and pale skin turns grey there.
BODY_SHAPE = [(0.35, 0.030), (0.66, 0.125), (0.88, 0.310), (1.00, 0.730), (0.68, 0.920)]
REAR_SHAPE = [(0.38, 0.035), (0.69, 0.135), (0.90, 0.330), (1.00, 0.700), (0.64, 0.910)]
TAIL_SHAPE = [(0.52, 0.050), (0.84, 0.180), (1.00, 0.380), (0.98, 0.640), (0.66, 0.880)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.45, 0.60, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, opening at the very tip, its corner a little lower."""
    return SNOUT + 0.15 - np.asarray(d) * 0.95 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge
    of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.70 * w, b + 0.24 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.95):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.74, 0.14), (0.94, 0.36), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = section([18.0, 18.2, 18.8, 20.2, 20.8, 18.8, 15.2], [(0.37, 0.030), (0.69, 0.125), (0.90, 0.320), (1.0, 0.71), (0.69, 0.915)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # Where the eye of the river form bulges, this head is hollow: the third point lies further in than a full cheek would.
    socket = section([8.4, 8.4, 8.0, 7.4, 8.2, 8.0, 7.6], [(0.42, 0.030), (0.75, 0.120), (0.79, 0.390), (1.03, 0.740), (0.72, 0.915)])
    end = section(87.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (0.6, 0.2, -0.4, -1.0, -1.0, -0.2, 0.6)
    return [
        snout(0.0, [(0.42, 0.08), (0.74, 0.30), (0.95, 0.64)]),
        corner,
        socket,
        gill,
        shoulder,
        section([26, 26, 26, 26.5, 27, 26, 24.5], BODY_SHAPE),
        section([33, 33, 33, 33, 33, 32, 31], BODY_SHAPE),
        section(42.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, SOCKET_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (211, 2), "dorsal": (2, 92), "anal": (47, 92), "adipose": (109, 92), "jaw": (109, 106), "mouth": (126, 106),
          "gills": (135, 106), "pectoral": (146, 92), "pelvic": (189, 92)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE, ANAL_BASE, ADIPOSE_BASE = (42.6, 52.4), (57.0, 76.2), (74.4, 78.2)


def dorsal_rays():
    """High and pointed, its rear edge falling steeply from the tip."""
    tips = spread([(53.6, 25.6), (55.2, 26.0), (56.4, 24.2), (57.2, 21.4), (58.0, 18.2)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    """Long at its base, a lobe in front, then a hollow edge that runs low along the body."""
    tips = spread([(64.6, -11.0), (66.6, -11.6), (68.2, -9.4), (70.6, -6.2), (74.2, -3.7), (79.6, -2.2)], 13)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 13), tips)]


def adipose_rays():
    """A tiny flap without rays, free at its rounded rear end."""
    tips = [(75.6, 10.6), (77.2, 11.4), (79.0, 11.2), (80.2, 9.8), (79.4, 8.5)]
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ADIPOSE_BASE, 5), tips)]


def caudal_rays():
    """Forked, with broad lobes, the lower one a little longer."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [91.2, 92.6, 96.2, 98.8, 100.0, 97.6])
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.85, 1.0], [0, 1.9, 5.6, 9.1, 11.7, 11.8]) * (np.sign(t) if t > 0 else -1.10)
        rays.append(((84.4 + 0.9 * (1 - s), AXIS + 3.1 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(13.2, 1.5), (13.6, 0.5), (12.4, -1.1), (10.0, -2.5), (7.0, -3.1)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 5), tips)]


def pelvic_rays():
    tips = [(9.4, 1.8), (9.8, 0.7), (9.2, -0.8), (7.8, -2.0), (5.6, -2.7)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.0, -1.0, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.5, embed=1.4)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 8], pad=0.5, embed=1.6),
        "anal": Fin(anal_rays(), [0, 2, 5, 12], pad=0.5, embed=1.6),
        "adipose": Fin(adipose_rays(), [0, 2, 4], pad=0.4, embed=1.0),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 10, 13, 16], pad=0.5, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.9, SNOUT - 7.2, z(20.6)])
PECTORAL_ALONG = unit([0.42, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3, SNOUT - 10.4, z(41.6)])
PELVIC_ALONG = unit([0.28, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.50, -0.86, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(38))))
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
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[WIDEST], tip[WIDEST] * flip, hinge[WIDEST] * flip, hinge[WIDEST]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[WIDEST], hinge[WIDEST] * flip, hinge[WIDEST + 1] * flip, hinge[WIDEST + 1]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 2, 4, 6]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.4, 0), flat[k], flat[k + 1], flat[k + 1] - (4.4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[:, 2] -= 0.25      # the lower lip closes a hair before the upper one
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, float(z(2.6))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "tail"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=(), keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0135)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so a pale fish is painted close to white there
# and its colour lies in small differences of hue. The back gets full light and may be darker.

# The skin from the middle of the back (0) to the middle of the belly (1).
SKIN = ([0.00, 0.10, 0.22, 0.34, 0.46, 0.60, 0.78, 0.90, 1.00],
        [(202, 189, 212), (208, 196, 219), (220, 207, 230), (232, 217, 238), (250, 230, 238), (255, 234, 228), (255, 244, 232), (255, 249, 240), (255, 251, 246)])
SILVER, ICE, GOLD = (255, 255, 255), (236, 248, 252), (255, 242, 200)
ROSE, BLOOD = (250, 186, 190), (232, 92, 104)

# Heights along the fish: the middle of the silver band and its half width, and the rosy stripe below it.
BAND = ([18.0, 24.0, 32.0, 42.0, 52.0, 62.0, 70.0, 78.0, 86.0], [6.2, 7.2, 8.4, 9.0, 8.8, 7.8, 6.4, 4.8, 3.7])
BAND_HALF = ([18.0, 26.0, 40.0, 54.0, 66.0, 76.0, 86.0], [1.6, 2.7, 2.6, 2.1, 1.5, 1.2, 0.9])
BLUSH = ([18.0, 30.0, 45.0, 60.0, 72.0, 86.0], [2.6, 3.6, 4.4, 4.2, 3.6, 2.4])


def texels():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys


def scale_cell():
    """Which scale a texel belongs to, four texels long and four high, every other row shifted, and whether it lies on the scale's free edge."""
    xs, ys = texels()
    row = ys // 4
    shifted = xs + 2 * (row % 2)
    edge = np.where(np.isin(ys % 4, (1, 2)), shifted % 4 == 3, shifted % 4 == 2)     # bent like a scale's rim
    return shifted // 4, row, edge


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    column, row, edge = scale_cell()
    chance = cell_random(column, row, 5)
    scaled = step(20.5, 23.0, d) * step(85.0, 82.0, d)
    colour = ramp(t, *SKIN)
    middle, half = np.interp(d, *BAND), np.interp(d, *BAND_HALF)

    # Warm and translucent below: the net of the scales shows best on the belly.
    below = step(middle - half + 0.4, middle - half - 1.6, h)
    colour = mix(colour, (255, 236, 206), 0.40 * step(0.35, 0.75, noise(d * 0.13, h * 0.22, 3)) * below * step(0.95, 0.80, t) * step(66, 54, d))
    colour = mix(colour, (238, 184, 176), 0.40 * edge * below * scaled * step(1.0, 0.86, t))
    colour = mix(colour, (255, 252, 240), 0.40 * (chance > 0.70) * ~edge * below * scaled)
    # Above, the scales are little more than a shimmer.
    colour = colour * (1 - 0.035 * edge * scaled * (1 - below))[..., None]

    # Blood along the flank under the silver, stronger behind the gills and on the stalk of the tail.
    blush = step(3.2, 0.4, np.abs(h - np.interp(d, *BLUSH))) * step(20, 24, d)
    colour = mix(colour, ROSE, (0.50 + 0.18 * noise(d * 0.22, h * 0.4, 9)) * blush)
    colour = mix(colour, (248, 178, 180), 0.45 * step(79.5, 85.0, d))
    root = np.hypot((d - 21.8) / 3.0, (h + 4.4) / 5.0)
    colour = mix(colour, (244, 146, 152), 0.55 * step(1.1, 0.4, root))
    dorsal_root = np.hypot((d - 47.5) / 6.5, (h - top(d) + SNOUT) / 1.6)
    colour = mix(colour, (236, 180, 200), 0.28 * step(1.1, 0.3, dorsal_root))

    # The silver band: whole scales flash up, so its edges are ragged; it turns to ice below and to gold on the tail.
    away = np.abs(h - middle + 0.9 * (chance - 0.5)) / half
    band = step(1.35, 0.75, away) * step(19.0, 23.0, d) * step(86.0, 83.0, d)
    shine = mix(np.zeros_like(colour) + SILVER, ICE, 0.85 * step(0.1, -0.8, (h - middle) / half))
    shine = mix(shine, GOLD, 0.70 * step(66, 76, d) * (chance > 0.35))
    colour = mix(colour, shine, band * (0.80 + 0.20 * chance))
    colour = mix(colour, (204, 206, 224), 0.26 * edge * band * scaled)
    # single scales sparkle beyond the band
    spark = (cell_random(column, row, 23) > 0.86) & ~edge & (np.abs(h - middle) < half + 2.4) & (t > 0.27) & (d > 23) & (d < 78)
    colour = mix(colour, SILVER, 0.60 * spark)

    # the end of the tail stalk slants backwards into the light
    colour = colour * (1 - 0.12 * step(FIRST_CAUDAL, FIRST_CAUDAL + 0.4, ring))[..., None]

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.05, 0.16, 0.86, 1.0], [0.93, 0.97, 1.0, 1.0, 0.97])[..., None]
    colour = mix(colour, (216, 140, 150), 0.45 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.5) * (k < 5.6))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a rosy skin over silvery plates, the closed socket, the blood of the gills."""
    colour = ramp(t, [0.0, 0.14, 0.30, 0.46, 0.70, 1.0], [(210, 192, 210), (220, 202, 216), (246, 224, 232), (255, 230, 230), (255, 234, 230), (255, 242, 238)])
    colour = mix(colour, (255, 214, 210), 0.40 * step(6.0, 1.0, d))
    colour = mix(colour, ramp(t, *SKIN), step(8, 17, d) * step(0.50, 0.34, t))
    # The socket: skin a shade warmer than the head, a soft shadow along its lower and rear rim.
    socket = np.hypot((d - 7.4) / 2.7, (h - 2.7) / 2.5)
    colour = mix(colour, (246, 206, 204), 0.70 * step(1.15, 0.55, socket))
    rim = step(0.34, 0.08, np.abs(socket - 1.05)) * step(-1.3, 0.3, (d - 7.4) / 2.7 - (h - 2.7) / 2.5)
    colour = mix(colour, (222, 162, 166), 0.42 * rim)
    # Gills shining through as an upright patch before the edge of the gill cover, darkest in its core.
    gills = np.hypot((d - 17.3 - 0.10 * h) / 2.0, (h + 0.9) / 5.4)
    colour = mix(colour, (250, 164, 166), 0.80 * step(1.40, 0.75, gills))
    arches = 0.65 + 0.35 * np.cos(2 * np.pi * (d - 17.0 - 0.10 * h - 0.02 * h * h) / 1.9)
    colour = mix(colour, BLOOD, 0.85 * step(1.0, 0.45, gills) * arches)
    # The silvery plates of cheek and gill cover, crumpled like foil.
    plate = np.hypot((d - 12.1) / 3.1, (h + 0.2) / 3.9)
    foil = noise(d * 1.1, h * 0.9, 14)
    colour = mix(colour, (232, 204, 206), 0.55 * step(1.15, 0.75, plate))
    colour = mix(colour, (255, 255, 250), 0.95 * step(1.1, 0.8, plate) * step(0.40, 0.58, foil))
    colour = mix(colour, GOLD, 0.50 * step(1.1, 0.8, plate) * step(0.66, 0.80, noise(d * 0.9, h * 1.0, 31)))
    # crease in front of the gill cover, and below it the seam towards the throat
    crease, _ = polyline_distance(d, h, [(14.9, 4.6), (15.2, 0.6), (14.4, -3.6), (12.6, -5.2)])
    colour = mix(colour, (222, 146, 152), 0.36 * step(0.62, 0.18, crease))
    # the pale skin along the free edge
    colour = mix(colour, (255, 236, 234), 0.65 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 5.5))
    # Lips around the small mouth, a nostril high on the snout.
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (248, 190, 188), 0.60 * step(4.4, 2.6, d) * step(1.5, 0.7, np.abs(h - cleft)))
    colour = mix(colour, (176, 98, 104), 0.80 * ((np.abs(h - cleft) < 0.30) & (d < 3.7)))
    return mix(colour, (196, 130, 138), 0.65 * ((np.abs(d - 3.9) < 0.45) & (np.abs(h - 3.5) < 0.24)))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = mix(ramp(k, [0.0, 1.0, 2.0], [(252, 206, 202), (255, 228, 224), (255, 240, 236)]), (248, 196, 194), 0.45 * step(2.2, 0.2, d))
    return mix(colour, (176, 98, 104), 0.55 * (k < 0.16))


# Clear fins cannot be drawn see-through, so they are a pale bluish white, rosy where the blood enters them.
BASE, CLEAR, RAY, FRONT = (246, 204, 212), (238, 241, 255), (212, 216, 240), (252, 252, 255)


def rays(m, colour, ray, strength):
    """Rays as lines a shade denser than the membrane, only where they stand far enough apart."""
    near = np.where(m.cell == 0, 1 - m.across, np.where(m.cell == m.count - 2, m.across, np.minimum(m.across, 1 - m.across))) * m.gap
    twig = (np.abs(m.across - 0.5) * m.gap < 0.20) & (m.along > 0.55) & (m.gap > 1.5)
    return mix(colour, ray, strength * (((near < 0.24) & (m.gap > 0.85)) | twig) * (m.along > 0.05))


def front_edge(m, colour, light=1.0, cell=0):
    side = m.across if cell == 0 else 1 - m.across
    return mix(colour, np.array(FRONT) * light, 0.75 * ((m.cell == cell) & (side * m.gap < 0.55)))


def membrane(m, light=1.0):
    return rays(m, ramp(m.along, [0.0, 0.38, 1.0], np.array([BASE, CLEAR, CLEAR]) * light), np.array(RAY) * light, 0.60)


def paint_midline(m):
    return front_edge(m, membrane(m))


def paint_caudal(m):
    colour = mix(membrane(m), (244, 184, 190), 0.55 * step(0.30, 0.0, m.along))
    return front_edge(m, front_edge(m, colour), 1.0, m.count - 2)


def paint_adipose(m):
    return mix(np.zeros((*m.along.shape, 3)) + CLEAR, (232, 208, 224), 0.8 * step(0.6, 0.1, m.along))


def paint_paired(m):
    """They face upwards and get more light than the flank."""
    return front_edge(m, membrane(m, 0.88), 0.92)


PAINTERS = {"dorsal": paint_midline, "anal": paint_midline, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_paired}
PLAIN = {"mouth": (206, 126, 128), "gills": (206, 104, 112)}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask], alpha[mask] = painter(place)[mask], (place.inside & (place.along <= 1))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering, never quite still: the pectoral fins flutter in turn, the tail trembles.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 170)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * sine(phase, 6, l)), s * 9 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second, as it does all its life: one and a half easy beats a second.
    swim = animkit.Clip(0.6667, 28)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.4, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 4 * sine(phase, 1, l)), s * 3 * sine(phase, 1, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (10 + 2 * sine(phase, 1, l), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the same wave wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.5, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 9, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.9 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (9, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.6 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    xs, ys = texels()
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
