"""Atlantic hagfish (Myxine glutinosa): model, texture and animations.

    python tools/species/atlantic_hagfish.py            writes the three asset files
    python tools/species/atlantic_hagfish.py --layout   writes a texture that shows the layout instead

A grown animal of 35 cm at real size: 16 units to the block, so 5.6 units from the tips of the barbels to the end of the
tail. Lengths below are `d`, units behind those tips; heights are `y` above the entity's origin, with the belly at 0.2.
Proportions follow photographs of living animals: a nearly round body, thickest a little behind the middle, a snout cut
off bluntly round the single nostril, six short barbels, the mouth a slit on the underside half a body height behind the
tip, one gill opening on each side at 28 % of the length, the vent at 86 %, and behind it a paddle with a low fold of
skin round it. There are no eyes, jaws, paired fins or fin rays.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "atlantic_hagfish"
WIDTH, HEIGHT = 512, 128
DENSITY = 90        # texels per unit: a texel is 0.7 mm of the animal
NOSE_DENSITY = 150
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

SNOUT_TIP = 0.05    # the barbels reach this far ahead of the snout
TAIL_TIP = 5.46     # here the flesh ends and only the fold goes on
OUTLINE = Profile(("top", "bot", "w"), [    # height of back and belly, half width
    (SNOUT_TIP, 0.392, 0.284, 0.057),
    (0.13, 0.414, 0.258, 0.081),
    (0.26, 0.444, 0.229, 0.107),
    (0.48, 0.494, 0.211, 0.138),
    (0.78, 0.542, 0.203, 0.162),
    (1.10, 0.563, 0.200, 0.173),
    (1.70, 0.576, 0.200, 0.180),
    (2.30, 0.584, 0.200, 0.184),
    (3.10, 0.590, 0.200, 0.186),
    (3.60, 0.587, 0.202, 0.183),
    (4.25, 0.572, 0.208, 0.163),
    (4.55, 0.561, 0.215, 0.141),
    (4.85, 0.547, 0.229, 0.110),
    (5.15, 0.521, 0.258, 0.069),
    (TAIL_TIP, 0.432, 0.350, 0.005),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (1.10, 1.70, 2.30, 2.95, 3.60, 4.25, 4.85)
NECK = 0.80     # the head turns about this point
AXIS = 0.37     # height of the middle line there

# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half width
# and of the depth below the back. The trunk is round and a little flat below, the tail a lens.
TRUNK_SHAPE = np.array([(0.40, 0.040), (0.73, 0.150), (0.94, 0.320), (1.00, 0.520), (0.93, 0.715), (0.73, 0.875), (0.40, 0.972)])
SNOUT_SHAPE = np.array([(0.42, 0.035), (0.76, 0.150), (0.96, 0.330), (1.00, 0.540), (0.90, 0.750), (0.66, 0.910), (0.34, 0.990)])
TAIL_SHAPE = np.array([(0.32, 0.060), (0.64, 0.180), (0.89, 0.335), (1.00, 0.510), (0.89, 0.685), (0.64, 0.830), (0.32, 0.945)])
WIDEST = 4      # index of the widest point: the texture is anchored there
SLIM = 5.0      # behind this fewer faces show the curve

# Where the rings lie, bone by bone.
STATIONS = [(SNOUT_TIP, 0.13, 0.26, 0.48, 0.78), (), (), (), (), (), (4.55,), (5.15, TAIL_TIP)]

# Edges of the fold of skin: round the paddle, and forward below the belly, interrupted at the vent.
VENT = 4.80
PADDLE = 4.55       # the sheet round the tail begins here
EDGE_TOP = ([PADDLE, 4.70, 4.85, 5.05, 5.25, 5.38, 5.47, 5.54, 5.58, LENGTH],
            [0.548, 0.560, 0.569, 0.582, 0.584, 0.572, 0.544, 0.496, 0.448, 0.392])
EDGE_BOT = ([PADDLE, 4.70, 4.765, 4.79, 4.82, 4.85, 4.94, 5.08, 5.25, 5.38, 5.47, 5.54, 5.58, LENGTH],
            [0.182, 0.186, 0.200, 0.228, 0.228, 0.205, 0.190, 0.185, 0.190, 0.206, 0.236, 0.286, 0.338, 0.392])
KEEL = ([2.30, 2.60, 3.10, 4.25, PADDLE], [0.0, 0.010, 0.018, 0.027, 0.033])     # its height below the belly further ahead
KEEL_ROOT = 0.030
KEEL_PIECES = (("rear", 2.30, 2.95), ("rear_2", 2.95, 3.60), ("tail", 3.60, 4.25), ("tail_2", 4.25, PADDLE))

NOSTRIL = (0.350, 0.024, 0.018)     # height, half width, half height

# Barbels of the right side: foot, way to the tip. Two pairs round the nostril, one beside the mouth.
BARBELS = [((0.028, 0.368, SNOUT_TIP + 0.020), (0.038, 0.032, -0.066)),
           ((0.038, 0.326, SNOUT_TIP + 0.024), (0.054, -0.014, -0.066)),
           ((0.052, 0.284, SNOUT_TIP + 0.080), (0.058, -0.048, -0.062))]
BARBEL_RADIUS = 0.0165

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "paddle": (3, 68), "keel": (110, 68), "nose": (110, 84), "barbel": (140, 84), "mouth": (160, 84)}
MOUTH_RINGS = 2     # the mouth lies on so many stretches behind the tip, on a patch of its own
BARBEL_PATCH = (8, 12)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def half_girth(d):
    """Length of the skin from the middle of the back to the middle of the belly."""
    places = np.linspace(SNOUT_TIP, TAIL_TIP, 60)
    lengths = [np.hypot(*np.diff(section(place)[:, :2], axis=0).T).sum() for place in places]
    return np.interp(d, places, lengths)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def section(d):
    """Half ring. On the slim end of the tail some points lie together, whose faces then vanish."""
    ahead, behind = np.interp(d, [0.13, 0.60], [1.0, 0.0]), np.interp(d, [3.6, 5.0], [0.0, 1.0])
    shape = SNOUT_SHAPE * ahead + TAIL_SHAPE * behind + TRUNK_SHAPE * (1 - ahead - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    ring = np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if d == SNOUT_TIP:      # cut off a little obliquely, the upper rim in front, and round from above
        ring[:, 2] += 0.030 * (top(d) - ring[:, 1]) / (top(d) - bot(d)) + 0.016 * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = max(len(result) - 1, 0)
        result += [section(d) for d in stations]
        if i < len(JOINTS):
            result.append(section(JOINTS[i]))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


def nose_pixel(x, y):
    return LAYOUT["nose"][0] + 2 + x * NOSE_DENSITY, LAYOUT["nose"][1] + 2 + (OUTLINE("top", SNOUT_TIP) - y) * NOSE_DENSITY


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    barbels = model.bone("barbels", "body", (0, 0.335, z(SNOUT_TIP + 0.08)))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    unseen = []
    for i, k, side, points, flat, attrs in loft.quads():
        inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
        if i < MOUTH_RINGS and k == 7:      # seen straight from below, so that the slit has clean edges; from afar the skin serves
            uvs = [(LAYOUT["mouth"][0] + (p[2] - z(SNOUT_TIP)) * NOSE_DENSITY, LAYOUT["mouth"][1] + abs(p[0]) * NOSE_DENSITY) for p in points]
            body.add(points, uvs, inside=inside, island="mouth", attrs=attrs, mirrored=side < 0)
            if side > 0:
                unseen.append(Face(points, [uv + corner for uv in flat], "skin", attrs))
            continue
        model.mesh(owner[i]).add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # The blunt front with the nostril, on a finer patch of its own.
    tip = every[0]

    def nose(mesh, polygons):
        for side in (1, -1):
            for ring in polygons:
                mesh.add([tip[j] * (side, 1, 1) for j in ring], [nose_pixel(*tip[j][:2]) for j in ring], outward=(0, 0, -1), island="nose",
                         attrs=[tuple(tip[j]) for j in ring], mirrored=side < 0)
    nose(body, ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend. The
    # body bends sideways only, and is seen from above: it is coarser below.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.84, 0.95, 1) + centre - (0, 0, reach)
        around = (0, 1, 2, 3, 4, 6, 8) if joint < 4.0 else (0, 2, 3, 4, 6, 8)
        for k, m in zip(around, around[1:]):
            uvs = [loft.flat[first][j] + corner + (ahead * DENSITY, 0) for j, ahead in ((k, reach), (k, 0), (m, 0), (m, reach))]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    # Barbels: three-sided, with a blunt end. The texture runs from the foot (below) to the tip (above).
    px, py = LAYOUT["barbel"]
    wide, high = BARBEL_PATCH
    for foot, way in BARBELS:
        foot, way = np.array([*foot[:2], z(foot[2])]), np.array(way)
        across = unit(np.cross(way, (0.3, 1, 0.2)))
        other = unit(np.cross(way, across))
        low = [foot + BARBEL_RADIUS * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
        end = [foot + way + 0.50 * (p - foot) for p in low]
        for side in (1, -1):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                barbels.add([p * (side, 1, 1) for p in (low[a], low[b], end[b], end[a])], [(px + 1, py + high - 1), (px + wide - 1, py + high - 1), (px + wide - 1, py + 1), (px + 1, py + 1)],
                            inside=(foot + way / 2) * (side, 1, 1), island="barbel", mirrored=True)
            barbels.add([p * (side, 1, 1) for p in end], [(px + 2, py + 1), (px + 5, py + 1), (px + 4, py + 3)], outward=way * (side, 1, 1), island="barbel", mirrored=True)

    # The fold of skin: one sheet through the whole tail, hidden in the flesh, and a low keel ahead of it.
    def sheet(name, island, places, low, high):
        x, y = LAYOUT[island]
        quad = [(places[0], low[0]), (places[1], low[1]), (places[1], high[1]), (places[0], high[0])]
        head, base = (PADDLE, 0.60) if island == "paddle" else (KEEL[0][0], None)
        uvs = [(x + (d - head) * DENSITY, y + (base - h if base else float(bot(d)) + KEEL_ROOT - h) * DENSITY) for d, h in quad]
        model.mesh(name).add([(0, h, z(d)) for d, h in quad], uvs, outward=(-1, 0, 0), island=island, attrs=quad)

    sheet("tail_2", "paddle", (PADDLE, 4.85), (0.176, 0.176), (0.560, 0.574))
    sheet("caudal_fin", "paddle", (4.85, 5.15), (0.176, 0.176), (0.574, 0.590))
    sheet("caudal_fin", "paddle", (5.15, 5.36), (0.176, 0.184), (0.590, 0.588))
    sheet("caudal_fin", "paddle", (5.36, LENGTH), (0.184, 0.300), (0.588, 0.480))
    for name, a, b in KEEL_PIECES:
        sheet(name, "keel", (a, b), [float(bot(d)) - keel(d) - 0.010 for d in (a, b)], [float(bot(d)) + KEEL_ROOT for d in (a, b)])

    nowhere = [(np.zeros(3), (0, 0))] * 4     # no eyes
    model.add_far(loft, corner, stretches, mouth=0, lip=WIDEST, eye=nowhere, keep=("paddle", "keel"), without=("barbels",), tolerance=0.0040)
    nose(model.far["body"], ((0, 2, 6, 8), (2, 4, 6)))
    return model, unseen


def keel(d):
    return np.interp(d, *KEEL)


# ---------------------------------------------------------------------------------------------
# Texture.

BACK, FLANK, ROSE = (124, 105, 121), (184, 147, 156), (212, 168, 172)
PALE, BELLY = (242, 200, 200), (248, 212, 215)
FOLD_COLOUR = (182, 154, 170)
PORE_LINE = 0.66        # share of the girth at which the slime pores lie
PORE_STEP = 6           # texels from one pore to the next
GILL = (1.57, 0.80)     # d and share of the girth


def paint_skin(attrs):
    """Greyish purple above, rosy on the flank, pale below the line of the slime glands. Smooth skin without scales."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    colour = ramp(t, [0.0, 0.14, 0.30, 0.46, 0.60], [BACK, (137, 114, 129), (162, 131, 143), FLANK, ROSE])

    # The pale belly, with a soft and slightly ragged border; it fades out on the tail.
    waver = 0.035 * (noise(d * 5, t * 0, 5) - 0.5) + 0.030 * (noise(d * 16, t * 9, 6) - 0.5)
    border = np.interp(d, [0.30, 0.62, 1.1, 3.0, 4.4, 5.2], [0.88, 0.70, 0.62, 0.61, 0.66, 0.82]) + waver
    pale = mix(np.broadcast_to(np.array(PALE, float), colour.shape), BELLY, step(0.70, 0.90, t))
    colour = mix(colour, pale, 0.55 * step(border - 0.08, border + 0.02, t) + 0.45 * step(border, border + 0.12, t))
    colour = mix(colour, (204, 146, 154), 0.42 * step(4.3, 5.2, d) * step(0.25, 0.45, t))      # blood shows through the tail
    colour = mix(colour, (204, 160, 170), 0.65 * step(4.7, 5.35, d) * step(0.6, 0.8, t))

    core = np.hypot((d - 5.26) / 0.34, (t - 0.50) / 0.17)
    colour = mix(colour, (206, 112, 118), 0.42 * step(1.0, 0.2, core))

    # The light line along the back, clearer behind the head.
    colour = mix(colour, (186, 160, 164), 0.62 * step(0.050, 0.022, t) * step(0.7, 1.5, d) * step(5.0, 4.4, d))

    # Soft clouds, faint muscle segments and a few fine veins under the thin skin.
    cloud, fine = noise(d * 2.8, t * 5, 3) - 0.5, noise(d * 11, t * 11, 4) - 0.5
    fold = (d + 0.10 * np.abs(t - 0.45)) / 0.128
    segment = step(0.22, 0.05, np.abs(fold - np.floor(fold) - 0.5)) * step(0.12, 0.25, t) * step(0.66, 0.50, t) * step(0.9, 1.4, d)
    colour *= (1 + 0.10 * cloud + 0.055 * fine - 0.035 * segment)[..., None]
    wander = d * 3.1 + 0.8 * (noise(d * 0 + np.floor(d * 3.1), t * 7, 9) - 0.5)
    vein = step(0.055, 0.020, np.abs(wander - np.floor(wander) - 0.5)) * step(0.16, 0.24, t) * step(0.60, 0.50, t) * step(0.8, 1.1, d) * step(4.6, 4.2, d)
    colour = mix(colour, (150, 92, 104), 0.13 * vein * (paintkit.cell_random(np.floor(wander), 0 * d, 12) > 0.35))

    # The slime glands: a paler band low on the flank with a row of small light dots, broken at the gill opening.
    line = PORE_LINE - 0.015 * step(1.2, 0.5, d)
    band = step(0.055, 0.015, np.abs(t - line)) * step(0.45, 0.80, d) * step(5.25, 4.9, d)
    colour = mix(colour, (248, 220, 208), 0.45 * band)
    girth = half_girth(d)
    row = np.abs(t - line) * girth * DENSITY < 1.0
    at = xs % PORE_STEP
    dots = row & (at < 2) & (np.abs(d - GILL[0]) > 0.09) & (d > 0.50) & (d < 5.15)
    rim = (np.abs(t - line) * girth * DENSITY < 2.0) & ((at < 3) | (at == PORE_STEP - 1)) & (np.abs(d - GILL[0]) > 0.09) & (d > 0.50) & (d < 5.15)
    colour = mix(colour, (178, 128, 128), 0.12 * rim)
    colour = mix(colour, (255, 238, 230), 0.70 * dots)

    # Form: a little darker under the curve of the flank, moist light on the shoulder of the back.
    colour *= np.interp(t, [0.0, 0.10, 0.24, 0.42, 0.62, 0.86, 1.0], [0.95, 1.00, 1.06, 1.02, 1.00, 0.97, 1.00])[..., None]
    colour = paint_head(colour, x, y, d, t)

    # The gill opening: a short oblique slit with a pale lip.
    across = (t - GILL[1]) * girth
    slit = paintkit.segment_distance(d - GILL[0], across, (-0.016, -0.022), (0.016, 0.022))[0]
    colour = mix(colour, (246, 226, 214), 0.75 * step(0.042, 0.026, slit))
    colour = mix(colour, (108, 58, 66), 0.92 * step(0.0165, 0.0095, slit))
    # The vent, a slit in the middle of the belly.
    vent = np.hypot((d - VENT) / 0.045, x / 0.020)
    colour = mix(colour, (134, 78, 86), 0.70 * step(1.2, 0.8, vent) * (t > 0.8))
    return colour


def paint_head(colour, x, y, d, t):
    """The snout is rosier, a pale patch lies where the eyes are buried, the mouth is a slit below."""
    colour = mix(colour, (214, 154, 160), 0.62 * step(0.62, 0.12, d) * step(0.02, 0.20, t))
    colour = mix(colour, (178, 132, 142), 0.45 * step(0.62, 0.12, d) * step(0.20, 0.02, t))
    colour = mix(colour, (218, 156, 152), 0.55 * step(0.15, 0.06, d))
    girth = half_girth(d)
    eye = np.hypot((d - 0.50) / 0.070, (t - 0.25) * girth / 0.046)
    colour = mix(colour, (206, 176, 174), 0.50 * step(1.15, 0.45, eye))
    # The mouth: pale folds of skin on both sides of a lengthwise slit, wider in front.
    where = (1 - t) * girth
    fold = np.hypot((d - 0.205) / 0.115, where / 0.050)
    colour = mix(colour, (236, 192, 184), 0.75 * step(1.15, 0.80, fold))
    wide = np.interp(d, [0.115, 0.135, 0.17, 0.25], [0.0, 0.0150, 0.0150, 0.0040])
    colour = mix(colour, (122, 58, 66), 0.90 * (where < wide) * (d < 0.245))
    crease = np.abs(np.hypot((d - 0.205) / 0.125, where / 0.062) - 1)
    return mix(colour, (164, 104, 110), 0.42 * step(0.16, 0.05, crease) * step(0.10, 0.14, d))


def paint_nose(attrs):
    """The rim of the snout round the dark opening of the nostril."""
    x, y = attrs[..., 0], attrs[..., 1]
    high, wide, deep = NOSTRIL
    colour = ramp(y, [0.284, 0.320, 0.392], [(222, 168, 162), (216, 156, 152), (194, 138, 140)])
    hole = np.hypot(x / wide, (y - high) / deep)
    colour = mix(colour, (238, 192, 182), 0.70 * step(1.65, 1.30, hole))
    return mix(colour, (76, 38, 48), 0.94 * step(1.12, 0.92, hole))


def paint_paddle(attrs):
    """Thin skin round the flesh of the tail: greyish purple, a little lighter at the edge. It has no rays to be seen."""
    d, y = attrs[..., 0], attrs[..., 1]
    high, low = np.interp(d, *EDGE_TOP), np.interp(d, *EDGE_BOT)
    rim = np.minimum(np.minimum(high - y, y - low), (LENGTH - d) * 1.2)
    colour = ramp(y, [0.20, 0.30, 0.46, 0.57], [(212, 180, 190), (206, 162, 172), (194, 152, 164), (166, 138, 154)])
    colour = mix(colour, (212, 128, 134), 0.40 * step(1.0, 0.2, np.hypot((d - 5.40) / 0.13, (y - 0.392) / 0.060)))
    colour = mix(colour, FOLD_COLOUR, 0.45 * step(0.085, 0.03, rim))
    colour *= (1 + 0.07 * (noise(d * 8, y * 10, 21) - 0.5))[..., None]
    colour = mix(colour, (222, 198, 208), 0.62 * step(0.024, 0.010, rim))
    return colour, (y <= high) & (y >= low)


def paint_keel(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    depth = bot(d) - y
    colour = mix(np.broadcast_to(np.array((208, 184, 186), float), (*d.shape, 3)), (186, 162, 176), step(0.004, 0.018, depth))
    return colour, depth <= keel(d)


def paint(model, unseen):
    """`unseen` are faces that only the version seen from afar shows."""
    faces = model.faces() + unseen
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("mouth", paint_skin), ("nose", paint_nose)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["barbel"]
    wide, high = BARBEL_PATCH
    colour[py:py + high, px:px + wide] = ramp(np.linspace(0, 1, high), [0.0, 0.35, 1.0], [(244, 208, 190), (226, 172, 162), (206, 148, 146)])[:, None]
    alpha[py:py + high, px:px + wide] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for island, painter in (("paddle", paint_paddle), ("keel", paint_keel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        fold, cut = painter(attrs)
        colour[mask], alpha[mask] = fold[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def turns_along(curve, twist):
    """The rotation of each bone that bends the chain along a curve, as functions of the phase."""
    def turn(phase, i):
        way = headings(curve, phase)
        return 0.0, way[i] - (way[i - 1] if i else 0.0), twist(i, phase)
    return {name: (lambda phase, i=i: turn(phase, i)) for i, name in enumerate(CHAIN)}


def follow(clip, curve, twist=lambda i, phase: 0.0):
    for name, turn in turns_along(curve, twist).items():
        clip.rotate(name, turn)
    return clip


def wave(head, tail, length, cycles=1, bend=1.4):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the animal."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def lowest(turns, phase):
    """How far an animal lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `turns` gives the rotation of each bone at a phase."""
    point, low = np.zeros(3), []
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    joints = [NECK, *JOINTS, LENGTH]
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in joints])
    for i, name in enumerate(CHAIN):
        rx, ry, rz = np.radians(turns[name](phase)) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y @ rot_x
        if i == 0:
            low += [(turn @ (0, (top(d) + bot(d)) / 2 - pivots[0][1], d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * w)) for d, w in ((0.05, 0.06), (0.30, 0.11))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + 0.03))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Resting on the bottom in a loose S, almost still; only the snout and its barbels feel about.
    idle = animkit.Clip(4.0, 48)

    def rest(s, phase):
        high = LENGTH * np.interp(s, [0.0, 0.25, 0.6, 1.0], [0.030, 0.075, 0.082, 0.052])
        feel = LENGTH * 0.010 * step(0.20, 0.0, s) * (animkit.sine(phase, 1, 0) + 0.5 * animkit.sine(phase, 2, 70))
        return high * np.sin(2 * np.pi * 1.02 * (s - 0.16) + 0.07 * animkit.sine(phase, 1, 120 * s)) + feel
    follow(idle, rest)
    middle = np.mean([rest(s, 0.0) for s in np.linspace(0, 1, 21)]) - rest(NECK / LENGTH, 0.0)
    idle.hold("root", "position", (float(middle), -0.162, 0))
    idle.rotate("barbels", lambda phase: (5 * animkit.sine(phase, 3, 20) + 3 * animkit.sine(phase, 5), 6 * animkit.sine(phase, 2, 60) + 3 * animkit.sine(phase, 5, 140), 0))
    clips["idle"] = idle

    # Cruising, 0.7 lengths a second: the wave of an eel, wide already at the head, two beats a second.
    swim = follow(animkit.Clip(0.5, 24), wave(0.020, 0.074, 0.72))
    swim.hold("barbels", "rotation", (0, 0, 0))
    clips["swim"] = swim

    # Fleeing: five beats a second and wider.
    dart = follow(animkit.Clip(0.2, 16), wave(0.026, 0.092, 0.80))
    dart.hold("barbels", "rotation", (0, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.4, 48)
    curve = wave(0.036, 0.080, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -8, -9, -9, -9, -8, -7, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - AXIS, 0))
    flop.rotate("barbels", lambda phase: (4 * animkit.sine(phase, 2), 8 * animkit.sine(phase, 2, 60), 0))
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, far_only = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, far_only)))
