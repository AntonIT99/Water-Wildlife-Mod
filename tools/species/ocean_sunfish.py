"""Ocean sunfish (Mola mola): model, texture and animations.

    python tools/species/ocean_sunfish.py            writes the three asset files

An adult of 180 cm from the snout to the edge of the clavus, at real size: 28.8 units. Everything is
stated in shares of that length: `d` behind the lips, `y` above the line through the mouth, `x` to the
side. The proportions are measured from photographs of live and freshly caught fish.

A sunfish has no tail: it is cut off behind the tall dorsal and anal fins, and the clavus, a flap that
steers, closes the end. The fins are therefore the wings that drive a stiff body.
"""
import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json

NAME = "ocean_sunfish"
WIDTH, HEIGHT = 512, 512
LENGTH = 28.8
AXIS = 0.70 * LENGTH     # height of the mouth; the tip of the anal fin touches 0
DENSITY = 15             # texels per unit
EYE_DENSITY = 30

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "dorsal": (4, 330), "anal": (420, 300), "pectoral": (110, 332), "eye": (180, 332), "mouth": (240, 332), "gill": (290, 332)}


def place(x, y, d):
    return np.array([x * LENGTH, AXIS + y * LENGTH, (d - 0.5) * LENGTH])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Body. Height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.026, -0.024, 0.021),
    (0.012, 0.081, -0.056, 0.041),
    (0.040, 0.133, -0.110, 0.064),
    (0.085, 0.173, -0.168, 0.085),
    (0.145, 0.211, -0.222, 0.102),
    (0.220, 0.246, -0.266, 0.115),
    (0.310, 0.279, -0.309, 0.121),
    (0.410, 0.308, -0.337, 0.118),
    (0.520, 0.325, -0.346, 0.107),
    (0.620, 0.333, -0.340, 0.092),
    (0.710, 0.330, -0.324, 0.074),
    (0.790, 0.316, -0.300, 0.054),
    (0.862, 0.291, -0.266, 0.032),
])
# Nine points between back and belly: share of the half width, share of the depth below the back. The
# body is widest at the level of eye and pectoral fin, a little above the middle.
SHAPE = [(0.30, 0.016), (0.58, 0.065), (0.81, 0.155), (0.95, 0.28), (1.00, 0.42), (0.965, 0.565), (0.86, 0.72), (0.67, 0.865), (0.38, 0.965)]
WIDEST = 5
POINTS = len(SHAPE) + 2
HINGE = len(OUTLINE.at) - 1          # the ring where the clavus begins
# The clavus: outer edge from top to bottom, as (d, y); the lobes are cut out of it by the texture.
EDGE = [(0.893, 0.300), (0.925, 0.277), (0.954, 0.236), (0.976, 0.180), (0.991, 0.114), (0.999, 0.042), (1.000, -0.032), (0.990, -0.104),
        (0.968, -0.170), (0.934, -0.226), (0.892, -0.268)]
BULGE = 0.016    # the hinge curves backwards in its middle
FLESH = 0.62     # where between hinge and edge the clavus has thinned to a sheet


def section(d):
    top, bot, w = (OUTLINE(name, d) for name in ("top", "bot", "w"))
    return np.array([place(fx * w, top - fy * (top - bot), d) for fx, fy in [(0, 0), *SHAPE, (0, 1)]])


def rings():
    body = [section(d) for d in OUTLINE.at]
    edge = np.array([place(0, y, d) for d, y in EDGE])
    body[-1][:, 2] += BULGE * LENGTH * np.sin(np.pi * np.linspace(0, 1, POINTS))
    thin = (body[-1] + FLESH * (edge - body[-1])) * (0, 1, 1)
    return [*body, thin, edge]


def flank(d, y):
    """The point of the right flank at (d, y) and the direction in which the skin looks there."""
    def x(d, y):
        top, bot = OUTLINE("top", d), OUTLINE("bot", d)
        shares = np.array([(0, 0), *SHAPE, (0, 1)])
        return np.interp((top - y) / (top - bot), shares[:, 1], shares[:, 0]) * OUTLINE("w", d)
    step = 0.022
    slope_d, slope_y = (x(d + step, y) - x(d - step, y)) / (2 * step), (x(d, y + step) - x(d, y - step)) / (2 * step)
    return place(x(d, y), y, d), unit([1, -slope_y, -slope_d])


# ---------------------------------------------------------------------------------------------
# Dorsal and anal fin: stiff blades with the section of a wing. Rows from the root, sunk into the body, to
# the tip: height, front edge, rear edge, half thickness. The root lies just under the skin, whose slope it
# follows (height in front, height behind): any deeper and it would come out of the flank as the fin sweeps.
DORSAL = [((0.314, 0.276), 0.664, 0.844, 0.012), (0.336, 0.666, 0.848, 0.021), (0.395, 0.692, 0.841, 0.017), (0.470, 0.717, 0.834, 0.013), (0.550, 0.739, 0.830, 0.010),
          (0.620, 0.759, 0.828, 0.007), (0.664, 0.775, 0.824, 0.004), (0.682, 0.791, 0.814, 0.0)]
ANAL = [((-0.313, -0.252), 0.672, 0.842, 0.012), (-0.330, 0.674, 0.847, 0.021), (-0.395, 0.697, 0.843, 0.017), (-0.475, 0.722, 0.838, 0.013), (-0.560, 0.745, 0.837, 0.010),
        (-0.635, 0.766, 0.838, 0.007), (-0.682, 0.782, 0.835, 0.004), (-0.700, 0.798, 0.825, 0.0)]
CHORD = [(0.0, 0.0), (0.28, 1.0), (0.70, 0.55), (1.0, 0.0)]


def blade(mesh, rows, name, chord=CHORD, mirrored=False):
    """Adds a wing-like fin, both sides showing the same texels."""
    rows = [(row[0] if isinstance(row[0], tuple) else (row[0], row[0]), *row[1:]) for row in rows]
    low_d, high_y = min(row[1] for row in rows), max(max(row[0]) for row in rows)
    root, tip = np.mean(rows[0][0]), rows[-1][0][0]

    def corner(row, share):
        heights, front, rear, thick = row
        at, x = share
        y = heights[0] + at * (heights[1] - heights[0])
        d = front + at * (rear - front)
        uv = np.array(LAYOUT[name]) + np.array([d - low_d, high_y - y]) * LENGTH * DENSITY
        return (x * thick, y, d), uv, (d, y, at, (y - root) / (tip - root))

    for a, b in zip(rows, rows[1:]):
        for m, n in zip(chord, chord[1:]):
            corners = [corner(a, m), corner(a, n), corner(b, n), corner(b, m)]
            for side in (1, -1):
                mesh.add([place(side * x, y, d) for (x, y, d), _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island=name,
                         attrs=[attr for _, _, attr in corners], mirrored=mirrored or side < 0)


# Pectoral fin: a small round fan which stands off the flank and points up and back.
PECTORAL_AT = (0.352, 0.036)
EYE = dict(d=0.128, y=0.066, radius=0.0215)
GILL = dict(d=0.318, y=0.034, long=0.017, high=0.025)


def pectoral():
    rays = []
    for t in np.linspace(1, -1, 13):
        angle = np.radians(12 + 47 * t)
        reach = np.interp(t, [-1, -0.6, 0, 0.6, 1], [0.066, 0.096, 0.112, 0.106, 0.076]) * LENGTH
        base = np.array([0.0, 0.034 * t * LENGTH])
        rays.append((tuple(base), tuple(base + reach * np.array([np.cos(angle), np.sin(angle)]))))
    return Fin(rays, [0, 3, 6, 9, 12], pad=0.08, embed=0.25)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, 0))
    clavus = model.bone("caudal_fin", "body", place(0, 0, OUTLINE.at[HINGE]))
    dorsal = model.bone("dorsal_fin_2", "body", place(0, 0.300, 0.80))
    anal = model.bone("anal_fin", "body", place(0, -0.285, 0.80))
    spot, normal = flank(*PECTORAL_AT)
    model.bone("pectoral_left", "body", spot * (-1, 1, 1))
    model.bone("pectoral_right", "body", spot)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    last = len(loft.rings) - 1
    for i, k, side, points, flat, attrs in loft.quads():
        if i == last - 1 and side < 0:      # the rim of the clavus is a single sheet
            continue
        middle = (0, np.mean([(r[:, 1].min() + r[:, 1].max()) / 2 for r in loft.rings[i:i + 2]]), np.mean([p[2] for p in points]))
        outward = np.mean(points, axis=0) - middle if i < HINGE else (side, 0, 0)
        (body if i < HINGE else clavus).add(points, [uv + corner for uv in flat], outward=outward, island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside the hinge fills the gap that opens when the clavus turns.
    ring = loft.rings[HINGE]
    inner = ring * (0.72, 1, 1) + (0, 0, -0.55)
    inner[:, 1] = AXIS + (ring[:, 1] - AXIS) * 0.97
    for _, k, side, points, flat, attrs in Loft([inner, ring], DENSITY, anchor=WIDEST).quads(sectors=range(1, POINTS - 2)):
        clavus.add(points, [uv + corner for uv in flat], outward=(side, 0, 0), island="skin", attrs=attrs, mirrored=True)

    # The mouth, small and always a little open, on the blunt front.
    lips = loft.rings[0]
    centre = np.array(LAYOUT["mouth"]) + (20, 20)
    for side in (1, -1):
        for quad in ((0, 1, 9, 10), (1, 2, 8, 9), (2, 3, 7, 8), (3, 4, 6, 7), (4, 5, 6)):
            corners = [lips[j] * (side, 1, 1) for j in quad]
            body.add(corners, [centre + ((p[0]) * 22, (AXIS - p[1]) * 22) for p in corners], outward=(0, 0, -1), island="mouth",
                     attrs=[(p[0] / LENGTH, (p[1] - AXIS) / LENGTH) for p in corners])

    # Eyes, and the round lobe that covers the gill opening: low domes on the skin.
    def dome(name, d, y, long, high, count, rim, lift, inner, density, size, turn):
        at, outward = flank(d, y)
        back = unit(np.array([0, 0, 1.0]) - outward * outward[2])
        up = np.cross(back, outward) * (1 if np.cross(back, outward)[1] > 0 else -1)
        middle = np.array(LAYOUT[name]) + size / 2

        def point(share, angle, height):
            a, b = share * long * np.cos(angle), share * high * np.sin(angle)
            return at + LENGTH * (a * back + b * up) + height * outward, middle + density * LENGTH * np.array([a, -b]), (a, b)
        angles = np.radians(np.arange(count) * 360 / count + turn)
        outer, top = [point(rim, a, -0.10) for a in angles], [point(inner, a, lift) for a in angles]
        faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
        faces += [[top[j] for j in quad] for quad in ([(0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)] if count == 8 else [(0, 1, 2, 3), (0, 3, 4, 5)])]
        for side in (1, -1):
            for face in faces:
                body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(at - outward * 3) * (side, 1, 1), island=name,
                         attrs=[a for _, _, a in face], mirrored=side < 0)
        return point
    eye_point = dome("eye", **EYE_DOME)
    dome("gill", **GILL_DOME)

    blade(dorsal, DORSAL, "dorsal")
    blade(anal, ANAL, "anal")
    fan = pectoral()
    along = unit(np.array([0, 0, 1.0]) - normal * normal[2] + 0.42 * normal)
    across = unit(np.array([0, 1.0, 0]) - along * along[1])
    for side in ("right", "left"):
        fan.add_to(model.mesh(f"pectoral_{side}"), spot, along, across, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0, 0), mirror=side == "left", mirrored=side == "left")

    # From afar.
    eye = [eye_point(1.1, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, corner, {"body": (0, HINGE), "caudal_fin": (HINGE, last)}, mouth=0, lip=WIDEST, eye=eye, tolerance=0.0105)
    for bone, rows, name in (("dorsal_fin_2", DORSAL, "dorsal"), ("anal_fin", ANAL, "anal")):
        model.far[bone] = Mesh()
        blade(model.far[bone], [rows[i] for i in (0, 2, 4, 7)], name, chord=[CHORD[0], CHORD[1], CHORD[3]], mirrored=True)
    return model, fan


EYE_DOME = dict(d=EYE["d"], y=EYE["y"], long=EYE["radius"], high=EYE["radius"], count=8, rim=1.22, lift=0.17, inner=0.66, density=EYE_DENSITY, size=52, turn=22.5)
GILL_DOME = dict(d=GILL["d"], y=GILL["y"], long=GILL["long"], high=GILL["high"], count=6, rim=1.0, lift=0.24, inner=0.62, density=DENSITY, size=26, turn=30)


# ---------------------------------------------------------------------------------------------
# Texture.
DARK, PALE = (92, 94, 99), (240, 245, 247)


def spots(d, s, field, cell, seed):
    """Pale spots in jittered cells, which grow and run together where `field` (0..1) is high. Returns 0 or 1."""
    column, row = np.floor(d / cell), np.floor(s / cell)
    nearest = np.full(np.shape(d), 9.0)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cx, cy = column + i, row + j
            px = (cx + 0.5 + 0.7 * (paintkit.cell_random(cx, cy, seed) - 0.5)) * cell
            py = (cy + 0.5 + 0.7 * (paintkit.cell_random(cx, cy, seed + 1) - 0.5)) * cell
            chance = paintkit.cell_random(cx, cy, seed + 2)
            radius = cell * np.clip(1.05 * field - 0.42 * chance, 0, 1.2)
            nearest = np.minimum(nearest, np.hypot(d - px, (s - py) * (0.75 + 0.6 * chance)) - radius)
    return (nearest + 0.30 * cell * (paintkit.noise(d * 2.6 / cell, s * 2.6 / cell, seed + 3) - 0.5) < 0).astype(float)


def skin_field(d, y):
    """How far the pale mottling of the flank has spread at a place: 1 is solid silver, 0 plain dark."""
    upper = np.interp(d, [0.0, 0.10, 0.25, 0.45, 0.65, 0.80], [0.03, 0.08, 0.135, 0.165, 0.14, 0.04])
    from_back = paintkit.step(upper + 0.05, upper - 0.12, y)
    rear = np.interp(y, [-0.35, -0.2, 0.0, 0.15], [0.88, 0.84, 0.76, 0.68])
    from_rear = paintkit.step(rear + 0.05, rear - 0.17, d)
    return from_back * from_rear


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d / LENGTH + 0.5, (y - AXIS) / LENGTH
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    coarse, fine = paintkit.noise(d * 13, y * 13, 1), paintkit.noise(d * 42, y * 42, 2)
    field = np.clip(skin_field(d + 0.05 * (coarse - 0.5), y + 0.07 * (paintkit.noise(d * 9, y * 9, 7) - 0.5)), 0, 1)

    # dark above and behind, silver on the flank, white below
    dark = paintkit.ramp(t, [0.0, 0.12, 0.35, 0.60, 0.85, 1.0], [(88, 88, 92), (100, 101, 105), (118, 121, 127), (132, 137, 143), (166, 171, 175), (206, 209, 209)])
    silver = paintkit.ramp(t, [0.0, 0.35, 0.50, 0.70, 0.86, 1.0], [(182, 190, 197), (202, 211, 219), (218, 227, 234), (234, 240, 244), (249, 250, 249), (253, 253, 250)])
    colour = paintkit.mix(dark, silver, 0.88 * paintkit.step(0.30, 0.80, field))
    mottle = spots(d, y, 0.10 + 0.74 * field, 0.026, 11) * paintkit.step(0.08, 0.22, field) * paintkit.step(0.98, 0.80, field) * paintkit.step(0.10, 0.17, d)
    colour = paintkit.mix(colour, paintkit.mix(silver, PALE, 0.7), 0.74 * mottle)
    # small dark islands left within the silver, as in the live fish
    holes = spots(d + 0.3, y, 0.40 * paintkit.step(0.98, 0.72, field) * paintkit.step(0.42, 0.62, field), 0.031, 31)
    colour = paintkit.mix(colour, dark, 0.34 * holes * (d > 0.2) * paintkit.step(0.72, 0.62, t))
    # the head: brownish grey, fading into silver cheeks
    snout = paintkit.step(0.15, 0.03, d)
    colour = paintkit.mix(colour, (150, 149, 146), 0.62 * snout * paintkit.step(0.95, 0.6, t))
    colour = paintkit.mix(colour, (132, 122, 114), 0.26 * paintkit.step(0.33, 0.12, t) * paintkit.step(0.6, 0.2, d))

    # rough skin: speckle in clusters, and folds behind the pectoral fin
    colour *= (1 + 0.09 * (coarse - 0.5) + 0.07 * (fine - 0.5) + 0.045 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    wave = y + 0.030 * (paintkit.noise(d * 11, y * 9, 8) - 0.5) + 0.10 * (d - 0.45)
    folds = (np.abs((wave / 0.021) % 1 - 0.5) < 0.10) & (paintkit.noise(d * 16, y * 40, 9) > 0.42)
    colour *= (1 - 0.09 * folds * paintkit.step(0.40, 0.46, d) * paintkit.step(0.64, 0.54, d) * paintkit.step(0.10, 0.04, np.abs(y + 0.04)))[..., None]

    # Form: dark ridge, light on the upper flank, a turn into shadow before the belly; the hollow of the
    # cheek between eye and gill, the brow over the eye.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.84, 0.93, 1.0], [0.86, 0.94, 1.04, 1.07, 1.02, 0.98, 0.93, 0.98, 1.0])[..., None]
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour *= (1 + 0.12 * np.clip(1 - np.hypot((d - 0.13) / 0.07, (y - 0.108) / 0.022), 0, 1) - 0.13 * np.clip(1 - np.hypot((d - 0.225) / 0.085, (y - 0.02) / 0.07), 0, 1))[..., None]
    colour = paintkit.mix(colour, (204, 213, 220), 0.66 * paintkit.step(2.1, 1.5, socket))
    colour = paintkit.mix(colour, (120, 126, 133), 0.60 * (socket < 1.36))
    # nostrils, lips
    for at in ((0.075, 0.062), (0.088, 0.066)):
        colour = paintkit.mix(colour, (48, 48, 52), 0.8 * (np.hypot(d - at[0], y - at[1]) < 0.0032))
    colour = paintkit.mix(colour, (176, 170, 164), 0.75 * paintkit.step(0.013, 0.004, d))
    colour *= (1 - 0.20 * paintkit.step(0.007, 0.0, np.abs(d - 0.0155)))[..., None]
    # shadow under the lobe of the gill opening and at the root of the pectoral fin
    colour *= (1 - 0.34 * (np.hypot((d - GILL["d"] - 0.006) / 0.021, (y - GILL["y"]) / 0.028) < 1))[..., None]
    colour *= (1 - 0.24 * paintkit.step(1.0, 0.5, np.hypot((d - PECTORAL_AT[0] - 0.012) / 0.030, (y - PECTORAL_AT[1]) / 0.040)))[..., None]
    # the roots of dorsal and anal fin are as dark as the fins
    for at, strength, high in ((0.312, 0.60, 0.055), (-0.300, 0.36, 0.036)):
        root = paintkit.step(1.0, 0.45, np.hypot((d - 0.77) / 0.115, (y - at) / high))
        colour = paintkit.mix(colour, DARK, strength * root)

    # The clavus: dark, with soft rays, pale round spots, a pale smooth band at the hinge and a worn edge.
    share = np.clip(ring - HINGE, 0, 2)
    out = np.where(share <= 1, share * FLESH, FLESH + (share - 1) * (1 - FLESH))   # 0 at the hinge, 1 at the edge
    flap = paintkit.ramp(out, [0.0, 0.25, 0.7, 1.0], [(124, 128, 132), (104, 107, 112), (92, 95, 101), (120, 123, 127)])
    flap = paintkit.mix(flap, (150, 154, 156), 0.35 * paintkit.step(0.72, 0.98, t))
    flap *= (1 + 0.08 * (coarse - 0.5) + 0.05 * (fine - 0.5))[..., None]
    flap *= (1 - 0.10 * (np.abs((k * LOBES / 10) % 1 - 0.0) < 0.10) * paintkit.step(0.2, 0.5, out))[..., None]
    # one round spot to each lobe, and smaller ones between them nearer the hinge
    pale = np.zeros(np.shape(d))
    for shift, at, size in ((0.0, 0.62, 0.0125), (0.5, 0.30, 0.0080)):
        across = k * LOBES / 10 + shift
        number = np.floor(across)
        chance = paintkit.cell_random(number, 7 * shift, 51)
        off = np.hypot((across - number - 0.5 - 0.3 * (chance - 0.5)) * 0.060, (out - at - 0.24 * (paintkit.cell_random(number, 3, 53) - 0.5)) * 0.125)
        pale = np.maximum(pale, off + 0.004 * (paintkit.noise(d * 110, y * 110, 54) - 0.5) < size * (0.7 + 0.6 * chance))
    pale = pale * (t > 0.05) * (t < 0.95)
    flap = paintkit.mix(flap, (214, 221, 224), 0.66 * pale)
    colour = np.where((ring > HINGE)[..., None], flap, colour)
    colour *= (1 - 0.26 * paintkit.step(0.0065, 0.0015, np.abs(ring - HINGE) * np.where(ring > HINGE, 0.10, 0.072)))[..., None]
    lobe = (k * LOBES / 10) % 1
    cut = 1 - 0.15 * np.abs(2 * lobe - 1) ** 2.6 - 0.05 * paintkit.cell_random(np.floor(k * LOBES / 10), 0, 5)
    return colour, out <= np.where(ring > HINGE, cut, 2)


LOBES = 9     # of the edge of the clavus


def paint_blade(attrs, below):
    """Dark, streaked along the hidden rays, paler and worn towards the rear edge and the tip."""
    d, y, at, up = (attrs[..., i] for i in range(4))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paintkit.ramp(up, [0.0, 0.2, 0.55, 1.0], [(98, 100, 105), (90, 92, 98), (84, 87, 93), (72, 75, 82)])
    if below:
        colour = paintkit.mix(colour, (176, 176, 174), 0.40 * paintkit.step(0.50, 0.12, up))
    streak = paintkit.noise(at * 15, up * 3.5, 21)
    colour *= (1 + 0.20 * (streak - 0.5) + 0.06 * (paintkit.cell_random(xs // 2, ys // 2, 23) - 0.5))[..., None]
    colour = paintkit.mix(colour, (134, 138, 142), 0.30 * paintkit.step(0.72, 1.0, at) * paintkit.step(0.2, 0.4, up))
    colour *= np.interp(at, [0, 0.10, 0.28, 0.6, 1.0], [0.84, 1.0, 1.08, 1.0, 0.95])[..., None]
    pale = spots(d, y, 0.22 + 0.10 * paintkit.step(0.7, 0.3, up), 0.027, 61 + below) * paintkit.step(0.22, 0.34, up) * paintkit.step(0.9, 0.7, up)
    return paintkit.mix(colour, (166, 172, 176), 0.30 * pale)


def paint_pectoral(m):
    colour = paintkit.ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(196, 202, 207), (178, 184, 189), (144, 149, 155), (112, 116, 122)])
    colour *= (1 + 0.08 * (paintkit.noise(m.position * 20, m.along * 4, 41) - 0.5) - 0.16 * paintkit.step(0.14, 0.0, m.along))[..., None]
    colour = paintkit.mix(colour, (214, 220, 224), 0.45 * (m.ray < 0.04) * paintkit.step(1.0, 0.6, m.along))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = paintkit.ramp(radius, [0.5, 0.75, 0.95], [(150, 156, 158), (196, 202, 204), (120, 126, 130)])
    colour = np.where((radius < 0.66)[..., None], (70, 78, 88), colour)
    colour = np.where((radius < 0.52)[..., None], (16, 17, 22), colour)
    colour = np.where((radius > 0.97)[..., None], (82, 85, 90), colour)
    return np.where(((np.abs(a + 0.24) < 0.115) & (np.abs(b - 0.26) < 0.115))[..., None], (244, 246, 246), colour)


def paint_mouth(attrs):
    """Fleshy lips around a dark opening, in which the beak of grown-together teeth shows."""
    x, y = attrs[..., 0] / 0.021, (attrs[..., 1] - 0.001) / 0.025
    radius = np.hypot(x, y)
    colour = paintkit.ramp(radius, [0.5, 0.7, 1.0], [(146, 134, 130), (184, 176, 170), (160, 158, 156)])
    colour = np.where((np.hypot(x / 0.60, y / 0.62) < 1)[..., None], (228, 222, 206), colour)
    return np.where((np.hypot(x / 0.66, y / 0.36) < 1)[..., None], (44, 32, 36), colour)


def paint_gill(attrs):
    a, b = attrs[..., 0] / GILL["long"], attrs[..., 1] / GILL["high"]
    colour = paintkit.ramp(b, [-1, 0, 1], [(150, 156, 160), (180, 187, 191), (196, 202, 205)])
    return colour * (1 - 0.50 * paintkit.step(0.42, 0.80, a) * (np.abs(b) < 0.8) - 0.14 * paintkit.step(0.7, 1.0, np.hypot(a, b)))[..., None]


def paint(model, fan):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    gone = np.zeros((HEIGHT, WIDTH), bool)
    painters = {"skin": paint_skin, "dorsal": lambda a: paint_blade(a, 0), "anal": lambda a: paint_blade(a, 1), "eye": paint_eye, "mouth": paint_mouth, "gill": paint_gill}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        result = painter(attrs)
        if isinstance(result, tuple):
            result, whole = result
            gone |= mask & ~whole
        colour[mask] = result[mask]
        alpha |= mask
    painted = alpha.copy()
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~gone & ~(paintkit.grow(gone, 3) & ~painted)
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    fin, whole = paint_pectoral(paintkit.FinMap(attrs[..., 0], attrs[..., 1], fan.rays))
    colour[mask], alpha[mask] = fin[mask], whole[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Dorsal and anal fin sweep to the same side at the same time, each turning about its own
# length so that the front edge leads; the body answers with a slight sway and stays stiff.

def beat(clip, sweep, twist, cycles=1, sway=0.0, yaw=0.0, steer=0.0):
    wave = lambda phase, lag=0.0: animkit.sine(phase, cycles, lag)
    clip.rotate("dorsal_fin_2", lambda phase: (0, twist * wave(phase, 90), sweep * wave(phase)))
    clip.rotate("anal_fin", lambda phase: (0, twist * wave(phase, 90), -sweep * wave(phase, 8)))
    clip.rotate("caudal_fin", lambda phase: (0, steer * wave(phase, 130), 0))
    clip.rotate("body", lambda phase: (0, yaw * wave(phase, 40), 0))
    clip.track("body", "position", lambda phase: (sway * wave(phase), 0, 0))


def animations():
    clips = {}
    idle = animkit.Clip(3.0, 48)
    beat(idle, 13, 5, sway=-0.10, yaw=0.6, steer=4)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (4 + 13 * animkit.sine(phase, 4, 90 * s)), s * 6 * animkit.sine(phase, 4, 90 * s + 80)))
    idle.track("root", "position", lambda phase: (0, 0.22 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.9 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.6, 32)
    beat(swim, 30, 8, sway=-0.28, yaw=1.4, steer=7)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 9 * animkit.sine(phase, 4, 90 * s)), s * 4 * animkit.sine(phase, 4, 90 * s + 80)))
    clips["swim"] = swim

    dart = animkit.Clip(0.66, 22)
    beat(dart, 37, 10, sway=-0.38, yaw=2.2, steer=10)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
    clips["dart"] = dart

    # Out of the water: flat on its side. The fins slap up and down, the stiff disc only rocks.
    flop = animkit.Clip(1.6, 40)

    def slap(phase):
        burst = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return burst * (1.0 if burst > 0 else 0.35) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLAT + 0.7 * abs(slap(phase)), 0))
    flop.rotate("body", lambda phase: (0, 3.5 * slap(phase), 0))
    flop.rotate("dorsal_fin_2", lambda phase: (0, 0, -34 * slap(phase)))
    flop.rotate("anal_fin", lambda phase: (0, 0, 34 * slap(phase)))
    flop.rotate("caudal_fin", lambda phase: (0, 14 * slap(phase), 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (8 + 10 * animkit.sine(phase, 6)), 0))
    clips["flop"] = flop
    return clips


FLAT = 0.121 * LENGTH + 0.05 - AXIS     # lowers the root until the flank rests on the ground


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs.max() <= WIDTH, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    fish, fan = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    for name in ("skin", "dorsal", "anal", "pectoral", "eye", "mouth", "gill"):
        uvs = np.concatenate([f.uvs for f in fish.faces() if f.island == name])
        print(name, uvs.min(axis=0).round(), uvs.max(axis=0).round())
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 3, 1.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fan))
