"""Mandarinfish (Synchiropus splendidus), a dragonet: model, both textures and animations.

    python tools/species/mandarinfish.py            writes the four asset files
    python tools/species/mandarinfish.py --layout   writes a texture that shows the layout instead

A fish of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the
total length, as measured from photographs of living fish from the side.

It hovers just above the ground and walks on its pelvic fins, two fans as large as the pectorals, whose tips
reach the ground at y = 0. The head is blunt, with a tiny mouth low at its front and eyes that bulge high on
its sides. Dragonets have no open gill cover, only a small pore on the nape: so there is no edge on the cheek.

The first dorsal fin has the height of the male's, with its long first spine. The texture of the female cuts
it down to a low fin; that of the male shows all of it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "mandarinfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 0.96
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 4.6 / U
SNOUT = 20.8 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.50, -1.50, 2.10),
    (3.4, 7.00, -2.90, 4.30),
    (7.0, 11.90, -4.40, 6.10),
    (12.5, 13.10, -6.50, 7.90),
    (19.0, 13.20, -7.80, 9.60),
    (28.0, 14.10, -7.90, 9.70),
    (42.0, 15.30, -6.20, 8.50),
    (66.0, 11.70, -3.30, 4.60),
    (75.5, 10.10, -2.40, 2.90),
    (81.0, 10.00, -2.30, 2.00),
])
MOUTH_CORNER = 3.4
JOINTS = (42.0, 66.0, 75.5)       # body | rear | tail | caudal fin
AXIS = 3.85                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The underside is flat.
BODY_SHAPE = [(0.50, 0.045), (0.87, 0.21), (1.00, 0.52), (0.90, 0.82), (0.55, 0.975)]
TAIL_SHAPE = [(0.75, 0.13), (0.75, 0.13), (1.00, 0.50), (0.75, 0.87), (0.75, 0.87)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -0.15 - d * 0.9 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.42 * (m - b)), z(d)), (0.48 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.0 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0006, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.96, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.50, 0.04), (0.88, 0.32), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The forehead is broad and flat; the cheeks swell below the eyes.
    brow = section([7.0, 7.2, 7.8, 8.4, 7.6, 6.8, 6.4], [(0.56, 0.02), (0.84, 0.20), (1.0, 0.60), (0.92, 0.83), (0.52, 0.97)])
    eye = section([12.5, 12.5, 12.8, 13.2, 12.6, 11.6, 11.0], [(0.54, 0.02), (0.82, 0.19), (1.0, 0.61), (0.94, 0.83), (0.54, 0.975)])
    cheek = section([19.0, 19.0, 19.2, 19.5, 19.0, 18.0, 17.5], [(0.50, 0.035), (0.84, 0.20), (1.0, 0.57), (0.94, 0.83), (0.55, 0.975)])
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.4, 4.0, 4.0, 5.0, 4.0, 4.0, 3.4]) * U
    return [snout(0.0, [(0.50, 0.08), (0.90, 0.45)]), corner, brow, eye, cheek, section(28.5, BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE), section(JOINTS[1], BODY_SHAPE), section(JOINTS[2], TAIL_SHAPE), fork]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 6, 7, 8
EYE = dict(d=11.9, h=6.2, x=6.6, radius=4.4 * U)      # the whole bulge, of which the iris takes the middle
EYE_LOOK = (0.90, 0.32, -0.26)   # a little upwards and forwards
SOCKET = 1.22                    # the foot of the bulge
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (330, 2), "eye": (446, 2), "jaw": (446, 58), "mouth": (490, 58), "sail": (2, 142), "flag": (79, 136),
          "anal": (367, 98), "pelvic": (204, 128), "pectoral": (293, 148)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spot(px, py):
    """Place (d, h) on the fish of a point measured on the levelled side photograph."""
    return (px - 25) / 11.45, (372 - py) / 11.45


SAIL_HEIGHTS = [25.0, 15.5, 14.0, 11.5]     # spines of the first dorsal fin of a male
SAIL_FEMALE = [7.2, 9.0, 7.6, 4.2]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    def rays(bases, tips, edge):
        return [((float(b * U), float(y(edge(b)))), (float(d * U), float(y(h)))) for b, (d, h) in zip(bases, tips)]
    bases = np.array([29.8, 32.6, 35.8, 39.0])
    sail = rays(bases, [(b + lean, top(b) + tall) for b, tall, lean in zip(bases, SAIL_HEIGHTS, [6.5, 6.0, 7.0, 7.0])], top)
    flag = rays(np.linspace(42.4, 68.5, 9), [spot(*p) for p in ((548, 164), (590, 128), (640, 90), (692, 67), (745, 74), (790, 102), (818, 142), (831, 184), (824, 222))], top)
    base = np.linspace(46.5, 70.5, 8)
    anal = rays(base, [(b + lean, bot(b) - deep) for b, deep, lean in zip(base, [5.2, 7.2, 8.2, 8.6, 8.6, 8.4, 8.0, 6.8], [2.5, 4, 5, 5.6, 6.2, 7, 8, 8.6])], bot)

    # Tail fin: a long fan with a rounded edge.
    caudal = []
    for t in np.linspace(-1, 1, 11):
        length, angle = np.interp(abs(t), [0, 0.4, 0.8, 1], [22.4, 21.8, 19.0, 15.6]), np.radians(24 * t)
        caudal.append(((77.0 * U, y(AXIS + 4.8 * t)), ((77.0 + length * np.cos(angle)) * U, y(AXIS + 4.8 * t + length * np.sin(angle)))))

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    def fan(lengths, angles, foot, count):
        made = []
        for t in np.linspace(1, -1, count):
            length, angle = np.interp(t, [-1, -0.5, 0, 0.5, 1], lengths) * U, np.radians(np.interp(t, [-1, 1], angles))
            start = np.array([0.4 * abs(t), foot * t]) * U
            made.append((tuple(start), tuple(start + length * np.array([np.cos(angle), np.sin(angle)]))))
        return made
    pectoral = fan([12.0, 15.6, 17.2, 16.2, 12.5], [-50, 44], 2.6, 13)
    pelvic = fan([14.5, 18.4, 18.8, 18.4, 14.5], [-62, 54], 1.9, 9)
    more = dict(pad=0.6 * U, embed=2.2 * U)
    return {
        "sail": Fin(sail, [0, 1, 2, 3], **more),
        "flag": Fin(flag, [0, 3, 5, 7, 8], **more),
        "anal": Fin(anal, [0, 2, 7], **more),
        "caudal": Fin(caudal, [0, 2, 5, 8, 10], pad=0.6 * U, embed=2.0 * U),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], pad=0.6 * U, embed=2.0 * U),
        "pelvic": Fin(pelvic, [0, 2, 4, 6, 8], pad=0.6 * U, embed=1.8 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([8.6 * U, y(-0.6), z(26.5)])
PECTORAL_ALONG = unit([0.72, -0.12, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.20, 0.95, 0.20]), PECTORAL_ALONG))
# The pelvic fins stand below the throat, spread to the sides, their front edge turned forwards.
PELVIC_ORIGIN = np.array([4.6 * U, y(-6.6), z(23.0)])
PELVIC_ALONG = unit([0.68, -0.70, 0.18])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.22, 0.10, -1.0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(3.5)), 0))
    body = model.bone("body", "root", (0, float(y(3.5)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(30))), float(z(30))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(43))), float(z(43))))
    model.bone("anal_fin", "rear", (0, float(y(bot(47))), float(z(47))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth, a little inside the lips
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.001, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.30 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = {FIRST_REAR: range(POINTS), FIRST_TAIL: [0, 2, 3, 4, 6], FIRST_CAUDAL: [0, 1, 4, 6]}[index]     # the widest gap needs the closest fit
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a small wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.0015, z(d)), (lip[0], lip[1] - 0.0006, z(d)), *below], d)
    chin = Loft([jaw_ring(0.25, 0.96), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("sail", "dorsal_fin_1"), ("flag", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.024)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome of skin that bulges from the side of the head and carries the eye in its middle.
    Returns a flat square that stands for the right eye from afar."""
    normal = unit(EYE_LOOK)
    place = np.array([EYE["x"] * U, y(EYE["h"]), z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((place + a * back + b * up + height * U * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -1.9), circle(0.74, 1.45)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.05, 1.0)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank lighter.

INK = (16, 22, 62)              # the dark seam of every band
ROYAL = (34, 60, 226)
YELLOW = (255, 236, 64)
# The turquoise bands of the flank, as points on the levelled photograph, with half their width in percent.
BANDS = [
    (0.75, [(206, 222), (222, 262), (228, 300), (222, 338)]),
    (1.20, [(278, 205), (290, 262), (282, 312), (256, 362)]),
    (0.80, [(318, 246), (334, 262), (328, 276)]),
    (0.95, [(352, 206), (392, 240), (440, 258)]),
    (1.30, [(342, 322), (374, 298), (408, 288)]),
    (1.50, [(500, 180), (490, 235), (455, 282), (440, 320), (446, 358)]),
    (1.50, [(530, 424), (507, 396), (508, 350), (530, 314), (575, 298), (620, 308), (650, 340), (668, 381), (722, 375), (780, 366), (808, 374)]),
    (1.45, [(552, 178), (554, 225), (572, 256)]),
    (1.10, [(598, 248), (610, 256)]),
    (1.50, [(584, 146), (618, 208), (650, 255), (690, 294), (742, 303), (786, 284), (808, 244), (816, 214)]),
    (1.00, [(706, 300), (690, 336)]),
    (0.70, [(668, 303), (671, 308)]),
    (1.00, [(792, 325), (812, 317)]),
    (0.70, [(838, 262), (842, 272)]),
    (1.20, [(896, 236), (886, 268), (856, 312), (849, 352), (858, 410)]),
    (1.00, [(612, 432), (650, 412)]),
    (0.60, [(384, 330), (390, 338)]),
]
EYESPOT = (585, 380)            # the spot inside the loop


def side_ring(d):
    """Heights, girth shares and half girth in percent of the plain cross-section at `d`."""
    shape = [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]
    points = np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for fx, fy in shape])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))])
    return points[:, 1], arc / arc[-1], arc[-1]


GIRTH_AT = np.linspace(0, 82, 42)
GIRTHS = np.array([side_ring(d)[2] for d in GIRTH_AT])


def unrolled(px, py):
    """A point of the photograph on the unrolled skin: d and the way round from the middle of the back, in percent.
    What lies above the back continues beyond it, so that a band crosses the back."""
    d, h = spot(px, py)
    heights, share, girth = side_ring(d)
    if h > heights[0]:
        return d, float(heights[0] - h)
    return d, float(np.interp(-h, -heights, share) * girth)


def band_field(x, w, where):
    """How far a place lies outside the nearest band; negative inside it."""
    field = np.full(np.shape(x), np.inf)
    for half, points in BANDS:
        field = np.minimum(field, polyline_distance(x, w, [where(*p) for p in points])[0] - half)
    return field


def maze(field, orange, brown, teal, rim):
    """Bands with a dark seam on orange that glows along the seam and is duller further away."""
    colour = mix(orange, brown, step(1.0, 2.8, field))
    colour = np.where((field < 0.62)[..., None], INK, colour)
    colour = np.where((field < 0.0)[..., None], rim, colour)
    return np.where((field < -0.45)[..., None], teal, colour)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    way = t * np.interp(d, GIRTH_AT, GIRTHS)
    x, w = d + 0.7 * (noise(d * 0.35, way * 0.35, 3) - 0.5), way + 0.7 * (noise(d * 0.35, way * 0.35, 4) - 0.5)
    field = band_field(x, w, unrolled)

    orange = ramp(t, [0, 0.2, 0.42, 0.75, 1], [(214, 96, 30), (234, 110, 36), (255, 132, 48), (255, 140, 60), (240, 130, 70)])
    brown = ramp(t, [0, 0.2, 0.42, 0.75, 1], [(158, 76, 34), (176, 86, 38), (214, 112, 52), (212, 120, 66), (170, 120, 110)])
    teal = ramp(t, [0, 0.25, 0.5, 0.75, 1], [(16, 158, 156), (20, 176, 174), (36, 212, 206), (44, 188, 224), (60, 150, 240)])
    rim = teal * (0.80, 0.86, 0.92)
    colour = maze(field, orange, brown, teal, rim)
    # the round spot in the loop, blue with a turquoise ring
    at = unrolled(*EYESPOT)
    away = np.hypot(x - at[0], w - at[1])
    colour = np.where((away < 2.3)[..., None], INK, colour)
    colour = np.where((away < 1.75)[..., None], (40, 200, 214), colour)
    colour = np.where((away < 0.95)[..., None], (48, 122, 255), colour)
    # blue underside, which the pattern fades into
    under = step(0.80, 0.90, t + 0.05 * (noise(d * 0.4, 1.5, 8) - 0.5)) * step(66, 58, d)
    colour = mix(colour, ramp(d, [10, 30, 60], [(66, 128, 240), (84, 146, 248), (92, 150, 240)]), 0.90 * under)
    # the shoulder around the root of the pectoral fin is dusky blue-green
    root = step(1.2, 0.55, np.hypot((d - 27.0) / 4.6, (h + 0.8) / 4.2))
    colour = mix(colour, (30, 104, 146), 0.90 * root)
    # rusty root of the tail fin
    colour = mix(colour, (206, 84, 40), 0.75 * step(76.5, 78.0, d) * (field > 0.62))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.93, 0.95])[..., None]
    stands = ((d > 29.5) & (d < 39.5)) | ((d > 42) & (d < 69))
    colour *= (1 - 0.10 * (t < 0.022) * stands)[..., None]
    head = paint_head(d, h, k, t)
    edge = np.interp(h, [-9, -6, -2, 1, 6, 9, 13], [24.5, 24.0, 21.5, 17.8, 16.6, 15.8, 14.6])
    return np.where((d < edge)[..., None], head, colour)


def line(d, h, points):
    return polyline_distance(d, h, [spot(*p) for p in points])[0]


def paint_head(d, h, k, t):
    """Olive brow with blue lines across it, green snout, a yellow framed patch on the cheek and, behind it, deep blue
    with yellow drops. The throat is blue."""
    colour = ramp(h, [-8, -3, 0.5, 3.5, 7, 11, 13], [(76, 134, 244), (62, 150, 236), (40, 168, 182), (66, 172, 124), (128, 160, 66), (150, 146, 60), (142, 124, 56)])
    colour = mix(colour, (34, 146, 172), 0.55 * step(5.5, 1.5, d))
    colour = mix(colour, (196, 98, 42), 0.85 * step(12.0, 14.0, d) * step(6.5, 8.5, h))        # the nape is orange already
    # deep blue behind the cheek
    drops = step(14.2, 15.4, d + 0.10 * h) * step(3.2, 2.0, h) * step(-8.0, -6.6, h)
    drops = drops * (1 - step(0.80, 0.92, t) * step(19.0, 24.0, d))       # below, it fades into the paler belly
    colour = mix(colour, (44, 40, 206), 0.95 * drops)
    for px, py, radius in ((214, 352, 0.75), (234, 360, 0.80), (222, 382, 0.95), (262, 378, 1.0), (250, 390, 0.7), (222, 408, 0.95), (284, 410, 0.65), (240, 428, 0.7),
                           (264, 432, 0.62), (292, 424, 0.55), (276, 394, 0.5), (252, 412, 0.55), (300, 398, 0.5), (212, 430, 0.7)):
        at = spot(px, py)
        colour = np.where((np.hypot(d - at[0], h - at[1]) < radius)[..., None], YELLOW, colour)
    # the cheek patch: pale green in a yellow frame, blue above and below it
    upper, lower = np.interp(d, [4.4, 10, 16.0], [-0.75, 0.05, 0.70]), np.interp(d, [4.4, 10, 14.4, 16.0], [-0.95, -4.3, -5.3, -2.2])
    inside = np.minimum(np.minimum(upper - h, h - lower), 1.2 * (15.9 - d))
    colour = np.where(((inside > -0.65) & (d > 3.6) & (d < 16.8))[..., None], ROYAL, colour)
    colour = np.where(((inside > 0) & (d > 4.4))[..., None], YELLOW, colour)
    colour = np.where((inside > 0.85)[..., None], ramp(d, [6, 11, 15], [(168, 250, 200), (196, 250, 160), (238, 250, 120)]), colour)
    # blue lines: two across the brow, one before the nape; a fine yellow one beside each
    for points, half in (([(20, 296), (62, 304), (88, 320), (112, 326)], 0.42), ([(84, 210), (96, 240), (110, 262), (126, 276)], 0.42), ([(196, 205), (206, 250), (218, 300)], 0.40)):
        away = line(d, h, points)
        colour = mix(colour, (222, 190, 52), 0.60 * (away < half + 0.55))
        colour = np.where((away < half)[..., None], ROYAL, colour)
    # the lips
    lip = (d < 3.9) & (np.abs(h - mouth(d)) < 0.95)
    colour = mix(colour, (72, 176, 226), 0.85 * lip)
    return mix(colour, (14, 40, 84), 0.80 * (d < 3.4) * (np.abs(h - mouth(d)) < 0.24))


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.4, 4.0], [(86, 188, 232), (64, 160, 224), (62, 140, 236), (70, 132, 244)])
    return mix(colour, (14, 40, 84), 0.65 * (k < 1.12))


def paint_eye(attrs):
    """The bulge is violet-blue; the eye in it has an orange-red iris in a dark ring and a round pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.1, -0.4, 0.4, 1.1], [(66, 88, 224), (92, 112, 222), (84, 124, 196), (96, 128, 128)])
    colour = mix(colour, (60, 64, 190), 0.55 * (np.abs(radius - 0.80) < 0.06))
    oval = np.hypot(a / 1.12, b)
    colour = np.where((oval < 0.62)[..., None], (52, 34, 128), colour)
    colour = np.where((oval < 0.52)[..., None], ramp(b, [-0.5, 0.5], [(255, 152, 70), (248, 92, 44)]), colour)
    colour = np.where((oval < 0.32)[..., None], (246, 190, 110), colour)
    colour = np.where((oval < 0.27)[..., None], (12, 11, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.12), np.abs(b - 0.13)) < 0.065)[..., None], (240, 244, 250), colour)


THIN = 0.14 * U   # half the thickness of a drawn ray, a little more than half a texel
EDGE = (30, 44, 206)


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def paint_sail(m, d, h, male):
    """First dorsal fin: tall and gaudy with a long thread on the male, a low dark flap on the female."""
    where = np.clip(m.position, 0, 1) * 3
    tall, low = np.interp(where, range(4), SAIL_HEIGHTS), np.interp(where, range(4), SAIL_FEMALE)
    if not male:
        share = m.along * tall / low
        keep = m.inside & (share <= 1 - 0.08 * np.sin(np.pi * np.clip(m.across, 0, 1)))
        colour = ramp(share, [0, 0.3, 0.65, 1], [(206, 96, 36), (132, 62, 36), (46, 34, 58), (36, 40, 90)])
        colour = mix(colour, (44, 176, 214), 0.9 * (np.abs(share - 0.40 - 0.10 * np.sin(where * 2.4)) < 0.09))
        colour = mix(colour, (248, 128, 44), 0.9 * (np.abs(m.across - 0.5) < 0.2) * (share > 0.55) * (share < 0.76))
        return np.where((share > 0.84)[..., None], EDGE, colour), keep
    # The membrane ends at the height of the second spine; beyond that the first one runs out as a thread.
    height = m.along * tall
    web = np.interp(where, [0, 0.35, 1, 2, 3], [17.5, 15.6, 15.5, 14.0, 11.5])
    thread = (m.across * m.gap < np.interp(m.along, [0.5, 1], [1.60, 0.75]) * U) & (m.cell == 0) & (m.along <= 1.0)
    keep = m.inside & (height <= web * (1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))) | thread
    level = height + 1.0 * np.sin(where * 2.3) - 1.2 * where
    colour = ramp(height / web, [0, 0.3, 0.6, 1], [(236, 112, 38), (252, 144, 44), (255, 190, 62), (240, 140, 50)])
    for at, half in ((3.0, 0.75), (6.6, 0.95), (10.2, 0.70)):
        away = np.abs(level - at)
        colour = np.where((away < half + 0.55)[..., None], INK, colour)
        colour = np.where((away < half)[..., None], (54, 150, 246), colour)
    colour = mix(colour, (255, 220, 70), 0.9 * (np.abs(level - 8.4) < 0.45) * (m.across > 0.2) * (m.across < 0.85))
    colour = np.where((height > web - 1.5)[..., None], (44, 34, 70), colour)
    colour = mix(colour, (248, 126, 40), 0.9 * (height > web - 1.5) * (np.abs(m.across - 0.5) < 0.18))
    colour = np.where((height > web - 0.7)[..., None], EDGE, colour)
    front = thread & (m.along > 0.12)
    colour = np.where(front[..., None], (238, 112, 40), colour)
    colour = np.where((front & (m.across * m.gap > 0.70 * U) & (m.along < 0.85))[..., None], (46, 78, 232), colour)
    return np.where((thread & (m.along > 0.93))[..., None], EDGE, colour), keep


def paint_flag(m, d, h):
    """Second dorsal fin: the bands of the back run up into it; outside them blue drops on orange, a dark border and a blue edge."""
    field = band_field(d, h, spot)
    orange = ramp(m.along, [0, 0.45, 0.72, 1], [(246, 122, 40), (252, 128, 40), (196, 92, 40), (66, 42, 56)])
    colour = maze(field, orange, orange * 0.88, np.array([36, 200, 190.0]), np.array([30, 172, 176.0]))
    colour = np.where((m.along > 0.74)[..., None], orange, colour)
    for px, py, radius in ((643, 146, 0.85), (676, 152, 1.0), (711, 166, 0.75), (686, 203, 1.45), (734, 194, 0.95), (771, 215, 1.1), (754, 244, 1.05), (764, 180, 0.6), (700, 122, 0.6),
                           (738, 136, 0.7), (640, 178, 0.6), (724, 224, 0.6), (792, 186, 0.6)):
        away = np.hypot(d - spot(px, py)[0], h - spot(px, py)[1]) - radius
        colour = np.where((away < 0.5)[..., None], INK, colour)
        colour = np.where((away < 0)[..., None], (58, 176, 246), colour)
    colour = rays_of(m, colour, (60, 40, 54), 0.22)
    speck = (np.abs(m.along - 0.83) < 0.035) & (np.abs(m.across - 0.5) < 0.2)
    colour = mix(colour, (255, 164, 44), 0.9 * speck)
    return np.where((m.along > 0.90)[..., None], EDGE, colour), cut(m, 0.05)


def paint_anal(m, d, h):
    """Blue with slanting orange stripes between the rays."""
    colour = ramp(m.along, [0, 0.4, 1], [(84, 158, 248), (52, 112, 240), (38, 58, 214)])
    slant = np.abs((m.position * 7 + 1.1 * m.along) % 1 - 0.5)
    fade = step(0.06, 0.16, m.along) * step(0.80, 0.66, m.along)
    colour = np.where((slant < 0.34 * fade)[..., None], INK, colour)
    colour = np.where((slant < 0.20 * fade)[..., None], ramp(m.along, [0.1, 0.7], [(255, 146, 66), (250, 178, 72)]), colour)
    return np.where((m.along > 0.88)[..., None], EDGE, colour), cut(m, 0.10)


def paint_caudal(m, d, h):
    """Rusty, with glowing orange streaks along the rays, and a blue edge."""
    colour = ramp(m.along, [0, 0.25, 0.75, 1], [(214, 90, 42), (176, 72, 42), (128, 52, 48), (70, 44, 84)])
    colour = rays_of(m, colour, (94, 38, 44), 0.55, branch=0.45)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    start, end = 0.16 + 0.16 * cell_random(ray, 1, 5), 0.68 + 0.16 * cell_random(ray, 2, 5)
    streak = (np.abs(m.across - 0.5) * m.gap < 0.26 * U) & (m.along > 0.16 + 0.18 * cell_random(m.cell, 3, 5)) & (m.along < 0.84)
    streak |= (m.ray < 0.20 * U) & (m.along > start + 0.2) & (m.along < end)
    colour = np.where(streak[..., None], ramp(m.along, [0.2, 0.8], [(255, 120, 44), (255, 98, 52)]), colour)
    outer = np.abs(m.position * 2 - 1)
    return np.where(((m.along > 0.925) | (outer > 0.965) & (m.along > 0.45))[..., None], EDGE, colour), cut(m, 0.03)


def paint_pectoral(m, d, h):
    """A clear bluish fan: turquoise at its root, then blue rays whose membrane is cut away between their ends."""
    colour = ramp(m.along, [0, 0.25, 0.7, 1], [(36, 132, 160), (46, 128, 196), (72, 132, 214), (84, 130, 218)])
    colour = rays_of(m, colour, (28, 54, 160), 0.80)
    colour = mix(colour, (150, 84, 60), 0.45 * (np.abs(m.along - 0.34) < 0.05) * (np.abs(m.across - 0.5) < 0.3))
    keep = m.inside & (m.along <= 1 - 0.32 * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7) | (m.ray < 0.18 * U) & (m.along <= 1.02) & (m.along > -0.5)
    return colour, keep


def paint_pelvic(m, d, h):
    """The strong walking fin: orange-brown with long blue drops between the rays and a broad blue border."""
    colour = ramp(m.along, [0, 0.2, 0.6, 1], [(40, 130, 190), (190, 98, 46), (230, 124, 48), (200, 100, 46)])
    colour = rays_of(m, colour, (96, 52, 50), 0.45)
    drop = np.full(m.along.shape, 9.0)
    for cell, at, long in ((0, 0.46, 0.20), (1, 0.34, 0.17), (2, 0.50, 0.17), (3, 0.36, 0.20), (4, 0.52, 0.15), (5, 0.34, 0.18), (6, 0.48, 0.20), (7, 0.40, 0.16), (1, 0.64, 0.05), (3, 0.66, 0.05), (5, 0.62, 0.06)):
        away = np.hypot((m.along - at) / long, (m.across - 0.5) * m.gap / (0.80 * U))
        drop = np.where(m.cell == cell, np.minimum(drop, away), drop)
    colour = np.where((drop < 1.45)[..., None], INK, colour)
    colour = np.where((drop < 0.95)[..., None], (54, 168, 250), colour)
    border = 0.76 - 0.04 * np.sin(np.pi * np.clip(m.across, 0, 1))
    colour = np.where((m.along > border)[..., None], ramp(m.along, [0.75, 1], [(40, 84, 240), (28, 44, 208)]), colour)
    colour = np.where(((m.position < 0.05) | (m.position > 0.95))[..., None], (40, 84, 236), colour)
    return colour * 0.90, cut(m, 0.05)      # it catches more light than the flank


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, v = LAYOUT["mouth"]
    colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = (150, 110, 150), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"sail": lambda m, d, h: paint_sail(m, d, h, male), "flag": paint_flag, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p / U, (q - SNOUT) / U)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))

    # Hovering over the ground on its pelvic fins, which step in turn: one swings forwards a little lifted while
    # the other holds the ground. The pectoral fins whirr all the time.
    idle = animkit.Clip(3.0, 90)
    idle.track("root", "position", lambda phase: (0, 0.35 * U * (1 - np.cos(4 * np.pi * phase)) / 2, 0))
    animkit.yaw_wave(idle, [("body", 2.0, 0), ("rear", -3.0, 20), ("tail", 3.0, 80), ("caudal_fin", 4.5, 130)])
    for side, sign in sides:
        lag = 0 if sign > 0 else 180
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 15 * animkit.sine(phase, 9, l / 3)), s * 6 * animkit.sine(phase, 9, 80 + l / 3)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 1, l), 0, s * 9 * max(0.0, animkit.sine(phase, 1, l + 90))))
    idle.rotate("dorsal_fin_1", lambda phase: (3.0 * animkit.sine(phase, 1, 60), 0, 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)), 0, 0))
    clips["idle"] = idle

    # A hop over the ground: the pectoral fins row, the pelvic fins trail.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -2.6, 0), ("rear", 7.0, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 20 * animkit.sine(phase, 4)), s * 9 * animkit.sine(phase, 4, 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (PELVIC_SWIM[0], PELVIC_SWIM[1] * s, s * (PELVIC_SWIM[2] + 3 * animkit.sine(phase, 2, 60))))
    swim.track("root", "position", lambda phase: (0, 1.5 * U + 1.0 * U * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-1.5 * animkit.sine(phase, 1, 90), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 11.0, 50), ("tail", 12.0, 100), ("caudal_fin", 17.0, 150)])
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -15.0 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    clips["flop"] = flop
    for clip in (dart, flop):
        for side, sign in sides:
            clip.hold(f"pectoral_{side}", "rotation", (10, sign * 50, -sign * 10))
            clip.hold(f"pelvic_{side}", "rotation", (PELVIC_FOLD[0], PELVIC_FOLD[1] * sign, PELVIC_FOLD[2] * sign))
        clip.hold("dorsal_fin_1", "rotation", (-38, 0, 0)).hold("dorsal_fin_2", "rotation", (-12, 0, 0))
    return clips


PELVIC_SWIM = (28, 0, 6)         # trailing
PELVIC_FOLD = (90, 45, -15)      # flat below the belly, pointing back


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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, is_male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, is_male)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
