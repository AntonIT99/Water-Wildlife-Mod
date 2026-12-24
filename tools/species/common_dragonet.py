"""Common dragonet (Callionymus lyra): model, both textures and animations.

    python tools/species/common_dragonet.py            writes the four asset files
    python tools/species/common_dragonet.py --layout   writes a texture that shows the layout instead

A fish of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the
total length, as measured from photographs of living fish and of one stretched out on a measuring board.

It lies on the ground, propped on its pelvic fins, two broad fans under the throat whose edges reach y = 0. The
head is flat below, broadest at the cheeks and triangular from above; the eyes bulge side by side on top of it.
Dragonets have no open gill cover, only a small pore on the nape.

The first dorsal fin has the size of the grown male's, with a first spine about half as long as the fish. The
texture of the female cuts it down to a low dark flap, and shortens the second dorsal and the tail fin too.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "common_dragonet"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5 / U
SNOUT = 6.4 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.90, -1.20, 2.30),
    (4.2, 3.90, -2.00, 4.70),
    (8.0, 6.60, -2.20, 6.40),
    (12.5, 8.20, -2.35, 8.30),
    (17.0, 8.90, -2.45, 10.00),
    (20.5, 9.10, -2.45, 10.40),
    (25.0, 9.10, -2.35, 8.50),
    (31.0, 8.90, -2.00, 7.20),
    (38.0, 8.30, -1.35, 6.40),
    (48.0, 7.20, -0.40, 5.20),
    (58.0, 6.00, 0.40, 3.90),
    (68.0, 5.00, 1.00, 2.60),
    (77.0, 4.50, 1.20, 1.60),
    (81.0, 4.50, 1.20, 1.20),
])
MOUTH_CORNER = 4.2
JOINTS = (38.0, 58.0, 77.0)       # body | rear | tail | caudal fin
AXIS = 2.85                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
HEAD_SHAPE = [(0.36, 0.02), (0.65, 0.15), (0.86, 0.43), (1.00, 0.81), (0.91, 0.95), (0.50, 0.995)]
BODY_SHAPE = [(0.40, 0.025), (0.72, 0.13), (0.91, 0.36), (1.00, 0.74), (0.90, 0.92), (0.48, 0.99)]
TAIL_SHAPE = [(0.70, 0.11), (0.70, 0.11), (1.00, 0.36), (1.00, 0.64), (0.70, 0.89), (0.70, 0.89)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point, and of the corner of the mouth: the texture is anchored there


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -0.15 - np.asarray(d) * 0.75 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.42 * (m - b)), z(d)), (0.50 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.5 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.002, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.97, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.38, 0.03), (0.70, 0.22), (0.92, 0.55), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the cheeks end in a rounded angle that stands out from the narrower trunk
    cheek = section([20.5, 20.5, 20.8, 21.4, 21.6, 20.6, 19.5, 19.5], HEAD_SHAPE)
    nape = section([25.0, 25.0, 25.0, 25.4, 25.6, 25.0, 24.6, 24.6], BODY_SHAPE)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([2.4, 3.0, 3.0, 3.8, 3.8, 3.0, 3.0, 2.4]) * U
    return [snout(0.0, [(0.40, 0.05), (0.74, 0.25), (0.95, 0.60)]), corner, section(8.0, HEAD_SHAPE), section(12.5, HEAD_SHAPE), section(17.0, HEAD_SHAPE),
            cheek, nape, section(31.0, BODY_SHAPE), section(JOINTS[0], BODY_SHAPE), section(48.0, BODY_SHAPE), section(JOINTS[1], BODY_SHAPE),
            section(68.0, BODY_SHAPE), section(JOINTS[2], TAIL_SHAPE), fork]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 8, 10, 12
EYE = dict(d=12.8, h=7.2, x=4.4, radius=2.85 * U)      # the whole bulge, of which the iris takes the middle
EYE_LOOK = (0.88, 0.44, -0.18)   # outwards and a little upwards
SOCKET = 1.16                    # the foot of the bulge
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (346, 194), "eye": (464, 2), "jaw": (464, 48), "mouth": (464, 88), "sail": (346, 2),
          "flag": (2, 120), "anal": (2, 212), "pelvic": (214, 118), "pectoral": (150, 186)}
PATCH = 6  # side of the plain patch for the inside of the mouth

# The first dorsal fin is described by its first spine, which curves backwards, and by how far its web reaches behind it.
SAIL_BASE = 25.6
SAIL_ROWS = [-2.2, 8.0, 19.0, 31.0, 44.5]
SAIL_TALL = 43.5
FEMALE_TALL = 9.5


def spine(tall):
    """How far behind its foot the first spine is at a height above the back."""
    return 0.10 * tall + 0.0046 * tall * np.abs(tall)


def web(tall):
    """Depth of the male's web behind the first spine; beyond it the spine runs out as a thread."""
    return np.interp(tall, [-3, 0, 5, 11, 18, 26, 34, 44], [7.4, 7.0, 6.2, 5.2, 3.7, 2.0, 0.75, 0.42])


def female_web(tall):
    return np.interp(tall, [-3, 0, 2.5, 5, 7.2, FEMALE_TALL], [7.2, 6.8, 5.6, 3.6, 1.5, 0.35])


def sail_quads():
    """Quads (d, h) of the first dorsal fin, one above the other."""
    foot = float(top(SAIL_BASE))
    edges = [((SAIL_BASE + spine(t) - 0.7, foot + t), (SAIL_BASE + spine(t) + web(t) + 0.7, foot + t)) for t in SAIL_ROWS]
    return [[a[0], a[1], b[1], b[0]] for a, b in zip(edges, edges[1:])]


FLAG_BASES = np.linspace(35.8, 62.0, 10)
FLAG_TALL = np.array([9.4, 11.4, 12.4, 12.6, 12.3, 11.8, 11.2, 10.6, 10.0, 9.2])
FLAG_FEMALE = np.array([7.4, 8.8, 9.0, 8.6, 8.0, 7.4, 6.7, 6.0, 5.2, 4.2]) / FLAG_TALL


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    def rays(bases, tips, edge):
        return [((float(b * U), float(y(edge(b)))), (float(d * U), float(y(h)))) for b, (d, h) in zip(bases, tips)]
    flag = rays(FLAG_BASES, [(b + lean, top(b) + tall) for b, tall, lean in zip(FLAG_BASES, FLAG_TALL, [1.4, 3, 4.4, 5.8, 7.2, 8.6, 10.4, 12.6, 15.4, 19.5])], top)
    base = np.linspace(42.0, 65.5, 9)
    anal = rays(base, [(b + lean, bot(b) - deep) for b, deep, lean in zip(base, [3.2, 4.4, 5.0, 5.2, 5.3, 5.3, 5.2, 5.0, 4.4], [2.0, 3, 3.8, 4.4, 5, 5.8, 6.8, 8.2, 10])], bot)

    # Tail fin: long and rounded, the middle rays longest.
    caudal = []
    for t in np.linspace(-1, 1, 10):
        length, angle = np.interp(abs(t), [0, 0.35, 0.75, 1], [22.6, 22.2, 19.2, 15.0]), np.radians(15 * t)
        caudal.append(((77.4 * U, y(AXIS + 1.55 * t)), ((77.4 + length * np.cos(angle)) * U, y(AXIS + 1.55 * t + length * np.sin(angle)))))

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    def fan(lengths, angles, foot, count):
        made = []
        for t in np.linspace(1, -1, count):
            length, angle = np.interp(t, [-1, -0.5, 0, 0.5, 1], lengths) * U, np.radians(np.interp(t, [-1, 1], angles))
            start = np.array([0.4 * abs(t), foot * t]) * U
            made.append((tuple(start), tuple(start + length * np.array([np.cos(angle), np.sin(angle)]))))
        return made
    pectoral = fan([9.0, 13.0, 15.0, 14.0, 10.5], [-24, 26], 2.0, 11)
    pelvic = fan([14.5, 16.4, 15.4, 13.0, 9.5], [-48, 58], 2.6, 9)
    more = dict(pad=0.6 * U, embed=1.8 * U)
    return {
        "flag": Fin(flag, [0, 2, 4, 7, 9], **more),
        "anal": Fin(anal, [0, 3, 8], pad=0.5 * U, embed=1.2 * U),
        "caudal": Fin(caudal, [0, 2, 4, 5, 7, 9], pad=0.6 * U, embed=1.8 * U),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 10], pad=0.6 * U, embed=1.6 * U),
        "pelvic": Fin(pelvic, [0, 2, 4, 6, 8], pad=0.5 * U, embed=1.6 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.6 * U, y(2.6), z(26.0)])
PECTORAL_ALONG = unit([0.56, -0.10, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 0.90, 0.15]), PECTORAL_ALONG))
# The pelvic fins slope from the throat down to the ground, spread like fans from sideways to backwards.
PELVIC_ORIGIN = np.array([6.0 * U, y(-1.3), z(20.5)])
PELVIC_SLOPE = np.radians(21.5)
PELVIC_TURN = np.radians(46)
_out, _back = np.array([np.cos(PELVIC_SLOPE), -np.sin(PELVIC_SLOPE), 0]), np.array([0, 0, 1.0])
PELVIC_ALONG = np.cos(PELVIC_TURN) * _out + np.sin(PELVIC_TURN) * _back
PELVIC_ACROSS = np.sin(PELVIC_TURN) * _out - np.cos(PELVIC_TURN) * _back


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(1.0)), float(z(22))))
    body = model.bone("body", "root", (0, float(y(3.0)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(SAIL_BASE))), float(z(SAIL_BASE))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(36))), float(z(36))))
    model.bone("anal_fin", "rear", (0, float(y(bot(42) + 0.3)), float(z(42))))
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
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.003, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.94, 1) + centre - (0, 0, 1.0 * U + 0.36 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = {FIRST_REAR: range(POINTS), FIRST_TAIL: [0, 1, 2, 3, 4, 5, 7], FIRST_CAUDAL: [0, 1, 3, 4, 5, 7]}[index]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a small wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.005, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.2, 0.98), jaw_ring(MOUTH_CORNER + 0.25, 1.012) - (0, 0.003, 0)], DENSITY, anchor=1)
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
    for name, bone in (("flag", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    quads = np.array(sail_quads())
    left, high = quads[..., 0].min(), quads[..., 1].max()
    for quad in quads:
        model.mesh("dorsal_fin_1").add([(0, float(y(h)), float(z(d))) for d, h in quad], [(LAYOUT["sail"][0] + (d - left) * U * DENSITY, LAYOUT["sail"][1] + (high - h) * U * DENSITY) for d, h in quad],
                                       outward=(-1, 0, 0), island="sail", attrs=[tuple(p) for p in quad])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side, which is the one players see
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome of skin that bulges from the top of the head and carries the eye in its middle.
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

    foot, dome = circle(SOCKET, -2.2), circle(0.84, 0.95)
    lens = circle(0.50, 1.60)
    faces = [[a[j], a[(j + 1) % 8], b[(j + 1) % 8], b[j]] for a, b in ((foot, dome), (dome, lens)) for j in range(8)]
    faces += [[lens[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.0, 0.35)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank lighter.

INK = (104, 74, 40)             # the brown seam of the blue marks
BLUE = (96, 178, 255)
LILAC = (172, 176, 255)
GOLD = (255, 196, 44)


def side_girth(d):
    shape = [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]
    points = np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for fx, fy in shape])
    return np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])).sum()


GIRTH_AT = np.linspace(0, 82, 42)
GIRTHS = np.array([side_girth(d) for d in GIRTH_AT])


def flecks(x, w, size, seed):
    """Distance to the nearest of many scattered points, as a share of their spacing, and a random number of that point."""
    x, w = np.asarray(x) / size, np.asarray(w) / size
    ix, iw = np.floor(x), np.floor(w)
    best, who = np.full(x.shape, 9.0), np.zeros(x.shape)
    for dx in (-1, 0, 1):
        for dw in (-1, 0, 1):
            cx, cw = ix + dx, iw + dw
            away = np.hypot(x - cx - 0.2 - 0.6 * cell_random(cx, cw, seed), w - cw - 0.2 - 0.6 * cell_random(cx, cw, seed + 1))
            closer = away < best
            best, who = np.where(closer, away, best), np.where(closer, cell_random(cx, cw, seed + 2), who)
    return best, who


def spot(px, py):
    """Place (d, h) on the head of a point measured on the close-up of a male from the side."""
    return (px - 105) / 33, (535 - py) / 33


# Blue marks on the male's head: half width in percent, and the line as points on that photograph.
HEAD_MARKS = [
    (0.34, [(690, 348), (645, 372), (610, 420), (560, 462), (492, 500), (430, 545)]),
    (0.30, [(522, 400), (548, 412), (536, 432)]),
    (0.46, [(662, 484), (590, 522), (520, 548), (445, 572), (400, 576)]),
    (0.24, [(722, 380), (690, 396)]),
    (0.26, [(720, 468), (694, 500), (650, 540), (570, 578)]),
    (0.24, [(704, 425), (640, 442), (596, 474)]),
    (0.32, [(772, 412), (800, 396), (850, 402), (905, 392), (948, 420), (940, 458), (905, 478)]),
    (0.38, [(900, 498), (820, 515), (745, 545)]),
    (0.26, [(408, 366), (384, 412), (340, 452), (300, 480)]),
]
# Broad pale washes of lilac on snout and cheek, without a seam.
HEAD_WASHES = [
    (1.35, [(396, 380), (350, 450), (285, 492), (215, 500)]),
    (1.50, [(478, 412), (440, 478), (385, 530)]),
]


def seams(colour, field, inner, seam=0.42):
    """A mark where the field is negative, in a thin seam."""
    colour = mix(colour, INK, 0.50 * (field < seam))
    return np.where((field < 0)[..., None], inner, colour)


SADDLES = ((30.5, 2.3), (44.0, 2.8), (56.5, 2.6), (68.5, 2.4))     # dark bars across the back: place and half length


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    way = t * np.interp(d, GIRTH_AT, GIRTHS)
    colour = (male_skin if male else female_skin)(d, h, t, way)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.05, 0.18, 0.35, 0.60, 0.80, 0.92, 1.0], [0.95, 0.99, 1.02, 1.02, 1.0, 0.95, 0.93, 0.96])[..., None]
    # a soft shade behind the angle of the cheek, and the gill pore high on the nape
    colour = colour * (1 - 0.16 * step(1.5, 0.2, np.abs(d - 23.0 - 0.10 * h)) * step(0.36, 0.48, t) * step(0.92, 0.80, t))[..., None]
    pore = np.hypot((d - 21.6) / 1.05, (way - 6.7) / 0.80)
    colour = mix(colour, (206, 164, 118), 0.75 * step(1.5, 1.0, pore))
    colour = mix(colour, (92, 60, 44), 0.70 * (np.hypot((d - 21.9) / 0.5, (way - 6.7) / 0.32) < 1.0))
    # the lips
    lip = (d < MOUTH_CORNER) & (np.abs(h - mouth(d)) < 0.9 - 0.12 * d)
    colour = mix(colour, (196, 196, 252) if male else (236, 214, 194), 0.85 * lip)
    return mix(colour, (64, 44, 48), 0.70 * (d < MOUTH_CORNER) * (np.abs(h - mouth(d)) < 0.20))


def saddles(d, way, seed, ragged):
    """How far a place lies in one of the dark bars across the back: 1 in its middle, 0 outside."""
    shade = np.zeros(np.shape(d))
    for at, half in SADDLES:
        shade = np.maximum(shade, step(half + 0.7, half - 0.7, np.abs(d - at + ragged * (noise(d * 0.45, way * 0.6, seed) - 0.5))))
    return shade


def male_skin(d, h, t, way):
    """Golden brown back with pale flecks and faint saddles; along the flank blue dashes and lines between yellow ones."""
    back = ramp(t, [0, 0.22, 0.42, 0.60, 0.74, 1], [(178, 130, 76), (192, 136, 74), (238, 164, 80), (255, 204, 104), (255, 236, 196), (244, 238, 234)])
    colour = back * (0.92 + 0.16 * noise(d * 0.5, way * 0.6, 11))[..., None]
    colour = mix(colour, (112, 70, 44), 0.55 * saddles(d, way, 12, 2.6) * step(0.62, 0.46, t))
    away, who = flecks(d, way, 1.9, 21)
    pale = (away < 0.16 + 0.20 * who) & (t < 0.52)
    colour = mix(colour, ramp(who, [0, 1], [(206, 178, 128), (170, 214, 210)]), 0.62 * pale)
    # flank: two rows of blue behind the pectoral fin, the upper one broken into dashes
    wave = 0.018 * np.sin(d * 0.85) + 0.02 * (noise(d * 0.35, 3.3, 14) - 0.5)
    trunk = step(26.0, 27.0, d)
    girth = np.interp(d, GIRTH_AT, GIRTHS)
    colour = mix(colour, GOLD, 0.80 * trunk * (np.abs(t - 0.565 - wave) * girth < 0.75))
    dash = np.abs(t - 0.48 - wave) * girth - np.interp(d, [24, 32, 60, 78], [0.62, 0.62, 0.45, 0.34])
    gap = 0.9 * (np.abs(((d + 0.6 * np.sin(d * 0.6)) / 2.9) % 1 - 0.5) > np.interp(d, [30, 60, 72], [0.33, 0.38, 0.55]))
    colour = np.where((trunk > 0.5)[..., None], seams(colour, dash + gap, ramp(d, [26, 50, 78], [(140, 244, 246), (128, 222, 255), (124, 200, 255)])), colour)
    lower = np.abs(t - 0.64 - wave * 0.6) * girth - np.interp(d, [24, 40, 78], [0.85, 0.70, 0.36])
    colour = np.where((trunk > 0.5)[..., None], seams(colour, lower, ramp(d, [26, 60], [(176, 194, 255), (150, 200, 255)]), 0.36), colour)
    colour = mix(colour, (255, 214, 80), 0.60 * trunk * (np.abs(t - 0.72) * girth < 0.45))
    # behind the pectoral fin a blue and black shoulder mark
    mark = np.hypot((d - 27.6) / 1.5, (h - 4.4) / 0.9)
    colour = mix(colour, (70, 60, 74), 0.70 * (mark < 1))
    head = male_head(d, h, t, way)
    return mix(colour, head, step(26.6, 25.9, d - 0.12 * h))


def male_head(d, h, t, way):
    """Olive tan above; cheeks of gold with blue and lilac streaks in brown seams; the throat pale lilac."""
    crown = ramp(d, [0, 5, 12, 24], [(186, 168, 138), (184, 150, 84), (182, 138, 66), (184, 126, 62)])
    crown = crown * (0.90 + 0.20 * noise(d * 0.6, way * 0.7, 31))[..., None]
    away, who = flecks(d, way, 1.7, 33)
    crown = mix(crown, (206, 186, 138), 0.50 * ((away < 0.15 + 0.2 * who) & (d > 13)))
    drop, _ = flecks(d, way, 2.3, 36)
    crown = mix(crown, (140, 172, 206), 0.45 * step(0.42, 0.24, drop) * step(11.5, 9, d))
    cheek = ramp(h, [-2.4, -1.2, 2.0, 5.0], [(255, 214, 96), (255, 200, 52), (255, 180, 48), (238, 160, 62)])
    side = step(0.36, 0.50, t + 0.05 * (noise(d * 0.5, 2.2, 37) - 0.5))
    colour = mix(crown, cheek, side)
    x, v = d + 0.55 * (noise(d * 0.8, h * 0.8, 41) - 0.5), h + 0.55 * (noise(d * 0.8, h * 0.8, 42) - 0.5)
    for half, points in HEAD_WASHES:
        away = polyline_distance(x, v, [spot(*p) for p in points])[0] + 0.5 * (noise(d * 1.6, h * 1.6, 47) - 0.5)
        colour = mix(colour, ramp(h, [-1, 4], [(196, 192, 250), (160, 200, 236)]), 0.85 * step(half + 0.12, half - 0.12, away))
    field = np.full(np.shape(d), np.inf)
    for half, points in HEAD_MARKS:
        field = np.minimum(field, polyline_distance(x, v, [spot(*p) for p in points])[0] - half)
    marks = ramp(h, [-1.6, 0.6, 3.0, 5], [LILAC, (138, 186, 255), (104, 206, 255), (128, 224, 255)])
    colour = np.where((t < 0.69)[..., None], seams(colour, field, marks, 0.30), colour)
    return mix(colour, (226, 218, 240), 0.9 * step(0.67, 0.74, t))


def female_skin(d, h, t, way):
    """Sand: warm brown reticulated around many small pale flecks, dark saddles with a pale one before each, and a row of
    dark blotches where the brown flank meets the white belly."""
    colour = ramp(t, [0, 0.25, 0.42, 0.56, 0.66, 0.76, 1], [(164, 130, 94), (172, 132, 94), (216, 164, 118), (250, 206, 160), (255, 238, 210), (255, 248, 236), (248, 240, 230)])
    upper = step(0.68, 0.54, t)
    colour = colour * (1 - upper * (0.14 - 0.28 * noise(d * 0.55, way * 0.6, 51)))[..., None]
    colour = mix(colour, (126, 78, 48), 0.42 * upper * step(0.52, 0.72, noise(d * 0.33 + 7, way * 0.42, 52)))
    # small dark grains, then pale flecks with a darker ring
    grain, _ = flecks(d, way, 1.05, 61)
    colour = mix(colour, (112, 72, 48), 0.36 * (grain < 0.24) * upper)
    dark = saddles(d, way, 55, 3.4) * step(0.72, 0.52, t)
    colour = mix(colour, (88, 56, 40), 0.80 * dark)
    for at, half in SADDLES[1:]:
        light = step(1.6, 0.6, np.abs(d - at + half + 1.9 + 2.0 * (noise(1.0, way * 0.55, int(at)) - 0.5))) * step(0.56, 0.42, t)
        colour = mix(colour, (228, 200, 158), 0.62 * light)
    away, who = flecks(d, way, 1.95, 71)
    size = 0.10 + 0.26 * who ** 1.4
    here = step(0.66, 0.58, t) * step(5.5, 8.0, d)
    colour = mix(colour, (120, 80, 54), 0.34 * here * (away < size + 0.13))
    colour = mix(colour, ramp(who, [0, 0.76, 0.84, 1], [(214, 186, 146), (226, 204, 166), (176, 214, 206), (188, 224, 216)]), (0.72 - 0.50 * dark) * here * (away < size))
    # blotches along the lower flank, in two uneven rows
    for level, spacing, large, seed in ((0.585, 5.2, 1.25, 81), (0.675, 4.1, 0.80, 91)):
        cell = np.floor(d / spacing)
        centre = (cell + 0.35 + 0.3 * cell_random(cell, 0, seed)) * spacing
        reach = large * (0.7 + 0.6 * cell_random(cell, 1, seed)) * np.interp(d, [30, 75], [1.05, 0.72])
        blot = np.hypot((d - centre) / 1.35, (t - level) * np.interp(d, GIRTH_AT, GIRTHS)) + 0.7 * (noise(d * 0.9, way * 0.9, seed) - 0.5)
        colour = mix(colour, (92, 58, 48), 0.78 * step(reach + 0.15, reach - 0.25, blot) * step(26, 28, d) * step(78, 76, d))
    # head: a dusky patch from the eye down across the cheek, spots on the upper lip
    bar = polyline_distance(d + 0.8 * (noise(d, h, 95) - 0.5), h, [(11.8, 6.0), (10.6, 2.6), (11.0, 0.2)])[0]
    colour = mix(colour, (112, 72, 52), 0.55 * step(1.5, 0.7, bar) * step(0.68, 0.60, t))
    drop, who = flecks(d, h * 1.1, 1.8, 97)
    colour = mix(colour, (122, 76, 54), 0.60 * (drop < 0.15 + 0.16 * who) * step(22, 20, d) * step(0.40, 0.48, t) * step(0.64, 0.58, t))
    return mix(colour, (136, 104, 78), 0.45 * step(7.5, 3.0, d) * step(0.55, 0.35, t))


def paint_jaw(attrs, male):
    k = attrs[..., 3]
    if male:
        colour = ramp(k, [1.0, 1.7, 2.4, 4.0], [(188, 190, 255), (160, 172, 255), (206, 204, 246), (226, 220, 240)])
    else:
        colour = ramp(k, [1.0, 1.7, 2.4, 4.0], [(244, 222, 202), (240, 214, 188), (246, 230, 214), (244, 234, 222)])
    return mix(colour, (64, 44, 48), 0.55 * (k < 1.10))


def paint_eye(attrs, male):
    """A bulge of skin with a heavy lid above the eye. Male: metallic blue-green iris in a yellow rim; female: copper."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    speck = noise(a * 5 + 9, b * 5 + 9, 7)
    if male:
        lid = ramp(b, [-1.2, -0.5, 0.4, 1.2], [(240, 180, 74), (232, 172, 70), (196, 146, 72), (180, 134, 72)])
        rim, iris, glint = (255, 214, 70), [(74, 170, 196), (34, 74, 92), (52, 92, 104)], (110, 230, 236)
    else:
        lid = ramp(b, [-1.2, -0.5, 0.4, 1.2], [(214, 164, 122), (206, 154, 110), (184, 138, 96), (170, 128, 88)])
        rim, iris, glint = (120, 78, 56), [(255, 158, 74), (232, 122, 52), (170, 92, 52)], (255, 206, 140)
    colour = lid * (0.94 + 0.12 * speck)[..., None]
    if not male:
        colour = mix(colour, (226, 204, 166), 0.30 * step(0.55, 0.75, speck))
    lower = b + 0.06
    oval = np.hypot(a / 1.10, np.where(lower > 0, lower / 0.80, lower))
    colour = np.where((oval < 0.80)[..., None], rim, colour)
    colour = np.where((oval < 0.69)[..., None], ramp(b, [-0.6, 0.0, 0.55], iris), colour)
    colour = mix(colour, glint, 0.75 * (np.abs(oval - 0.45) < 0.05))
    colour = np.where((oval < 0.39)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.13)) < 0.085)[..., None], (240, 246, 250), colour)


THIN = 0.14 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut_short(m, dip, limit):
    """Outline of a female's fin, whose rays end at the share `limit` of those of a male."""
    share = m.along / limit
    return m.inside & ((share <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (share <= 1.02))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def paint_sail(d, h, male):
    """First dorsal fin: on the male a tall golden sail with blue stripes along its spines that runs out in a thread; on
    the female a low blackish flap with a pale front edge and tip."""
    tall = h - top(SAIL_BASE)
    behind = d - SAIL_BASE - spine(tall)
    if not male:
        keep = (behind > -0.32) & (behind < female_web(tall)) & (tall < FEMALE_TALL)
        colour = ramp(tall, [0, 2, 6, 9], [(112, 80, 60), (52, 38, 36), (44, 34, 36), (150, 120, 92)])
        veins = noise(d * 1.6, h * 1.6, 5)
        colour = mix(colour, (190, 158, 104), 0.70 * (np.abs(veins - 0.5) < 0.055) * (tall > 0.8))
        colour = mix(colour, (232, 214, 176), 0.85 * (behind < 0.30))
        return mix(colour, (238, 224, 192), 0.85 * (behind > female_web(tall) - 0.45) * (tall > 4.5)), keep
    keep = (behind > -0.32) & (behind < web(tall)) & (tall < SAIL_TALL)
    share = behind / web(tall)
    colour = ramp(tall, [0, 6, 20, 44], [(255, 196, 78), (255, 216, 92), (255, 212, 96), (250, 196, 84)])
    # blue stripes in brown seams between the spines, those behind ending lower
    for at, low, high, half in ((0.26, 3.4, 31.0, 0.36), (0.58, 3.0, 17.0, 0.34), (0.86, 2.2, 7.0, 0.36)):
        away = np.abs(share - at) * web(tall)
        taper = np.clip(np.minimum((tall - low) / 1.2, (high - tall) / 6.0), 0, 1)
        field = away - np.minimum(half, 0.24 * web(tall)) * taper + 0.8 * (taper <= 0)
        colour = mix(colour, (92, 70, 44), 0.75 * (field < 0.32))
        colour = np.where((field < 0)[..., None], ramp(tall, [3, 14, 30], [(150, 226, 255), (196, 222, 255), (232, 238, 255)]), colour)
    foot = np.abs(tall - 1.3 - 0.35 * np.sin(behind * 1.9)) - 0.42
    colour = mix(colour, (92, 70, 44), 0.75 * (foot < 0.30))
    colour = np.where((foot < 0)[..., None], (150, 226, 255), colour)
    return mix(colour, (190, 124, 44), 0.75 * (behind < 0.22)), keep


def paint_flag(m, d, h, male):
    """Second dorsal fin. Male: blue bands along the fish on olive gold. Female: glassy, with pale and brown dashes."""
    if male:
        level = (h - top(np.clip(d, 36, 62))) + 0.22 * np.sin(m.position * 28) - 2.2 * np.clip(m.position - 0.55, 0, 1) * m.along
        band = np.abs(level / 2.55 % 1 - 0.5) * 2.55
        colour = ramp(m.along, [0, 0.4, 1], [(255, 206, 92), (248, 222, 96), (255, 212, 96)])
        colour = mix(colour, (120, 108, 56), 0.62 * (band < 0.84) * (m.along > 0.06))
        colour = np.where(((band < 0.58) & (m.along > 0.06))[..., None], ramp(m.along, [0, 0.5, 1], [(156, 220, 255), (140, 180, 255), (186, 206, 255)]), colour)
        colour = rays_of(m, colour, (255, 238, 170), 0.62)
        colour = np.where((m.along > 0.955)[..., None], (232, 156, 70), colour)
        return colour, cut(m, 0.05)
    limit = np.interp(np.clip(m.position, 0, 1) * 9, range(10), FLAG_FEMALE)
    share = m.along / limit
    colour = ramp(share, [0, 0.4, 1], [(232, 194, 152), (230, 212, 188), (236, 214, 182)])
    rows = np.abs((share * 3.4 + 0.12 * np.sin(m.position * 15)) % 1 - 0.5)
    colour = mix(colour, (150, 106, 78), 0.55 * (rows < 0.13) * (np.abs(m.across - 0.5) < 0.42))
    colour = mix(colour, (224, 246, 242), 0.62 * (rows > 0.38) * (np.abs(m.across - 0.5) < 0.30))
    colour = rays_of(m, colour, (255, 238, 204), 0.80)
    colour = mix(colour, (112, 76, 54), 0.72 * (m.ray < THIN) * (rows < 0.13))
    return mix(colour, (98, 68, 52), 0.55 * (share > 0.93)), cut_short(m, 0.10, limit)


def paint_anal(m, d, h, male):
    if male:
        colour = ramp(m.along, [0, 0.35, 0.8, 1], [(255, 236, 180), (190, 204, 255), (112, 140, 250), (76, 92, 210)])
        return rays_of(m, colour, (236, 206, 112), 0.55), cut(m, 0.10)
    colour = ramp(m.along, [0, 0.5, 0.8, 1], [(255, 242, 226), (250, 236, 220), (214, 186, 164), (150, 118, 104)])
    return rays_of(m, colour, (250, 240, 222), 0.60), cut_short(m, 0.12, 0.90)


def paint_caudal(m, d, h, male):
    """Male: olive gold rays with blue streaks between them, blue below and at the edge. Female: brown bars on cream."""
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    middle = np.abs(m.across - 0.5) * m.gap
    if male:
        colour = ramp(m.along, [0, 0.25, 0.75, 1], [(255, 208, 100), (255, 214, 104), (232, 218, 140), (170, 206, 255)])
        colour = mix(colour, (130, 172, 255), 0.80 * step(0.30, 0.16, m.position) + 0.5 * step(0.80, 1.0, m.along) * (m.position >= 0.30))
        streak = (middle < 0.30 * m.gap) & (m.along > 0.10 + 0.10 * cell_random(m.cell, 3, 5)) & (m.along < 0.90)
        colour = np.where(streak[..., None], ramp(m.along, [0.1, 0.9], [(160, 232, 255), (140, 194, 255)]), colour)
        colour = rays_of(m, colour, (255, 232, 140), 0.80)
        return colour, cut(m, 0.05)
    limit = 0.80
    share = m.along / limit
    bars = np.abs((share * 4.6 + 0.22 * cell_random(ray, 1, 8) + 0.05) % 1 - 0.5)
    colour = ramp(share, [0, 0.4, 1], [(250, 214, 172), (255, 230, 192), (255, 238, 208)])
    colour = mix(colour, (134, 88, 64), 0.75 * (bars < 0.20))
    colour = rays_of(m, colour, (246, 226, 186), 0.42)
    return mix(colour, (142, 104, 78), 0.45 * (share > 0.94)), cut_short(m, 0.06, limit)


def paint_pectoral(m, d, h, male):
    """Clear fan: rays with rows of small spots, the membrane cut away between their ends."""
    colour = ramp(m.along, [0, 0.4, 1], [(250, 206, 120), (240, 214, 156), (232, 216, 180)] if male else [(226, 188, 148), (228, 202, 168), (236, 218, 190)])
    colour = rays_of(m, colour, (206, 156, 84) if male else (176, 130, 94), 0.60)
    rows = np.abs((m.along * 5.0 + 0.3 * m.position) % 1 - 0.5) < 0.13
    colour = mix(colour, (150, 116, 84) if male else (128, 86, 62), 0.70 * rows * (m.ray < 0.30 * U))
    return colour * 0.94, m.inside & (m.along <= 1 - 0.42 * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7) | (m.ray < 0.18 * U) & (m.along <= 1.02) & (m.along > -0.5)


def paint_pelvic(m, d, h, male):
    """The strong fan it stands on. Male: gold with blue streaks, dusky towards its edge. Female: cream and brown."""
    if male:
        colour = ramp(m.along, [0, 0.3, 0.65, 1], [(250, 190, 60), (232, 184, 62), (138, 124, 74), (84, 84, 92)])
        drop = (np.abs(m.across - 0.5) < 0.27) & (m.along > 0.12 + 0.10 * cell_random(m.cell, 1, 3)) & (m.along < 0.62 + 0.22 * cell_random(m.cell, 2, 3))
        colour = np.where(drop[..., None], ramp(m.along, [0.1, 0.5, 0.9], [(120, 206, 255), (92, 140, 246), (74, 90, 180)]), colour)
        colour = rays_of(m, colour, (240, 206, 110), 0.72, branch=0.55)
    else:
        colour = ramp(m.along, [0, 0.35, 1], [(216, 172, 128), (226, 192, 150), (224, 200, 166)])
        blot = noise(m.position * 9 + 3, m.along * 5.0, 23)
        colour = mix(colour, (128, 84, 58), 0.66 * step(0.55, 0.66, blot))
        colour = rays_of(m, colour, (244, 226, 190), 0.70, branch=0.55)
        colour = mix(colour, (120, 82, 60), 0.40 * (m.along > 0.93))
    return colour * 0.92, cut(m, 0.10)


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    x, v = LAYOUT["mouth"]
    colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = (196, 140, 136), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in {"flag": paint_flag, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p / U, (q - SNOUT) / U, male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "sail", WIDTH, HEIGHT)
    fin_colour, fin_alpha = paint_sail(attrs[..., 0], attrs[..., 1], male)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

SIDES = (("right", 1), ("left", -1))


def animations():
    clips = {}

    # Resting: the pelvic fans hold the front up while the tail sinks to the ground, its anal fin folded. It breathes, flicks
    # a pectoral fin, and lifts its first dorsal fin once, as dragonets do to signal.
    idle = animkit.Clip(3.0, 60)

    def breath(phase):
        return max(0.0, animkit.sine(phase, 3)) ** 1.5

    def signal(phase):
        return np.sin(np.pi * np.clip((phase - 0.30) / 0.45, 0, 1)) ** 2
    idle.hold("root", "rotation", (-3.3, 0, 0)).hold("rear", "rotation", (-2.0, 0, 0)).hold("anal_fin", "scale", (1, 0.45, 1))
    idle.rotate("tail", lambda phase: (0.5, 1.2 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (4.8, 2.4 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (3.5 * breath(phase), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-20 + 20 * signal(phase), 0, 0))
    for side, sign in SIDES:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 + 5 * animkit.sine(phase, 2, 60 if s > 0 else 100)), s * 4 * animkit.sine(phase, 2, 140)))
        idle.hold(f"pelvic_{side}", "rotation", (3.0, 0, 0))
    clips["idle"] = idle

    # A short glide just above the bottom, the fans trailing.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.5, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 155)], cycles=2)
    for side, sign in SIDES:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (4 + 14 * animkit.sine(phase, 2)), s * 9 * animkit.sine(phase, 2, 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (26 + 3 * animkit.sine(phase, 2, 60)), s * 8))
        swim.hold(f"pelvic_{side}", "scale", (0.85, 1, 1))
    swim.track("root", "position", lambda phase: (0, 2.0 * U + 0.8 * U * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-1.2 * animkit.sine(phase, 1, 90), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-46, 5, 0)).hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 10.5, 50), ("tail", 12.5, 105), ("caudal_fin", 17.0, 155)])
    dart.hold("root", "position", (0, 1.5 * U, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_LIFT * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    clips["flop"] = flop
    for clip in (dart, flop):
        for side, sign in SIDES:
            clip.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 6))
            clip.hold(f"pelvic_{side}", "rotation", (0, sign * 40, sign * 14)).hold(f"pelvic_{side}", "scale", (0.55, 1, 1))
        clip.hold("dorsal_fin_1", "rotation", (-62, 5, 0)).hold("dorsal_fin_2", "scale", (1, 0.45, 1)).hold("anal_fin", "scale", (1, 0.55, 1))
    flop.hold("pelvic_left", "scale", (0.25, 1, 1))     # the one it lies on
    return clips


FLOP_LIFT = 3.0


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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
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
