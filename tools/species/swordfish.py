"""Swordfish (Xiphias gladius): model, texture and animations.

    python tools/species/swordfish.py            writes the three asset files
    python tools/species/swordfish.py --layout   writes a texture that shows the layout instead

An adult of 250 cm from the tip of the sword to the line through the tips of the tail, at real size: 16 units
to the block, so 40 units. All measures below are per cent of that length: `d` behind the tip of the sword,
`v` above the axis, which runs through the stalk of the tail. They are taken from a photograph of a living
fish from the side and two of fresh ones: the lower jaw begins at 28 %, the eye sits high at 34 %, the gill cover ends
at 46 %, right below the dorsal fin; the body is 14 % deep and 12 % wide. It has two dorsal and two anal fins,
the hind ones tiny and on the stalk of the tail, and no pelvic fins. The pectoral fins sit low and hang like sickles.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step
from raster import fan, triangle

NAME = "swordfish"
WIDTH, HEIGHT = 512, 512
LENGTH = 40.0
UNIT = LENGTH / 100     # one per cent of the length
DENSITY = 24            # texels per unit: a texel is 2.6 mm of fish
EYE_DENSITY = 32
AXIS = 5.44             # height of the axis: the lower tip of the tail, the lowest part, is at 0


def z(d):
    return d * UNIT - LENGTH / 2


def height(v):
    return AXIS + v * UNIT


def at(x, v, d):
    return np.array([x * UNIT, height(v), z(d)])


# Outline of head and trunk with the mouth closed: back, belly, half width, and the height of the
# widest place, which on the head is the line where the jaws meet.
OUTLINE = Profile(("top", "bot", "w", "lip"), [
    (25.5, 0.50, -0.90, 1.26, -0.20),
    (28.3, 0.80, -1.55, 1.50, -1.30),
    (31.9, 1.55, -3.35, 2.20, -2.35),
    (35.8, 2.95, -5.05, 3.20, -3.30),
    (40.0, 4.75, -6.65, 4.45, -2.20),
    (46.0, 6.45, -7.85, 5.60, -1.10),
    (51.0, 6.55, -8.05, 5.95, -0.80),
    (56.5, 6.05, -7.75, 5.85, -0.75),
    (62.0, 5.35, -7.05, 5.35, -0.70),
    (69.0, 4.35, -5.75, 4.30, -0.55),
    (76.0, 3.30, -3.95, 3.05, -0.30),
    (82.0, 2.35, -2.55, 1.90, -0.05),
    (87.0, 1.65, -1.70, 1.15, 0.00),
    (90.5, 1.50, -1.50, 0.80, 0.00),
])
JAW_WIDTH = Profile(("w",), [(28.3, 0.35), (30.0, 1.40), (31.9, 2.05), (35.8, 3.26), (36.5, 3.40)])
MOUTH_CORNER = 35.8
JOINTS = (62.0, 76.0, 87.0)     # body | rear | tail | caudal fin
# Where the points of a half ring lie, as angles from the middle of the back to the widest place and
# from the middle of the belly to it. On the head the points 4 and 5 frame the flat that carries the large eye.
UPPER_BODY = (0, 16, 32, 47, 62, 76, 90)
UPPER_HEAD = (0, 11, 21, 29, 36, 79, 90)
LOWER = (90, 71, 53, 35, 17, 0)
WIDEST = 6
POINTS = 12
STEP = np.array([0, 0, 0.10, 0.25, 0.38, 0.42, 0.42, 0.42, 0.40, 0.34, 0.15, 0])   # how far the gill cover stands out
GILL = (43.6, 43.8, 44.4, 45.2, 45.9, 46.2, 46.2, 45.9, 45.0, 43.6, 41.8, 40.6)     # its edge, point by point

# The sword: `d`, half width, upper and lower face. It is flat, broad and sharp on both sides.
SWORD = [(0.0, 0.10, 0.56, 0.32), (1.6, 0.46, 0.66, 0.12), (9.0, 0.80, 0.66, -0.12), (18.0, 1.03, 0.56, -0.46), (24.0, 1.18, 0.50, -0.80), (26.2, 1.26, 0.52, -0.94)]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip(d):
    return OUTLINE("lip", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, wide=1.0):
    """Half ring of (x, v, d). Each point may sit at its own `d`, which lets a ring sweep backwards."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        w, middle = half_width(d) * wide, lip(d)
        if i <= WIDEST:
            head = min(step(28.3, 31.5, d), step(43.0, 36.5, d))
            angle = np.radians(UPPER_BODY[i] + (UPPER_HEAD[i] - UPPER_BODY[i]) * head)
            points.append((w * np.sin(angle), middle + (top(d) - middle) * np.cos(angle), d))
        else:
            angle = np.radians(LOWER[i - WIDEST])
            points.append((w * np.sin(angle), middle + (bot(d) - middle) * np.cos(angle), d))
    return np.array(points)


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    ring = section(d)
    w, m = half_width(d), lip(d)
    ring[WIDEST + 1:] = [(share * w, m + rise, d) for share, rise in ((0.8, 0.08), (0.6, 0.14), (0.4, 0.18), (0.2, 0.20), (0, 0.20))]
    return ring


def place(ring):
    """From per cent to the space of the model."""
    return np.array([at(*point) for point in ring])


def rings():
    gill = section(GILL)
    shoulder = gill.copy()
    shoulder[:, 0] = np.maximum(0, gill[:, 0] - STEP * (0.35 + 0.65 * gill[:, 0] / gill[:, 0].max()))
    shoulder[:, 2] -= 0.04 * (STEP > 0)
    # the flesh of the tail stalk runs out in a wedge on the root of the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 2] += (0.8, 0.9, 1.3, 1.9, 2.6, 3.1, 3.3, 2.9, 2.1, 1.3, 0.9, 0.8)
    before = section(np.array(GILL) * 0.55 + MOUTH_CORNER * 0.45)
    return [place(ring) for ring in (
        section(25.5), section(28.3), snout(31.9), section(MOUTH_CORNER), before, gill, shoulder,
        section(51.0), section(56.5), section(JOINTS[0]), section(JOINTS[0]), section(69.0), section(JOINTS[1]), section(82.0), section(JOINTS[2]), fork)]


# The ring at the first joint stands twice in the list, because the skin is cut there into two pieces that
# lie below each other on the texture.
JAW_RING, CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 5, 10, 12, 14


def unrolled():
    """The skin, its hind piece moved to its own place on the texture; and the corner of the whole."""
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    front, hind = np.concatenate(loft.flat[:FIRST_REAR]).min(axis=0), np.concatenate(loft.flat[FIRST_REAR:]).min(axis=0)
    corner = np.array(LAYOUT["skin"]) - front
    for flat in loft.flat[FIRST_REAR:]:
        flat += np.array(LAYOUT["skin_hind"]) - hind - corner
    return loft, corner


EYE = dict(d=33.95, v=-0.45, radius=1.52 * UNIT)
EYE_RIM = 1.05   # the dome reaches this far beyond the eye itself
SOCKET = 1.18    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "skin_hind": (2, 226), "caudal": (366, 2), "dorsal_1": (290, 226), "sword": (2, 404), "jaw": (290, 372), "pectoral": (2, 440),
          "anal": (420, 370), "eye": (170, 436), "dorsal_2": (222, 436), "anal_2": (222, 464), "keel": (274, 470), "mouth": (270, 440), "gills": (280, 440)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_1 = 44.0
DORSAL_2 = 80.6
ANAL = 68.4


class Blade(Fin):
    """A sickle-shaped fin. Its stations run from the root to the tip, each a pair of points on the leading
    and on the trailing edge; so `along` leads across the blade, and lines of the same `along` run as its
    rays do, nearly parallel to the leading edge. The first station is left as it is, for the root."""

    def __init__(self, stations, columns, pad):
        self.rays = np.asarray(stations, float)
        self.columns = list(columns)
        lead, trail = self.rays[:, 0], self.rays[:, 1]
        across = trail - lead
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        inner, outer = lead - pad * across, trail + pad * across
        inner[0], outer[0] = lead[0], trail[0]
        end = self._unit(self.rays[-1].mean(axis=0) - self.rays[-2].mean(axis=0))
        inner[-1] += pad * end
        outer[-1] += pad * end
        for edge, points, way in ((inner, lead, -across), (outer, trail, across)):
            for _ in range(8):
                for a, b in zip(self.columns, self.columns[1:]):
                    line = edge[b] - edge[a]
                    normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
                    normal *= np.sign(normal @ (way[a] + way[b])) or 1.0
                    over = max((normal @ (points[i] - edge[a]) + pad for i in range(a + 1, b)), default=0)
                    if over > 0:
                        for i in (a, b):
                            if i > 0:
                                edge[i] += over * way[i]
        self.inner, self.outer = inner, outer
        every = np.concatenate([inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def blade(lead, trail, count, columns, pad=0.05):
    """A Blade between two edges given by a few points each; the points between them lie on smooth curves."""
    def curve(points):
        points = np.asarray(points, float) * UNIT
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        want = np.linspace(0, 1, count)
        # a cubic through the points (Catmull-Rom), sampled evenly
        slope = np.gradient(points, run, axis=0)
        i = np.clip(np.searchsorted(run, want * run[-1], side="right") - 1, 0, len(run) - 2)
        h = (run[i + 1] - run[i])[:, None]
        t = ((want * run[-1] - run[i])[:, None]) / h
        return ((2 * t**3 - 3 * t**2 + 1) * points[i] + (t**3 - 2 * t**2 + t) * h * slope[i]
                + (3 * t**2 - 2 * t**3) * points[i + 1] + (t**3 - t**2) * h * slope[i + 1])
    return Blade(np.stack([curve(lead), curve(trail)], axis=1), columns, pad)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, v), in units."""
    # The first dorsal fin: tall, stiff, bent back, with a low skirt behind it. It cannot be folded.
    dorsal_1 = blade([(43.4, 5.2), (46.0, 10.6), (49.4, 15.0), (53.6, 17.9), (58.6, 18.9)], [(57.6, 5.3), (53.7, 8.0), (53.2, 11.9), (54.8, 15.6), (58.9, 18.4)], 17, [0, 3, 6, 10, 13, 16])
    dorsal_2 = blade([(80.8, 2.1), (82.3, 3.1), (83.8, 3.55)], [(83.2, 1.8), (83.1, 2.5), (84.0, 3.35)], 7, [0, 3, 6], pad=0.03)
    anal_2 = blade([(80.0, -2.6), (81.7, -3.7), (83.3, -4.2)], [(82.7, -2.1), (82.6, -3.0), (83.5, -4.0)], 7, [0, 3, 6], pad=0.03)
    anal = blade([(68.0, -5.3), (70.4, -8.6), (73.0, -10.9), (76.0, -11.9)], [(75.6, -3.6), (74.0, -6.6), (74.3, -9.4), (76.3, -11.6)], 13, [0, 3, 6, 9, 12])
    # One lobe of the crescent of the tail, from just across the axis to the tip; the other mirrors it.
    caudal = blade([(87.2, -0.25), (88.9, 3.6), (91.6, 7.6), (95.2, 11.1), (99.7, 13.5)], [(93.4, -0.25), (93.9, 3.4), (95.2, 7.2), (97.2, 10.6), (100.0, 13.2)], 17, [0, 4, 8, 12, 16])
    # The pectoral fin lies in a plane of its own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = blade([(-1.3, 1.45), (3.0, 2.0), (7.6, 1.75), (11.6, 0.55), (15.0, -1.5)], [(1.5, -1.75), (4.2, -1.35), (7.4, -1.25), (11.4, -1.45), (14.9, -1.8)], 17, [0, 4, 8, 12, 16])
    return {"dorsal_1": dorsal_1, "dorsal_2": dorsal_2, "anal": anal, "anal_2": anal_2, "caudal": caudal, "pectoral": pectoral}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axes(along, up):
    """Direction of a paired fin and the direction across it, which leans towards `up`."""
    along = unit(along)
    return along, unit(np.asarray(up, float) - along * np.dot(up, along))


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. It is rooted low on the body.
PECTORAL_ORIGIN = at(3.05, -6.55, 48.0)
PECTORAL = axes([0.42, -0.50, 0.76], [0.30, -0.55, -0.60])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", at(0, 0, 50))
    rear = model.bone("rear", "body", at(0, 0, JOINTS[0]))
    tail = model.bone("tail", "rear", at(0, 0, JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", at(0, 0, JOINTS[2]))
    jaw = model.bone("jaw", "body", at(0, lip(MOUTH_CORNER) - 0.1, 36.2))
    model.bone("dorsal_fin_1", "body", at(0, float(top(DORSAL_1)), DORSAL_1))
    # The second dorsal fin stands on the stalk, behind the joint of the tail, and moves with it.
    model.bone("dorsal_fin_2", "tail", at(0, float(top(DORSAL_2)), DORSAL_2))
    model.bone("anal_fin", "rear", at(0, float(bot(ANAL)), ANAL))
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)

    loft, corner = unrolled()

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def middle(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if JAW_RING <= i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, middle(i, points))

    add_sword(body)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * ((0.965, 0.975, 1) if index == FIRST_REAR else (0.88, 0.94, 1)) + centre - (0, 0, 0.05 + 0.40 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        shift = loft.flat[index - (index == FIRST_REAR)] - sleeve.flat[1]
        for flat in sleeve.flat:         # it shows the skin that lies over it
            flat += shift
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: short and pointed, a wedge of its own, so that the mouth can open.
    def jaw_ring(d, tongue=0.45):
        edge, *below = section(d, JAW_WIDTH("w", d) / half_width(d))[WIDEST:]
        return place([(0, edge[1] - tongue, d), (edge[0], edge[1] - 0.05, d), *below])
    # The hind end is a hair wider and lower than the head there: it covers the back of the mouth.
    cover = np.outer([0, 0, 0.015, 0.030, 0.040, 0.045, 0.050], [0, 1, 0])
    chin = Loft([jaw_ring(28.3, 0.05), jaw_ring(30.0, 0.15), jaw_ring(31.9), jaw_ring(MOUTH_CORNER) - cover, jaw_ring(36.5) + 0.2 * cover], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for ring in chin.rings[i:i + 2] for p in ring])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), density=DENSITY, outward=(-1, 0, 0))
    for name, mesh in (("dorsal_1", model.mesh("dorsal_fin_1")), ("dorsal_2", model.mesh("dorsal_fin_2")), ("anal", model.mesh("anal_fin")), ("anal_2", tail), ("caudal", caudal)):
        parts[name].add_to(mesh, corner=LAYOUT[name], island=name, q_axis=(0, 1, 0), **midline)
    parts["caudal"].add_to(caudal, corner=LAYOUT["caudal"], island="caudal", q_axis=(0, -1, 0), mirrored=True, **midline)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, *PECTORAL, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.4, 0),
                                 mirror=side == "left", mirrored=side == "left")
    add_keels(tail)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "anal_2", "keel"), without=("jaw",), tolerance=0.0075)
    add_sword(model.far["body"], simple=True)
    return model, parts


def add_sword(body, simple=False):
    """The sword: flat above and below, with sharp edges. Its root sits in the front of the head."""
    def ring(d, w, up, down):
        middle = (up + down) / 2
        return place(np.array([(0, up, d), (0.62 * w, up - 0.12 * (up - down), d), (w, middle, d), (0.62 * w, down + 0.12 * (up - down), d), (0, down, d)]))
    loft = Loft([ring(*station) for station in SWORD], DENSITY, anchor=2)
    corner = np.array(LAYOUT["sword"]) - loft.bounds()[0]
    if simple:
        kept = Loft([loft.rings[i][[0, 2, 4]] for i in (0, 1, 3, 5)], DENSITY, anchor=1)
        kept.flat = [loft.flat[i][[0, 2, 4]] for i in (0, 1, 3, 5)]
        loft = kept
    for i, k, side, points, flat, attrs in loft.quads():
        centre = (0, float(np.mean([r[:, 1].mean() for r in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points])))
        body.add(points, [uv + corner for uv in flat], inside=centre, island="sword", attrs=attrs, mirrored=side < 0 or simple)


def add_keels(tail):
    """The single large keel on each side of the stalk of the tail."""
    x, y = LAYOUT["keel"]
    for side in (1, -1):
        front, ridge, back = at(2.10 * side, -0.05, 79.6), at(2.95 * side, 0, 85.0), at(0.45 * side, 0, 88.0)
        for up in (1, -1):
            root = at(0.95 * side, 0.95 * up, 85.2)
            for corners in ((front, ridge, root), (ridge, back, root)):
                uvs = [(x + 1 + (p[2] - front[2]) * DENSITY * 0.8, y + 1 + 4 * (p is root)) for p in corners]
                tail.add(corners, uvs, outward=(0.2 * side, up, 0), island="keel", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    frame = [loft.rings[a][b] for a, b in ((CORNER_RING - 1, 4), (CORNER_RING, 4), (CORNER_RING, 5), (CORNER_RING - 1, 5))]
    centre, normal, _, _ = frame_of(frame)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, height(EYE["v"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, rise):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + rise * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim, dome = circle(SOCKET, -0.10), circle(EYE_RIM, 0.055), circle(0.66, 0.12)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.15)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it,
# turned back into per cent of the length. A texel is about 0.10 of these.

TEXEL = 1 / (DENSITY * UNIT)


def back_edge(d):
    """Height of the lower edge of the dark back: through the eye, then low along the flank to the stalk of the tail."""
    return np.interp(d, [25, 28, 31, 34, 37, 41, 46, 52, 58, 65, 72, 78, 83, 87], [-0.6, -0.8, -1.0, -0.6, 0.3, 0.7, 0.2, -0.7, -1.2, -1.4, -1.4, -1.6, -2.0, -3.0])


def girth_at(ring):
    """Half the girth of the body in per cent, by the ring coordinate."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / UNIT for points in rings()]
    return np.interp(ring, np.arange(len(girth)), girth)


def paint_back(d, s, above, room, glitter):
    """Blackish brown on the ridge, bronze and violet blue on the shoulder, darkest again along its lower edge."""
    share = np.clip(above / np.maximum(room, 0.8), 0, 1)
    back = ramp(share, [0.0, 0.10, 0.30, 0.55, 0.80, 1.0], [(60, 60, 78), (50, 52, 74), (72, 74, 106), (74, 73, 98), (54, 50, 61), (38, 34, 39)])
    sheen = step(0.45, 0.85, noise(d * 0.14, s * 0.35, 7))
    back = mix(back, (110, 100, 122), 0.30 * sheen * step(0.95, 0.6, share))
    back = mix(back, (98, 78, 64), 0.32 * step(0.45, 0.8, noise(d * 0.17 + 4, s * 0.30, 8)) * step(0.1, 0.4, share))      # bronze
    return back * (1 + 0.09 * (noise(d * 0.9, s * 0.9, 5) - 0.5) + 0.04 * (glitter - 0.5))[..., None]


def paint_skin(mask, attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d, v = (along + LENGTH / 2) / UNIT, (y - AXIS) / UNIT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s = t * girth_at(ring)
    belly = np.clip((v - bot(d)) / (top(d) - bot(d)), 0, 1)        # 0 at the belly, 1 at the back
    glitter = paintkit.cell_random(xs // 2, ys // 2, 3)
    # The dark back ends below in upright tongues of uneven length.
    tongues = 1.2 * (noise(d * 0.75, v * 0.12, 11) - 0.5) + 0.45 * (noise(d * 1.7, v * 0.25, 12) - 0.5) + 1.2 * (noise(d * 0.16, 0 * d, 13) - 0.5)
    edge = back_edge(d) + tongues * step(39, 47, d) * step(88, 80, d)
    above = v - edge

    # Silver with a breath of brown; it is brightest just below the back and on the belly.
    colour = ramp(belly, [0.0, 0.10, 0.25, 0.38, 0.50, 0.65], [(250, 250, 248), (248, 247, 245), (240, 237, 234), (228, 223, 222), (216, 210, 214), (200, 194, 203)])
    colour = mix(colour, (188, 170, 152), 0.42 * step(0.45, 0.8, noise(d * 0.20, s * 0.22, 9)) * step(0.10, 0.30, belly))
    colour = mix(colour, (190, 200, 224), 0.45 * step(0.45, 0.8, noise(d * 0.15 + 7, s * 0.26, 10)) * step(0.05, 0.25, belly))
    # faint upright streaks, where the silver is rubbed thin
    streak = step(0.60, 0.80, noise(d * 1.3, v * 0.16, 15)) * step(-6.0, -1.0, above)
    colour = mix(colour, (150, 138, 142), 0.34 * streak * step(46, 50, d) * step(84, 78, d))
    # the flank goes over into the back within a short dusky seam
    colour = mix(colour, (136, 126, 138), 0.60 * step(-1.5, -0.1, above))
    colour *= (1 + 0.03 * (glitter - 0.5) + 0.05 * (noise(d * 0.6, s * 0.7, 1) - 0.5))[..., None]
    colour = mix(colour, paint_back(d, s, above, top(d) - edge, glitter), step(-0.20, 0.25, above))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(belly, [0.0, 0.10, 0.35, 0.6, 0.85, 1.0], [0.95, 0.99, 1.0, 1.0, 1.03, 0.97])[..., None]
    # shadow behind the gill cover, and the hollow the pectoral fin stands in
    colour *= (1 - 0.34 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 10.5))[..., None]
    root = np.hypot((d - 48.6) / 2.8, (v + 6.7) / 1.0)
    colour = mix(colour, (120, 106, 112), 0.55 * step(1.1, 0.4, root) * (ring > GILL_RING + 1))
    # the stalk of the tail is dark like the fin
    colour = mix(colour, (54, 49, 58), 0.90 * step(82.5, 87.5, d + 1.2 * step(-1.5, 1.0, v)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, v, s, k, ring, t, glitter), colour)


def paint_head(d, v, s, k, ring, t, glitter):
    """The dark crown reaches down to the middle of the eye; cheek and gill cover are silver with a bronze gleam."""
    sides = step(0.95, 0.87, t)     # on the level throat a height says nothing about the place
    edge = back_edge(d) + 0.7 * (noise(d * 0.5, v * 0.3, 11) - 0.5) * step(36, 40, d)
    head = ramp(v, [-8, -5.5, -3.0, -1.0, 1.0], [(250, 249, 247), (246, 244, 241), (236, 231, 227), (220, 213, 211), (200, 192, 197)])
    head = mix(head, (196, 168, 140), 0.45 * step(0.42, 0.78, noise(d * 0.24 + 2, v * 0.30, 4)) * step(34, 38, d) * sides)
    head = mix(head, (188, 200, 222), 0.40 * step(0.48, 0.80, noise(d * 0.22, v * 0.3 + 5, 6)) * step(34, 38, d) * sides)

    # Edge of the preopercle and the folds of the branchiostegal skin below it.
    crease, _ = paintkit.polyline_distance(d, v, [(40.6, 0.2), (41.0, -2.2), (40.5, -4.0), (39.4, -5.1), (38.2, -5.4)])
    head *= (1 - 0.09 * sides * step(1.3, 0.2, crease) * (d < 41.0))[..., None]
    head = mix(head, (158, 146, 145), 0.34 * sides * step(2.6, 0.4, crease / TEXEL))
    seam, _ = paintkit.polyline_distance(d, v, [(39.6, -5.9), (42.0, -5.9), (44.4, -5.0)])
    head = mix(head, (172, 158, 155), 0.32 * sides * step(2.2, 0.4, seam / TEXEL))
    head = mix(head, (142, 128, 136), 0.55 * step(-1.2, 0.0, v - edge))
    head = mix(head, paint_back(d, s, v - edge, top(d) - edge, glitter), step(-0.20, 0.25, v - edge))
    # the bare skin round the eye
    lid = np.hypot(d - EYE["d"], v - EYE["v"]) / (EYE["radius"] / UNIT)
    head = mix(head, (150, 142, 150), 0.60 * step(1.65, 1.25, lid))
    # the free edge of the gill cover: a pale rim behind a soft line
    lit = (k > 1.9) * (k < 10.6)
    head = mix(head, ramp(v - edge, [-0.3, 0.6], [(238, 230, 228), (128, 118, 136)]), 0.65 * (ring > GILL_RING - 0.09) * lit)
    head = mix(head, ramp(v - edge, [-0.3, 0.6], [(140, 126, 130), (40, 36, 44)]), 0.50 * (np.abs(ring - GILL_RING + 0.13) < 0.035) * lit)

    # The cleft of the mouth, dark, with a pale lip above it.
    cleft = lip(np.minimum(d, MOUTH_CORNER))
    mouth = (d > 28.4) * (d < MOUTH_CORNER + 0.35) * (v > cleft - 0.35)
    head = mix(head, (176, 162, 162), 0.70 * mouth * step(0.95, 0.60, v - cleft) * step(28.4, 31, d) * step(36.1, 34.8, d))
    head = mix(head, (40, 34, 40), 0.90 * mouth * (v < cleft + 0.26))
    # the sword's dark skin runs over the front of the head
    head = mix(head, sword_colour(d, v, bot(d) * 0.5 + top(d) * 0.5), step(31.0, 28.0, d) * ((v > cleft + 0.26) | (d < 28.4)))
    head = mix(head, (30, 27, 34), 0.75 * (np.abs(d - 31.4) < 0.24) * (np.abs(v - 0.40) < 0.15))      # nostril
    return head * (1 + 0.03 * (glitter - 0.5))[..., None]


def sword_colour(d, v, middle):
    """Dark brownish violet above, paler and browner below the sharp edge."""
    upper = ramp(d, [0, 6, 20, 30], [(58, 52, 58), (72, 65, 72), (70, 64, 76), (58, 55, 72)])
    lower = ramp(d, [0, 6, 20, 30], [(104, 94, 94), (134, 122, 120), (150, 138, 136), (172, 160, 160)])
    return mix(lower, upper, step(-0.05, 0.05, v - middle))


def paint_sword(attrs):
    x, y, along, k = (attrs[..., i] for i in range(4))
    d = (along + LENGTH / 2) / UNIT
    colour = sword_colour(d, 2.0 - k, 0.0)
    colour = mix(colour, (104, 94, 102), 0.45 * (np.abs(k - 1.75) < 0.22))      # light on the upper side of the edge
    colour = mix(colour, (44, 40, 48), 0.35 * (k < 0.35))
    return colour * (1 + 0.10 * (noise(d * 0.8, k * 1.5, 51) - 0.5))[..., None]


def paint_jaw(attrs):
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    d = (along + LENGTH / 2) / UNIT
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 6.0], [(172, 162, 162), (204, 197, 194), (224, 220, 216), (238, 236, 233), (246, 245, 243)])
    colour = mix(colour, (120, 108, 116), 0.70 * step(30.6, 28.6, d))      # dusky point
    return mix(colour, (48, 40, 46), 0.70 * (k < 1.14) * (d < MOUTH_CORNER + 0.1))


def paint_eye(attrs):
    """Very large: a wide black pupil in a deep blue iris, a thin silver ring and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, high = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(high, [-0.8, 0.0, 0.8], [(66, 82, 116), (42, 54, 84), (24, 30, 50)])
    colour = np.where((radius <= 0.62)[..., None], (8, 9, 15), colour)
    colour = np.where((radius > 0.88)[..., None], ramp(high, [-0.9, 0.0, 0.9], [(196, 192, 192), (150, 146, 152), (84, 80, 92)]), colour)
    colour = np.where((radius > 1.03)[..., None], ramp(high, [-1.2, -0.3, 0.5, 1.0], [(150, 142, 146), (112, 104, 112), (70, 65, 78), (50, 46, 58)]), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.19)) < 0.062)[..., None], (236, 240, 246), colour)


def streaks(m, number, seed):
    """Fine rays of a blade: they run with it from the root to the tip."""
    lane = np.floor(m.along * number)
    return paintkit.cell_random(lane, 0, seed) - 0.5


def cut(m):
    return m.inside & (m.along >= 0) & (m.along <= 1)


def within(part, corner):
    """The texels between the two edges of a blade. Beyond a strongly hollow edge FinMap may take a stray one for a part of it."""
    mask = np.zeros((HEIGHT, WIDTH), bool)
    for (a, b), (d, c) in zip(part.rays, part.rays[1:]):
        quad = part.pixel([a, b, c, d], DENSITY, corner)
        for corners in fan(4):
            hit = triangle(quad[list(corners)], WIDTH, HEIGHT)
            if hit is not None:
                mask[hit[0], hit[1]] = True
    return mask


def paint_dorsal_1(m):
    """Blackish, with a membrane of dark brownish grey in its lower half."""
    colour = ramp(m.along, [0.0, 0.14, 0.5, 0.85, 1.0], [(40, 36, 42), (66, 60, 66), (92, 85, 86), (80, 74, 78), (48, 44, 50)])
    colour = mix(colour, (42, 38, 44), 0.85 * step(0.45, 0.85, m.position))
    colour = mix(colour, (52, 48, 60), 0.70 * step(0.16, 0.02, m.position))
    return colour * (1 + 0.22 * streaks(m, 13, 41))[..., None], cut(m)


def paint_small(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(44, 40, 48), (64, 58, 66), (56, 51, 58)])
    return colour * (1 + 0.10 * streaks(m, 5, 45))[..., None], cut(m)


def paint_anal(m):
    """Silvery at its root, dusky along the edges and at the tip."""
    colour = ramp(m.position, [0.0, 0.30, 0.65, 1.0], [(232, 229, 226), (208, 202, 200), (150, 140, 142), (72, 65, 72)])
    colour = mix(colour, (94, 86, 92), 0.65 * step(0.74, 0.96, m.along) * step(0.1, 0.35, m.position))
    colour = mix(colour, (140, 130, 134), 0.45 * step(0.16, 0.04, m.along))
    return colour * (1 + 0.12 * streaks(m, 9, 46))[..., None], cut(m)


def paint_caudal(m):
    """Blackish brown and stiff, a little lighter in the middle, with fine rays running out into the tips."""
    colour = ramp(m.along, [0.0, 0.15, 0.55, 0.88, 1.0], [(38, 34, 41), (52, 47, 55), (78, 72, 79), (66, 60, 67), (42, 38, 45)])
    colour = mix(colour, (46, 41, 49), 0.70 * step(0.24, 0.04, m.position) + 0.6 * step(0.65, 1.0, m.position))
    return colour * (1 + 0.18 * streaks(m, 13, 43) * step(0.05, 0.2, m.position))[..., None], cut(m)


def paint_pectoral(m):
    """Reddish brown to blackish, pale only at the root behind."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(54, 46, 54), (84, 70, 78), (108, 90, 94), (118, 104, 106)])
    colour = mix(colour, (212, 202, 200), 0.60 * step(0.26, 0.10, m.position) * step(0.35, 0.7, m.along))
    colour = mix(colour, (48, 43, 50), 0.75 * step(0.55, 0.95, m.position))
    return colour * (1 + 0.18 * streaks(m, 9, 44))[..., None], cut(m)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("sword", paint_sword)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain, size in (("mouth", (142, 110, 112), (PATCH, PATCH)), ("gills", (84, 66, 72), (PATCH, PATCH)), ("keel", (50, 46, 56), (74, 7))):
        x, y = LAYOUT[name]
        colour[y:y + size[1], x:x + size[0]], alpha[y:y + size[1], x:x + size[0]] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_small, "anal_2": paint_small, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        fin_alpha &= within(parts[name], LAYOUT[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def turn(rest, target, side):
    """Rotation, in the angles of an animation, that takes a paired fin from its place at rest to another:
    both are pairs of directions, along the fin and across it, for the right side."""
    def basis(pair):
        along, across = pair
        frame = np.stack([along, across, np.cross(along, across)], axis=1)
        return frame if side > 0 else np.diag([-1, 1, 1]) @ frame @ np.diag([1, 1, -1])
    m = basis(target) @ basis(rest).T
    angles = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])
    return np.degrees(angles) * (-1, -1, 1)


def sickles(out, down, back=1.0):
    """The pectoral fins spread stiffly, as they always are: how far they point outwards and downwards, against backwards."""
    return axes([out, -down, back], [0.30, -0.45, -0.60])


PRESSED = axes([0.10, 0.16, 1.0], [0.15, -1, 0])


def animations():
    clips = {}

    # It has no way to hover: it glides slowly on its stiff pectoral fins with gentle beats of the tail.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", -0.2, 0), ("rear", 0.8, 40), ("tail", 3.5, 90), ("caudal_fin", 6.0, 150)], cycles=1)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: turn(PECTORAL, sickles(0.62 + 0.05 * animkit.sine(phase, 1, l), 0.60 + 0.07 * animkit.sine(phase, 1, l + 80)), s))
    idle.rotate("jaw", lambda phase: (1.8 + 1.4 * animkit.sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.18 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, a beat in 1.2 s. The front two thirds stay stiff; the stalk and the crescent do the work.
    swim = animkit.Clip(1.2, 24)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 2.2, 40), ("tail", 8.5, 90), ("caudal_fin", 12.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, sickles(0.42, 0.50), sign))
    clips["swim"] = swim

    # Fleeing: two and a half beats a second, wider, the pectoral fins laid against the belly. The dorsal fin of a grown fish does not fold.
    dart = animkit.Clip(0.4, 14)
    animkit.yaw_wave(dart, [("body", -1.0, 0), ("rear", 4.0, 40), ("tail", 13.0, 90), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", turn(PECTORAL, PRESSED, sign))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which the tail hammers the ground, then a pause
    # with a twitch. The trunk is stiff even here. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.8, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3.5 * phase) * (phase < 4 / 7)
        return beat * (1.0 if beat > 0 else 0.4) + 0.12 * np.sin(2 * np.pi * 7 * phase) * (phase >= 4 / 7)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 5.95 * UNIT - AXIS + 0.9 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -10), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", turn(PECTORAL, PRESSED, -1))
    flop.rotate("pectoral_right", lambda phase: turn(PECTORAL, sickles(0.25 + 0.2 * max(0.0, curl(phase)), 0.35), 1))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
