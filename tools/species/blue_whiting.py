"""Blue whiting (Micromesistius poutassou): model, texture and animations.

    python tools/species/blue_whiting.py            writes the three asset files
    python tools/species/blue_whiting.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the tip of the
lower jaw to the tip of the tail. The fish is described in percent of its total length and scaled when
it is written: lengths are `d`, behind the tip of the jaw; heights are `h`, above the line from there to
the middle of the tail stalk, which runs at AXIS. Proportions are measured from three photographs taken
exactly from the side, the height of the fins from two of living fish with their fins spread: head 20 %,
greatest depth 17 %, tail stalk 5 %, eye 5.3 %. The width, 12 %, is judged from pictures taken at an angle.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blue_whiting"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.0
UNIT = LENGTH / 100     # of the model, in one percent of the length
DENSITY = 5.0           # texels per percent: a texel is half a millimetre of fish
EYE_DENSITY = 8.0
AXIS = 14.5             # brings the tip of the first anal fin to y = 0, the belly to y = 0.26 units


def z(d):
    return d - 50.0


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. The back is gently arched, the belly
# almost straight, and the body stays full for half its length before it tapers.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.45, -0.75, 0.48),
    (1.0, 1.35, -1.60, 1.30),
    (3.2, 3.20, -2.85, 2.60),
    (6.0, 4.70, -4.05, 3.65),
    (9.0, 5.80, -5.05, 4.40),
    (12.0, 6.65, -5.85, 4.90),
    (16.0, 7.55, -6.65, 5.35),
    (20.0, 8.25, -7.20, 5.70),
    (27.0, 9.05, -7.80, 6.00),
    (35.0, 9.30, -8.00, 5.90),
    (44.5, 8.90, -7.75, 5.45),
    (55.0, 7.65, -6.75, 4.50),
    (65.8, 5.75, -5.45, 3.25),
    (76.0, 3.60, -3.80, 2.00),
    (83.0, 2.55, -2.75, 1.30),
    (86.0, 2.40, -2.55, 1.08),
    (91.0, 2.50, -2.60, 0.80),
])
MOUTH_CORNER = 6.0
JOINTS = (44.5, 65.8, 86.0)     # body | rear | tail | caudal fin: the first two lie in the gaps between the dorsal fins
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round, seven facets a side.
BODY_SHAPE = [(0.47, 0.045), (0.84, 0.185), (1.00, 0.430), (0.94, 0.665), (0.70, 0.865), (0.37, 0.970)]
TAIL_SHAPE = [(0.50, 0.055), (0.86, 0.205), (1.00, 0.450), (0.95, 0.670), (0.73, 0.855), (0.40, 0.960)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there; in front it is the lip
STEP = (0.0, 0.0, 0.34, 0.50, 0.50, 0.42, 0.24, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slants up to the tip of the protruding lower jaw."""
    return np.interp(d, [0.0, 1.0, 3.2, MOUTH_CORNER], [0.20, -0.20, -1.25, -2.65])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep, as the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head from the lip down, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, AXIS + mouth(d), AXIS + bot(d)
    return [(w, m, z(d)), (0.93 * w, b + 0.60 * (m - b), z(d)), (0.74 * w, b + 0.27 * (m - b), z(d)), (0.40 * w, b + 0.05 * (m - b), z(d)), (0, b, z(d))]


def snout(d, roof, brow, wide):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    m = mouth(d)
    return np.array([(0, AXIS + top(d), z(d)), (roof[0], AXIS + roof[1], z(d)), (brow[0], AXIS + brow[1], z(d)),
                     *[(share * wide, AXIS + m, z(d)) for share in (1.0, 0.75, 0.50, 0.25, 0.0)]])


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.100), (1.0, 0.5), (0.9, 0.7), (0.8, 0.8), (0.4, 0.9)])
    corner[3:] = chin_points(MOUTH_CORNER)
    gill = section([18.4, 18.7, 19.6, 20.6, 20.2, 18.6, 16.4, 15.0], [(0.47, 0.045), (0.85, 0.185), (1.00, 0.450), (0.95, 0.680), (0.72, 0.870), (0.39, 0.970)])
    step_in = np.array(STEP)
    shoulder = gill - np.stack([step_in, np.zeros(POINTS), np.where(step_in > 0, -0.15, 0.0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.90
    end[:, 2] += (1.4, 2.4, 3.6, 4.4, 4.2, 3.2, 2.2, 1.4)
    return [
        snout(1.0, (0.44, 1.24), (0.78, 0.84), 1.00),
        snout(3.2, (1.12, 3.04), (2.10, 2.20), 2.60),
        corner,
        section([12.0, 12.0, 12.0, 12.0, 11.9, 11.4, 10.8, 10.4], [(0.45, 0.025), (0.83, 0.130), (1.00, 0.540), (0.95, 0.735), (0.74, 0.885), (0.40, 0.972)]),
        section([15.0, 15.2, 15.6, 16.0, 15.6, 14.4, 13.0, 12.2], [(0.46, 0.035), (0.85, 0.160), (1.01, 0.500), (0.96, 0.710), (0.74, 0.878), (0.40, 0.972)]),
        gill,
        shoulder,
        section([27, 27, 27.1, 27.3, 27.2, 26.8, 26.2, 25.6], BODY_SHAPE),
        section(35, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(55, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
SLEEVE = [0, 2, 3, 5, 7]    # the points of a ring that the sleeve inside the thin joint of the tail fin uses
EYE = dict(d=8.15, h=1.35, radius=2.65)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
PATCH = 6       # side of the plain patches for the palate and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its outline closely. The front rays of a triangular fin lie almost along
    its edge; an edge pushed out along them, as `Fin` does it, would run into long empty spikes."""

    def __init__(self, rays, columns, pad=0.5, embed=1.5):
        super().__init__(rays, columns, pad, embed)
        tip = self.rays[:, 1]
        way = np.gradient(tip, axis=0)
        normal = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True)
        centre = len(tip) // 2
        if np.dot(normal[centre], tip[centre] - self.rays[centre, 0]) < 0:
            normal = -normal
        outer = tip + pad * normal
        outer[0] -= pad * self._unit(tip[1] - tip[0])
        outer[-1] += pad * self._unit(tip[-1] - tip[-2])
        for _ in range(20):
            for a, b in zip(self.columns, self.columns[1:]):
                away = np.array([-(outer[b] - outer[a])[1], (outer[b] - outer[a])[0]])
                away *= np.sign(np.dot(away, normal[a] + normal[b])) / np.linalg.norm(away)
                over = max(0.0, max(np.dot(tip[i] - outer[a], away) for i in range(a, b + 1)) + 0.5 * pad)
                outer[a] += over * normal[a]
                outer[b] += over * normal[b]
        self.outer = outer
        every = np.concatenate([self.inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def midline_fin(first, last, edge, contour, columns, count, embed):
    """A fin on the back or belly. The `contour` runs round it from the front, as (d, height above the edge
    of the body)."""
    sign = 1 if edge is top else -1
    outline = [(d, float(edge(d)) + sign * high) for d, high in contour]
    rays = [((b, float(edge(b))), tuple(t)) for b, t in zip(np.linspace(first, last, count), along_contour(outline, count))]
    return Sheet(rays, columns, embed=embed)


DORSALS = ((33.5, 41.5), (47.5, 55.5), (68.0, 81.0))
ANALS = ((32.5, 64.5), (67.0, 81.0))
THREAD = 6.6    # length of the pelvic fin's longest ray


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: forked, the lobes a little rounded.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.10, 0.30, 0.50, 0.70, 0.90, 1.0], [95.8, 96.0, 97.0, 98.3, 99.5, 100.0, 99.3])
    height = np.interp(share, [0, 0.10, 0.30, 0.50, 0.70, 0.90, 1.0], [0.0, 0.80, 2.60, 4.55, 6.50, 8.15, 8.60])
    caudal = [((87.6, 2.15 * s), (r, np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(7.0, 1.45), (10.2, 1.55), (12.2, 1.25), (12.7, 0.45), (12.2, -0.55), (10.8, -1.55), (8.6, -2.25), (6.4, -2.35), (4.4, -1.95)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.10, -1.10, 13), pectoral_tips)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.60, -0.60, 6), [(4.4, 0.85), (THREAD, 0.35), (4.2, 0.05), (3.6, -0.40), (3.0, -0.75), (2.3, -0.95)])]
    return {
        # the first two short and high, set far apart
        "dorsal_1": midline_fin(*DORSALS[0], top, [(34.8, 2.2), (36.8, 5.2), (38.6, 7.8), (39.4, 8.5), (40.0, 8.2), (41.0, 5.6), (41.9, 3.0), (42.5, 0.9)], [0, 6, 8, 12], 13, 1.6),
        "dorsal_2": midline_fin(*DORSALS[1], top, [(48.8, 1.9), (50.8, 4.5), (52.6, 6.8), (53.5, 7.6), (54.2, 7.2), (55.2, 5.0), (56.1, 2.6), (56.7, 0.8)], [0, 6, 8, 12], 13, 1.6),
        "dorsal_3": midline_fin(*DORSALS[2], top, [(69.8, 1.6), (72.0, 3.4), (73.8, 4.8), (74.8, 5.2), (75.8, 4.8), (78.8, 2.7), (81.6, 1.2), (82.4, 0.4)], [0, 7, 10, 18], 19, 1.3),
        # a third of the fish long, highest in front
        "anal_1": midline_fin(*ANALS[0], bot, [(34.0, 2.0), (36.4, 4.5), (38.6, 6.2), (39.9, 6.6), (42.0, 6.1), (48.0, 4.9), (54.0, 4.1), (60.0, 3.1), (64.0, 2.0), (65.4, 0.7)], [0, 5, 9, 28, 32], 33, 1.6),
        "anal_2": midline_fin(*ANALS[1], bot, [(68.7, 1.6), (70.8, 3.6), (72.6, 5.0), (73.8, 5.4), (75.6, 4.6), (79.0, 2.7), (81.6, 1.2), (82.4, 0.4)], [0, 7, 10, 18], 19, 1.3),
        "caudal": Sheet(caudal, [0, 2, 10, 18, 20], embed=1.8),
        "pectoral": Sheet(pectoral, [0, 3, 6, 12], embed=1.1),
        "pelvic": Fin(pelvic, [0, 2, 5], pad=0.4, embed=1.0),
    }


def halves(quad, cut):
    """The parts of a quad of a fin, points (p, q), in front of and behind the line p = `cut`, as faces of 3 or 4 corners."""
    def clip(sign):
        kept = []
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            da, db = sign * (cut - a[0]), sign * (cut - b[0])
            if da >= 0:
                kept.append(a)
            if da * db < 0:
                kept.append(a + (b - a) * da / (da - db))
        return kept

    def pieces(corners):
        if len(corners) < 3:
            return []
        return [corners] if len(corners) <= 4 else [corners[:4], [corners[0], *corners[3:]]]
    return pieces(clip(1)), pieces(clip(-1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.25, AXIS + 0.35, z(21.8)])
PECTORAL_ALONG = unit([0.38, -0.12, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.0, AXIS - 6.75, z(20.0)])   # on the throat, in front of the pectorals
PELVIC_ALONG = unit([0.24, -0.52, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))
MIDLINE_FINS = {"dorsal_1": ("dorsal_fin_1", "body", top, DORSALS[0][0]), "dorsal_2": ("dorsal_fin_2", "rear", top, DORSALS[1][0]),
                "dorsal_3": ("dorsal_fin_3", "tail", top, DORSALS[2][0]), "anal_1": ("anal_fin", "rear", bot, JOINTS[0]), "anal_2": ("anal_fin_2", "tail", bot, ANALS[1][0])}


def pack(sizes, width, gap=4):
    """Places boxes one after the other, the largest first, each as high up as it fits. Returns the top left corners."""
    corners, floor = {}, np.full(width, 2)
    for name, (w, h) in sorted(sizes.items(), key=lambda item: (-item[1][0] * item[1][1], item[0])):
        w, h = int(w), int(h)
        y, x = min((int(floor[x:x + w + gap].max()), x) for x in range(2, width - w - 1))
        corners[name] = (x, y)
        floor[x:x + w + gap] = y + h + gap
    return corners


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(32)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 2.6, z(6.6)))
    for bone, parent, edge, d in MIDLINE_FINS.values():
        model.bone(bone, parent, (0, AXIS + float(edge(d)), z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    # The lower jaw is a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.0):
        lip, *below = chin_points(d, scale)
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.05, z(d)), *below]
    parts = fins()
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(3.2, 0.99, 0.5), jaw_ring(MOUTH_CORNER + 0.45, 1.05, 0.8) - np.array([(0, 0, 0)] * 2 + [(0, 0.12, 0)] * 4)], DENSITY, anchor=1)
    eye_size = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
    size = lambda skin_: tuple(np.ceil(skin_.bounds()[1] - skin_.bounds()[0]).astype(int) + 2)
    layout = pack({"skin": size(loft), "jaw": size(chin), "floor": (int(MOUTH_CORNER * DENSITY) + 6, int(3.6 * DENSITY) + 4), "eye": (eye_size, eye_size),
                   "mouth": (PATCH, PATCH), "gills": (PATCH, PATCH), **{name: tuple(fin.size(DENSITY)) for name, fin in parts.items()}}, WIDTH)
    corner = np.array(layout["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = layout[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= WIDEST:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, 2)] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        kept = SLEEVE if index == FIRST_CAUDAL else list(range(POINTS))
        ring = loft.rings[index][kept]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 1.2 + 0.45 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.78, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=kept.index(WIDEST))
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    chin_corner = np.array(layout["jaw"]) - chin.bounds()[0] + (1, 1)
    for _, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            x, y = layout["floor"]
            jaw.add(points, [(x + 1 + (p[2] - z(0)) * DENSITY, y + 1 + abs(p[0]) * DENSITY) for p in points], outward=(0, 1, 0), island="floor",
                    attrs=[(abs(p[0]), p[1] - AXIS, p[2] - z(0)) for p in points], mirrored=side < 0)
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS - 1.0, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 3, 5)], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (1.5, 0.5 if j < 2 else 0) for j in (0, 1, 3, 5)],
                outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, AXIS + EYE["h"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(layout["eye"]) + eye_size / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.10) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.55) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in [(name, entry[0]) for name, entry in MIDLINE_FINS.items() if name != "anal_1"] + [("caudal", "caudal_fin")]:
        parts[name].add_to(model.mesh(bone), corner=layout[name], island=name, **midline)
    # The long anal fin starts far in front of the joint. It is cut there along the axis about which the joint
    # turns, so its two parts stay together however far the fish bends.
    fin = parts["anal_1"]
    for quad in fin.quads():
        for mesh, pieces in zip((body, model.mesh("anal_fin")), halves(np.asarray(quad), JOINTS[0])):
            for piece in pieces:
                mesh.add([(0, AXIS + q, z(p)) for p, q in piece], [fin.pixel(pq, DENSITY, layout["anal_1"]) for pq in piece], outward=(-1, 0, 0),
                         island="anal_1", attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, layout[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.30)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "anal_1"), without=("jaw",), tolerance=0.006)
    # From afar the jaw borrows the skin behind the mouth, all of it up to the silver of the cheek: only the dusky start of it is wanted.
    start = (loft.flat[MOUTH_RING][-1] + corner)[0]
    for face in model.far["body"].faces:
        if face.island == "skin" and max(p[2] for p in face.points) < z(MOUTH_CORNER) + 0.01:
            face.uvs = [(start + 0.15 * (u - start) if u > start else u, v) for u, v in face.uvs]
    to_units(model)
    return model, parts, layout


def to_units(model):
    """From percent of the length to the units of the game. What painters are told stays in percent."""
    faces = [face for bone in model.bones.values() for face in bone.mesh.faces] + [face for mesh in model.far.values() for face in mesh.faces]
    for face in {id(face): face for face in faces}.values():
        face.points = [tuple(c * UNIT for c in p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the edge of the dark back, at 0, down to the middle of the belly. The game gives a flank half its
# light at best, so the silver is painted bright, with the blue and violet it has in a living fish.
FLANK = ([0.00, 0.06, 0.15, 0.27, 0.42, 0.58, 0.74, 0.88, 1.00],
         [(136, 156, 200), (204, 220, 242), (240, 246, 252), (206, 212, 242), (190, 198, 238), (208, 217, 246), (234, 241, 255), (246, 250, 255), (250, 252, 255)])
BACK = ([0.00, 0.45, 0.80, 1.00], [(38, 50, 78), (46, 62, 98), (62, 82, 126), (92, 114, 162)])
VIOLET = (78, 74, 130)
POINT = (48, 54, 92)
TAIL_ROOT = (128, 128, 160)


def edge_share(d):
    """How far down the side the dark of the back reaches, as a share of the depth."""
    return np.interp(d, [16, 22, 30, 46, 60, 72, 82, 86], [0.29, 0.26, 0.225, 0.205, 0.215, 0.24, 0.29, 0.32])


def line_share(d):
    """The lateral line, as a share of the depth: high over the gill cover, then a long even slope to the middle of the stalk."""
    return np.interp(d, [19, 25, 36, 46, 56, 66, 76, 87], [0.265, 0.270, 0.285, 0.325, 0.38, 0.45, 0.51, 0.52])


def pepper(colour, xs, ys, strength, chance=0.86, seed=71):
    """The fine dark points of the skin: single texels, never two side by side."""
    value = paintkit.cell_random(xs, ys, seed)
    loner = (value > chance) & (value >= paintkit.cell_random(xs - 1, ys, seed)) & (value >= paintkit.cell_random(xs, ys - 1, seed))
    return mix(colour, POINT, 0.72 * strength * loner)


def facet_light(k):
    """Evens the steps between the facets, which would run along the whole fish as straight lines, and lifts
    those that look down, because the game leaves them in the dark."""
    return np.interp(k, [0.0, 0.9, 1.05, 1.95, 2.05, 2.94, 3.06, 4.0, 5.0, 6.0, 7.0], [0.92, 0.95, 0.97, 0.93, 1.06, 0.97, 1.09, 1.08, 1.10, 1.06, 1.03])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50.0, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    depth = top(d) - bot(d)
    share = (top(d) - h) / depth
    # The dark of the back ends in a soft, slightly uneven edge.
    edge = edge_share(d) + 0.045 * (noise(d / 0.8, h * 0.10, 1) - 0.5) * step(86, 78, d) + 0.04 * (noise(d / 5.0, h / 6.0, 2) - 0.5)
    down = np.clip((share - edge) / (1 - edge), 0, 1)
    flank = ramp(np.clip(down + 0.10 * (noise(d / 4.5, h / 1.7, 9) - 0.5) * step(0.05, 0.2, down) * step(0.95, 0.7, down), 0, 1), *FLANK)
    side = step(0.03, 0.12, down) * step(0.80, 0.60, down)
    # muscle segments: faint narrow chevrons pointing forward at mid height
    fold = np.abs(share - 0.45) * 7.0
    wave = np.sin(2 * np.pi * (d - fold + 0.6 * noise(d / 3.0, h / 3.0, 3)) / 1.9)
    flank = mix(flank, (250, 252, 255), 0.34 * side * step(0.25, 0.95, wave))
    flank = mix(flank, (158, 168, 218), 0.24 * side * step(-0.35, -1.0, wave))
    # the sheen of the silver: violet, rose, and green over the shoulder
    cloud = noise(d / 5.5, h / 2.4, 4)
    flank = mix(flank, (196, 176, 236), 0.36 * side * step(0.55, 0.85, cloud))
    flank = mix(flank, (240, 212, 228), 0.32 * step(0.40, 0.55, down) * step(0.85, 0.66, down) * step(0.42, 0.74, noise(d / 6.0, h / 2.2, 5)))
    flank = mix(flank, (160, 220, 222), 0.26 * step(36, 22, d) * step(0.0, 0.05, down) * step(0.20, 0.10, down))

    into = np.clip(share / np.maximum(edge, 0.02), 0, 1)
    dark = ramp(into, *BACK)
    dark = mix(dark, VIOLET, 0.34 * step(0.38, 0.72, noise(d / 5.5, t * 9, 6)) * step(0.05, 0.40, into) * step(1.0, 0.75, into))
    dark *= (1 + 0.16 * (noise(d / 1.6, t * 16, 7) - 0.5))[..., None]
    colour = mix(flank, dark, step(0.030, -0.030, share - edge))
    colour = pepper(colour, xs, ys, 0.30 * np.interp(down, [0.0, 0.05, 0.3, 0.55, 0.7], [0.5, 0.9, 0.8, 0.45, 0.0]))
    colour *= facet_light(k)[..., None]

    # The lateral line: thin, dark and unbroken.
    off = np.abs(share - line_share(d)) * depth
    here = step(20.5, 22.5, d) * step(88, 85, d)
    colour = mix(colour, (72, 78, 124), 0.62 * here * (off < 0.13))

    # Where fins stand on the body.
    for first, last in DORSALS:
        colour *= (1 - 0.20 * (t < 0.018) * (d > first) * (d < last))[..., None]
    for first, last in ANALS:
        colour = mix(colour, (206, 210, 230), 0.45 * step(0.06, 0.01, 1 - t) * step(first, first + 2, d) * step(last, last - 2, d))
    # a small dark blotch at the root of the pectoral fin
    colour = mix(colour, (38, 40, 62), 0.88 * step(1.05, 0.70, np.hypot((d - 21.9) / 1.15, (h - 0.75) / 1.45)))
    # shade under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.32 * step(0.13, 0.0, behind) * step(1.2, 2.0, k) * step(6.6, 5.8, k))[..., None]
    # the scales run out on the tail in a rounded, dusky edge
    colour = mix(colour, TAIL_ROOT, 0.80 * step(84.0, 89.5, d + 0.8 * (noise(d, h, 8) - 0.5)))
    head = paint_head(h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# Heights and lengths of the hind edge of the cheek.
PREOPERCLE_EDGE = [(13.6, 2.6), (14.6, 0.8), (14.8, -1.2), (14.2, -3.4), (12.6, -4.8), (10.8, -5.4)]


def jaw_colour(k):
    """The lower jaw from the lip (1) to the middle of the chin (5)."""
    return ramp(k, [1.0, 1.35, 1.9, 2.8, 3.8, 5.0], [(116, 120, 150), (150, 155, 184), (196, 201, 222), (226, 230, 241), (244, 246, 250), (250, 251, 253)])


def paint_head(h, d, k, ring, t, xs, ys):
    """Dark blue crown and snout, smooth silver on cheek and gill cover, white throat, dusky lips."""
    bd, bh = np.floor(d * DENSITY / 2) * 2 / DENSITY, np.floor(h * DENSITY / 2) * 2 / DENSITY
    share = (top(d) - h) / (top(d) - bot(d))
    down = share + 0.05 * (noise(bd / 1.5, bh / 1.5, 11) - 0.5)
    head = ramp(down, [0.00, 0.16, 0.25, 0.34, 0.46, 0.62, 0.78, 0.90, 1.00],
                [(37, 46, 78), (45, 56, 94), (70, 86, 130), (148, 162, 198), (214, 221, 238), (232, 236, 246), (242, 244, 250), (251, 252, 254), (255, 255, 255)])
    head = mix(head, VIOLET, 0.26 * step(0.45, 0.75, noise(bd / 3.0, bh / 2.0, 12)) * step(0.34, 0.22, down))
    side = step(0.32, 0.44, down) * step(0.84, 0.70, down)
    head = mix(head, (255, 255, 255), 0.50 * side * step(0.50, 0.80, noise(bd / 1.6, bh / 1.6, 13)))
    head = mix(head, (188, 184, 228), 0.40 * side * step(0.46, 0.20, noise(bd / 1.6, bh / 1.6, 13)))
    head = mix(head, (130, 190, 206), 0.22 * step(0.24, 0.32, down) * step(0.44, 0.36, down) * step(10, 13, d))
    # snout and the skin in front of the eye are dusky right down to the mouth
    head = mix(head, (66, 78, 116), 0.74 * step(7.4, 4.0, d + 0.25 * h) * step(-0.2, 0.5, h - mouth(d)))
    head *= (1 + 0.07 * (noise(bd / 0.9, bh / 0.9, 14) - 0.5))[..., None]
    head = pepper(head, xs, ys, 0.22 * step(0.75, 0.5, share), 0.86, 72)
    head *= facet_light(k)[..., None]

    # relief: the cheek falls to the preopercle, a pale rim and a crease behind it; then the edge of the gill cover
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [-5.4, -4.8, -3.4, -1.2, 0.8, 2.6], [10.8, 12.6, 14.2, 14.8, 14.6, 13.6])
    cover, low = d > edge_d, (h < 2.6) * (d > 10)
    head = mix(head, (255, 255, 255), 0.40 * low * ~cover * step(0.60, 0.20, edge) * step(0.90, 0.75, share))
    head *= (1 - 0.24 * low * cover * step(0.75, 0.10, edge))[..., None]
    rim = GILL_RING - ring
    head *= (1 - 0.18 * step(0.32, 0.16, rim) * step(1.4, 2.0, k) * step(6.6, 5.8, k))[..., None]
    head = mix(head, (250, 252, 255), 0.50 * step(0.12, 0.05, rim) * step(1.6, 2.2, k) * step(6.6, 5.8, k))
    # Dusky upper lip, the cleft of the mouth, and the hind end of the jaw behind its corner.
    cleft = mouth(d)
    head = mix(head, (130, 136, 168), 0.65 * (d < MOUTH_CORNER + 0.6) * (h < cleft + 0.70) * (h > cleft - 0.02))
    head *= (1 - 0.25 * (d < MOUTH_CORNER + 0.6) * (np.abs(h - cleft - 0.80) < 0.12))[..., None]
    head = mix(head, (30, 30, 48), 0.80 * (d < MOUTH_CORNER + 0.5) * (np.abs(h - cleft) < 0.17) * (k < 3.05))

    # the dusky skin of the jaw fades out on the throat
    head = mix(head, jaw_colour(k - 2), step(11.0, 6.4, d) * step(2.95, 3.15, k))

    # The eye sits in a dark ring. Two nostrils in front of it.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (52, 62, 98), 0.62 * step(1.34, 1.12, socket))
    for at_d, at_h in ((4.15, 2.05), (4.75, 2.30)):
        head = mix(head, (18, 20, 34), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.17))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, silver below."""
    d, k = attrs[..., 2] + 50.0, attrs[..., 3]
    colour = jaw_colour(k)
    colour = mix(colour, (74, 82, 118), 0.75 * step(3.0, 0.4, d) * step(5.0, 2.2, k))
    colour *= (1 + 0.07 * (noise(d / 0.8, k * 4, 15) - 0.5))[..., None]
    return mix(colour, (52, 54, 80), 0.6 * (k < 1.12))


def paint_floor(attrs):
    """The lip of the protruding tip, then the floor of the mouth, which is black in this species."""
    x, d = attrs[..., 0], attrs[..., 2]
    colour = ramp(d, [1.4, 3.2, 6.4], [(58, 58, 80), (46, 42, 56), (28, 26, 36)])
    lip = np.interp(d, [0.0, 1.0, 3.2, 6.4], [0.48, 1.20, 2.55, 3.80]) - x
    return mix(colour, (66, 72, 102), np.maximum(step(1.5, 0.9, d), lip < 0.55))


def paint_eye(attrs):
    """Silver iris with a breath of blue, dusky above, round a large pupil; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(250, 252, 254), (236, 242, 248), (188, 204, 226), (112, 130, 170)])
    colour = mix(colour, (134, 150, 188), 0.45 * step(0.74, 0.90, radius))
    colour = np.where((radius < 0.60)[..., None], (246, 246, 236), colour)
    colour = np.where((radius < 0.50)[..., None], (10, 12, 22), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 48, 78), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.080)[..., None], (246, 250, 254), colour)
    return colour, radius <= 1.04


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.13):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.85)
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def pale_edge(m, colour, width=0.055, first=0.30):
    """The thin pale edge behind the leading rays."""
    return mix(colour, (206, 214, 234), 0.75 * step(1 - width - 0.02, 1 - width, m.along) * step(first, first + 0.10, m.position))


def paint_dorsal(m, p, q, seed):
    """Clear blue grey with fine dusky rays, darker towards the tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 0.88, 1.0], [(84, 96, 138), (138, 150, 184), (164, 176, 202), (128, 140, 172), (104, 114, 150)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 103, 140), 0.40, branch=2)
    colour = mix(colour, (58, 66, 104), 0.55 * step(0.07, 0.02, m.position))   # the leading edge
    return pale_edge(m, colour), rounded(m)


def paint_anal(m, p, q, seed):
    """Whitish with a blue sheen, a white edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.70, 1.0], [(240, 243, 250), (218, 225, 243), (188, 199, 230), (202, 211, 234)])
    colour *= (1 + 0.06 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (144, 156, 196), 0.42)
    return mix(colour, (246, 249, 254), 0.7 * step(0.90, 0.93, m.along)), rounded(m)


def paint_caudal(m, p, q):
    """Blue grey, dusky towards the edges of the lobes."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.10, 0.35, 0.65, 0.90, 1.0], [TAIL_ROOT, (158, 166, 196), (148, 157, 190), (94, 103, 140), (74, 82, 116)])
    colour = mix(colour, (68, 77, 114), 0.50 * step(0.20, 0.04, middle))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    return rays_of(m, colour, (76, 85, 122), 0.36, branch=2), rounded(m, 0.02)


def paint_pectoral(m, p, q):
    """Dusky, blackish at the root and along the upper edge."""
    colour = ramp(m.along, [0.0, 0.15, 0.50, 0.85, 1.0], [(46, 50, 74), (86, 94, 126), (138, 148, 180), (124, 133, 166), (98, 106, 140)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (58, 64, 94), 0.50, branch=0.6)
    return mix(colour, (46, 50, 76), 0.60 * step(0.08, 0.03, m.position)), rounded(m)


def paint_pelvic(m, p, q):
    """White, one ray drawn out."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(252, 253, 255), (240, 243, 250), (232, 237, 247)])
    thread = paintkit.segment_distance(p, q, np.array([0.0, 0.36]), np.array([THREAD, 0.35]))[0] < 0.20
    return rays_of(m, colour, (166, 174, 202), 0.40, branch=2), (rounded(m) & (p < 4.4 - 0.8 * np.abs(q - 0.4))) | (thread & (p < THREAD))


FIN_PAINTERS = {"dorsal_1": lambda *m: paint_dorsal(*m, 41), "dorsal_2": lambda *m: paint_dorsal(*m, 42), "dorsal_3": lambda *m: paint_dorsal(*m, 43),
                "anal_1": lambda *m: paint_anal(*m, 51), "anal_2": lambda *m: paint_anal(*m, 52), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts, layout):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("floor", paint_floor)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (34, 30, 42)), ("gills", (84, 62, 74))):
        px, py = layout[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(2.6, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.3, 50), ("tail", 2.4, 110), ("caudal_fin", 4.4, 170)])
    for bone, lag in (("dorsal_fin_1", 0), ("dorsal_fin_2", 60), ("dorsal_fin_3", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 2, l), 3.0 * animkit.sine(phase, 2, l + 60)))
    # The first anal fin only turns with the joint it is cut at, or it would come apart.
    idle.rotate("anal_fin", lambda phase: (0, 1.0 * animkit.sine(phase, 2, 60), 0))
    idle.rotate("anal_fin_2", lambda phase: (0, 1.4 * animkit.sine(phase, 2, 120), -3.0 * animkit.sine(phase, 2, 180)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-16 + 16 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The front third stays stiff, the wave grows behind it.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 40), ("tail", 9.5, 100), ("caudal_fin", 12.0, 165)])
    for bone, lag, sign in (("dorsal_fin_2", 110, 1), ("dorsal_fin_3", 160, 1), ("anal_fin_2", 160, -1)):
        swim.rotate(bone, lambda phase, l=lag, s=sign: (0, 1.5 * animkit.sine(phase, 1, l), s * 3.0 * animkit.sine(phase, 1, l + 60)))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 110), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (8 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 40), ("tail", 16.0, 100), ("caudal_fin", 18.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.35, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.45, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 17, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS * UNIT + 0.25 + 0.04 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 5 * max(0.0, curl(phase))), 0))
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
    fish, fin_parts, places = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json())
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        print(places)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts, places))
