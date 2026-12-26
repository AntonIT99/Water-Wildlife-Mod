"""Mexican blind brotula (Typhliasina pearsei) of the flooded caves of Yucatan: model, texture and animations.

    python tools/species/mexican_blind_brotula.py            writes the three asset files
    python tools/species/mexican_blind_brotula.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the tip of the
tail fin. Everything below is written in percent of that length and scaled at the very end: `d` is the distance
behind the snout, `h` the height above it. Proportions are measured on photographs of living fish: gill cover up to
25 % of the length, greatest depth 21 %, dorsal fin from 31 % and anal fin from 47 % almost to the small tail fin.

It has no eyes and no pigment. Its colour is that of flesh and blood behind clear skin. The long fins have to bend
with the fish: every bone carries its own piece of them, cut exactly at the joints. All pieces of one fin are folded
about the same height, so that they stay together.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "mexican_blind_brotula"
WIDTH, HEIGHT = 384, 160
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is 0.3 mm of fish
SNOUT = 24.8            # height of the snout, which puts the belly at y = 0.2
MIDDLE = SNOUT - 0.3    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# ---------------------------------------------------------------------------------------------
# Shape.

# The trunk behind the gill cover, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (17.5, 9.8, -10.3, 8.10),
    (25.0, 10.2, -10.5, 8.10),
    (32.0, 10.2, -10.8, 7.90),
    (43.0, 9.6, -10.9, 6.90),
    (55.0, 8.2, -9.2, 5.40),
    (67.0, 6.4, -6.9, 3.70),
    (79.0, 4.3, -4.4, 2.10),
    (91.0, 2.7, -2.7, 0.95),
    (100.0, 2.7, -2.7, 0.95),
])
JOINTS = (43.0, 67.0, 91.0)     # body | rear | tail | caudal fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Six facets a side in front, four on the thin tail.
BODY_SHAPE = np.array([(0.42, 0.035), (0.80, 0.200), (1.00, 0.500), (0.87, 0.790), (0.50, 0.960)])
TAIL_SHAPE = np.array([(0.72, 0.130), (0.72, 0.130), (1.00, 0.500), (0.72, 0.870), (0.72, 0.870)])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and h of every point. Ring 0 is no cross-section but the profile of the blunt
# snout on the plane of symmetry; from there the snout sweeps round to the corners of the wide, overhung mouth.
HEAD = [
    [(1.10, 0, 1.90), (0.45, 0, 1.10), (0.10, 0, 0.30), (0.00, 0, -0.80), (0.70, 0, -2.60), (2.80, 0, -2.10), (4.20, 0, -2.10)],
    [(3.40, 0, 3.90), (3.20, 2.40, 3.25), (2.80, 4.00, 1.30), (2.70, 4.55, -1.10), (3.20, 4.30, -3.80), (4.20, 2.20, -3.00), (5.00, 0, -3.00)],
    [(6.60, 0, 6.00), (6.50, 3.05, 5.25), (6.40, 5.35, 2.65), (6.50, 6.05, -1.10), (7.00, 5.60, -5.20), (7.60, 3.00, -4.10), (8.00, 0, -4.10)],
    # the corner of the mouth: the last points are the throat
    [(10.4, 0, 7.75), (10.4, 3.45, 6.95), (10.6, 6.25, 3.90), (10.9, 7.15, -1.10), (11.2, 6.45, -6.80), (11.4, 3.80, -8.70), (11.4, 0, -9.10)],
    # the cheek, then the edge of the gill cover, which runs forward below
    [(17.0, 0, 9.60), (17.0, 3.75, 8.80), (17.3, 7.00, 5.30), (17.6, 8.15, -0.90), (16.8, 7.35, -6.60), (15.6, 4.35, -9.45), (14.6, 0, -10.0)],
    [(24.0, 0, 10.2), (24.5, 3.75, 9.45), (25.7, 7.10, 5.90), (25.0, 8.50, -0.50), (22.5, 7.65, -6.40), (19.4, 4.50, -9.70), (17.5, 0, -10.3)],
]
STEP = np.array((0.0, 0.0, 0.55, 0.95, 0.85, 0.40, 0.0))    # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, SNOUT + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.15 * (STEP > 0)], axis=1)
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)    # the flesh ends in a rounded edge on the fin, which turns inside it
    end[:, 1] = SNOUT + (end[:, 1] - SNOUT) * 0.92
    end[:, 2] += (0.6, 1.4, 1.4, 2.4, 1.4, 1.4, 0.6)
    return [
        *head,
        shoulder,
        section([32.5, 32.5, 32.8, 32.8, 32.2, 31.5, 31.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(55.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(79.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL = 3, 5, 8, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (2, 112), "anal": (196, 112), "pectoral": (292, 2), "caudal": (336, 50), "jaw": (292, 50),
          "mouth": (372, 2), "gills": (372, 12), "thread": (340, 100)}
PATCH = 6               # side of the plain patches for the inside of the mouth and the gill slit
THREAD_STRIP = (36, 4)  # its length and breadth on the texture


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Outer edges of the two long fins: low in front, highest far back, then round down to the root of the tail fin.
DORSAL_EDGE = [(31.8, 10.9), (34.0, 12.0), (38.0, 13.2), (45.0, 14.2), (55.0, 14.7), (65.0, 14.3), (74.0, 12.9), (81.0, 10.9), (86.0, 8.6), (89.4, 6.0), (90.8, 3.6)]
ANAL_EDGE = [(47.8, -11.4), (50.0, -12.9), (55.0, -14.1), (62.0, -14.1), (69.0, -13.0), (76.0, -11.2), (82.0, -9.2), (86.5, -7.3), (89.6, -5.0), (90.8, -3.4)]
DORSAL_BASE, ANAL_BASE = (31.0, 89.4), (47.0, 89.4)
DORSAL_CUTS = (30.6, 36.5, JOINTS[0], 55.0, JOINTS[1], 79.0, 91.3)
ANAL_CUTS = (46.6, 55.0, JOINTS[1], 79.0, 91.3)
DORSAL_FOLD, ANAL_FOLD = 5.0, -4.6      # heights about which the fins are folded


class LongFin:
    """A fin along the back (`side` 1) or the belly (-1): like `Fin`, but its faces are cut along upright lines,
    some of them through the joints."""

    def __init__(self, island, rays, cuts, edge, side, pad=0.4, embed=2.0):
        self.island, self.rays = island, np.asarray(rays, float)
        cuts, tips = np.asarray(cuts, float), self.rays[:, 1]
        root = edge(cuts) - side * embed
        outer = np.interp(cuts, tips[:, 0], tips[:, 1]) * side + pad
        for _ in range(8):  # outwards until every tip lies inside
            for i in range(len(cuts) - 1):
                here = (tips[:, 0] >= cuts[i]) & (tips[:, 0] <= cuts[i + 1])
                if here.any():
                    outer[i:i + 2] += max(0.0, (tips[here, 1] * side + pad - np.interp(tips[here, 0], cuts[i:i + 2], outer[i:i + 2])).max())
        self.cuts, self.root, self.outer = cuts, root, outer * side
        heights = np.concatenate([root, self.outer])
        self.low, self.high = np.array([cuts[0], heights.min()]), np.array([cuts[-1], heights.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh_at, corner):
        for i in range(len(self.cuts) - 1):
            a, b = self.cuts[i], self.cuts[i + 1]
            quad = np.array([(a, self.root[i]), (b, self.root[i + 1]), (b, self.outer[i + 1]), (a, self.outer[i])])
            mesh_at((a + b) / 2).add([(0, q, float(z(p))) for p, q in quad], [self.pixel(pq, DENSITY, corner) for pq in quad], outward=(-1, 0, 0),
                                     island=self.island, attrs=[tuple(pq) for pq in quad])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    up = lambda edge: [(d, SNOUT + h) for d, h in edge]
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(*DORSAL_BASE, 42), along_contour(up(DORSAL_EDGE), 42))]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(*ANAL_BASE, 33), along_contour(up(ANAL_EDGE), 33))]

    # Tail fin: small and rounded, its middle rays the longest.
    half = along_contour([(100.0, 0.0), (99.5, 0.8), (98.0, 1.9), (96.2, 2.8), (94.4, 3.2), (92.8, 2.9)], 7)
    tips = [(d, SNOUT - h) for d, h in half[:0:-1]] + [(d, SNOUT + h) for d, h in half]
    caudal = [((91.6, SNOUT + 2.1 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # The pectoral lies in a plane of its own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(8.6, 4.9), (11.6, 4.6), (13.2, 2.8), (13.6, 0.4), (12.9, -2.2), (11.0, -4.3), (8.2, -5.2), (5.6, -4.6)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.3, -2.3, 11), tips)]
    return {
        "dorsal": LongFin("dorsal", dorsal, DORSAL_CUTS, top, 1),
        "anal": LongFin("anal", anal, ANAL_CUTS, bot, -1),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral, [0, 4, 7, 10], pad=0.4, embed=1.4),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.5, SNOUT - 1.2, float(z(27.2))])
PECTORAL_ALONG = unit([0.62, -0.12, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.90, -0.10]), PECTORAL_ALONG))

# The lower jaw closes behind the overhanging lip. Ring 0 is again a profile on the plane of symmetry. Points: middle
# of the floor, upper edge of the lip, edge of the chin, middle of the chin.
JAW = [
    [(3.20, 0, -3.00), (1.50, 0, -2.50), (2.10, 0, -4.10), (3.20, 0, -4.90)],
    [(4.60, 0, -3.60), (3.60, 4.12, -3.70), (4.10, 3.10, -5.35), (5.00, 0, -6.15)],
    [(8.00, 0, -5.40), (7.10, 5.48, -5.02), (7.50, 3.55, -7.05), (8.00, 0, -7.85)],
    [(11.0, 0, -7.10), (11.6, 6.50, -6.85), (11.7, 3.86, -8.78), (11.7, 0, -9.16)],
]
JAW_PIVOT = np.array([0.0, SNOUT - 6.8, float(z(11.2))])

# Each pelvic fin is a single thin ray that hangs from the throat: d, x, h.
THREAD = [(16.6, 1.0, -9.7), (20.6, 2.1, -13.6), (26.6, 3.0, -16.6)]
THREAD_WIDTH = 0.62


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it: gives the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.03 * loft.density)


def alike(quads):
    """The game cuts a quad in two from its first corner. Turning those of the right side by one corner cuts both sides
    along the same line; the other one would let the palate through the twisted faces of the jaw."""
    for i, k, side, *corners in quads:
        yield (i, k, side, *(corners if side < 0 else [[*c[1:], c[0]] for c in corners]))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(27))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    dorsal = [model.bone(name, parent, (0, SNOUT + DORSAL_FOLD, float(z(d))))
              for name, parent, d in (("dorsal_fin_1", "body", DORSAL_BASE[0]), ("dorsal_fin_2", "rear", JOINTS[0]), ("dorsal_fin_3", "tail", JOINTS[1]))]
    anal = [model.bone(name, parent, (0, SNOUT + ANAL_FOLD, float(z(d)))) for name, parent, d in (("anal_fin", "rear", ANAL_BASE[0]), ("anal_fin_2", "tail", JOINTS[1]))]
    thread_root = np.array([THREAD[0][1], SNOUT + THREAD[0][2], float(z(THREAD[0][0]))])
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", thread_root)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(np.concatenate(loft.flat).min(axis=0))

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (4.0 if i == 0 else 2.0 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in alike(loft.quads()):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It shows
    # the skin behind the joint mirrored, at its true size.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.6 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.90, 0.97, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            corners = [(inner, 0, k), (ring, 1, k), (ring, 1, k + 1), (inner, 0, k + 1)]
            for side in (1, -1):
                mesh.add([line[j] * (side, 1, 1) for line, _, j in corners], [loft.flat[index][j] + corner + (0 if at else reach * DENSITY, 0) for _, at, j in corners],
                         inside=centre, island="skin", mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, SNOUT + h, float(z(d))) for d, x, h in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0))
    for i, k, side, points, flat, attrs in alike(chin.quads()):
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, SNOUT - (3.4 if i == 0 else 5.4), float(np.mean([p[2] for p in points])) + (3.0 if i == 0 else 1.5))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Fins.
    parts = fins()
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, float(z(0))), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    parts["dorsal"].add_to(lambda d: dorsal[0 if d < JOINTS[0] else 1 if d < JOINTS[1] else 2], LAYOUT["dorsal"])
    parts["anal"].add_to(lambda d: anal[0 if d < JOINTS[1] else 1], LAYOUT["anal"])
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.3, 1, 0), mirror=side == "left", mirrored=side == "left")
        thread(model.mesh(f"pelvic_{side}"), 1 if side == "right" else -1)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=(), without=("jaw",), tolerance=0.0152)
    return to_size(model), parts


def thread(mesh, side):
    """A flat band that thins out to its tip and leans towards the light, so that it is seen from the side and from above."""
    points = [np.array([x * side, SNOUT + h, float(z(d))]) for d, x, h in THREAD]
    x, y = LAYOUT["thread"]
    share = x + np.linspace(0, 1, len(points)) * THREAD_STRIP[0]
    lean = np.array((0.72 * side, 0.70, 0))
    across = [unit(np.cross(points[min(i + 1, 2)] - points[max(i - 1, 0)], lean)) * THREAD_WIDTH / 2 * (1, 0.85, 0.45)[i] for i in range(3)]
    for i in range(2):
        mesh.add([points[i] - across[i], points[i + 1] - across[i + 1], points[i + 1] + across[i + 1], points[i] + across[i]],
                 [(share[i], y + 1), (share[i + 1], y + 1), (share[i + 1], y + 3), (share[i], y + 3)], outward=lean, island="thread", mirrored=True)


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it. So the flank is painted
# almost white, the back a little deeper, and every shade is a shift of hue towards flesh or lilac and never grey.

SKIN = ([0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00],
        [(228, 204, 210), (234, 210, 214), (246, 226, 226), (255, 243, 240), (255, 240, 236), (255, 236, 232), (255, 234, 229), (254, 230, 225)])
BLOOD, ROSE, LILAC, PALE = (236, 112, 124), (250, 178, 180), (226, 210, 234), (255, 252, 247)
# The large round scales and swollen skin on cheek and gill cover: d, h, radii.
PLATES = [(12.6, 3.9, 1.7, 1.5), (13.6, 0.6, 1.8, 1.7), (14.0, -3.0, 1.7, 1.8), (17.0, 2.6, 1.7, 1.8), (17.8, -1.4, 1.7, 1.9), (17.4, -5.2, 1.6, 1.5), (20.8, 4.6, 1.8, 1.4)]


def blob(d, h, at, size):
    """1 in the middle of an oval spot, softly down to 0 at its edge."""
    r = np.hypot((d - at[0]) / size[0], (h - at[1]) / size[1])
    return step(1.0, 0.25, r)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    head = ring <= GILL_RING
    sides = step(0.90, 0.80, t) * step(0.06, 0.16, t)   # on the level back and throat a height says nothing about the place
    colour = ramp(t, *SKIN)
    # Living tissue is never even: slow drifts between lilac and rosy.
    drift = noise(d * 0.15 + 7, t * 5, 3) - 0.5
    colour = mix(colour, (255, 214, 210), 0.40 * np.clip(drift, 0, 1))
    colour = mix(colour, (228, 220, 242), 0.45 * np.clip(-drift, 0, 1))

    # Trunk: the muscles shine through as chevrons that point forward, with two pale bands along the flank.
    trunk = ~head * step(28.0, 36.0, d)
    axis = np.interp(d, [25, 43, 67, 91], [1.2, 0.6, 0.2, 0.0])
    depth = np.interp(d, [25, 43, 67, 91], [10.5, 10.2, 6.6, 2.7])
    from_axis = (h - axis) / depth
    fold = np.where(np.abs(from_axis) < 0.55, np.abs(from_axis), 1.1 - np.abs(from_axis))   # each one is bent like a W
    wave = np.mod((d - 4.6 * fold) / 2.0, 1.0)
    colour = mix(colour, (246, 200, 200), 0.38 * (wave < 0.34) * trunk * step(0.98, 0.75, np.abs(from_axis)))
    band = np.maximum(step(0.17, 0.05, np.abs(from_axis - 0.20)), step(0.17, 0.05, np.abs(from_axis + 0.24)))
    colour = mix(colour, PALE, 0.55 * band * trunk)
    colour = mix(colour, (244, 178, 180), 0.42 * step(0.075, 0.03, np.abs(from_axis)) * trunk)
    # The body cavity behind the gill cover is clearer than the muscle around it, down to the vent before the anal fin.
    cavity = step(1.0, 0.45, np.hypot((d - 33.5) / 9.5, (h + 3.6) / 5.2)) * ~head
    colour = mix(colour, (242, 170, 172), 0.42 * cavity)
    colour = mix(colour, (250, 196, 190), 0.38 * step(0.78, 0.92, t) * step(48, 38, d) * step(15, 22, d))
    colour = mix(colour, (232, 146, 150), 0.60 * blob(d, x, (45.6, 0.0), (1.6, 1.3)) * (t > 0.8))
    # The flesh ends towards the tail fin, where blood collects.
    colour = mix(colour, (250, 196, 194), 0.55 * step(84, 92, d))

    # Head: bare thin skin. The blood of the gills shows through the cover, strongest before its edge.
    colour = mix(colour, (240, 214, 224), 0.45 * head * step(2.0, 10.0, d) * step(0.50, 0.30, t))
    gills = np.maximum(blob(d, h, (21.0, -0.6), (5.0, 5.6)), 0.65 * blob(d, h, (17.5, -5.6), (5.0, 3.6)))
    colour = mix(colour, BLOOD, 0.62 * gills * head * sides)
    for index, (at_d, at_h, wide, high) in enumerate(PLATES):
        r = np.hypot((d - at_d) / wide, (h - at_h) / high)
        colour = mix(colour, LILAC if index % 3 == 1 else PALE, (0.42 * step(1.0, 0.70, r) * head * sides))
        rim = (np.abs(r - 1.05) < 0.12) & (d > at_d - 0.2)
        colour = mix(colour, (224, 142, 160), 0.26 * rim * head * sides)
    # crease of the preopercle, then the free edge of the gill cover: a pale seam before a deep line
    crease = polyline_distance(d, h, [(15.2, 5.0), (15.6, 2.0), (15.9, -1.0), (15.4, -4.6), (13.6, -7.2)])[0]
    colour = mix(colour, (222, 140, 156), 0.40 * sides * step(0.46, 0.18, crease) * head)
    colour = mix(colour, (255, 238, 234), 0.70 * head * (ring > GILL_RING - 0.16) * step(1.4, 2.4, k) * (k < 5.6))
    colour = mix(colour, (206, 106, 118), 0.60 * head * (ring > GILL_RING - 0.055) * (k > 1.6) * (k < 5.5))
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (214, 118, 126), 0.55 * step(0.26, 0.05, behind) * (behind >= 0) * step(1.2, 2.2, k) * step(5.8, 5.0, k))
    # The snout is thick and white, up to a wedge between the nostrils.
    colour = mix(colour, (255, 245, 240), 0.70 * head * step(7.5, 2.5, d))
    # rows of sensory pores over the snout and along the crown
    for at_d, at_h in ((5.2, 2.3), (7.6, 3.6), (10.2, 4.7), (6.4, -2.2), (9.0, -2.9)):
        colour = mix(colour, (232, 170, 176), 0.50 * (np.hypot(d - at_d, h - at_h) < 0.34) * sides)
    # the maxilla: a broad pale blade above the mouth that widens towards its corner
    lip = np.interp(d, [0.7, 3.2, 7.0, 11.2], [-2.6, -3.8, -5.2, -6.8])
    above = h - lip
    blade = np.interp(d, [0.5, 6.0, 9.6, 10.9, 11.9], [0.9, 1.6, 3.0, 2.7, 0.3])
    gape = (d < 11.9) & (k <= LIP + 0.02)
    colour = mix(colour, (255, 246, 241), 0.80 * gape * (above < blade))
    colour = mix(colour, (222, 146, 150), 0.36 * gape * (np.abs(above - blade - 0.17) < 0.19) * step(1.5, 4.0, d))
    colour = mix(colour, (190, 104, 110), 0.72 * gape * (above < 0.36))
    # two nostrils a side: the hind one an open ring, the front one on the edge of the lip
    r = np.hypot(d - 4.9, h - 0.3)
    colour = mix(colour, PALE, 0.9 * (r < 0.95))
    colour = mix(colour, (190, 108, 96), 0.75 * (np.maximum(np.abs(d - 4.9), np.abs(h - 0.3)) < 0.40))
    colour = mix(colour, (214, 138, 128), 0.65 * (np.hypot(d - 2.5, h + 0.5) < 0.36))
    # base of the pectoral fin: a thick fold red with blood
    root = np.hypot((d - 27.6) / 1.9, (h + 1.2) / 3.4)
    return mix(colour, (240, 136, 142), 0.60 * step(1.1, 0.5, root) * ~head)


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.3, 2.0, 3.0], [(255, 244, 232), (255, 238, 230), (255, 230, 226), (255, 234, 228)])
    colour = mix(colour, ROSE, 0.40 * step(4.0, 11.0, d))
    colour = mix(colour, (222, 146, 152), 0.30 * (np.abs(k - 1.62) < 0.13) * step(2.5, 4.5, d))    # fold below the lip
    for at in (4.3, 6.8, 9.3):      # pores under the jaw
        colour = mix(colour, (226, 150, 158), 0.55 * (np.hypot(d - at, (k - 2.25) * 3) < 0.36))
    return mix(colour, (190, 104, 110), 0.50 * (k < 1.12) * (d > 2.4))


# The fins are clear, which a cut-out texture cannot show: they turn from the pink of the flesh to the tone of glass in
# water, and the rays, denser than the skin between them, are the whiter part.
CLEAR, RAY = (226, 234, 246), (255, 255, 255)


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.20, 0.50, 0.80, 1.0], [(255, 226, 224), (250, 232, 234), (240, 236, 243), CLEAR, (212, 225, 243)])
    colour = colour * (1 + 0.05 * (noise(m.position * 14, m.along * 3, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, RAY, np.interp(m.along, [0, 0.7, 1], [0.75, 0.75, 0.45]) * (near < 0.24) * (m.gap > 0.75))


def edge_of(name, m):
    """How far the fin reaches between two rays: their tips stand out from the clear skin like a fringe."""
    dip = {"pectoral": 0.0}.get(name, 0.06)
    return 1 - dip * (np.minimum(m.across, 1 - m.across) * m.gap > 0.36) * (m.cell > 0) * (m.cell < m.count - 2)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (212, 122, 126)), ("gills", (196, 92, 104))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    x, y = LAYOUT["thread"]
    box = slice(y, y + THREAD_STRIP[1]), slice(x - 1, x + THREAD_STRIP[0] + 1)
    colour[box], alpha[box] = ramp(np.linspace(0, 1, THREAD_STRIP[0] + 2), [0, 0.3, 1], [(236, 200, 200), (228, 212, 214), (212, 216, 226)])[None], True
    for seed, name in enumerate(("dorsal", "anal", "caudal", "pectoral")):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        # paired fins face upwards and get more light than the flank
        shown = membrane(m, seed + 7) * (0.93 if name == "pectoral" else 1.0)
        seen = m.inside & (m.along <= edge_of(name, m))
        if isinstance(parts[name], LongFin):    # the root inside the body comes into sight when the fin is folded or the body bends
            p, q, base = attrs[..., 0], attrs[..., 1], parts[name].rays[:, 0]
            seen |= ((np.interp(p, *base.T) - q) * (1 if name == "dorsal" else -1) > -0.2) & (p > base[0, 0]) & (p < base[-1, 0])
        colour[mask], alpha[mask] = shown[mask], seen[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

DORSAL, ANAL = ("dorsal_fin_1", "dorsal_fin_2", "dorsal_fin_3"), ("anal_fin", "anal_fin_2")


def lean(clip, names, degrees, lag):
    """All pieces of a long fin lean to the side together, or it would tear at the joints."""
    for name in names:
        clip.rotate(name, lambda phase: (0, 0, degrees * animkit.sine(phase, 1, lag)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering through the dark: the head still, a slow ripple through the tail, pectorals sculling, and the threads
    # feeling about below, each at its own time.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.7, 0), ("rear", 2.0, 50), ("tail", 3.8, 120), ("caudal_fin", 6.0, 190)])
    lean(idle, DORSAL, 2.5, 60)
    lean(idle, ANAL, 2.5, 150)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * sine(phase, 2, l + 80), s * (-8 + 13 * sine(phase, 2, l)), s * 9 * sine(phase, 2, l + 70)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-20 + 12 * sine(phase, 1, l), s * 5 * sine(phase, 1, l + 60), s * (4 + 6 * sine(phase, 2, l + 110))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: calm waves that only the hind half of the body follows.
    swim = animkit.Clip(0.6, 20)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 5.5, 45), ("tail", 9.5, 110), ("caudal_fin", 13.0, 175)])
    lean(swim, DORSAL, 3.0, 100)
    lean(swim, ANAL, 3.0, 160)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3, s * (10 + 5 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (8 + 4 * sine(phase, 1, l * 0.5 + 40), s * 2 + 3 * sine(phase, 1, 70), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, long fins folded down, pectorals and threads laid back along the body.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.0, 45), ("tail", 15.0, 110), ("caudal_fin", 18.0, 175)])
    for name in DORSAL + ANAL:
        dart.hold(name, "scale", (1, 0.68, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, 0))
        dart.hold(f"pelvic_{side}", "rotation", (28, sign * 4, 0))
    clips["dart"] = dart

    # Out of the water, lying on its left side: quick bursts in which head and tail curl up off the ground and slap
    # back, then a short pause with a twitch.
    flop = animkit.Clip(1.0, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.6 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # the lower pectoral fin is pressed flat under the body, the upper one flaps; the threads lie limp
    flop.hold("pectoral_left", "rotation", (0, -36, 0))
    flop.rotate("pectoral_right", lambda phase: (0, -22 - 14 * max(0.0, curl(phase)), 0))
    flop.hold("pelvic_left", "rotation", (10, -6, 0))
    flop.rotate("pelvic_right", lambda phase: (4 + 8 * curl(phase), 8, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
