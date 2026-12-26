"""Reticulated hillstream loach (Sewellia lineolata): model, texture and animations.

    python tools/species/reticulated_hillstream_loach.py            writes the three asset files
    python tools/species/reticulated_hillstream_loach.py --layout   writes a texture that shows the layout instead

A fish of 6.5 cm total length at real size: 16 units to the block, so 1.04 units from the snout to the tip of the lower
lobe of the tail. Everything below is written in percent of that length and scaled at the very end (`UNIT`): `d` is the
distance behind the snout, `y` the height above the ground. Measured on photographs from above and below: head 21 % wide,
eyes at 10 % and 10.5 % apart, pectoral fins from 10 to 40 % and 36 to 42 % across, pelvic fins from 37 to 64 % and 30 to
38 % across, dorsal fin from 39 %, end of the flesh at 79 %.

The body is a vault over a flat floor. Pectoral and pelvic fins lie flat around it and form one disc with the head. Unlike
on other fish the two flanks have texels of their own: seen from above, a mirrored maze would look like an ink blot.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, sparse, write_json
from paintkit import mix, noise, step
from raster import triangle

NAME = "reticulated_hillstream_loach"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.04
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.6           # texels per percent


def z(d):
    return d - 50.0


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------------------------
# Shape.

# Ring by ring: length, height of back and belly, half width, and how far the side of the ring lies behind its middle.
# Ring 0 frames the small blunt front of the snout.
RINGS = np.array([
    (0.0, 5.8, 0.70, 3.5, 0.9),
    (2.1, 8.6, 0.45, 6.7, 1.0),
    (5.6, 11.2, 0.40, 9.2, 0.9),
    (10.2, 13.3, 0.40, 10.6, 0.6),
    (15.8, 14.7, 0.40, 10.1, 0.3),
    (23.0, 15.6, 0.40, 10.3, 0.0),
    (32.0, 15.8, 0.40, 9.6, 0.0),
    (42.0, 15.2, 0.45, 8.0, 0.0),
    (52.0, 13.8, 0.60, 6.2, 0.0),
    (69.0, 11.7, 2.60, 3.0, 0.0),
    (79.0, 11.4, 3.10, 1.6, 0.0),
])
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 8, 9, 10
AXIS = 7.2              # height of the middle of the tail stalk
# Cross-sections from the middle of the back to the edge of the flat belly: share of the half width, share of the depth.
SHAPES = [
    (0.0, [(0, 0), (0.42, 0.05), (0.74, 0.21), (0.94, 0.47), (1.00, 0.75), (0.84, 1.0)]),
    (10.0, [(0, 0), (0.30, 0.030), (0.61, 0.16), (0.86, 0.44), (1.00, 0.79), (0.90, 1.0)]),
    (30.0, [(0, 0), (0.31, 0.035), (0.62, 0.18), (0.84, 0.45), (1.00, 0.83), (0.92, 1.0)]),
    (60.0, [(0, 0), (0.36, 0.035), (0.72, 0.18), (0.95, 0.43), (0.98, 0.74), (0.66, 1.0)]),
    (79.0, [(0, 0), (0.50, 0.040), (0.88, 0.20), (1.00, 0.46), (0.88, 0.76), (0.44, 1.0)]),
]
POINTS = 6


def top(d):
    return np.interp(d, RINGS[:, 0], RINGS[:, 1])


def bot(d):
    return np.interp(d, RINGS[:, 0], RINGS[:, 2])


def rings():
    """The right half of every ring, from the middle of the back to the edge of the belly."""
    out = []
    for d, high, low, w, sweep in RINGS:
        share = np.array([[np.interp(d, [s for s, _ in SHAPES], [p[k][i] for _, p in SHAPES]) for i in (0, 1)] for k in range(POINTS)])
        out.append(np.stack([share[:, 0] * w, high - share[:, 1] * (high - low), z(d + sweep * share[:, 0] ** 2)], axis=1))
    # the snout is rounded and hangs over the mouth
    out[0][:, 2] += (0.5, 0.0, -0.45, -0.6, 0.0, 1.1)
    # the flesh ends in a blunt edge on the middle of the tail fin
    end = out[-1] * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (2.4, 2.6, 3.4, 4.0, 3.6, 3.0)
    return np.array([*out, end])


def unrolled(shape):
    """The skin laid flat: along the back it advances with the way along the fish, which on the steep snout is longer than
    the step in length, and across it with the way around the girth."""
    arc = np.concatenate([np.zeros((len(shape), 1)), np.cumsum(np.linalg.norm(np.diff(shape[..., :2], axis=1), axis=2), axis=1)], axis=1)
    along = shape[..., 2].copy()
    for i in range(3, -1, -1):
        way = np.linalg.norm(shape[i + 1] - shape[i], axis=1)
        bend = arc[i + 1] - arc[i]
        along[i] = along[i + 1] - np.sqrt(np.maximum(way ** 2 - bend ** 2, (shape[i + 1, :, 2] - shape[i, :, 2]) ** 2))
    return np.stack([along, arc], axis=2)


EYE = dict(at=(5.75, 11.45, 10.4), radius=1.75, out=(0.70, 0.68, -0.20))    # x, y, d; radius; where it looks
EYE_RIM, EYE_DENSITY = 1.45, 5.0
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
MOUTH = 4.4             # its distance behind the snout, under the head

LAYOUT = {"skin": (2, 2), "belly": (2, 163), "snout": (300, 224), "pectoral": (330, 2), "pelvic": (330, 66), "caudal": (330, 144),
          "dorsal": (420, 144), "anal": (420, 200), "eye": (466, 200)}


# ---------------------------------------------------------------------------------------------
# Fins.

class Sheet:
    """A fin over curved rays, described in its own plane.

    `base`, `bow` and `tip` are lines of points: where the rays begin, what they bend towards and where they end, from the
    first ray to the last. The geometry joins the rays in `columns` at some `stations` along them; the alpha cuts out the edge.
    """
    STEPS = 8

    def __init__(self, base, bow, tip, count, columns, stations, embed=1.0, pad=0.5):
        share = np.linspace(0, 1, count)
        base, bow, tip = (np.stack([np.interp(share, np.linspace(0, 1, len(line)), np.asarray(line, float)[:, i]) for i in (0, 1)], axis=1) for line in (base, bow, tip))
        t = np.linspace(0, 1, self.STEPS + 1)[None, :, None]
        self.rays = (1 - t) ** 2 * base[:, None] + 2 * t * (1 - t) * bow[:, None] + t ** 2 * tip[:, None]  # ray, step, (p, q)
        self.count, self.columns, self.stations = count, columns, stations
        self.net = self.rays.copy()
        self.net[:, 0] -= embed * unit(self.rays[:, 1] - self.rays[:, 0])
        # the outline bulges beyond the straight edge between two columns, so the mesh reaches out as far as it does
        for a, b in zip(columns, columns[1:]):
            edge = self.rays[b, -1] - self.rays[a, -1]
            normal = unit(np.array([edge[1], -edge[0]]))
            if normal @ (self.rays[a, -1] - self.rays[a, 0]) < 0:
                normal = -normal
            bulge = max(0.0, float(((self.rays[a:b + 1, -1] - self.rays[a, -1]) @ normal).max()))
            for c in (a, b):
                way = unit(self.rays[c, -1] - self.rays[c, -2])
                self.net[c, -1] = max(self.net[c, -1].tolist(), (self.rays[c, -1] + (bulge + pad) * way).tolist(), key=lambda p: np.dot(np.array(p) - self.rays[c, -1], way))
        used = self.net[columns][:, stations].reshape(-1, 2)
        self.low, self.high = used.min(axis=0) - 0.3, used.max(axis=0) + 0.3

    def pixel(self, pq, corner):
        return np.array([corner[0] + (pq[0] - self.low[0]) * DENSITY, corner[1] + (self.high[1] - pq[1]) * DENSITY])

    def add_to(self, mesh, place, name, outward, flip=(1, 1, 1), columns=None, stations=None):
        columns, stations = columns or self.columns, stations or self.stations
        for a, b in zip(columns, columns[1:]):
            for s, t in zip(stations, stations[1:]):
                quad = [self.net[a, s], self.net[b, s], self.net[b, t], self.net[a, t]]
                mesh.add([np.asarray(place(*pq), float) * flip for pq in quad], [self.pixel(pq, LAYOUT[name]) for pq in quad],
                         outward=np.asarray(outward, float) * flip, island=name, attrs=[tuple(pq) for pq in quad], mirrored=flip[0] < 0)

    def map(self, corner):
        """For every texel: whether the fin is there, its place between the first ray (0) and the last (count - 1), and along the rays."""
        inside = np.zeros((HEIGHT, WIDTH), bool)
        ray, along = np.zeros((HEIGHT, WIDTH)), np.zeros((HEIGHT, WIDTH))
        grid = self.rays.copy()
        grid[:, 0] = self.net[:, 0]
        for i in range(self.count - 1):
            for j in range(self.STEPS):
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                uv = np.array([self.pixel(grid[c], corner) for c in corners])
                for tri in ([0, 1, 2], [0, 2, 3]):
                    hit = triangle(uv[tri], WIDTH, HEIGHT)
                    if hit is not None:
                        ys, xs, weights = hit
                        got = weights @ np.array([corners[c] for c in tri], float)
                        inside[ys, xs], ray[ys, xs], along[ys, xs] = True, got[:, 0], got[:, 1] / self.STEPS
        return inside, ray, along


# The paired fins are described as (d, distance from the middle), so that they lie on the texture as they are seen from above.
def fins():
    t = lambda d: float(top(d)) - 0.2
    return {
        # The first rays are short and stand on a fleshy base; the last ones reach over the front of the pelvic fin.
        "pectoral": Sheet([(11.0, 9.0), (16.0, 9.3), (26.0, 8.8), (35.6, 7.6)], [(11.5, 12.0), (17.0, 15.0), (27.5, 14.5), (38.0, 9.6)],
                          [(10.6, 12.6), (11.2, 15.6), (13.6, 18.4), (17.2, 20.4), (21.6, 21.3), (26.4, 21.1), (31.0, 19.6), (35.0, 17.0), (38.2, 13.6), (39.8, 9.8)],
                          23, [0, 4, 9, 14, 18, 22], [0, 4, 8]),
        # The last rays of both sides meet under the tail stalk and close the disc behind.
        "pelvic": Sheet([(36.0, 6.6), (42.0, 6.2), (48.0, 5.0), (53.0, 3.0), (54.0, 0.0)], [(37.5, 11.0), (43.5, 12.8), (51.0, 11.4), (57.0, 6.5), (59.0, 0.0)],
                        [(36.2, 14.0), (38.6, 16.8), (42.4, 18.4), (47.2, 18.8), (52.2, 17.8), (57.0, 15.2), (61.0, 11.4), (63.6, 7.2), (64.2, 3.4), (62.4, 0.0)],
                        23, [0, 5, 10, 14, 18, 22], [0, 4, 8]),
        "dorsal": Sheet([(39.6, t(39.6)), (45.0, t(45)), (50.5, t(50.5))], [(43.2, 20.0), (48.6, 18.2), (53.0, 14.7)],
                        [(47.6, 22.6), (50.4, 22.0), (53.0, 20.6), (55.2, 18.6), (56.8, 16.5), (57.6, 14.5)], 10, [0, 3, 6, 9], [0, 8], embed=1.9),
        "anal": Sheet([(64.8, 2.6), (68.6, 3.0)], [(67.0, 1.2), (70.0, 2.4)], [(70.4, 0.4), (72.2, 0.7), (73.2, 1.6), (73.0, 2.9)], 6, [0, 3, 5], [0, 8], pad=0.2),
        # Forked, the lower lobe a little longer.
        "caudal": Sheet([(78.4, 11.0), (80.6, AXIS), (78.4, 3.4)], [(86.0, 13.6), (86.0, 10.0), (86.0, AXIS), (86.0, 4.6), (86.0, 1.9)],
                        [(96.8, 16.4), (95.8, 13.9), (93.2, 11.0), (91.2, 8.6), (91.0, 6.6), (93.6, 4.4), (97.0, 2.2), (99.6, 0.3)],
                        17, [0, 3, 7, 10, 13, 16], [0, 8]),
    }


def midline(d, y):
    return 0.0, y, z(d)


def on_pectoral(d, x):
    """Flat on the ground at its edge, rising to the flank in a low arch."""
    return x, float(np.interp(x, [8.0, 12.0, 16.0, 21.3, 22.5], [4.7, 3.9, 2.4, 0.25, 0.10])), z(d)


def on_pelvic(d, x):
    return x, float(np.interp(x, [0.0, 3.0, 7.0, 11.0, 18.0, 20.0], [0.35, 0.70, 2.10, 2.00, 0.20, 0.10])), z(d)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda i: (0.0, float(RINGS[i, 1:3].mean()), z(RINGS[i, 0]))
    model.bone("root", None, (0, 6.0, 0))
    body = model.bone("body", "root", (0, 6.0, z(30)))
    rear = model.bone("rear", "body", middle(FIRST_REAR))
    tail = model.bone("tail", "rear", middle(FIRST_TAIL))
    caudal = model.bone("caudal_fin", "tail", middle(FIRST_CAUDAL))
    jaw = model.bone("jaw", "body", (0, 0.5, z(MOUTH + 1.6)))
    model.bone("dorsal_fin_1", "body", (0, float(top(39.6)), z(39.6)))
    model.bone("anal_fin", "rear", (0, 2.8, z(65)))
    for name, origin in (("pectoral", on_pectoral(20.0, 9.0)), ("pelvic", on_pelvic(44.0, 7.0))):
        for side, sign in (("left", -1), ("right", 1)):
            model.bone(f"{name}_{side}", "body", np.array(origin) * (sign, 1, 1))

    shape = rings()
    flat = unrolled(shape)
    reach = flat[..., 1].max()
    corner = np.array(LAYOUT["skin"]) + np.array([-flat[..., 0].min(), reach]) * DENSITY
    belly_corner = np.array(LAYOUT["belly"]) + np.array([50.0, 9.6]) * DENSITY

    def on_belly(p):
        return belly_corner + np.array([p[2], p[0]]) * DENSITY

    def skin(mesh, i, j, k, m, sign, copy=False, squeeze=None):
        """The piece of skin between rings i and j and points k and m, on the right (1) or left (-1)."""
        corners = [(i, k), (j, k), (j, m), (i, m)]
        points = [shape[a, b] * (sign, 1, 1) for a, b in corners]
        if squeeze is not None:
            points = [squeeze(p) if a == i else p for p, (a, b) in zip(points, corners)]
        mesh.add(points, [corner + flat[a, b] * (1, sign) * DENSITY for a, b in corners],
                 inside=(0, shape[[i, j], :, 1].mean() - 1.0, np.mean([p[2] for p in points])), island="skin",
                 attrs=[(*(shape[a, b] * (sign, 1, 1)), b) for a, b in corners], mirrored=copy)

    def under(mesh, i, j, copy=False):
        points = [shape[i, -1], shape[j, -1], shape[j, -1] * (-1, 1, 1), shape[i, -1] * (-1, 1, 1)]
        mesh.add(points, [on_belly(p) for p in points], outward=(0, -1, 0), island="belly", attrs=[tuple(p) for p in points], mirrored=copy)

    def snout(mesh, points, copy=False):
        for k, m in zip(points, points[1:]):
            quad = [shape[0, k], shape[0, k] * (-1, 1, 1), shape[0, m] * (-1, 1, 1), shape[0, m]]
            mesh.add(quad, [np.array(LAYOUT["snout"]) + np.array([3.8 + p[0], 6.4 - p[1]]) * DENSITY for p in quad],
                     outward=(0, 0.1, -1), island="snout", attrs=[tuple(p) for p in quad], mirrored=copy)

    def bone_of(i):
        return "body" if i < FIRST_REAR else "rear" if i < FIRST_TAIL else "tail" if i < FIRST_CAUDAL else "caudal_fin"

    last = len(shape) - 1
    for i in range(last):
        for sign in (1, -1):
            for k in range(POINTS - 1):
                skin(model.mesh(bone_of(i)), i, i + 1, k, k + 1, sign)
        under(model.mesh(bone_of(i)), i, i + 1)
    snout(body, range(POINTS))

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends.
    for i, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        centre = np.array([0, shape[i, :, 1].mean(), shape[i, 0, 2]])
        inward = 0.5 + 0.45 * shape[i, :, 0].max()
        steps = (0, 2, 4, 5) if mesh is caudal else range(POINTS)
        for sign in (1, -1):
            for k, m in zip(steps, steps[1:]):
                corners = [(i, k), (i, m)]
                hind = [shape[c] * (sign, 1, 1) for c in corners]
                fore = [(p - centre) * (0.80, 0.88, 1) + centre - (0, 0, inward) for p in hind]
                uvs = [corner + flat[c] * (1, sign) * DENSITY for c in corners]
                mesh.add([*hind, *fore[::-1]], [*uvs, *[uv - (inward * DENSITY, 0) for uv in uvs[::-1]]], inside=centre - (0, 0, inward / 2), island="skin", mirrored=True)

    # The lower lip, a low swelling under the head that shows the painted belly around it.
    rim = [np.array([x, bot(MOUTH) + 0.05, z(d)]) for x, d in ((3.0, MOUTH - 1.1), (2.6, MOUTH + 1.7))]
    low = [np.array([x, 0.0, z(d)]) for x, d in ((2.2, MOUTH - 0.5), (1.8, MOUTH + 1.0))]
    flip = np.array([-1, 1, 1])
    for quad, out in (([low[0], low[1], low[1] * flip, low[0] * flip], (0, -1, 0)), ([rim[0], low[0], low[0] * flip, rim[0] * flip], (0, -0.3, -1)),
                      ([rim[1], low[1], low[1] * flip, rim[1] * flip], (0, -0.3, 1)), ([rim[0], rim[1], low[1], low[0]], (1, -0.3, 0)),
                      ([p * flip for p in (rim[0], rim[1], low[1], low[0])], (-1, -0.3, 0))):
        jaw.add(quad, [on_belly(p) for p in quad], outward=out, island="belly", mirrored=True)

    # Eyes, high on the head, each in a low bulge.
    ex, ey, ed = EYE["at"]
    spot, normal = np.array([ex, ey, z(ed)]), unit(EYE["out"])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        a, b = radius * np.cos(angle), radius * np.sin(angle)
        return spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)

    turns = np.radians(np.arange(6) * 60 + 30)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.55) for a in turns]
    inner = [eye_point(EYE["radius"] * 0.86, a, 0.75) for a in turns]
    for sign in (1, -1):
        turn = np.array([sign, 1, 1])
        for face in [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]:
            body.add([p * turn for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * turn, island="eye", attrs=[a for _, _, a in face], mirrored=sign < 0)

    parts = fins()
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), midline, name, (-1, 0, 0))
    for side, turn in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        for name, place in (("pectoral", on_pectoral), ("pelvic", on_pelvic)):
            parts[name].add_to(model.mesh(f"{name}_{side}"), place, name, (0, 1, 0), turn)

    # From afar: fewer rings, fewer points around, fins of a few large pieces.
    kept = [0, 2, 4, 5]
    for name, first, end in (("body", 0, FIRST_REAR), ("rear", FIRST_REAR, FIRST_TAIL), ("tail", FIRST_TAIL, FIRST_CAUDAL), ("caudal_fin", FIRST_CAUDAL, last)):
        far = model.far[name] = Mesh()
        cuts = sparse(shape[:, kept], first, end, 0.9)
        for i, j in zip(cuts, cuts[1:]):
            for sign in (1, -1):
                for k, m in zip(kept, kept[1:]):
                    skin(far, i, j, k, m, sign, copy=True)
            under(far, i, j, copy=True)
    snout(model.far["body"], [0, 2, 4, 5], copy=True)
    for sign in (1, -1):
        square = [eye_point(EYE["radius"] * 1.15, a, 0.75) for a in np.radians([45, 135, 225, 315])]
        model.far["body"].add([p * (sign, 1, 1) for p, _, _ in square], [uv for _, uv, _ in square], outward=normal * (sign, 1, 1), island="eye", mirrored=True)
    model.far["jaw"] = Mesh()
    for name, bone, columns in (("caudal", "caudal_fin", [0, 5, 10, 16]), ("dorsal", "dorsal_fin_1", [0, 5, 9]), ("anal", "anal_fin", [0, 5])):
        far = model.far.setdefault(bone, Mesh())
        parts[name].add_to(far, midline, name, (-1, 0, 0), columns=columns)
    for side, turn in (("right", (1, 1, 1)), ("left", (-1, 1, 1))):
        for name, place in (("pectoral", on_pectoral), ("pelvic", on_pelvic)):
            far = model.far[f"{name}_{side}"] = Mesh()
            parts[name].add_to(far, place, name, (0, 1, 0), turn, columns=[0, 4, 9, 14, 18, 22] if name == "pectoral" else [0, 5, 10, 14, 18, 22], stations=[0, 8])

    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        split_well(mesh.faces)
        for face in mesh.faces:
            face.points = [tuple(c * UNIT for c in p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


# ---------------------------------------------------------------------------------------------
# Texture. The back gets the full light in the game and the flanks the least, so the flanks are painted lighter than they
# are to appear.

DARK, DARK_WARM = (47, 38, 32), (66, 52, 39)
GOLD, PALE = (206, 162, 84), (222, 204, 156)
EDGE = (128, 122, 96)
BELLY, BELLY_EDGE, BLOTCH = (206, 212, 218), (190, 178, 150), (112, 96, 80)
WAVE = 3.0      # from one dark line of the maze to the next, in percent of the fish


def maze(shape, spots, lead, pull, seed=5, steps=220):
    """A pattern that grows as those of real fish do: ridges and spots of one spacing order themselves out of noise
    (the Swift-Hohenberg equation). Where `spots` is high they become light spots in a dark net, elsewhere a maze;
    `lead`, a wave of the wanted lines, sets their direction as firmly as `pull` says."""
    field = 0.3 * (np.random.default_rng(seed).random(shape) - 0.5)
    ky, kx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.rfftfreq(shape[1]), indexing="ij")
    growth = 0.35 - (1 - (kx ** 2 + ky ** 2) * (WAVE * DENSITY) ** 2) ** 2
    rest = 1 / (1 - 0.4 * np.minimum(growth, 0))
    for _ in range(steps):
        push = 0.4 * (np.maximum(growth, 0) * np.fft.rfft2(field) + np.fft.rfft2(spots * field ** 2 - field ** 3 + pull * lead))
        field = np.fft.irfft2(rest * (np.fft.rfft2(field) + push), shape)
    return field


def gold(light, pale):
    """From the dark of the net over a brown edge to the ground colour."""
    ground = np.array(GOLD) + (np.array(PALE) - np.array(GOLD)) * np.asarray(pale, float)[..., None]
    return ramp3(light, np.array(DARK, float), np.array(DARK_WARM, float), ground)


def ramp3(t, a, b, c):
    t = np.asarray(t, float)[..., None]
    return np.where(t < 0.4, a + (b - a) * t / 0.4, b + (c - b) * (t - 0.4) / 0.6)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    grain = noise(xs / 2.2, ys / 2.2, 3) - 0.5

    def put(mask, shown):
        wide, there = paintkit.bleed(np.where(mask[..., None], shown, 0), mask, 2)
        fresh = there & ~alpha | mask
        colour[fresh], alpha[fresh] = wide[fresh], True

    # The skin: spots on the head, a maze on the back, lengthwise lines on the flanks, blotches along the back of the stalk.
    mask, at = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    x, y, d, k = at[..., 0], at[..., 1], at[..., 2] + 50, at[..., 3]
    shape = rings()
    reach = unrolled(shape)[..., 1].max()
    around = (ys + 0.5 - LAYOUT["skin"][1]) / DENSITY - reach     # way from the middle of the back
    box = np.s_[LAYOUT["skin"][1]:LAYOUT["skin"][1] + 2 * int(reach * DENSITY) + 6, 0:324]
    # beyond the outline the pattern goes on as at its edge
    length = np.where(mask, d, (xs - LAYOUT["skin"][0]) / DENSITY - 5)
    sway = 1.6 * (noise(xs / 26, ys / 26, 41) - 0.5)
    flank = step(5.5, 8.0, np.abs(around)) * step(26, 44, length)
    ridge = step(4.5, 2.5, np.abs(around)) * step(52, 60, length)
    lead = np.where(np.abs(around) > 4.0, np.cos(2 * np.pi * (np.abs(around) - 5.6 + sway) / WAVE), np.cos(2 * np.pi * (length + 2 * sway) / (WAVE * 1.25)))
    spots = 1.0 * step(30, 14, length) + 0.75 * step(52, 40, length) * step(8, 5.5, np.abs(around)) * step(14, 30, length) + 0.35 * ridge
    field = maze(xs[box].shape, spots[box], lead[box], (0.16 * np.maximum(flank, ridge))[box])
    light = np.zeros(mask.shape)
    light[box] = step(-0.28, 0.30, field + 0.05)
    # thin dark crease of the gill opening, above the root of the pectoral fin
    crease = np.exp(-((d - 13.4 - 0.10 * (y - 6) ** 2 * 0.3) / 0.80) ** 2) * step(9.5, 8.0, y) * step(1.5, 3.0, y)
    light = light * (1 - 0.60 * crease)
    shown = gold(light, 0.10 + 0.45 * step(1.5, 3.4, k) + 0.25 * step(60, 78, d))
    shade = 0.90 + 0.20 * step(0.5, 3.2, k) - 0.20 * step(4.2, 5.0, k) - 0.10 * step(0.0, 1.0, d) * step(3, 0, d)
    put(mask, shown * (shade + 0.07 * grain)[..., None])

    # The blunt front of the snout: small spots.
    mask, at = paintkit.bake(faces, "snout", WIDTH, HEIGHT)
    light, (left, high) = np.zeros(mask.shape), LAYOUT["snout"]
    light[high:high + 32, left:left + 32] = step(-0.28, 0.30, maze((32, 32), 0.9, 0.0, 0.0, seed=8, steps=120))
    lip = step(1.9, 1.3, at[..., 1])
    put(mask, mix(gold(light, np.full(mask.shape, 0.35)), (186, 160, 118), 0.8 * lip) * (1 + 0.07 * grain)[..., None])

    # The belly: bare and bluish white, brown blotches towards its edge and under the head, the mouth a small arch.
    mask, at = paintkit.bake(faces, "belly", WIDTH, HEIGHT)
    x, d = at[..., 0], at[..., 2] + 50
    half = np.interp(d, RINGS[:, 0], RINGS[:, 3] * 0.86)
    rim = np.abs(x) / np.maximum(half, 0.5)
    shown = mix(np.broadcast_to(np.array(BELLY, float), colour.shape), BELLY_EDGE, np.maximum(step(0.55, 1.0, rim), step(54, 64, d)))
    shown = mix(shown, (214, 196, 200), 0.6 * step(14, 9, np.hypot(x * 1.3, d - 14)))
    patch = 0.6 * noise(x / 2.6 + 7, d / 2.6, 11) + 0.4 * noise(x / 1.1, d / 1.1, 12) + 0.24 * step(0.50, 0.90, rim) + 0.20 * step(56, 66, d)
    shown = mix(shown, BLOTCH, 0.75 * step(0.72, 0.80, patch) * step(3, 7, d))
    arch = np.hypot(x / 2.7, (d - MOUTH - 1.5) / 2.0)
    front = d < MOUTH + 1.3
    shown = mix(shown, (222, 206, 186), 0.9 * step(1.35, 1.1, arch) * step(0.35, 0.6, arch))
    shown = mix(shown, (92, 62, 58), 0.95 * front * step(0.30, 0.10, np.abs(arch - 0.82)))
    put(mask, shown * (1 + 0.06 * grain)[..., None])

    # Eye: dark pupil, narrow golden iris, the dark net around it and a light ring on the socket.
    mask, at = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    r = np.hypot(at[..., 0], at[..., 1]) / EYE["radius"]
    shown = np.zeros(colour.shape)
    for limit, tone in ((9, DARK_WARM), (1.38, (196, 160, 92)), (1.10, DARK), (0.84, (198, 160, 78)), (0.56, (16, 15, 18))):
        shown[r < limit] = tone
    glint = np.hypot(at[..., 0] + 0.42, at[..., 1] - 0.48) < 0.30
    shown[glint] = (226, 232, 236)
    put(mask, shown)

    for name, sheet in parts.items():
        inside, ray, along = sheet.map(LAYOUT[name])
        wobble = 0.5 * (noise(xs / 7, ys / 7, 21) - 0.5)
        if name in ("pectoral", "pelvic"):
            # Arcs around the root, then rows of dashes between the rays, a dark line and a thin clear edge.
            wave = np.cos(2 * np.pi * (along * (5.0 if name == "pectoral" else 4.4) + 0.5 * wobble))
            patch, arcs = np.s_[LAYOUT[name][1]:LAYOUT[name][1] + 78, LAYOUT[name][0]:LAYOUT[name][0] + 120], np.zeros(xs.shape)
            arcs[patch] = maze((78, 120), 0.55, wave[patch], 0.06, seed=17, steps=150)
            between = 0.5 - 0.5 * np.cos(2 * np.pi * ray)
            row = np.minimum(step(0.40, 0.46, along) * step(0.66, 0.62, along) + step(0.69, 0.73, along) * step(0.91, 0.87, along), 1)
            light = np.where(along < 0.42, step(-0.28, 0.30, arcs), step(0.30, 0.68, between) * row)
            shown = gold(light, 0.10 + 0.40 * along)
            shown = mix(shown, EDGE, step(0.945, 0.965, along))
            shown = shown * (0.86 + 0.16 * step(0.0, 0.35, along))[..., None]     # darker where it leaves the flank
            if name == "pelvic":
                # what the tail stalk hides from above is bare from below, like the belly it goes on from
                d, x = (xs + 0.5 - LAYOUT[name][0]) / DENSITY + sheet.low[0], sheet.high[1] - (ys + 0.5 - LAYOUT[name][1]) / DENSITY
                hidden = np.interp(d, RINGS[:, 0], RINGS[:, 3]) - np.interp(d, [44, 48, 62], [9.0, 2.4, 3.2]) - x
                bare = mix(np.broadcast_to(np.array(BELLY, float), shown.shape), BELLY_EDGE, step(48, 62, d))
                shown = mix(shown, bare, step(-0.1, 0.1, hidden))
        else:
            bars = {"caudal": 4.6, "dorsal": 3.4, "anal": 2.0}[name]
            centre = sheet.count / 2 - 0.5
            bend = 0.10 * np.cos(2 * np.pi * ray / 5.5) + (0.12 * np.abs(ray - centre) / centre if name == "caudal" else 0)
            light = step(0.34, 0.66, 0.5 + 0.5 * np.cos(2 * np.pi * (along * bars + bend + 0.6 * wobble)))
            shown = gold(light, 0.55)
            shown = mix(shown, EDGE, 0.8 * step(0.95, 0.97, along))
            shown = shown * (1 - 0.10 * (0.5 + 0.5 * np.cos(2 * np.pi * ray)))[..., None]
        shown = shown * (1 + 0.06 * grain)[..., None]
        wide, there = paintkit.bleed(np.where(inside[..., None], shown, 0), inside, 1)
        colour[inside], alpha[inside] = wide[inside], True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, height, extra=lambda phase: 0.0):
    """Lays the dorsal fin down to a share of its height, turned back so that its root stays in the sloping back."""
    drop, reach = float(top(39.6) - top(50.5)), 50.5 - 39.6
    angle = np.degrees(np.arctan(drop / reach) - np.arctan(height * drop / reach))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1))
    clip.rotate("dorsal_fin_1", lambda phase: (-angle, 0, extra(phase)))


def animations():
    sine, clips = animkit.sine, {}
    lift = lambda phase, lag=0.0: 0.5 + 0.5 * sine(phase, 1, lag)   # the fins lie on the ground: their edge only ever goes up

    # Holding on to a stone: the edges of the pectoral fins ripple, the mouth grazes, the tail gives a little in the current.
    idle = animkit.Clip(2.5, 40)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 60)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 5.0 * (0.5 + 0.5 * sine(phase, 2, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 1.5 * (0.5 + 0.5 * sine(phase, 2, l + 90))))
    idle.track("jaw", "scale", lambda phase: (1 + 0.08 * sine(phase, 2), 1, 1 + 0.12 * sine(phase, 2, 40)))
    fold(idle, 0.60, lambda phase: 1.5 * sine(phase, 1, 60))
    animkit.yaw_wave(idle, [("rear", 1.0, 0), ("tail", 1.8, 50), ("caudal_fin", 3.0, 110)])
    clips["idle"] = idle

    # Creeping and short hops close over the stones: the disc stays level, the tail drives.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -2.5, 0), ("rear", 7.0, 45), ("tail", 11.0, 95), ("caudal_fin", 15.0, 150)])
    fold(swim, 0.60, lambda phase: 2.0 * sine(phase, 1, 90))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 3, s * (2 + 7 * lift(phase, l))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1 + 3 * lift(phase, l + 80))))
    swim.track("root", "position", lambda phase: (0, UNIT * 1.2 * lift(phase, 30), 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, dorsal fin down, the disc drawn in.
    dart = animkit.Clip(0.1667, 12)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 165)])
    fold(dart, 0.28)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 10, sign * -2)).hold(f"pectoral_{side}", "scale", (0.72, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 6, sign * -2)).hold(f"pelvic_{side}", "scale", (0.76, 1, 1))
    dart.hold("root", "position", (0, UNIT * 1.5, 0))
    clips["dart"] = dart

    # Out of the water, on its side: bursts of beats, then a pause with a twitch.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, UNIT * (5.0 + 4.0 * max(0.0, -curl(phase))), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    # what lies under the fish is pressed flat against it, what lies above hangs
    flop.hold("pectoral_left", "scale", (0.12, 1, 1))
    flop.hold("pelvic_left", "scale", (0.14, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 8, -14 + 16 * max(0.0, curl(phase))))
    flop.rotate("pelvic_right", lambda phase: (0, 5, -10 + 10 * max(0.0, curl(phase))))
    fold(flop, 0.45)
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
