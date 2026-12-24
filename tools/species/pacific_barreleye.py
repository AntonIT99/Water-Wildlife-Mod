"""Pacific barreleye (Macropinna microstoma): model, texture and animations.

    python tools/species/pacific_barreleye.py            writes the three asset files
    python tools/species/pacific_barreleye.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the mouth to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance
behind the foremost point, `y` the height above the tip of the snout, which itself lies at SNOUT above the
entity's origin. The outline is measured from a scientific illustration of a fish with its shield intact, the
length of the paired fins from caught ones, the colours from films of living ones.

The shield over the eyes is clear skin, and the only part of the texture that is partly translucent: the game blends
this species as it does jellyfish. It is milky and thin, denser where it joins the head and the nape. As the
game draws the farthest face first, it is a single layer on each side and stays clear of the eyes, which are
solid tubes that stand free inside.
"""
import argparse

import numpy as np
from PIL import Image

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "pacific_barreleye"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.4
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.4           # texels per percent
SNOUT = 19.0            # so that the tips of the anal fin are at the origin
FLIP = np.array([-1.0, 1.0, 1.0])


def z(d):
    return d - 50.0


def ring_of(points):
    return np.array([(w, SNOUT + y, z(d)) for d, y, w in points], float)


# Half rings of the head: middle of the top, rim of the shield, cheek, throat, middle of the underside, as
# (d, height, half width). From the third ring on the top is the floor of the hollow under the shield.
HEAD = [
    [(0.3, 1.3, 0), (0.2, 0.9, 1.4), (0.0, -0.4, 1.9), (0.5, -1.4, 1.4), (0.7, -1.9, 0)],
    [(4.5, 3.5, 0), (4.5, 2.8, 2.6), (4.2, -2.3, 4.1), (4.4, -4.0, 2.8), (4.5, -4.8, 0)],
    [(8.0, 5.0, 0), (8.0, 3.2, 4.8), (8.0, -3.2, 6.0), (8.0, -6.0, 4.0), (8.0, -7.0, 0)],
    [(12.5, 1.4, 0), (12.5, 1.5, 7.3), (12.5, -4.4, 8.0), (12.5, -8.3, 5.3), (12.5, -9.6, 0)],
    [(19.0, 0.4, 0), (19.0, 0.5, 9.2), (19.0, -5.2, 9.6), (19.0, -10.2, 6.4), (19.0, -12.0, 0)],
    [(27.5, 1.5, 0), (28.6, 1.5, 10.5), (28.0, -6.0, 10.2), (27.0, -11.2, 6.6), (26.5, -13.0, 0)],
]
# The shield without its rim: lower and upper side, shoulder, crown. The first ring lies on the snout, the last on the nape. The clear
# skin has a bone of its own, which the game draws after all others, so that nothing behind it is missing.
SHIELD = [
    [(4.5, 3.0, 2.3), (4.5, 3.15, 1.7), (4.5, 3.35, 0.9), (4.5, 3.5, 0)],
    [(8.0, 4.7, 4.8), (8.0, 6.2, 4.3), (8.0, 7.9, 2.6), (8.0, 8.6, 0)],
    [(12.0, 4.8, 7.4), (12.0, 7.9, 6.9), (12.0, 10.9, 5.0), (12.0, 12.3, 0)],
    [(16.5, 4.6, 8.9), (16.5, 8.5, 8.3), (16.5, 12.4, 5.7), (16.5, 13.8, 0)],
    [(21.0, 4.8, 9.7), (21.0, 8.9, 9.0), (21.0, 13.3, 5.9), (21.0, 14.7, 0)],
    [(28.7, 5.2, 10.0), (28.8, 9.0, 9.2), (27.0, 13.8, 5.6), (25.2, 15.4, 0)],
]
# Half rings of the trunk from the middle of the back to the middle of the belly; the fourth point is the widest.
TRUNK = [
    [*SHIELD[-1][:0:-1], *HEAD[-1][1:]],
    [(34.5, 17.2, 0), (34.5, 15.3, 5.6), (34.5, 9.7, 9.9), (34.5, 1.5, 11.3), (34.5, -6.5, 10.5), (34.5, -11.7, 6.6), (34.5, -13.5, 0)],
    [(44.0, 16.4, 0), (44.0, 14.6, 5.3), (44.0, 9.2, 9.5), (44.0, 1.2, 10.9), (44.0, -6.5, 10.0), (44.0, -12.3, 6.0), (44.0, -14.3, 0)],
    [(53.5, 15.6, 0), (53.5, 13.8, 4.6), (53.5, 8.7, 8.2), (53.5, 0.8, 9.4), (53.5, -6.8, 8.4), (53.5, -12.6, 4.8), (53.5, -14.7, 0)],
    [(62.5, 13.6, 0), (62.5, 12.0, 3.7), (62.5, 7.4, 6.5), (62.5, 0.6, 7.4), (62.5, -5.9, 6.4), (62.5, -10.7, 3.6), (62.5, -12.5, 0)],
    [(70.0, 9.9, 0), (70.0, 8.7, 2.8), (70.0, 5.4, 4.8), (70.0, 0.4, 5.4), (70.0, -4.4, 4.6), (70.0, -7.8, 2.6), (70.0, -9.1, 0)],
    [(75.5, 6.9, 0), (75.5, 6.0, 2.1), (75.5, 3.7, 3.5), (75.5, 0.2, 3.9), (75.5, -3.2, 3.3), (75.5, -5.8, 2.0), (75.5, -6.9, 0)],
    [(82.0, 6.4, 0), (82.0, 5.5, 1.5), (82.0, 3.2, 2.4), (82.0, 0.0, 2.6), (82.0, -3.0, 2.3), (82.0, -5.5, 1.4), (82.0, -6.5, 0)],
    [(85.4, 8.4, 0), (86.2, 5.8, 0), (86.6, 3.0, 0), (86.8, 0.1, 0), (86.6, -2.8, 0), (86.2, -5.6, 0), (85.4, -8.2, 0)],
]
JOINTS = {"rear": 3, "tail": 6, "caudal_fin": 7}      # the first ring of each bone behind the body
BACK = ([r[0][0] for r in TRUNK], [r[0][1] for r in TRUNK])
BELLY = ([r[-1][0] for r in TRUNK], [r[-1][1] for r in TRUNK])

# Upright tubes close to each other, longer than wide by the factor `long`; the lens on the upper end is a broad cap with a flat top.
EYE = dict(d=16.6, x=4.0, radius=3.4, long=1.2, foot=0.2, brim=7.7, top=10.4, flat=0.76)


def top(d):
    return np.interp(d, *BACK)


def bot(d):
    return np.interp(d, *BELLY)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    tips = spread([(67.6, 22.2), (71.5, 21.9), (75.2, 19.0), (75.4, 14.6), (73.0, 9.6)], 11)
    return [((d, SNOUT + float(top(d))), (p, SNOUT + q)) for d, (p, q) in zip(np.linspace(57.2, 69.6, 11), tips)]


def anal_rays():
    tips = spread([(67.6, -18.3), (72.0, -18.1), (76.6, -15.6), (78.0, -12.0), (77.0, -8.6)], 11)
    return [((d, SNOUT + float(bot(d))), (p, SNOUT + q)) for d, (p, q) in zip(np.linspace(62.4, 74.6, 11), tips)]


def caudal_rays():
    """Broad, with a narrow notch between two rounded lobes."""
    rays, at = [], [-1, -0.8, -0.5, -0.2, 0, 0.2, 0.5, 0.8, 1]
    for t in np.linspace(-1, 1, 15):    # from the lower lobe to the upper one
        far = np.interp(t, at, [95.6, 98.8, 100.0, 98.0, 92.6, 98.0, 100.0, 98.8, 95.6])
        high = np.interp(t, at, [-12.6, -10.8, -6.6, -2.4, 0.2, 2.8, 7.0, 11.2, 13.0])
        rays.append(((86.4 - 1.0 * t * t, SNOUT + 0.1 + 7.7 * t), (far, SNOUT + high)))
    return rays


def fan_rays(count, base, reach, front, back):
    """A paired fin in its own plane: p runs along the fin, q across it, the leading edge at +q. The rays spread like a hand."""
    rays = []
    for t in np.linspace(1, -1, count):
        angle = np.radians(front if t > 0 else back) * abs(t)
        length = np.interp(t, [-1, -0.6, 0.1, 0.7, 1], reach)
        q = base * t
        rays.append(((0.0, q), (length * np.cos(angle), q + np.sign(t) * length * np.sin(angle))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 7, 10], pad=0.4, embed=1.5),
        "anal": Fin(anal_rays(), [0, 3, 7, 10], pad=0.4, embed=1.5),
        "caudal": Fin(caudal_rays(), [0, 3, 7, 11, 14], pad=0.4, embed=1.5),
        "pectoral": Fin(fan_rays(13, 2.6, [15.0, 20.0, 24.5, 24.0, 21.0], 30, 42), [0, 3, 6, 9, 12], pad=0.4, embed=1.8),
        "pelvic": Fin(fan_rays(9, 1.8, [18.0, 23.0, 26.0, 25.0, 22.0], 17, 24), [0, 3, 6, 8], pad=0.4, embed=1.8),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def across(along, towards):
    """The direction in the plane of a fin that looks most towards a given one."""
    return unit(np.cross(np.cross(along, towards), along))


# Planes of the right paired fins: origin, direction of the fin, direction across it. They are held out almost level.
PAIRED = {}
for _name, _origin, _along, _lead in (("pectoral", (10.4, -5.6, 34.5), (0.80, 0.10, 0.58), (0.5, 0.30, -0.8)),
                                      ("pelvic", (7.0, -10.0, 53.0), (0.66, -0.06, 0.75), (0.7, 0.22, -0.7))):
    PAIRED[_name] = (np.array([_origin[0], SNOUT + _origin[1], z(_origin[2])]), unit(_along), across(unit(_along), _lead))

ADIPOSE = [(77.0, 5.2), (78.6, 5.2), (80.6, 10.2), (78.2, 9.6)]

# Rows of parts on the texture: x, y and the names from the left to the right.
SHELVES = [(2, 2, ["trunk"]), (212, 2, ["head", "shield", "pectoral"]), (212, 134, ["pelvic", "caudal", "dorsal"]), (392, 188, ["anal"]),
           (2, 180, ["wall", "tube", "lens", "adipose", "mouth"]), (50, 214, ["partition"])]


def place_parts(size):
    at = {}
    for x, y, names in SHELVES:
        for name in names:
            at[name] = np.array([x, y], float)
            x += int(np.ceil(size[name][0])) + 4
    return at


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda i: (0.0, SNOUT + (TRUNK[i][0][1] + TRUNK[i][-1][1]) / 2, z(TRUNK[i][3][0]))
    model.bone("root", None, (0, SNOUT, 0))
    model.bone("body", "root", (0, SNOUT, z(36)))
    for name, parent in (("rear", "body"), ("tail", "rear"), ("caudal_fin", "tail")):
        model.bone(name, parent, middle(JOINTS[name]))
    model.bone("jaw", "body", (0, SNOUT + HEAD[1][2][1], z(HEAD[1][2][0])))
    model.bone("dorsal_fin_2", "rear", (0, SNOUT + float(top(57.2)), z(57.2)))
    model.bone("anal_fin", "rear", (0, SNOUT + float(bot(62.4)), z(62.4)))
    model.bone("head_clear", "body", (0, SNOUT, z(16)))     # drawn after all others
    for name, (origin, _, _) in PAIRED.items():
        model.bone(f"{name}_left", "body", origin * FLIP)
        model.bone(f"{name}_right", "body", origin)
    body, jaw = model.mesh("body"), model.mesh("jaw")

    trunk = Loft([ring_of(r) for r in TRUNK], DENSITY, anchor=3)
    head = Loft([ring_of(r) for r in HEAD], DENSITY, anchor=1)
    rims = [r[1] for r in HEAD]
    rim = lambda d: (d, *(float(np.interp(d, [p[0] for p in rims], [p[axis] for p in rims])) for axis in (1, 2)))
    shield = Loft([ring_of([rim(r[0][0] if r is not SHIELD[-1] else rims[-1][0]), *r]) for r in SHIELD], DENSITY, anchor=0)
    parts = fins()
    lofts = {"trunk": trunk, "head": head, "shield": shield}
    size = {name: loft.bounds()[1] - loft.bounds()[0] for name, loft in lofts.items()}
    size.update({name: fin.size(DENSITY) for name, fin in parts.items()})
    size.update(wall=(12 * DENSITY, 17 * DENSITY), tube=(74, 28), lens=(26, 26), mouth=(6, 6), partition=(8, 8), adipose=(8, 20))
    at = place_parts(size)
    corners = {name: at[name] - loft.bounds()[0] for name, loft in lofts.items()}

    def patch(count=4):
        x, y = at["mouth"]
        return [(x + 1.5, y + 1.5), (x + 4.5, y + 1.5), (x + 4.5, y + 4.5), (x + 1.5, y + 4.5)][:count]

    # Trunk.
    bones = ["body", "body", "body", "rear", "rear", "rear", "tail", "caudal_fin"]
    for i, k, side, points, flat, attrs in trunk.quads():
        heart = (0, SNOUT + np.clip(np.mean([p[1] for p in points]) - SNOUT, -4, 4), np.mean([p[2] for p in points]))
        model.mesh(bones[i]).add(points, [uv + corners["trunk"] for uv in flat], inside=heart, island="trunk", attrs=attrs, mirrored=side < 0)
    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for name, i in JOINTS.items():
        chosen = range(7) if name == "rear" else [0, 2, 3, 4, 6]
        ring, flat = trunk.rings[i][list(chosen)], trunk.flat[i][list(chosen)] + corners["trunk"]
        centre = np.array([0, ring[:, 1].mean(), 0])
        inner = (ring - centre) * (0.75, 0.9, 1) + centre - (0, 0, 2.6)
        for k in range(len(chosen) - 1):
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                                     [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=(0, centre[1], ring[0, 2]), island="trunk", mirrored=True)

    # Head: snout, cheeks and throat, and the floor of the hollow. The lower jaw is the underside of the first segment.
    for i, k, side, points, flat, attrs in head.quads():
        heart = (0, SNOUT + (-1.5 if i == 0 else -3.0), np.mean([p[2] for p in points]))
        (jaw if i == 0 and k >= 2 else body).add(points, [uv + corners["head"] for uv in flat], island="head", attrs=attrs, mirrored=side < 0,
                                                 **(dict(outward=(0, 1, 0)) if k == 0 else dict(inside=heart)))
    tip, hinge = head.rings[0], head.rings[1]
    middle_lip = np.array([0, tip[2][1], tip[2][2]])
    for side in (1, -1):
        for mesh, points, rows in ((body, [tip[0], tip[1], tip[2], middle_lip], (0, 1, 2, 2)), (jaw, [middle_lip, tip[2], tip[3], tip[4]], (2, 2, 3, 4))):
            mesh.add([p * (side, 1, 1) for p in points], [head.flat[0][j] + corners["head"] + (1, 0) for j in rows], outward=(0, 0, -1), island="head", mirrored=True)
    for mesh, up in ((body, -1), (jaw, 1)):
        mesh.add([tip[2], tip[2] * FLIP, hinge[2] * FLIP, hinge[2]], patch(), outward=(0, up, 0), island="mouth")
    body.add([hinge[2], hinge[2] * FLIP, hinge[3] * FLIP, hinge[3]], patch(), outward=(0, 0, -1), island="mouth")

    # The nape, which closes the hollow behind: the dark skin of the trunk begins here.
    nape = trunk.rings[0]
    centre = head.rings[-1][0]
    wall = lambda p: at["wall"] + (p[0] * DENSITY + 1, (SNOUT + 15.8 - p[1]) * DENSITY + 1)
    for side in (1, -1):
        for points in ([centre, nape[3], nape[2], nape[1]], [centre, nape[1], nape[0]]):
            body.add([p * (side, 1, 1) for p in points], [wall(p) for p in points], outward=(0, 0, -1), island="wall",
                     attrs=[tuple(p) for p in points], mirrored=side < 0)

    # The shield.
    for i, k, side, points, flat, attrs in shield.quads():
        model.mesh("head_clear").add(points, [uv + corners["shield"] for uv in flat], inside=(0, SNOUT, np.mean([p[2] for p in points])), island="shield", attrs=attrs, mirrored=side < 0)

    add_eyes(body, at, 8)
    # the pale partition between the tubes
    front, back = (z(EYE["d"] + s * 3.0) for s in (-1, 1))
    body.add([(0, SNOUT + y, along) for y, along in ((1, front), (1, back), (EYE["top"] - 0.6, back), (EYE["top"] - 0.6, front))],
             [at["partition"] + p for p in ((2, 2), (6, 2), (6, 6), (2, 6))], outward=(-1, 0, 0), island="partition")

    # Fins.
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=at[name], island=name, **midline)
    for name, (origin, along, over) in PAIRED.items():
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, over, DENSITY, at[name], name, outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")
    model.mesh("tail").add([(0, SNOUT + y, z(d)) for d, y in ADIPOSE], [at["adipose"] + p for p in ((1, 17), (6, 17), (6, 1), (1, 1))], outward=(-1, 0, 0), island="adipose")

    add_far(model, trunk, head, shield, corners, at, wall, nape, centre)
    return to_size(model), parts, at


def add_eyes(mesh, at, count):
    """Two upright tubes, each closed above by its lens. From afar they have four sides."""
    angles = np.radians((np.arange(count) + 0.5) * 360 / count)
    centre = np.array([EYE["x"], SNOUT, z(EYE["d"])])

    def circle(share, y):
        r = EYE["radius"] * share
        return [centre + (r * np.cos(a), y, r * np.sin(a) * EYE["long"]) for a in angles]

    def add(points, uvs, side, **more):
        mesh.add([p * (side, 1, 1) for p in points], uvs, mirrored=side < 0 or count < 8, **more)

    foot, brim, cap = circle(0.90, EYE["foot"]), circle(1.0, EYE["brim"]), circle(EYE["flat"], EYE["top"])
    place = lambda p: (p - centre)[[0, 2]] / (1, EYE["long"]) / EYE["radius"]
    lens = lambda points: dict(uvs=[at["lens"] + 13 + place(p) * 11.5 for p in points], island="lens", attrs=[tuple(place(p)) for p in points])
    for side in (1, -1):
        heart = (centre + (0, 4, 0)) * (side, 1, 1)
        for j in range(count):
            n = (j + 1) % count
            u = [at["tube"][0] + 1 + 72 * s / count for s in (j, j + 1)]
            v = [at["tube"][1] + 1, at["tube"][1] + 26]
            add([brim[j], brim[n], foot[n], foot[j]], [(u[0], v[0]), (u[1], v[0]), (u[1], v[1]), (u[0], v[1])], side, inside=heart,
                island="tube", attrs=[(j, 0), (j + 1, 0), (j + 1, 1), (j, 1)])
            quad = [brim[j], brim[n], cap[n], cap[j]]
            add(quad, side=side, inside=heart, **lens(quad))
        for chosen in ([(0, 1, 2, 3)] if count < 8 else [(0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)]):
            quad = [cap[j] for j in chosen]
            add(quad, side=side, outward=(0, 1, 0), **lens(quad))


def add_far(model, trunk, head, shield, corners, at, wall, nape, centre):
    """The simple version: the trunk as for every fish; the head with its hollow and the tubes by hand."""
    nothing = [(np.zeros(3), (0, 0))] * 4     # the eyes come below
    stretches = {"body": (0, 3), "rear": (3, 6), "tail": (6, 7), "caudal_fin": (7, 8)}
    model.add_far(trunk, corners["trunk"], stretches, mouth=0, lip=3, eye=nothing, keep=("caudal",), without=("jaw",), tolerance=0.034)
    mesh = model.far["body"]
    # The floor of the hollow is cut into shorter pieces, for the sake of the order in which the game draws them.
    for a, b, stripes in ((0, 2, ((0, 1), (1, 2), (2, 4))), (2, 5, ((1, 2), (2, 4))), (2, 3, ((0, 1),)), (3, 4, ((0, 1),)), (4, 5, ((0, 1),))):
        for k, m in stripes:
            for side in (1, -1):
                pairs = [(a, k), (b, k), (b, m), (a, m)]
                mesh.add([head.rings[i][j] * (side, 1, 1) for i, j in pairs], [head.flat[i][j] + corners["head"] for i, j in pairs], island="head", mirrored=True,
                         **(dict(outward=(0, 1, 0)) if k == 0 else dict(inside=(0, SNOUT - 3, head.rings[a][0][2] + 4))))
    for side in (1, -1):
        points = [centre, nape[3], nape[1], nape[0]]
        mesh.add([p * (side, 1, 1) for p in points], [wall(p) for p in points], outward=(0, 0, -1), island="wall", mirrored=True)
    clear = model.far["head_clear"] = Mesh()
    # The shield with half the rings; its rim follows that of the simpler head.
    kept = (0, 2, 3, 5)
    rings = {i: shield.rings[i].copy() for i in kept}
    ends = [head.rings[i][1] for i in (0, 2, 5)]
    for ring in rings.values():
        ring[0, :2] = [np.interp(ring[0, 2], [p[2] for p in ends], [p[axis] for p in ends]) for axis in (0, 1)]
    for a, b in zip(kept, kept[1:]):
        for k, m in ((0, 2), (2, 3), (3, 4)):
            pairs = [(a, k), (b, k), (b, m), (a, m)]
            for side in (1, -1):
                clear.add([rings[i][j] * (side, 1, 1) for i, j in pairs], [shield.flat[i][j] + corners["shield"] for i, j in pairs],
                         inside=(0, SNOUT, (rings[a][0, 2] + rings[b][0, 2]) / 2), island="shield", mirrored=True)
    add_eyes(mesh, at, 4)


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

SKIN = ([0.0, 0.25, 0.6, 1.0], [(68, 44, 38), (92, 60, 49), (94, 62, 51), (70, 48, 43)])      # from the back to the belly
GLINT = (244, 248, 255)
GLASS = (196, 210, 238)     # milky, between white and blue
GREY = (188, 194, 200)


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def scales(long=11.0, high=12):
    """Large rounded scales in shifted rows, texel by texel: how many texels ahead of the next free edge, and a random number for each scale."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    front, number = np.full(ys.shape, 1e9), np.zeros(ys.shape)
    for shift, offset in ((0, 0.0), (high // 2, long / 2)):
        line = (ys + shift) // high
        v = ((ys + shift) % high - (high - 1) / 2) / (high / 2)
        x = xs - offset + 0.5 - long * 0.62 * np.sqrt(np.clip(1 - v * v, 0, 1))     # the free edge is an arc
        ahead = np.mod(-x, long)
        nearer = ahead < front
        front = np.where(nearer, ahead, front)
        number = np.where(nearer, cell_random(np.floor(x / long), line * 2 + (shift > 0), 3), number)
    return front, number


def paint_trunk(attrs):
    _, y, d, _, _, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    colour = ramp(t, *SKIN)
    front, number = scales()
    colour = colour * (0.90 + 0.22 * number)[..., None]
    colour = mix(colour, (128, 92, 76), 0.30 * ((front >= 1) & (front < 3)))
    colour = mix(colour, (42, 28, 27), 0.42 * (front < 1))
    # a dull silver sheen where scales are still whole, high on the flank
    sheen = np.exp(-((t - 0.24) / 0.09) ** 2) * step(29, 36, d) * step(72, 56, d) * step(0.35, 0.7, noise(d * 0.22, y * 0.3, 7))
    colour = mix(colour, (160, 150, 150), 0.45 * sheen * (front >= 1))
    # lateral line
    line = np.abs(y - np.interp(d, [28, 45, 60, 85], [3.2, 1.6, 0.6, 0.0]))
    colour = mix(colour, (56, 38, 34), 0.55 * (line < 0.22) * (d > 30))
    # dark where the skin begins behind the shield, and thin over the root of the tail fin
    colour = mix(colour, (56, 38, 35), 0.7 * step(30.5, 28.0, d))
    return mix(colour, (122, 94, 76), 0.6 * step(83.2, 85.0, d))


def paint_head(attrs):
    x, y, d, k = (attrs[..., i] for i in range(4))
    d, y = d + 50, y - SNOUT
    rim = np.interp(d, [r[1][0] for r in HEAD], [r[1][1] for r in HEAD])
    line = np.interp(d, [0, 4.4, 12, 20, 25, 27.5], [-0.6, -2.8, -5.4, -7.0, -6.0, -3.0])       # lower edge of the pale face
    mottle = noise(d * 0.45, y * 0.45, 4) - 0.5
    # face: greyish white, bluer below the shield, smudged with dark
    face = mix(plain(GREY, d), (150, 166, 196), step(6.0, 0.0, rim - y) * step(7, 14, d))
    face = mix(face, (92, 88, 96), 0.55 * step(0.08, 0.36, mottle))
    throat = mix(plain((98, 72, 62), d), (72, 52, 48), step(-5, -12, y))
    throat = throat * (1 + 0.25 * mottle)[..., None]
    colour = mix(face, throat, step(0.6, -0.6, y - line + 2.0 * mottle))
    colour = mix(colour, (64, 46, 43), 0.8 * step(24.4, 26.6, d + 0.035 * (y + 3) ** 2))       # gill cover
    # lips and the cleft of the mouth
    colour = np.where(((d < 1.5) & (k > 0.9))[..., None], (150, 138, 128), colour)
    colour = np.where((polyline_distance(d, y, [(-0.2, -0.4), (4.3, -2.3)])[0] < 0.28)[..., None], (38, 32, 36), colour)
    # floor of the hollow: dark and bluish, so that the lenses stand out against it; the ridge of the snout is pale
    floor = mix(plain((70, 78, 108), d), (38, 40, 58), step(6.0, 2.0, np.abs(x)))
    floor = mix(floor, (156, 160, 172), step(9.2, 7.4, d))
    colour = np.where((k < 0.93)[..., None], floor, colour)
    # nostril: a dark round pit, what everybody takes for the eye
    nostril = np.hypot(d - 6.0, y - 1.0)
    side = k >= 0.93
    colour = np.where(((nostril < 1.75) & side)[..., None], (208, 212, 218), colour)
    return np.where(((nostril < 1.15) & side)[..., None], (22, 20, 26), colour)


def paint_wall(attrs):
    x, y = attrs[..., 0], attrs[..., 1] - SNOUT
    colour = ramp(step(1.5, 15.6, y), [0, 0.5, 1], [(66, 60, 76), (62, 46, 48), (86, 60, 52)])
    return colour * (0.9 + 0.2 * noise(x * 0.6, y * 0.6, 9))[..., None]


def paint_shield(attrs):
    """Milky clear skin. Returns its colour and its alpha, which stays well above the 26 below which the game drops a pixel."""
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    s = np.interp(k, [0, 1, 2, 3, 4], [0, 4.2, 8.2, 13.0, 19.0])     # way round the shell from the rim, in percent of the length
    edge = np.interp(k, [0, 1, 2, 3, 4], [28.6, 28.7, 28.8, 27.0, 25.2])     # where the skin of the nape begins
    away = np.minimum(np.minimum(s, edge - d), 1.2 * (d - 5.5))
    alpha = 52 + 60 * np.clip(1 - away / 4.2, 0, 1) ** 1.6
    # two soft reflections: a broad one on the upper back edge and a faint one in front
    light = np.zeros(np.shape(d))
    for places, breadth, strength in (([(20.6, 13.6), (23.4, 12.8)], 1.7, 1.0), ([(9.6, 10.4), (11.6, 11.8)], 1.1, 0.55)):
        light = np.maximum(light, strength * np.exp(-(polyline_distance(d, s, places)[0] / breadth) ** 2))
    return mix(plain(GLASS, d), GLINT, light), alpha + (168 - alpha) * light


def paint_tube(attrs):
    """The wall of the eye: dark, with a dull blue sheen."""
    a, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(t, [0, 0.15, 0.5, 1.0], [(36, 46, 48), (50, 62, 82), (40, 48, 68), (30, 32, 46)])
    return mix(colour, (96, 112, 138), 0.35 * step(0.5, 0.8, noise(a, t * 3, 5)))


def paint_lens(attrs):
    """Moss green pigment, darker at the brim."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = ramp(np.hypot(a, b), [0, 0.5, 0.78, 1.0], [(134, 172, 96), (114, 156, 82), (92, 136, 70), (62, 100, 56)])
    return np.where((np.maximum(np.abs(a - 0.25), np.abs(b + 0.30)) < 0.16)[..., None], (206, 228, 176), colour)


PALE = ([0.0, 0.25, 1.0], [(134, 102, 82), (166, 146, 132), (198, 196, 196)])
DARK = ([0.0, 0.3, 1.0], [(88, 60, 50), (116, 88, 76), (148, 134, 130)])


def paint_fin(m, colours, closed):
    """Rays with clear membrane between them, which stays closed near the root and where a gap would be too narrow."""
    colour = ramp(m.along, *colours)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    half = 0.40
    colour = mix(colour, colour * (0.82, 0.83, 0.88), near >= half)
    return colour, m.inside & (m.along <= 1 - 0.06 * cell_random(m.cell, 0, 2)) & ((near < half) | (m.gap < 1.3) | (m.along < closed + 0.16 * (cell_random(m.cell, 1, 2) - 0.5)))


def paint(model, parts, at):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("trunk", paint_trunk), ("head", paint_head), ("wall", paint_wall), ("tube", paint_tube), ("lens", paint_lens)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, width, height, value in (("mouth", 6, 6, (70, 54, 58)), ("adipose", 8, 20, (150, 134, 124)), ("partition", 8, 8, (150, 158, 184))):
        x, y = at[name].astype(int)
        colour[y:y + height, x:x + width], alpha[y:y + height, x:x + width] = value, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, colours, closed in (("dorsal", PALE, 0.45), ("anal", PALE, 0.45), ("caudal", PALE, 0.45), ("pectoral", DARK, 0.52), ("pelvic", DARK, 0.52)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = paint_fin(place, colours, closed)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    alpha = np.where(alpha, 255.0, 0.0)
    mask, attrs = paintkit.bake(faces, "shield", WIDTH, HEIGHT)
    glass, thickness = paint_shield(attrs)
    # also the texels just beyond the edge, or a seam would open along the rim
    glass, wide = paintkit.bleed(np.dstack([glass, thickness]), mask, 2)
    colour[wide], alpha[wide] = glass[wide][:, :3], glass[wide][:, 3]
    return colour, alpha


def save(path, colour, alpha):
    """As paintkit.save, but it keeps the alpha of the shield."""
    picture = np.clip(np.rint(np.dstack([colour, alpha])), 0, 255).astype(np.uint8)
    picture[picture[..., 3] == 0] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture, "RGBA").save(path)


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine
    sides = (("right", 1), ("left", -1))

    # Hanging motionless in the water, held by the broad fins, which hardly move.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("rear", 0.5, 30), ("tail", 0.9, 80), ("caudal_fin", 2.2, 130)])
    for side, s in sides:
        idle.rotate(f"pectoral_{side}", lambda phase, s=s: (1.5 * sine(phase, 1, 60), s * 2 * sine(phase, 1, 90), s * 3.5 * sine(phase, 1, 15 * s)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=s: (0, s * 1.5 * sine(phase, 1, 150), s * 2.5 * sine(phase, 1, 120 + 15 * s)))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * sine(phase, 1, 90), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase), 0))
    clips["idle"] = idle

    # Gentle cruising, a beat and a half a second; the stout trunk stays stiff.
    swim = animkit.Clip(1.3333, 48)
    animkit.yaw_wave(swim, [("body", 1.2, 0), ("rear", 4.0, 50), ("tail", 7.0, 100), ("caudal_fin", 10.0, 150)], cycles=2)
    for side, s in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * (14 + 3 * sine(phase, 1, 90)), s * (2 + 5 * sine(phase, 1))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=s: (0, s * (10 + 2 * sine(phase, 1, 60)), s * 4 * sine(phase, 1, 120)))
    clips["swim"] = swim

    # Fleeing: five beats a second, the fins half folded.
    dart = animkit.Clip(0.4, 24)
    animkit.yaw_wave(dart, [("body", 3.0, 0), ("rear", 9.0, 50), ("tail", 13.0, 100), ("caudal_fin", 16.0, 150)], cycles=2)
    for side, s in sides:
        dart.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * 34, s * (-4 + 3 * sine(phase, 2))))
        dart.rotate(f"pelvic_{side}", lambda phase, s=s: (0, s * 26, s * 2 * sine(phase, 2, 90)))
    dart.hold("dorsal_fin_2", "rotation", (-16, 0, 0))
    dart.hold("anal_fin", "rotation", (14, 0, 0))
    clips["dart"] = dart

    # Out of the water: on its side, bursts in which head and tail curl up and slap back, then a short pause.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (12.0 - SNOUT + 4.0 * abs(curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -17), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 5 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 40 - 10 * max(0.0, curl(phase)), 0))
    flop.hold("pelvic_right", "rotation", (0, 36, 0))
    # the fins of the lower side lie flat against the body, not in the ground
    flop.hold("pectoral_left", "rotation", (0, -46, -75))
    flop.hold("pelvic_left", "rotation", (0, -40, -75))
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
    return colour, np.where(alpha, 255, 0)


def check_layout(model):
    for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts, places = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, places)))
    check_layout(fish)
