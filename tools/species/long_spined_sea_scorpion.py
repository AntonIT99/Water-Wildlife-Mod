"""Long-spined sea scorpion (Taurulus bubalis): model, texture and animations.

    python tools/species/long_spined_sea_scorpion.py            writes the three asset files
    python tools/species/long_spined_sea_scorpion.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size. Everything below is written in hundredths of the total length and
brought to size at the end: `d` is the distance behind the tip of the upper lip, `y` the height above the ground
the fish lies on. Proportions are measured on Day's plate of the species from the side, on a fish photographed
from above and on portraits: head 34 % of the length, greatest depth 20 %, width over the front gill covers 26 %, tail
stalk 5 %, first dorsal fin from 28 to 48 %, second from 50 to 73 %, tail fin 19 %.

What tells it from the shorthorn sculpin: the long spine of the front gill cover, which reaches below the first
dorsal fin, larger eyes standing out over a short steep snout, a head that narrows to that snout, white flaps at
the corners of the mouth, and pale fins with neat rows of red-brown marks.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "long_spined_sea_scorpion"
WIDTH, HEIGHT = 256, 256
SIZE = 14 * 0.16 / 100  # units per hundredth of the length
DENSITY = 2.85          # texels per hundredth: a texel is about half a millimetre of fish
EYE_DENSITY = 4.2


def z(d):
    return d - 50.0


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (28, 19.8, 0.9, 11.3),
    (33, 20.2, 0.9, 11.0),
    (38, 19.8, 0.9, 10.2),
    (46, 17.9, 1.2, 8.2),
    (54, 15.9, 2.7, 6.1),
    (64, 13.9, 5.1, 4.1),
    (75, 12.5, 7.4, 2.3),
    (83, 12.4, 7.6, 1.5),
])
JOINTS = (54, 75, 80.5)     # body | rear | tail | caudal fin
AXIS = 10.0                 # height of the middle of the tail
# Cross-sections of the trunk: for the points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Widest low down, for the fish lies on its belly.
BODY_SHAPE = [(0.34, 0.030), (0.70, 0.150), (0.94, 0.36), (1.00, 0.60), (0.86, 0.86), (0.48, 0.985)]
TAIL_SHAPE = [(0.42, 0.040), (0.80, 0.190), (1.00, 0.42), (0.98, 0.62), (0.78, 0.85), (0.42, 0.970)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of
# the snout on the plane of symmetry. Point 2 is the rim over the eye, higher than the hollow between the eyes; 3 the
# ridge from under the eye to the long spine; from 4 to 5 goes the upper lip, behind the mouth the cheek.
HEAD = [
    [(4.4, 0, 11.6), (3.2, 0, 10.5), (2.1, 0, 9.3), (1.0, 0, 8.3), (0.5, 0, 7.6), (0.0, 0, 5.9), (2.0, 0, 6.0), (3.5, 0, 6.2)],
    [(5.2, 0, 12.6), (5.1, 2.1, 12.5), (4.6, 3.6, 11.3), (3.7, 4.9, 9.2), (3.0, 5.7, 7.2), (2.6, 6.3, 5.0), (3.2, 3.0, 5.2), (3.6, 0, 5.4)],
    [(7.4, 0, 14.0), (7.4, 1.9, 14.6), (7.2, 4.1, 15.9), (7.4, 7.4, 10.7), (8.4, 8.6, 7.0), (10.0, 9.5, 3.4), (10.0, 5.0, 3.4), (10.0, 0, 3.4)],
    # behind the eye and the corner of the mouth: the last points are the throat
    [(14.9, 0, 16.4), (14.9, 2.1, 17.0), (14.9, 4.8, 17.9), (14.6, 9.4, 12.5), (13.8, 10.7, 8.4), (12.8, 10.6, 3.9), (11.6, 7.0, 1.5), (11.2, 0, 1.2)],
    # edge of the preopercle, then the crease behind it
    [(24.0, 0, 18.5), (24.0, 2.7, 19.0), (23.6, 5.7, 18.2), (24.2, 11.3, 13.2), (24.6, 13.0, 8.8), (22.8, 12.6, 4.2), (18.6, 9.0, 1.4), (16.8, 0, 1.0)],
    [(24.0, 0, 18.5), (24.0, 2.7, 19.0), (23.6, 5.7, 18.2), (25.0, 10.1, 13.2), (25.6, 11.4, 8.8), (23.8, 11.3, 4.2), (19.4, 8.6, 1.4), (17.4, 0, 1.0)],
    # edge of the gill cover
    [(30.6, 0, 20.1), (30.6, 3.5, 19.5), (30.6, 7.2, 17.6), (32.4, 10.6, 14.2), (34.4, 11.8, 9.8), (31.0, 11.8, 4.6), (25.6, 8.8, 1.4), (22.0, 0, 0.9)],
]
STEP = (0, 0, 0, 1.0, 1.3, 1.2, 0.6, 0)  # how far the gill cover stands out from the shoulder
CORNER, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL = 3, 4, 6, 10, 12


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0, 0), *shape, (0, 1)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring], float) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail ends as a wedge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.6, 1.2, 2.2, 3.0, 3.0, 2.2, 1.2, 0.6)
    return [
        *head,
        shoulder,
        section([37, 37, 37.4, 38.6, 40, 38.6, 36, 34.5], BODY_SHAPE),
        section([45, 45, 45, 45.6, 46.2, 45.6, 44.5, 44], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(64, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        end,
    ]


EYE = dict(d=11.0, y=14.3, radius=3.4)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_BOX = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (2, 112), "dorsal_1": (78, 112), "dorsal_2": (150, 112), "caudal": (78, 166), "anal": (146, 166),
          "pelvic": (146, 208), "jaw": (2, 218), "eye": (218, 208), "mouth": (240, 180), "gills": (248, 180), "flap": (240, 188), "spike": (240, 112)}
PATCH = 6        # side of the plain patches
SPIKE = (8, 34)  # width and length of the texture of the long spine


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 8
PECTORAL_RAYS = 15


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.linspace(28.8, 47.0, SPINES)
    lengths = [8.6, 10.4, 10.9, 10.6, 9.8, 8.6, 6.9, 4.6]
    angles = np.radians([2, 9, 16, 23, 30, 37, 45, 54])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(53.5, 23.6), (55.5, 25.6), (58.5, 26.3), (63, 25.6), (68, 23.6), (73, 20.6), (77.2, 17.4), (78.0, 15.4)], 12)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(50.2, 73, 12), tips)]
    # nine soft rays, laid back along the ground
    tips = along_contour([(58.5, 0.3), (63, 0.2), (68, 0.3), (73, 1.0), (77, 2.6), (78, 4.4)], 9)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(55, 72.5, 9), tips)]
    # Tail fin: small, its edge almost straight with rounded corners.
    half = along_contour([(100, 0), (99.8, 3.0), (99.2, 5.6), (98.0, 7.2), (95.6, 7.9), (92.5, 7.3)], 6)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((81.6, AXIS + 2.1 * s), t) for s, t in zip(np.linspace(-1, 1, 11), tips)]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `add_pectoral` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [56, -76]))
    reach = np.interp(share, [0.0, 0.12, 0.28, 0.45, 0.62, 0.80, 1.0], [15.0, 18.6, 21.2, 21.6, 20.4, 17.6, 12.5])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(4.6, -4.6, PECTORAL_RAYS), turn, reach)]
    pelvic = [((0.0, q), tip) for q, tip in zip((0.9, 0.3, -0.3, -0.9), ((10.5, 1.7), (13.5, 0.8), (13.0, -0.6), (10.0, -1.5)))]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 5, 7], embed=1.4, pad=0.6),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11], embed=1.4, pad=0.6),
        "anal": Fin(anal[::-1], [0, 2, 5, 8], embed=1.4, pad=0.5),
        "caudal": Fin(caudal, [0, 2, 5, 8, 10], embed=2.4, pad=0.5),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11, 14], embed=1.3, pad=0.6),
        "pelvic": Fin(pelvic, [0, 1, 3], embed=1.2, pad=0.5),
    }


# The right pectoral: its base runs down behind the gill cover, its middle ray points `ALONG`, and the
# upper rays lie towards `ACROSS`. Rays that would reach below the ground are laid flat on it.
PECTORAL_ORIGIN = np.array([9.8, 7.2, z(35.0)])
PECTORAL_BASE = unit([-0.08, 1.0, 0.24])
PECTORAL_ALONG = unit([0.80, 0.02, 0.60])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.18, 0.55, 0.80]), PECTORAL_ALONG))
GROUND = 0.4
# The pelvics are splayed on the ground under the belly.
PELVIC_ORIGIN = np.array([4.6, 1.3, z(32.0)])
PELVIC_ALONG = unit([0.46, -0.055, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.16, 0]), PELVIC_ALONG))

# The lower jaw, a little shorter than the upper. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, the crease under it, middle of the chin.
JAW = [
    [(3.0, 0, 5.4), (0.7, 0, 5.8), (1.3, 0, 3.6), (3.0, 0, 2.3)],
    [(4.4, 0, 4.6), (3.0, 6.0, 5.0), (3.7, 5.5, 2.7), (5.4, 0, 1.5)],
    [(12.6, 0, 2.6), (10.8, 9.2, 3.5), (11.2, 8.4, 1.6), (12.4, 0, 1.1)],
]
JAW_PIVOT = np.array([0.0, 3.6, z(12.0)])


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 8), range(0, 6), sides=(1,)):
        for corners in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[i] for i in corners])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-6:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry and would fold over itself; on the texture it gets the way it has on the animal in front of ring 1."""
    for k in range(len(loft.rings[0])):
        dx, dy, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k] = loft.flat[1][k] - (np.hypot(np.hypot(dx, dz), dy) * loft.density, 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 10, 0))
    body = model.bone("body", "root", (0, 10, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    model.bone("caudal_fin", "tail", (0, AXIS, z(81.5)))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(28.8)), z(28.8)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(52)), z(52)))
    model.bone("anal_fin", "rear", (0, float(bot(55)), z(55)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (5 if i == 0 else 0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail
        if i < CORNER and k >= LIP:     # the palate, in one piece from the lip to the middle
            if k == LIP:
                flip = (side, 1, 1)
                a, b = loft.rings[i], loft.rings[i + 1]
                body.add([a[LIP] * flip, b[LIP] * flip, b[-1] * flip, a[-1] * flip], patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.8 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([f[1:] for f in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for p in points])) + (1.5 if k == 2 else 0), float(np.mean([p[2] for p in points])) + (4 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a six-sided dome under the rim of the brow, looking sideways and up.
    corners = [loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))]
    centre, normal, _, _ = frame_of(corners)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_BOX / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.35) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.74, a, 1.35) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    add_spines(model, loft, patch)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, len(loft.rings) - 1)},
                  mouth=CORNER, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 1.5)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("long_spine",), without=("jaw", "pelvic_left", "pelvic_right"), tolerance=0.024)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    bring_to_size(model)
    return model, parts


def add_spines(model, loft, patch):
    """The long spine of the front gill cover as a slender pyramid, the small ones as single faces seen from both of their sides."""
    body = model.mesh("body")
    u, v = LAYOUT["spike"]
    foot, tip = v + SPIKE[1] - 0.5, v + 0.6
    at = lambda d, y, out=-0.5: np.array([wall(loft, d, y) + out, y, z(d)])
    p = lambda d, x, y: np.array([x, y, z(d)], float)

    # It rises from the upper corner of the preopercle and ends below the first spines of the dorsal fin.
    base = [at(22.6, 13.6, -0.4), at(22.0, 10.9, -0.4), at(21.4, 12.3, -0.2) + (1.5, 0, 1.6)]
    point = p(35.2, 14.6, 17.6)
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        centre = np.mean(base, axis=0) * flip
        for a, b in ((0, 2), (2, 1), (1, 0)):
            body.add([base[a] * flip, base[b] * flip, point * flip], [(u + 0.5, foot), (u + SPIKE[0] - 0.5, foot), (u + SPIKE[0] / 2, tip)],
                     inside=centre + (point * flip - centre) * 0.3, island="long_spine", mirrored=True)

    def thorn(*points):
        for side in (1, -1):
            corners = [q * (side, 1, 1) for q in points]
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            body.add(corners, [(u + 1, foot), (u + SPIKE[0] - 1, foot), (u + SPIKE[0] / 2, foot - 7)],
                     outward=normal if normal[1] > 0 else -normal, island="spike", mirrored=True)  # lit from above, as the skin around it

    thorn(at(23.6, 9.4), at(23.4, 7.4), at(23.6, 8.2) + (2.0, -0.6, 3.6))   # second spine of the preopercle
    thorn(at(22.6, 6.0), at(21.6, 4.2), at(22.4, 5.0) + (1.7, -1.5, 1.2))   # third, pointing down
    thorn(p(4.6, 1.5, 11.6), p(6.6, 1.7, 13.4), p(6.4, 2.2, 15.2))          # over the nostril
    thorn(p(13.4, 4.5, 17.2), p(15.2, 4.6, 17.5), p(15.8, 5.0, 19.0))       # behind the brow
    thorn(p(23.4, 4.8, 18.2), p(25.6, 5.0, 18.5), p(27.0, 5.4, 20.2))       # on the nape
    for side in (1, -1):  # the flap of skin at the corner of the mouth
        flip = np.array([side, 1, 1])
        body.add([q * flip for q in (at(11.0, 4.4, -0.3), at(12.0, 4.6, -0.3), at(12.2, 4.4, 0) + (1.0, -2.3, 0.3), at(11.6, 4.4, 0) + (0.9, -2.2, 0.2))],
                 patch("flap"), outward=(side, 0.3, 0), island="flap", mirrored=True)


def bring_to_size(model):
    """From hundredths of the length to units of the game."""
    for bone in model.bones.values():
        bone.pivot = tuple(float(c) * SIZE for c in bone.pivot)
    # near and far version share some faces, which must shrink only once
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [tuple(c * SIZE for c in point) for point in face.points]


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


def add_pectoral(mesh, fin, left):
    """The big pectoral stands out from the body like a fan, and where it meets the ground its lower rays bend outwards along it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = PECTORAL_ORIGIN + base[1] * PECTORAL_BASE
        way = np.asarray(pq) - base
        reach = np.linalg.norm(way)
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            direction = unit(direction * (1, 0, 1)) * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach * (-1 if inward else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get
# the least light in the game, so colours are painted lighter and more saturated than they are to appear.

DARK, DARKER = (86, 42, 34), (50, 28, 28)
PALE, PINK = (244, 226, 206), (222, 164, 138)
TURQUOISE, PALE_TURQUOISE = (84, 186, 196), (186, 226, 212)
RUST, OCHRE = (178, 84, 50), (196, 138, 74)
RIDGE = (226, 158, 112)
BACK = [(136, 74, 52), (146, 78, 54), (162, 86, 58), (184, 100, 66), (208, 128, 88), (228, 176, 136), (222, 222, 194), (212, 228, 206)]
MEMBRANE, FIN_RAY, FIN_MARK, FIN_TIP = (242, 196, 138), (255, 222, 164), (136, 50, 36), (248, 226, 180)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def fray(a, b, seed):
    """Two sizes of noise around zero, which make the edges of marks ragged."""
    return 0.65 * (noise(a / 5.0, b / 5.0, seed) - 0.5) + 0.35 * (noise(a / 1.9, b / 1.9, seed + 1) - 0.5)


def blot(a, b, centre, size, seed, rough=2.0):
    """Strength 0..1 of a ragged patch round `centre`, `size` being its half axes; crumbs lie round it and holes in it."""
    crumbs = 0.55 * (noise(a / 2.6, b / 2.6, seed) - 0.5) + 0.45 * (noise(a / 1.15, b / 1.15, seed + 1) - 0.5)
    return step(1.03, 0.97, np.hypot((a - centre[0]) / size[0], (b - centre[1]) / size[1]) + rough * crumbs)


def line(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(np.clip(t + 0.10 * (noise(d / 7, arc / 6, 1) - 0.5) * step(0.2, 0.5, t), 0, 1), [0, 0.10, 0.25, 0.42, 0.56, 0.68, 0.82, 1.0], BACK)
    colour = mix(colour, OCHRE, 0.40 * step(0.50, 0.70, noise(d / 9 + 3, arc / 7, 2)) * step(0.70, 0.55, t))

    # Four broad dark saddles, and pale patches like crusts of lime between them.
    ragged = fray(d, arc, 20)
    at = d + 0.16 * arc + 9 * ragged + 3.0 * (noise(d / 1.2, arc / 1.2, 25) - 0.5)
    saddle = np.zeros(t.shape)
    for centre, half, down in ((36.0, 5.2, 0.62), (54.0, 4.6, 0.72), (68.5, 4.0, 0.80), (81.5, 2.6, 1.1)):
        saddle = np.maximum(saddle, step(half + 0.5, half - 0.5, np.abs(at - centre)) * step(down + 0.04, down - 0.04, t + 0.35 * ragged))
    colour = mix(colour, DARK, 0.80 * saddle)
    colour = mix(colour, DARKER, 0.45 * saddle * step(0.52, 0.64, noise(d / 3.4, arc / 3.4, 23)))
    patches = np.zeros(t.shape)
    for centre, size, seed in (((44.4, 3.4), (3.6, 3.4), 30), ((46.4, 8.6), (2.6, 4.0), 33), ((61.6, 2.8), (2.6, 3.4), 36), ((63.0, 8.0), (1.7, 1.8), 39), ((75.0, 4.2), (2.0, 4.2), 48), ((50.0, 15.0), (2.4, 2.0), 51)):
        patches = np.maximum(patches, blot(d, arc, centre, size, seed))
    crust = 0.25 + 0.75 * step(0.35, 0.60, noise(d / 1.5, arc / 1.5, 42))
    colour = mix(colour, mix(np.broadcast_to(np.array(PINK, float), colour.shape), PALE, crust), 0.78 * patches)
    colour = mix(colour, DARK, 0.50 * step(0.58, 0.64, noise(d / 1.9, arc / 1.9, 44)) * (1 - patches) * (1 - saddle) * step(0.76, 0.66, t))
    # small light flecks, on the dark parts too
    colour = mix(colour, PINK, 0.55 * step(0.70, 0.75, noise(d / 1.2, arc / 1.2, 46)) * (1 - patches) * step(0.70, 0.60, t))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour = colour * np.interp(k, [0, 0.8, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 5.0, 6.0, 7.0], [0.92, 0.97, 0.98, 1.03, 1.0, 1.06, 1.05, 1.11, 1.12, 1.04, 1.0])[..., None]

    # The row of small spines along the lateral line.
    line_at = np.interp(d, [36, 46, 60, 74, 81], [0.30, 0.30, 0.31, 0.36, 0.42])
    away = (t - line_at) * girth
    here = (d > 35) & (d < 80)
    colour = mix(colour, DARKER, 0.40 * (away > 0.1) * (away < 0.62) * here)
    colour = mix(colour, PALE, 0.72 * (xs % 5 < 2) * (away > -0.62) * (away <= 0.1) * here)

    colour = colour * (1 - 0.20 * (arc < 0.6) * (d > 28) * (d < 74))[..., None]  # where the fins stand on the back
    # Shadow under the gill cover, and the fleshy base of the pectoral.
    behind = ring - (GILL_RING + 1)
    colour = colour * (1 - 0.45 * step(0.45, 0.02, behind) * step(2.0, 2.8, k) * step(6.6, 5.8, k))[..., None]

    head = paint_head(x, y, d, k, ring, arc)
    return mix(colour, head, (ring <= GILL_RING) * (1 - step(27.0, 30.0, d + 5 * ragged) * step(2.8, 2.2, k)))  # the nape already wears the pattern of the back


def paint_head(x, y, d, k, ring, arc):
    """Mottled red-brown with pale crusts on cheek and brow, bars running from the eye, ridges catching the light, turquoise below."""
    fall = np.clip(1 - y / np.interp(d, [0, 5, 12, 24, 32], [8.5, 13, 17, 19, 20]), 0, 1)
    across = d + 0.25 * arc * step(3.5, 1.5, k)
    ragged = fray(across, arc, 60)
    head = ramp(np.clip(fall + 0.12 * ragged, 0, 1), [0, 0.2, 0.42, 0.62, 0.80, 1.0], [(140, 74, 52), (152, 80, 56), (174, 94, 64), (194, 112, 76), (216, 150, 112), (224, 188, 150)])
    side = step(1.9, 2.4, k)
    head = mix(head, OCHRE, 0.45 * step(0.50, 0.68, noise(across / 5 + 5, arc / 5, 12)))
    head = mix(head, DARK, 0.55 * step(0.54, 0.60, 0.6 * noise(across / 2.8, arc / 2.8, 14) + 0.4 * noise(across / 1.2, arc / 1.2, 15)))

    # dark bars from the eye: down over the cheek, to the lip, and back towards the long spine
    for path, half in (([(11.5, 12), (14.5, 7.5), (16, 3.5)], 1.7), ([(8.4, 12), (5.0, 9.4), (2.5, 7.6)], 1.2), ([(14, 14), (22, 15.4)], 1.0)):
        head = mix(head, DARK, 0.68 * side * step(half + 0.3, half - 0.1, paintkit.polyline_distance(d, y, path)[0] + 3 * ragged))
    # between the eyes and over the nape
    head = mix(head, DARK, 0.62 * (k < 2.05) * step(1.7, 1.3, np.abs(d - 11.0 + 0.3 * x) + 4 * ragged))
    head = mix(head, DARK, 0.62 * (k < 2.4) * step(2.0, 1.6, np.abs(d - 19.5 - 0.2 * x) + 4 * ragged))

    # pale crusts: cheek, upper gill cover, snout, brow
    crusts = np.zeros(d.shape)
    for centre, size, seed, where in (((19.6, 8.2), (3.4, 2.5), 70, side), ((29.4, 9.0), (2.0, 2.6), 73, side), ((6.4, 8.0), (1.7, 1.2), 76, side),
                                      ((16.0, 13.4), (2.0, 1.3), 79, side)):
        crusts = np.maximum(crusts, where * blot(d, y, centre, size, seed))
    crusts = np.maximum(crusts, (k < 2.2) * blot(d, x, (15.6, 1.2), (1.6, 3.4), 82))
    crusts = np.maximum(crusts, (k < 2.2) * blot(d, x, (6.6, 1.4), (1.0, 1.8), 85))
    crust = 0.25 + 0.75 * step(0.35, 0.60, noise(across / 1.4, arc / 1.4, 88))
    head = mix(head, mix(np.broadcast_to(np.array(PINK, float), head.shape), PALE, crust), 0.76 * crusts)
    head = mix(head, PINK, 0.55 * step(0.68, 0.73, noise(across / 1.2, arc / 1.2, 90)) * (1 - crusts))

    # Relief: the ridge under the eye that runs out into the long spine, the edges of both gill covers.
    head = mix(head, RIDGE, 0.60 * side * line(d, y, [(9.0, 10.7), (14.6, 12.2), (22.6, 12.9)], 0.30, 0.45))
    head = head * (1 - 0.28 * side * line(d, y, [(9.0, 9.6), (14.6, 11.0), (22.6, 11.6)], 0.25, 0.8) * (k > 3))[..., None]
    head = head * (1 - 0.18 * step(1.0, 0.3, np.hypot((d - 11) / 4.5, x / 3.0)) * (k < 1.6))[..., None]
    lower, edge = step(2.7, 3.3, k), ring - PREOPERCLE
    head = mix(head, RIDGE, 0.60 * lower * step(-0.16, -0.06, edge) * (edge < 0) * step(6.7, 6.0, k))
    head = head * (1 - 0.48 * lower * (edge >= 0) * step(1.55, 1.05, edge) * step(6.7, 6.0, k))[..., None]
    plate = (ring > PREOPERCLE + 1) * side
    head = mix(head, RIDGE, 0.60 * plate * line(d, y, [(25.6, 15.4), (29, 14.7), (33.0, 13.2)], 0.30, 0.40))  # the ridge of the opercle
    head = mix(head, RIDGE, 0.55 * step(GILL_RING - 0.14, GILL_RING - 0.05, ring) * step(2.7, 3.2, k) * step(6.8, 6.2, k))

    # Turquoise skin: the throat, and a glimpse of it above the corner of the mouth and at the hind edge of the cheek.
    under = step(5.05, 5.6, k + 0.5 * ragged) * (ring > CORNER - 0.4)
    throat = mix(np.broadcast_to(np.array(PALE_TURQUOISE, float), head.shape), TURQUOISE, 0.75 * step(6.8, 5.6, k) * step(0.34, 0.60, noise(d / 3, x / 3, 95)))
    head = mix(head, throat, 0.92 * under)
    head = head * (1 - 0.10 * under * (ring > PREOPERCLE) * (1 + np.sin(2 * np.pi * ring * 1.5)))[..., None]  # folds over the gill rays
    head = mix(head, TURQUOISE, 0.70 * step(0.9, 0.6, paintkit.polyline_distance(d, y, [(11.4, 5.6), (13.6, 4.4), (17.0, 3.2)])[0] + 3 * ragged) * (k > 3.6))

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, DARKER, 0.42 * step(1.45, 1.30, socket) * (k > 1.9))
    head = mix(head, DARKER, 0.80 * step(0.75, 0.45, np.hypot(d - 5.6, y - 10.8)) * (k > 1.2))  # nostril

    # The upper lip, barred.
    lip = (ring < CORNER) * (k > 4) * (k <= LIP + 0.01) * step(CORNER, CORNER - 0.6, ring)
    roll = ramp(k, [4.0, 4.18, 4.5, 5.0], [DARKER, (190, 120, 84), (238, 192, 148), (176, 112, 82)])
    return mix(head, mix(roll, DARK, 0.66 * lip_bars(x, d)), 0.95 * lip)


def lip_bars(x, d):
    """Broad dark blots across the lips."""
    return step(0.50, 0.56, noise((x + 0.8 * d) / 2.6 + 2, 0 * x, 33))


def paint_jaw(attrs):
    """Barred lip over a pale chin with a breath of turquoise."""
    x, y, d, k = (attrs[..., i] for i in range(4))
    d = d + 50
    colour = ramp(k, [1.0, 1.25, 1.75, 2.0, 2.15, 3.0], [(120, 72, 56), (232, 182, 138), (184, 114, 82), (104, 60, 48), PALE_TURQUOISE, PALE_TURQUOISE])
    colour = mix(colour, DARK, 0.60 * lip_bars(x, d + 5) * step(2.0, 1.9, k))
    return mix(colour, TURQUOISE, 0.60 * step(0.50, 0.62, noise(d / 2.8, x / 2.8, 6)) * step(2.05, 2.15, k))


def paint_eye(attrs):
    """Orange-red iris with a bright ring round the pupil and dark spokes, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(218, 128, 74), (186, 78, 46), (128, 52, 40)])
    colour = mix(colour, DARKER, 0.55 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.58) * (radius > 0.70))
    pupil = np.hypot(a * 0.94, b * 1.06)
    colour = np.where((pupil < 0.60)[..., None], (246, 164, 88), colour)
    colour = np.where((pupil < 0.49)[..., None], (14, 14, 22), colour)
    colour = np.where((radius > 0.96)[..., None], DARKER, colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 244, 240), colour)
    return colour, radius <= 1.12


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


#           rows of marks, slant of the rows, notch between the tips, seed
FIN_LOOK = {"dorsal_1": (2.4, 0.8, 0.20, 210), "dorsal_2": (3.2, 1.6, 0.12, 220), "anal": (2.4, 1.2, 0.24, 230),
            "caudal": (3.7, 0.0, 0.05, 240), "pectoral": (4.4, 0.0, 0.12, 250), "pelvic": (3.6, 0.0, 0.20, 260)}


def paint_fin(name, m, p, q):
    """Pale rays carrying rows of red-brown marks; the membrane between them is duller and shows the rows faintly."""
    rows, slant, notch, seed = FIN_LOOK[name]
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    along = np.clip(m.along, 0, 1)
    at = along * rows + slant * m.position + 0.7 * (noise(m.position * 5, 0 * along, seed) - 0.5) + 0.14 * (paintkit.cell_random(ray, 0 * ray, seed) - 0.5)
    phase, row = at - np.floor(at), np.floor(at)
    mark = (phase < 0.42 + 0.30 * (paintkit.cell_random(ray, row, seed + 1) - 0.5)) & (paintkit.cell_random(ray, row, seed + 2) > 0.12)
    on_ray = m.ray < np.interp(along, [0, 0.5, 1], [0.42, 0.34, 0.26])
    near_ray = m.ray < 0.46

    colour = mix(np.broadcast_to(np.array(MEMBRANE, float), (*p.shape, 3)), (196, 140, 100), 0.20 + 0.50 * noise(m.position * 6, along * 3, seed + 3))
    colour = mix(colour, FIN_MARK, 0.26 * mark)
    if name == "dorsal_1":  # a dark blot in front and one behind, a pale window between
        colour = mix(colour, DARK, 0.62 * step(0.50, 0.58, noise(p / 5.2, q / 6.5, seed + 4)))
        colour = mix(colour, PALE, 0.62 * step(0.60, 0.68, noise(p / 4.4 + 7, q / 4.4, seed + 5)))
    colour = np.where(on_ray[..., None], mix(np.broadcast_to(np.array(FIN_RAY, float), colour.shape), RUST, 0.35 * step(0.35, 0, along)), colour)
    colour = mix(colour, FIN_MARK, 0.88 * mark * near_ray)
    colour = mix(colour, FIN_TIP, 0.75 * step(0.93, 0.97, along) * (~mark | (along > 0.96)))
    colour = colour * (1 - 0.18 * step(0.14, 0.0, m.along))[..., None]
    limit = np.full(p.shape, float(notch))
    if name == "pectoral":  # the lower rays end free
        limit = np.interp(m.position, [0, 0.45, 0.7, 1], [0.07, 0.10, 0.30, 0.36])
    alpha = m.inside & (m.along <= 1 - limit * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)
    return colour, (alpha | (on_ray & (m.along <= 1) & m.inside))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (222, 170, 150)), ("gills", (70, 128, 134)), ("flap", (250, 240, 224))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    # the long spine: pale, ringed with brown
    px, py = LAYOUT["spike"]
    share = np.linspace(1, 0, SPIKE[1])
    spine = ramp(share, [0, 0.25, 0.8, 1], [(190, 112, 76), (232, 178, 128), (250, 224, 184), (255, 240, 214)])
    spine = mix(spine, FIN_MARK, 0.62 * ((share * 4.2 + 0.35) % 1 < 0.36) * (share > 0.12))
    colour[py:py + SPIKE[1], px:px + SPIKE[0]] = spine[:, None]
    alpha[py:py + SPIKE[1], px:px + SPIKE[0]] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(p, q, fin.rays), p, q)
        if name in ("pectoral", "pelvic"):  # they lie flat, where the light is much stronger than on the flank
            fin_colour = fin_colour * 0.86
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying on the bottom, on its belly and its spread fins: only the breath moves, in the jaw and in the width of the gill covers.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (4.0 * breath(phase, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.022 * breath(phase, 70), 1, 1))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 120), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.5 * animkit.sine(phase, 1, 200), 0))
    clips["idle"] = idle

    # Short clumsy trips over the ground: the hind body beats twice a second while the big pectorals row.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -3.5, 0), ("rear", 9.0, 55), ("tail", 12.0, 110), ("caudal_fin", 13.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (20 + 20 * animkit.sine(phase, 2)), s * (2 + 12 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-6 + 5 * animkit.sine(phase, 2, 60), s * 14, 0))
    swim.hold("anal_fin", "rotation", (-6, 0, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))
    swim.track("root", "position", lambda phase: (0, 0.08 + 0.03 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst: six hard beats a second, the spines laid down, the pectorals pressed to the body.
    dart = animkit.Clip(0.1667, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 15.0, 55), ("tail", 17.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        # the fan stands so far out that turning it back is not enough: it is also folded flat
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.32, 0.8, 1))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 22, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("root", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.10 + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.36, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 22 * max(0.0, curl(phase)), 0))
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
    faces = [face for face in model.faces() if face.island != "long_spine"]  # it shares its texels with the small spines
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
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
