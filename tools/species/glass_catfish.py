"""Glass catfish (Kryptopterus vitreolus): model, texture and animations.

    python tools/species/glass_catfish.py            writes the three asset files
    python tools/species/glass_catfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the tips of the
tail, the barbels not counted. Everything below is written in percent of that length and scaled at the very end: `d`
is the distance behind the snout, `y` the height above it, and the snout lies at SNOUT above the entity's origin.
Outline, backbone and fins are the middle of three photographs of living fish from the side, the widths are from one
from above.

Behind the head the fish is as clear as glass. Its skin there hangs on bones whose name ends in `_clear`, which the
game blends and draws after all others; the fins are clear too. Inside stand solid parts: the sac with the organs,
a thin tube for the backbone and one upright sheet with the spines. The far flank shines through the near one, so
the skin is thinner in the texture than it looks on the fish.
"""
import argparse

import numpy as np
from PIL import Image

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "glass_catfish"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.2           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 14.4            # height of the snout, which puts the lowest edge of the anal fin at the origin
FLIP = np.array([-1.0, 1.0, 1.0])


def z(d):
    return np.asarray(d, float) - 50.0


# Outline of head and trunk without the anal fin, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.7, 1.7),
    (1.2, 1.6, -2.3, 2.6),
    (2.8, 2.3, -3.0, 3.4),
    (6.0, 3.3, -4.4, 4.1),
    (10.0, 4.6, -6.2, 4.3),
    (15.0, 5.9, -8.3, 4.2),
    (19.5, 6.9, -9.5, 3.8),
    (24.0, 8.0, -9.5, 3.3),
    (28.0, 8.6, -9.3, 3.0),
    (40.0, 8.5, -8.0, 2.5),
    (50.0, 7.9, -6.9, 2.2),
    (60.0, 6.6, -5.7, 1.8),
    (71.0, 4.6, -4.0, 1.3),
    (81.0, 2.6, -2.3, 0.7),
    (85.0, 2.3, -2.6, 0.0),
])
SPINE = ([14, 20, 30, 40, 50, 60, 70, 76, 82, 86], [2.2, 2.7, 3.1, 3.2, 3.1, 2.7, 1.8, 1.1, 0.25, 0.0])   # height of the backbone
JOINTS = (40.0, 60.0, 81.0)       # body | rear | tail | caudal fin
MOUTH_CORNER = 2.8
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back.
CHEEK_SHAPE = [(0.50, 0.030), (0.84, 0.150), (1.00, 0.46), (0.74, 0.80)]
BODY_SHAPE = [(0.42, 0.040), (0.80, 0.200), (1.00, 0.48), (0.72, 0.82)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
# Where the solid head ends: from the crown behind the eyes slanting back to the breast. The clear skin begins there.
HEAD_END = [11.5, 12.5, 15.0, 17.6, 19.2, 20.0]
EYE = dict(d=6.1, y=-0.55, radius=2.3)
EYE_RIM = 1.08
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
PATCH = 6

LAYOUT = {"clear": (2, 2), "frame": (2, 72), "tube": (2, 133), "anal": (2, 143), "head": (2, 187), "sac": (72, 187), "caudal": (124, 185),
          "pectoral": (190, 185), "pelvic": (190, 221), "eye": (190, 232), "jaw": (216, 234), "mouth": (240, 184), "sleeve": (240, 194),
          "barbel": (240, 204), "thread": (208, 220)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def spine(d):
    return np.interp(d, *SPINE)


def mouth(d):
    """Height of the line where the jaws meet: it slants down behind a lower jaw that juts out a little."""
    return -0.35 - np.asarray(d) * 0.40


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring slant backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), SNOUT + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, SNOUT + mouth(d), SNOUT + bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.5], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), SNOUT + mouth(d), SNOUT + top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def head_rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.86, 0.20), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    tip = snout(0.0, [(0.50, 0.10), (0.88, 0.45)])
    tip[:3, 2] += (0.7, 0.55, 0.3)      # the upper lip recedes
    return [tip, snout(1.2, [(0.46, 0.06), (0.86, 0.32)]), corner, section(6.0, CHEEK_SHAPE), section([9.0, 9.2, 10.0, 11.0, 11.6, 12.0], CHEEK_SHAPE),
            section(HEAD_END, CHEEK_SHAPE)]


def clear_rings():
    end = section(85.0, BODY_SHAPE)
    return [section(HEAD_END, CHEEK_SHAPE), section(28.0, BODY_SHAPE), *(section(d, BODY_SHAPE) for d in (JOINTS[0], JOINTS[1], 71.0, JOINTS[2])), end]


# The clear skin: which bone each stretch between two rings hangs on.
CLEAR = ["body", "body", "rear", "tail", "tail", "caudal_fin"]


def sac_rings():
    """The gas bladder and the gut, a short round sac behind the gills."""
    start = section(HEAD_END, CHEEK_SHAPE) * (0.97, 1, 1)
    middle = [(0, 3.6, 15.0), (1.5, 3.3, 15.6), (2.7, 1.9, 17.6), (3.1, -1.2, 19.8), (2.2, -5.0, 20.2), (0, -7.4, 20.4)]
    end = [(0, 2.0, 21.0), (0.8, 1.8, 21.2), (1.4, 0.8, 22.0), (1.5, -1.2, 22.8), (1.0, -3.4, 22.2), (0, -4.6, 21.4)]
    return [start, *(np.array([(x, SNOUT + y, z(d)) for x, y, d in ring], float) for ring in (middle, end))]


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


ANAL_EDGE = ([25.0, 27.5, 30.0, 35.0, 45.0, 60.0, 70.0, 78.0, 82.5], [-11.2, -12.9, -13.7, -13.9, -12.9, -10.9, -9.1, -7.2, -5.2])
ANAL_PIECES = {"anal_fin_front": (0, 1, 3, 6), "anal_fin": (6, 10, 14), "anal_fin_tail": (14, 18, 23)}
ANAL_PARENT = {"anal_fin_front": "body", "anal_fin": "rear", "anal_fin_tail": "tail"}


def anal_rays():
    """Along almost the whole underside. Every second or third ray of the living fish; the finer ones are painted."""
    return [((d, SNOUT + float(bot(d))), (d + np.interp(d, [25, 35, 82.5], [1.6, 2.6, 2.6]), SNOUT + float(np.interp(d, *ANAL_EDGE)))) for d in 25.0 + 2.5 * np.arange(24)]


def caudal_rays():
    """Deeply forked, with two narrow lobes, the lower one a little longer."""
    rays, at = [], [-1, -0.8, -0.5, -0.2, 0, 0.2, 0.5, 0.8, 1]
    for t in np.linspace(-1, 1, 11):    # from the lower lobe to the upper one
        far = np.interp(t, at, [97.6, 100.0, 95.6, 89.4, 87.0, 89.2, 95.0, 99.4, 97.4])
        high = np.interp(t, at, [-9.8, -9.4, -5.2, -1.6, -0.2, 1.3, 4.6, 8.2, 8.7])
        rays.append(((84.2, SNOUT - 0.15 + 2.3 * t), (far, SNOUT + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(13.2, 2.2), (13.0, 0.4), (10.6, -2.8), (7.0, -4.4)], 7)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.3, -1.3, 7), tips)]


def pelvic_rays():
    return [((0.0, q), tip) for q, tip in zip((0.5, 0, -0.5), [(3.4, 0.9), (3.4, -0.2), (2.6, -1.0)])]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    return {
        "anal": Fin(anal_rays(), sorted({c for columns in ANAL_PIECES.values() for c in columns}), pad=0.4, embed=0.5),
        "caudal": Fin(caudal_rays(), [0, 2, 5, 8, 10], pad=0.4, embed=0.9),
        "pectoral": Fin(pectoral_rays(), [0, 2, 6], pad=0.4, embed=0.9),
        "pelvic": Fin(pelvic_rays(), [0, 2], pad=0.3, embed=0.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def across(along, towards):
    """The direction in the plane of a fin that looks most towards a given one."""
    return unit(np.cross(np.cross(along, towards), along))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PAIRED = {}
for _name, _origin, _along, _lead in (("pectoral", (3.5, -5.2, 18.8), (0.52, 0.02, 0.86), (0.35, 1.0, -0.2)), ("pelvic", (0.9, -9.1, 22.6), (0.35, -0.62, 0.75), (0.4, 0.8, 0))):
    PAIRED[_name] = (np.array([_origin[0], SNOUT + _origin[1], z(_origin[2])]), unit(_along), across(unit(_along), _lead))

BARBEL = [(1.7, 0.7, 1.4), (3.5, 3.0, -6.5), (5.9, 4.3, -15.0), (8.8, 4.1, -24.0)]     # x, height, d of the right one
BARBEL_BREADTH = [0.42, 0.34, 0.27, 0.13]
FRAME_TOP, FRAME_LOW = 0.9, 0.7      # the sheet with the spines ends this far below the back and above the belly
FRAME = {"body": (16.0, 28.0, JOINTS[0]), "rear": JOINTS[:2], "tail": (JOINTS[1], 71.0, JOINTS[2]), "caudal_fin": (JOINTS[2], 85.6)}
FRAME_HIGH = 8.2                      # its highest point, for the layout
PAPILLA = [(22.4, -8.6), (24.4, -8.6), (25.6, -11.6), (23.2, -11.6)]
THREAD = [(26.2, 7.7), (27.2, 7.7), (30.2, 10.7), (29.2, 10.7)]      # what is left of the dorsal fin


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, SNOUT + float(top(d) + bot(d)) / 2, float(z(d)))
    model.bone("root", None, (0, SNOUT, 0))
    body = model.bone("body", "root", (0, SNOUT, float(z(24))))
    for (name, parent), d in zip((("rear", "body"), ("tail", "rear"), ("caudal_fin", "tail")), JOINTS):
        model.bone(name, parent, middle(d))
    jaw = model.bone("jaw", "body", (0, SNOUT + float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    for name, columns in ANAL_PIECES.items():
        d = 25.0 + 2.5 * columns[0]
        model.bone(name, ANAL_PARENT[name], (0, SNOUT + float(bot(d)), float(z(d))))
    for name, origin in (("pectoral", PAIRED["pectoral"][0]), ("pelvic", PAIRED["pelvic"][0]), ("barbel", place_of(BARBEL[0]))):
        model.bone(f"{name}_left", "body", origin * FLIP)
        model.bone(f"{name}_right", "body", origin)
    # What is clear hangs on a child of each of them.
    for name in (*dict.fromkeys(CLEAR), *ANAL_PIECES, "pectoral_left", "pectoral_right", "pelvic_left", "pelvic_right"):
        model.bone(f"{name}_clear", name, model.bones[name].pivot)

    head, clear, sac = Loft(head_rings(), DENSITY, anchor=WIDEST), Loft(clear_rings(), DENSITY, anchor=WIDEST), Loft(sac_rings(), DENSITY, anchor=WIDEST)
    corners = {name: np.array(LAYOUT[name]) - np.floor(loft.bounds()[0]) for name, loft in (("head", head), ("clear", clear), ("sac", sac))}
    corner = corners["head"]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, SNOUT + float(top(d) + bot(d)) / 2, float(z(d))

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    # Head.
    corner_ring = 2
    for i, k, side, points, flat, attrs in head.quads():
        if i >= corner_ring or k < WIDEST:      # below the open mouth lies the jaw
            body.add(points, [uv + corner for uv in flat], inside=axis(points), island="head", attrs=attrs, mirrored=side < 0)
    tip, lip, hinge = head.rings[0], head.rings[1], head.rings[corner_ring]
    for side in (1, -1):        # the upper lip
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            body.add([tip[j] * (side, 1, 1) for j in js], [head.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js], outward=(0, 0, -1), island="head", mirrored=True)
    body.add([tip[3], tip[3] * FLIP, hinge[3] * FLIP, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * FLIP, hinge[4] * FLIP, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # Lower jaw: a small wedge of its own, so that the mouth can move. Its tip juts out below the upper lip.
    foremost = rounded(np.array(chin_points(0.0)) - (0, 0.05, 0.15), 0.0)
    chin = Loft([foremost, np.array(chin_points(MOUTH_CORNER + 0.2, 1.01)) - (0, 0.05, 0)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.4, float(z(2.2))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * FLIP, back[0] * FLIP, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        jaw.add([np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The sac with the organs, which one sees through the skin.
    for i, k, side, points, flat, attrs in sac.quads():
        body.add(points, [uv + corners["sac"] for uv in flat], inside=(0, SNOUT - 1.5, float(np.mean([p[2] for p in points])) - 1), island="sac", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 4, 5)):
            body.add([sac.rings[2][j] * (side, 1, 1) for j in js], [sac.flat[2][j] + corners["sac"] - (1, 0) for j in js], outward=(0, 0, 1), island="sac", mirrored=True)
    eye = add_eyes(body, head)

    # The clear skin.
    for i, k, side, points, flat, attrs in clear.quads():
        model.mesh(f"{CLEAR[i]}_clear").add(points, [uv + corners["clear"] for uv in flat], inside=axis(points), island="clear", attrs=attrs, mirrored=side < 0)
    # A very faint sleeve inside each joint fills the gap that opens when it bends.
    x, y = LAYOUT["sleeve"]
    for name, index in (("rear", 2), ("tail", 3)):
        ring = clear.rings[index][[0, 2, 3, 5]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.65, 0.93, 1) + centre - (0, 0, 1.0)
        for k in range(3):
            for side in (1, -1):
                model.mesh(f"{name}_clear").add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                                                [(x + 1, y + 1), (x + 5, y + 1), (x + 5, y + 5), (x + 1, y + 5)], inside=centre, island="sleeve", mirrored=True)

    add_frame(model)
    for name, place in (("papilla", PAPILLA), ("thread", THREAD)):
        x, y = LAYOUT["thread"]
        low, high = np.min(place, axis=0), np.max(place, axis=0)
        u = x if name == "thread" else x + 16
        body.add([(0, SNOUT + h, float(z(d))) for d, h in place], [(u + (d - low[0]) * DENSITY, y + (high[1] - h) * DENSITY) for d, h in place],
                 outward=(-1, 0, 0), island=name, attrs=place)
    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    parts["caudal"].add_to(model.mesh("caudal_fin_clear"), corner=LAYOUT["caudal"], island="caudal", **midline)
    for name, columns in ANAL_PIECES.items():
        add_anal(model.mesh(f"{name}_clear"), parts["anal"], columns)
    for name, (origin, along, over) in PAIRED.items():
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}_clear"), origin, along, over, DENSITY, LAYOUT[name], name, outward=(1, 0.3, 0), mirror=side == "left", mirrored=side == "left")

    add_far(model, head, clear, sac, corners, eye, parts)
    return to_size(model), parts


def place_of(point):
    x, y, d = point
    return np.array([x, SNOUT + y, float(z(d))])


def add_anal(mesh, fin, columns, mirrored=False):
    """One piece of the anal fin; the pieces share the picture of the whole."""
    for a, b in zip(columns, columns[1:]):
        quad = [fin.inner[a], fin.inner[b], fin.outer[b], fin.outer[a]]
        mesh.add([(0, q, float(z(p))) for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT["anal"]) for pq in quad], outward=(-1, 0, 0),
                 island="anal", attrs=[tuple(pq) for pq in quad], mirrored=mirrored)


def frame_uv(d, y):
    return LAYOUT["frame"][0] + (d - 16.0) * DENSITY, LAYOUT["frame"][1] + (FRAME_HIGH - y) * DENSITY


def add_frame(model):
    """The backbone as a thin tube, so that it is seen from above too, and its spines on an upright sheet."""
    u, v = LAYOUT["tube"]
    for bone, places in FRAME.items():
        mesh = model.mesh(bone)
        for a, b in zip(places, places[1:]):
            corners = [(a, top(a) - FRAME_TOP), (b, top(b) - FRAME_TOP), (b, bot(b) + FRAME_LOW), (a, bot(a) + FRAME_LOW)]
            mesh.add([(0, SNOUT + y, float(z(d))) for d, y in corners], [frame_uv(d, y) for d, y in corners], outward=(-1, 0, 0), island="frame", attrs=corners)
            if bone == "caudal_fin":
                continue
            thick = [np.interp(d, [16, 60, 81], [0.75, 0.6, 0.35]) for d in (a, b)]
            for up, row in ((1, 0), (-1, 1)):
                for side in (1, -1):
                    quad = [(0, up * thick[0], a), (0, up * thick[1], b), (0.8 * thick[1], 0, b), (0.8 * thick[0], 0, a)]
                    mesh.add([(x * side, SNOUT + float(spine(d)) + y, float(z(d))) for x, y, d in quad],
                             [(u + (d - 16.0) * DENSITY, v + 4 * row + (0.5 if y else 3.5)) for x, y, d in quad],
                             outward=(side, up, 0), island="tube", attrs=[(d, row + (y == 0)) for x, y, d in quad], mirrored=side < 0)


def add_barbel(mesh, side, pieces=3):
    """Three-sided and thin as a hair, running out to a point."""
    u, v = LAYOUT["barbel"]
    points = [place_of(p) for p in BARBEL]
    kept = range(4) if pieces == 3 else (0, 2, 3)
    corners = [(0, 1.0), (0.87, -0.5), (-0.87, -0.5)] if pieces == 3 else [(0.7, 0.8), (-0.7, -0.8)]
    rings = {i: [points[i] + np.array([a, b, 0]) * BARBEL_BREADTH[i] for a, b in corners] for i in kept}
    for a, b in zip(kept, kept[1:] if pieces == 3 else kept[1:]):
        for j in range(3 if pieces == 3 else 1):
            n = (j + 1) % len(corners)
            along = [(v + 1 + 14 * i) for i in (a, b, b, a)]
            quad = [rings[a][j], rings[b][j], rings[b][n], rings[a][n]]
            aim = dict(inside=(points[a] + points[b]) / 2) if pieces == 3 else dict(outward=(0, 1, 0))
            if "inside" in aim:
                aim["inside"] = aim["inside"] * (side, 1, 1)
            mesh.add([p * (side, 1, 1) for p in quad], [(u + 1 + 3 * j + c, w) for c, w in zip((0, 0, 3, 3), along)], island="barbel",
                     attrs=[(i / 3, j) for i in (a, b, b, a)], mirrored=side < 0 or pieces != 3, **aim)


def add_far(model, head, clear, sac, corners, eye, parts):
    """The simple version: head and jaw as for every fish; clear skin, sac and backbone by hand."""
    last = len(head.rings) - 1
    model.add_far(head, corners["head"], {"body": (0, last)}, mouth=2, lip=WIDEST, eye=eye, without=("jaw", "pelvic_left_clear", "pelvic_right_clear"), tolerance=0.02 * 5)
    body = model.far["body"]
    for i, j in ((0, 2),):
        for k, m in ((0, 2), (2, 3), (3, 5)):
            for side in (1, -1):
                pairs = [(i, k), (j, k), (j, m), (i, m)]
                body.add([sac.rings[a][b] * (side, 1, 1) for a, b in pairs], [sac.flat[a][b] + corners["sac"] for a, b in pairs], inside=(0, SNOUT - 2, float(z(17))), island="sac", mirrored=True)
    kept = {"body": (0, 1, 2), "rear": (2, 3), "tail": (3, 5), "caudal_fin": (5, 6)}
    for bone, rings in kept.items():
        mesh = model.far[f"{bone}_clear"] = Mesh()
        for a, b in zip(rings, rings[1:]):
            for k, m in ((0, 2), (2, 3), (3, 5)) if a < 5 else ((0, 3), (3, 5)):
                for side in (1, -1):
                    pairs = [(a, k), (b, k), (b, m), (a, m)]
                    mesh.add([clear.rings[i][j] * (side, 1, 1) for i, j in pairs], [clear.flat[i][j] + corners["clear"] for i, j in pairs],
                             inside=(0, SNOUT, float(z(50))) if a < 0 else (0, SNOUT + float(spine(clear.rings[a][3][2] + 50)) - 2, float(np.mean([clear.rings[i][3][2] for i in (a, b)]))), island="clear", mirrored=True)
    model.far["caudal_fin_clear"].faces += [f for f in model.mesh("caudal_fin_clear").faces if f.island == "caudal"]
    for bone, places in FRAME.items():
        mesh = model.far[bone] if bone == "body" else model.far.setdefault(bone, Mesh())
        a, b = places[0], places[-1]
        lines = [(a, spine(a) + 1.0), (b, spine(b) + 1.0), (b, spine(b) - 1.6), (a, spine(a) - 1.6)]
        mesh.add([(0, SNOUT + float(y), float(z(d))) for d, y in lines], [frame_uv(d, y) for d, y in lines], outward=(-1, 0, 0), island="frame", mirrored=True)
    for name, columns in {"anal_fin_front": (0, 1, 6), "anal_fin": (6, 14), "anal_fin_tail": (14, 23)}.items():
        add_anal(model.far.setdefault(f"{name}_clear", Mesh()), parts["anal"], columns, mirrored=True)
    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.far.setdefault(f"barbel_{name}", Mesh()), side, pieces=2)


def add_eyes(body, loft):
    """Large round eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (4, 2), (4, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["y"], float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_RIM, -0.45), circle(0.74, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.2, 0.35, np.array([45, 135, 225, 315]))]


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and returns colour
# and alpha. In clear parts the alpha stays above 26, below which the game drops a pixel.

SILVER, WHITE, INK = (184, 178, 192), (232, 230, 236), (46, 40, 52)


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def blot(d, y, at, size, soft=0.35):
    """1 inside an ellipse, running out to 0 at its edge."""
    return step(1 + soft, 1 - soft, np.hypot((d - at[0]) / size[0], (y - at[1]) / size[1]))


def dots(share, seed, cell=2):
    """Single dark pigment cells, texel by texel: at most one in every square of `cell` texels."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cx, cy = xs // cell, ys // cell
    spot = np.floor(cell_random(cx, cy, seed + 1) * cell * cell)
    return (cell_random(cx, cy, seed) < share) & ((xs % cell) + cell * (ys % cell) == spot)


def paint_head(attrs):
    x, y, d, k, _, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    mottle = noise(d * 0.7, y * 0.7, 4) - 0.5
    colour = mix(plain(SILVER, d), (196, 156, 172), 0.6 * blot(d, y, (10.6, -2.6), (3.2, 2.2), 0.6))
    # white, silvery throat and lower cheek
    line = np.interp(d, [0, 3, 6, 9, 12, 16, 20], [-0.6, -2.0, -3.4, -4.6, -6.0, -7.6, -9.0])
    colour = mix(colour, WHITE, step(line + 0.7, line - 0.5, y))
    # crown: yellowish clear flesh over the skull
    crown = np.interp(d, [0, 3, 6, 9, 12, 16], [1.0, 1.4, 2.0, 3.0, 3.6, 4.2])
    colour = mix(colour, mix(plain((190, 184, 154), d), (150, 142, 116), step(0.5, 0.75, noise(d * 0.5, x * 0.6, 12))), 0.75 * step(crown - 0.3, crown + 0.7, y))
    # the dark patches: on the snout, on the brain and behind the eye
    colour = mix(colour, INK, 0.80 * blot(d, y, (2.2, 0.9), (1.7, 1.0)))
    colour = mix(colour, INK, 0.82 * blot(d, y, (10.4, 1.9), (2.5, 1.2)))
    # the blood and the liver behind the gills: one dark mass with a blue sheen, down to the white of the throat
    gills, _ = polyline_distance(d, y, [(13.6, -4.0), (15.8, -4.7), (18.8, -5.4)])
    mass = step(2.95, 2.45, gills + 0.9 * mottle) * step(line - 0.7, line - 0.1, y)
    dark = mix(plain((58, 60, 88), d), (120, 142, 192), 0.85 * step(0.95, 0.35, polyline_distance(d, y, [(13.6, -3.3), (15.4, -3.8), (17.2, -4.4)])[0] + 0.6 * mottle))
    colour = mix(colour, dark, 0.95 * mass)
    # hind edge of the gill cover, a silver arc
    crease, _ = polyline_distance(d, y, [(13.6, 1.5), (15.8, 0.2), (16.9, -1.6), (17.3, -3.4)])
    colour = mix(colour, (236, 234, 244), 0.60 * step(0.50, 0.20, crease))
    colour = colour * (1 + 0.10 * mottle)[..., None]
    colour = mix(colour, INK, 0.62 * (dots(0.30, 21, 3) & (y > line + 0.6) & (d > 3)))
    cleft = mouth(d)
    colour = mix(colour, (70, 54, 64), 0.8 * ((np.abs(y - cleft) < 0.28) & (d < 3.2)))
    return colour, np.full(d.shape, 255.0)


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(196, 186, 194), (222, 218, 224), WHITE])
    return mix(colour, (96, 80, 92), 0.6 * (k < 0.16)), np.full(k.shape, 255.0)


def paint_sac(attrs):
    """Gas bladder above, silver blue with black pigment on top; the dark gut below it."""
    y, d = attrs[..., 1] - SNOUT, attrs[..., 2] + 50
    colour = ramp(y, [-8.0, -5.0, -2.6, -0.6, 1.6, 3.4], [(196, 196, 206), (74, 78, 108), (84, 96, 140), (150, 172, 214), (112, 104, 122), (54, 46, 58)])
    colour = mix(colour, (214, 226, 246), 0.8 * blot(d, y, (19.6, -0.9), (1.3, 0.9)))
    colour = mix(colour, (150, 84, 92), 0.55 * blot(d, y, (17.0, 0.9), (1.6, 0.9)))
    return mix(colour, INK, 0.6 * (dots(0.5, 31, 3) & (y > -0.6))), np.full(d.shape, 255.0)


def paint_clear(attrs):
    """Skin and flesh like glass: a bluish violet shimmer, yellowish along the back, a little denser along the outline."""
    y, d, k, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3], attrs[..., 5]
    colour = ramp(t, [0, 0.12, 0.30, 0.62, 0.85, 1], [(212, 204, 186), (200, 200, 208), (182, 194, 226), (178, 184, 226), (190, 196, 216), (212, 212, 206)])
    alpha = 56 + 62 * step(0.13, 0.0, t) + 30 * step(0.88, 1.0, t)
    # the shimmer: a long streak on the lower flank and a soft one above the backbone
    wander = noise(d * 0.16, y * 0.4, 8)
    streak = np.exp(-((y + 3.4 - 0.05 * (d - 50)) / 1.5) ** 2) * step(26, 40, d) * step(80, 66, d) * (0.45 + 0.55 * wander)
    colour = mix(colour, (156, 146, 240), 0.75 * streak)
    glow = np.exp(-((y - 5.4 + 0.07 * np.maximum(d - 45, 0)) / 1.0) ** 2) * step(20, 30, d) * step(70, 58, d) * step(0.35, 0.8, noise(d * 0.2, y * 0.3, 9))
    colour = mix(colour, (222, 238, 255), 0.7 * glow)
    alpha = alpha + 34 * streak + 26 * glow
    # behind the head the flesh is a little milky, over the belly silvery
    milk = np.maximum(step(23, 13, d) * step(0.55, 0.2, t), 0.9 * blot(d, y, (20.6, -7.4), (2.6, 2.4), 0.6))
    colour, alpha = mix(colour, (226, 226, 228), 0.7 * milk), alpha + 60 * milk
    # pigment cells: a row along the back and one where the anal fin begins
    rows = (dots(0.75, 41, 2) & (t < 0.085)) | (dots(0.8, 43, 3) & (np.abs(y - bot(d) - 1.0) < 0.35) & (d > 24)) | (dots(0.10, 45, 3) & (t < 0.45) & (d > 16))
    return mix(colour, (72, 62, 88), 0.8 * rows), np.clip(alpha + 60 * rows, 40, 200)


def paint_frame(attrs):
    """Spines above and ribs below the backbone, all leaning back, and the great vein below it."""
    d, y = attrs[..., 0], attrs[..., 1]
    away = y - spine(d)
    lean = d - np.where(away > 0, 0.62 * away, -0.30 * away)
    number = np.floor(lean * DENSITY / 5)
    line = np.mod(np.floor(lean * DENSITY), 5) < 1
    above, below = top(d) - 1.3 - spine(d), spine(d) - bot(d) - np.interp(d, [20, 40, 82], [2.0, 1.4, 0.8])
    reach = 0.86 + 0.14 * cell_random(number, 0, 5)
    bone = line & (away < above * reach) & (-away < below * reach) & (lean > 18.5) & (d < 82)
    colour = mix(plain((92, 78, 106), d), (128, 116, 144), 0.8 * step(0.45, 1.0, np.abs(away) / np.where(away > 0, above, below)))
    core = np.abs(away) < np.interp(d, [16, 60, 83], [0.65, 0.55, 0.40])
    colour = np.where(core[..., None], (104, 82, 108), colour)
    vein = (np.abs(away + 1.15) < 0.17) & (d > 20) & (d < 76)
    colour = np.where(vein[..., None], (136, 66, 78), colour)
    # the plate that carries the tail fin
    plate = (d > 82) & (np.abs(y + 0.1) < np.interp(d, [82, 84.2, 85.3], [0.4, 1.35, 0.5]))
    colour = np.where(plate[..., None], (118, 98, 116), colour)
    return colour, 255.0 * (bone | core | vein | plate)


def paint_tube(attrs):
    """Two dark lines with the paler vertebrae between them."""
    d, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0, 0.55, 1.0, 1.5, 2.0], [(70, 54, 76), (92, 74, 100), (164, 138, 160), (120, 92, 116), (88, 60, 82)])
    joints = np.mod(np.floor(d * DENSITY), 5) < 1
    return mix(colour, (74, 58, 80), 0.35 * joints), np.full(d.shape, 255.0)


def paint_papilla(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    return plain((44, 36, 48), d), 255.0 * (polyline_distance(d, y, [(23.2, -8.6), (24.0, -10.6)])[0] < np.interp(y, [-11, -8.6], [0.25, 0.7]))


def paint_thread(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    return plain((112, 100, 118), d), 255.0 * (np.abs((d - 26.7) - (y - 7.7)) < 0.24)


def paint_barbel(attrs):
    """Dark at the root, then white as a thread of glass."""
    t = attrs[..., 0]
    return ramp(t, [0, 0.10, 0.28, 1.0], [(66, 54, 66), (112, 100, 116), (190, 188, 204), (222, 224, 238)]), np.full(t.shape, 255.0)


def paint_eye(attrs):
    """A wide black pupil in a silver ring, a little golden above, dark outside."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.9, -0.3, 0.3, 0.9], [(150, 144, 156), (206, 204, 214), (232, 228, 226), (214, 196, 150)])
    colour = np.where((radius < 0.90)[..., None], iris, (146, 138, 150))
    colour = np.where((radius < 0.54)[..., None], (12, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.26)[..., None], (246, 250, 255), colour), np.full(a.shape, 255.0)


def paint_fin(m, name):
    """Clear membrane, a breath of blue and white, with fine rays that are only a little denser. `fine` rays are painted for each one of the mesh."""
    fine = dict(anal=2, caudal=1, pectoral=1, pelvic=1)[name]
    part = np.mod(m.across * fine, 1.0)
    near = np.minimum(part, 1 - part) * m.gap / fine
    ray = near < (0.17 if name == "anal" else 0.24)
    membrane, rays = (188, 198, 224), (206, 206, 222)
    alpha = np.where(ray, 128.0, 40.0)
    if name == "anal":
        rays = (112, 100, 128)      # dusky at the root, pale towards the edge
        colour = mix(plain(membrane, m.along), mix(plain(rays, m.along), (206, 210, 230), step(0.25, 0.8, m.along)), ray)
        alpha = np.where(ray, 140 - 40 * m.along, 44.0)
    else:
        colour = mix(plain(membrane, m.along), rays, ray)
    if name == "caudal":
        edge = (m.position < 0.05) | (m.position > 0.95)
        colour = mix(colour, (150, 138, 164), 0.55 * step(0.35, 0.0, m.along))
        alpha = np.where(edge, 165.0, np.where(ray, 132.0, 84.0)) + 30 * step(0.4, 0.0, m.along)
    if name == "pectoral":
        alpha = np.where(m.position < 0.05, 170.0, np.where(ray, 112.0, 62.0))
    ragged = 1 - 0.05 * cell_random(m.cell, 0, 2)
    return colour, np.where(m.inside & (m.along <= ragged), alpha, 0.0)


SOLID = {"head": paint_head, "jaw": paint_jaw, "sac": paint_sac, "tube": paint_tube, "eye": paint_eye, "barbel": paint_barbel}
CUT = {"frame": paint_frame, "papilla": paint_papilla, "thread": paint_thread}


def paint(model, parts):
    faces = model.faces()
    picture = np.zeros((HEIGHT, WIDTH, 4))

    def put(name, painter, bleed):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        texels = np.dstack(painter(attrs))
        if bleed:       # also the texels just beyond the edge, which a face may still catch
            texels, mask = paintkit.bleed(texels, mask, bleed)
        picture[mask] = texels[mask]
    for name, painter in SOLID.items():
        put(name, painter, 1 if name in ("tube", "barbel") else 2)
    put("clear", paint_clear, 2)
    for name, painter in CUT.items():
        put(name, painter, 0)
    for name, value in (("mouth", (150, 112, 122, 255)), ("sleeve", (188, 196, 224, 28))):
        x, y = LAYOUT[name]
        picture[y:y + PATCH, x:x + PATCH] = value
    for name, fin in parts.items():
        put(name, lambda attrs, fin=fin, name=name: paint_fin(paintkit.FinMap(attrs[..., 0], attrs[..., 1], fin.rays), name), 0)
    return picture


def save(path, picture):
    """As paintkit.save, but it keeps the alpha of the clear parts."""
    picture = np.clip(np.rint(picture), 0, 255).astype(np.uint8)
    picture[picture[..., 3] == 0] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture, "RGBA").save(path)


# ---------------------------------------------------------------------------------------------
# Animations.

SIDES = (("right", 1), ("left", -1))


def ripple(clip, amplitude, cycles, step_lag=75):
    """The long anal fin swings in a wave that runs from the front to the tail."""
    for i, name in enumerate(ANAL_PIECES):
        clip.rotate(name, lambda phase, l=i * step_lag: (0, 0, amplitude * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hanging in the water with the tail a little lower, held there by the rippling anal fin and slow beats of the hind body.
    idle = animkit.Clip(2.5, 75)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 45), ("tail", 4.0, 100), ("caudal_fin", 6.0, 150)], cycles=2)
    ripple(idle, 7, 3)
    for side, s in SIDES:
        idle.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * (-4 + 9 * sine(phase, 4, 80 * (s < 0))), s * 8 * sine(phase, 4, 90 + 80 * (s < 0))))
        idle.rotate(f"barbel_{side}", lambda phase, s=s: (3 * sine(phase, 1, 60 * s), s * 6 * sine(phase, 1, 40 + 50 * s), 0))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("root", lambda phase: (-10 + 1.2 * sine(phase, 1, 90), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1), 0))
    clips["idle"] = idle

    # Cruising at one length a second: two beats a second, a wave in the hind two thirds.
    swim = animkit.Clip(1.0, 48)
    animkit.yaw_wave(swim, [("body", 1.8, 0), ("rear", 5.0, 55), ("tail", 8.5, 110), ("caudal_fin", 12.0, 160)], cycles=2)
    ripple(swim, 6, 2)
    for side, s in SIDES:
        swim.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * (12 + 4 * sine(phase, 2, 40)), 0))
        swim.rotate(f"barbel_{side}", lambda phase, s=s: (2 * sine(phase, 1, 70 * s), s * 10 + 3 * sine(phase, 2, 120), 0))
    swim.hold("root", "rotation", (-4, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, paired fins and barbels laid back.
    dart = animkit.Clip(0.3333, 24)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 9.5, 55), ("tail", 14.0, 110), ("caudal_fin", 17.0, 160)], cycles=2)
    for name in ANAL_PIECES:
        dart.hold(name, "scale", (1, 0.8, 1))
    for side, s in SIDES:
        dart.hold(f"pectoral_{side}", "rotation", (0, s * 27, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, s * 10, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=s: (0, s * 88 + 4 * sine(phase, 2, 120), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground and slap
    # back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 5.5 + 4.5 * max(0.0, -curl(phase)) + 1.2 * max(0.0, curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -18), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 14 - 8 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (0, -29, 0))
    flop.rotate("barbel_right", lambda phase: (0, -6 + 5 * curl(phase), 0))
    flop.rotate("barbel_left", lambda phase: (0, 14 + 5 * curl(phase), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    picture = np.zeros((HEIGHT, WIDTH, 4))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        picture[mask, :3] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        picture[mask, 3] = 255
    return picture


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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    save(ASSETS / f"textures/entity/{NAME}.png", layout_picture(fish) if args.layout else paint(fish, fin_parts))
    check_layout(fish)
