"""Northern cavefish (Amblyopsis spelaea) of Mammoth Cave: model, texture and animations.

    python tools/species/northern_cavefish.py            writes the three asset files
    python tools/species/northern_cavefish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the lower lip to the
tip of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower lip, `h` the height above it. The outline from the side is
measured from an old exact drawing of the species, the breadth from living fish seen from above.

It has no eyes and no pigment. What shapes it is a broad head, flat as a shovel, and what colours it is the
blood that shows through the skin: at the gills, the throat and along the body cavity.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "northern_cavefish"
WIDTH, HEIGHT = 384, 160
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a quarter of a millimetre of fish
SNOUT = 21.8            # height of the lower lip, which puts the belly at y = 0.2
MIDDLE = SNOUT + 0.8    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -0.6, 3.60),
    (1.0, 1.7, -1.4, 4.20),
    (4.0, 3.1, -2.2, 6.30),
    (8.7, 4.4, -3.1, 7.75),
    (13.5, 5.5, -3.9, 8.50),
    (19.5, 6.6, -4.9, 8.75),
    (25.5, 7.2, -5.8, 8.15),
    (30.0, 7.45, -6.05, 7.50),
    (36.0, 7.5, -6.1, 6.90),
    (44.0, 7.3, -5.5, 5.90),
    (54.0, 6.3, -4.3, 4.45),
    (64.0, 5.0, -3.0, 3.10),
    (70.0, 4.8, -2.7, 2.40),
    (76.0, 5.2, -3.0, 1.50),
    (80.0, 5.5, -3.3, 0.0),
])
MOUTH_CORNER = 8.7
JOINTS = (44.0, 64.0, 76.0)       # body | rear | tail | caudal fin; dorsal and anal fin stand on the rear
AXIS = SNOUT + 1.1                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
HEAD_SHAPE = [(0.46, 0.030), (0.80, 0.150), (0.95, 0.370), (1.00, 0.690), (0.74, 0.935)]    # flat above and below
BODY_SHAPE = [(0.40, 0.040), (0.74, 0.155), (0.95, 0.365), (1.00, 0.690), (0.66, 0.925)]    # nearly a cylinder
REAR_SHAPE = [(0.40, 0.040), (0.74, 0.150), (0.95, 0.360), (1.00, 0.680), (0.66, 0.920)]
TAIL_SHAPE = [(0.80, 0.160), (0.80, 0.160), (1.00, 0.590), (1.00, 0.590), (0.78, 0.900)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.50, 0.85, 0.85, 0.50, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it rises towards the lips, the lower of which is the foremost point."""
    return SNOUT + 0.45 - np.asarray(d) * 1.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.76 * w, b + 0.24 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the mouth is a wide arch when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.0, 4.0, MOUTH_CORNER], [2.3, 2.2, 1.5, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


LIPS = (1.0, 4.0)       # the upper lip begins this far behind the lower one; a second ring rounds the snout


def rings():
    front = []
    for d in LIPS:
        w, m, t = half_width(d), mouth(d), top(d)
        front.append(rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in ((0.46, 0.05), (0.80, 0.24), (0.97, 0.62))),
                              (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d))
    front[0][:4, 2] += (1.3, 1.1, 0.7, 0.2)     # the snout slopes, so that light falls on the upper lip
    corner = section(MOUTH_CORNER, HEAD_SHAPE)
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill = section([22.2, 22.8, 24.2, 25.9, 26.4, 24.6, 21.4], [(0.44, 0.035), (0.79, 0.155), (0.98, 0.375), (1.03, 0.690), (0.74, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.2, 0)], axis=1)
    end = section(80.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp, rounded edge on the fin
    end[:, 2] += (-2.0, -0.6, -0.6, 0.4, 0.4, -0.8, -2.0)
    return [
        *front,
        corner,
        section(13.5, HEAD_SHAPE),
        section([18.6, 18.8, 19.2, 19.6, 19.4, 18.4, 17.6], HEAD_SHAPE),
        gill,
        shoulder,
        section(33.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(54.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (264, 2), "jaw": (264, 62), "mouth": (356, 2), "gills": (366, 2), "lip": (375, 2),
          "dorsal": (2, 104), "anal": (62, 104), "pelvic": (122, 104), "pectoral": (158, 104)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (47.2, 58.4)
ANAL_BASE = (49.6, 58.6)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """A round fan: the first rays are short, those in the middle the longest."""
    tips = spread([(50.6, 12.2), (52.6, 15.6), (55.4, 17.4), (58.6, 17.0), (60.8, 14.0), (61.3, 10.2), (60.6, 7.0)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    tips = spread([(51.8, -8.6), (53.8, -11.6), (56.8, -13.3), (60.2, -12.4), (62.2, -9.4), (62.2, -6.6), (61.2, -4.7)], 8)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 8), tips)]


def caudal_rays():
    """A paddle, not forked: the middle rays are the longest and give it a slightly pointed end."""
    rays = []
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, share, [100.0, 98.9, 97.0, 94.8, 91.4, 87.4, 83.2])
        high = np.interp(s, share, [0, 1.8, 4.2, 6.2, 7.5, 7.4, 6.3]) * np.sign(t)
        rays.append(((76.6, AXIS + 4.0 * t), (far, AXIS + 0.2 + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(15.6, 4.6), (17.6, 3.2), (17.8, 0.6), (16.0, -2.4), (12.8, -4.6), (9.0, -5.0)], 9)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 9), tips)]


def pelvic_rays():
    tips = spread([(4.6, 1.2), (5.2, 0.4), (4.9, -0.6), (3.8, -1.3)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.6, -0.6, 4), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5, 8], **more),
        "anal": Fin(anal_rays(), [0, 2, 5, 7], **more),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.4, embed=1.6),
        "pectoral": Fin(pectoral_rays(), [0, 4, 8], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], pad=0.4, embed=1.0),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.4, SNOUT - 1.8, z(27.8)])
PECTORAL_ALONG = unit([0.52, -0.10, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.5, SNOUT - 5.3, z(41.0)])
PELVIC_ALONG = unit([0.22, -0.52, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for i in range(CORNER_RING):
        loft.flat[i][:, 1] += (loft.rings[i][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js, rows in (((0, 1, 5, 6), (0, 0, 1, 1)), ((1, 2, 4, 5), (0, 0, 1, 1)), ((2, 3, 4), (0, 0.5, 1))):
            x, y = LAYOUT["lip"]
            body.add([tip[j] * (side, 1, 1) for j in js], [(x + PATCH / 2, y + 0.5 + v * (PATCH - 1)) for v in rows], outward=(0, 0.3, -1), island="lip")
    # Palate and back of the mouth.
    for a, c in zip(loft.rings[:CORNER_RING], loft.rings[1:]):
        body.add([a[4], a[4] * flip, c[4] * flip, c[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a broad scoop of its own that ends in front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(LIPS[1], 1.01), jaw_ring(MOUTH_CORNER + 0.2, 1.006)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.6, float(z(6.0))), island="jaw", attrs=attrs, mirrored=side < 0)
    for a, c in zip(chin.rings, chin.rings[1:]):
        jaw.add([a[0], a[0] * flip, c[0] * flip, c[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    front = chin.rings[0]
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=(), keep=("caudal",), without=("jaw",), tolerance=0.012)
    close_far_snout(model, loft, corner)
    return to_size(model), parts


def close_far_snout(model, loft, corner):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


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
# The game halves the light on a flank that faces east or west and gives the back all of it. So the flank is
# painted almost white, the back a little deeper, and every shade is a shift of hue and never grey.

SKIN = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.70, 0.84, 1.00],
        [(214, 222, 242), (222, 228, 246), (240, 238, 250), (255, 244, 244), (255, 236, 236), (255, 224, 224), (255, 236, 232), (255, 248, 244)])
BLOOD, ROSE, MAUVE, PALE = (240, 104, 122), (252, 176, 184), (212, 164, 206), (255, 253, 250)
SCALE, ROW = 5, 4       # length of a scale and distance of the rows of scales, in texels
# Rows of sensory papillae, each a short raised ridge: from where to where it runs, d and h.
RIDGES = [((3.4, 2.4), (3.9, 0.8)), ((6.3, 3.0), (6.7, 0.7)), ((9.4, 3.3), (10.0, 0.9)), ((12.4, 3.6), (12.9, 1.0)), ((15.3, 3.8), (15.9, 1.6)),
          ((10.6, -0.5), (11.0, -2.0)), ((13.7, 0.0), (14.1, -2.3)), ((16.5, 0.5), (16.7, -2.4)), ((21.0, 3.9), (21.5, 1.9)),
          ((31.0, 3.6), (31.4, 1.0)), ((36.0, 3.4), (36.4, 0.6)), ((41.0, 3.2), (41.4, 0.4)), ((46.5, 3.0), (46.9, 0.3)),
          ((52.0, 2.6), (52.3, 0.2)), ((58.0, 2.3), (58.3, 0.1)), ((64.0, 2.2), (64.2, 0.1)), ((70.0, 2.3), (70.2, 0.2))]


def scales():
    """The scale each texel belongs to: the texels to its rear edge, its distance 0..1 from the middle of the
    row, and the numbers of column and row. Scales are rounded behind, and every other row is shifted by half."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = np.abs(row - j)
        shift = 0.5 * (j % 2)
        reach = 1 - 0.85 * (v / 0.8) ** 1.7
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - xs / SCALE) * SCALE, v, i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best[1:]


def blob(d, h, at, size):
    """1 in the middle of an oval spot, softly down to 0 at its edge."""
    r = np.hypot((d - at[0]) / size[0], (h - at[1]) / size[1])
    return step(1.0, 0.25, r)


def ridges(colour, d, h):
    """A pale crest with its rosy foot behind it, both one texel wide."""
    for a, b in RIDGES:
        inside = (h <= a[1]) & (h >= b[1])
        behind = d - (a[0] + (b[0] - a[0]) * (a[1] - h) / (a[1] - b[1]))
        colour = mix(colour, PALE, 0.80 * inside * (np.abs(behind) < 0.17))
        colour = mix(colour, (238, 164, 180), 0.26 * inside * (np.abs(behind - 0.34) <= 0.17))
    return colour


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, *SKIN)
    # Living tissue is never even: slow drifts between bluish and rosy.
    drift = noise(d * 0.16, t * 5, 3) - 0.5
    colour = mix(colour, (255, 214, 214), 0.34 * np.clip(drift, 0, 1) * step(0.1, 0.35, t))
    colour = mix(colour, (222, 230, 250), 0.40 * np.clip(-drift, 0, 1))
    rim, v, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    trunk = ~head * step(26.0, 30.0, d) * step(0.99, 0.86, t)
    colour = colour * (1 + 0.035 * (chance - 0.5) * trunk)[..., None]
    colour = mix(colour, (226, 176, 194), 0.27 * (rim <= 1.0) * trunk)

    # Blood that shows through: along the lateral line, over the body cavity, and before the tail fin.
    colour = mix(colour, ROSE, 0.42 * step(1.0, 0.2, np.abs(h - np.interp(d, [26, 50, 76], [1.4, 0.9, 1.1])) / 0.8) * step(27, 33, d) * step(77, 60, d))
    cavity = step(1.0, 0.1, np.abs(h - np.interp(d, [26, 36, 46, 60], [-3.4, -3.8, -3.2, -2.0])) / 1.9) * step(62, 34, d) * ~head
    colour = mix(colour, (246, 138, 150), 0.62 * cavity)
    colour = mix(colour, (250, 178, 168), 0.50 * step(74.5, 78.6, d) * step(1.0, 0.5, np.abs(h - 1.1) / 5.0))
    # from above, two mauve fields behind the head on both sides of the pale line of the spine
    field = step(15.0, 23.0, d) * step(35.0, 25.0, d) * step(0.03, 0.08, t) * step(0.33, 0.20, t)
    colour = mix(colour, MAUVE, 0.62 * field * (0.55 + 0.8 * noise(d * 0.45, t * 16, 9)))
    colour = mix(colour, (246, 246, 252), 0.55 * (t < 0.030) * step(20, 26, d) * step(48, 44, d))

    sides = step(0.86, 0.78, t)     # on the level throat a height says nothing about the place
    # Gills: the red shines through the thin gill cover, strongest low down and before its edge.
    gills = np.maximum(blob(d, h, (22.4, -1.4), (5.2, 4.2)), 0.55 * blob(d, h, (17.0, -3.2), (5.5, 2.2)))
    colour = mix(colour, BLOOD, 0.74 * gills * np.where(head, 1.0, 0.45) * np.where(t > 0.84, 0.8, 1.0))
    colour = mix(colour, (250, 162, 168), 0.62 * step(0.80, 0.92, t) * step(8.0, 14.0, d) * step(27.0, 21.0, d))
    # crease of the preopercle, then the free edge of the gill cover: a pale seam before a deep rose line
    crease, _ = polyline_distance(d, h, [(16.6, 3.0), (18.3, 2.2), (18.9, 0.4), (18.6, -1.8), (17.2, -3.4), (14.6, -4.0)])
    colour = mix(colour, (222, 122, 142), 0.50 * sides * step(0.46, 0.20, crease) * head)
    ahead, _ = polyline_distance(d, h, [(16.1, 3.0), (17.8, 2.1), (18.35, 0.4), (18.1, -1.6), (16.8, -3.0)])
    colour = mix(colour, PALE, 0.45 * sides * step(0.40, 0.20, ahead) * head)
    colour = mix(colour, (255, 236, 234), 0.70 * head * (ring > GILL_RING - 0.17) * (k > 1.6) * (k < 5.6))
    colour = mix(colour, (214, 104, 126), 0.62 * head * (ring > GILL_RING - 0.055) * (k > 1.8) * (k < 5.5))
    colour = mix(colour, (232, 150, 166), 0.50 * ~head * (ring < GILL_RING + 1.13) * (k > 1.8) * (k < 5.6))
    # Flat crown and snout: a little yellowish, as skin over bone.
    colour = mix(colour, (250, 238, 228), 0.50 * step(13.0, 4.0, d) * step(0.62, 0.30, t))
    colour = ridges(colour, d, h)
    # where an eye would be there is only a shallow dimple; before it the nostril
    colour = mix(colour, (222, 184, 200), 0.34 * blob(d, h, (7.9, 1.9), (1.2, 1.0)))
    colour = mix(colour, (206, 134, 146), 0.60 * (np.hypot((d - 2.9) / 0.34, (h - 1.5) / 0.34) < 1))
    # the upper lip, and the shaded line of the mouth
    above = h - (mouth(d) - SNOUT)
    gape = (d < MOUTH_CORNER + 0.5) & (k <= WIDEST + 0.3)
    colour = mix(colour, (255, 226, 222), 0.60 * gape * (above > 0.3) * (above < 1.0))
    colour = mix(colour, (208, 120, 132), 0.26 * gape * (above >= 1.0) * (above < 1.34) * step(1.6, 3.6, d))
    colour = mix(colour, (178, 92, 104), 0.70 * gape * (np.abs(above) < 0.34))
    # base of the pectoral fin
    root = np.hypot((d - 28.2) / 1.5, (h + 1.7) / 2.2)
    return mix(colour, (244, 150, 160), 0.45 * step(1.1, 0.5, root) * ~head)


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.35, 1.0, 2.0], [(255, 232, 228), (255, 236, 232), (255, 238, 234), (255, 244, 240)])
    colour = mix(colour, ROSE, 0.55 * step(3.0, 9.0, d) * step(0.3, 1.0, k))
    colour = mix(colour, (222, 144, 154), 0.22 * (k > 0.42) * (k < 0.62) * step(1.8, 3.2, d))    # fold below the lip
    return mix(colour, (178, 92, 104), 0.45 * (k < 0.14) * (d > 2.6))


# The fins are clear, which a cut-out texture cannot show: they take the tone of glass in water, and the rays,
# denser than the membrane, are the whiter part.
BASE, CLEAR, RAY = (255, 232, 232), (229, 236, 247), (255, 255, 255)


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.22, 0.6, 1.0], [BASE, (242, 238, 245), CLEAR, (222, 231, 244)])
    colour = colour * (1 + 0.04 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, RAY, 0.85 * (near < 0.26) * (m.gap > 0.80))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, RAY, 0.45 * (twig < 0.20) * (m.gap > 1.3) * (m.along > 0.55))


def edge_of(name, m):
    """How far the fin reaches between two rays: their tips stand out a little from the clear skin."""
    dip = {"caudal": 0.045, "pelvic": 0.0}.get(name, 0.07)
    return 1 - dip * (np.minimum(m.across, 1 - m.across) * m.gap > 0.34) * (m.cell > 0) * (m.cell < m.count - 2)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (206, 108, 116)), ("gills", (206, 104, 124))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["lip"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = ramp(np.arange(PATCH), [0, 3, 5], [(252, 240, 234), (255, 226, 222), (232, 164, 170)])[:, None], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for seed, name in enumerate(("dorsal", "anal", "caudal", "pectoral", "pelvic")):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        # paired fins face upwards and get more light than the flank
        colour[mask] = (membrane(m, seed + 7) * (0.90 if name in ("pectoral", "pelvic") else 1.0))[mask]
        alpha[mask] = (m.inside & (m.along <= edge_of(name, m)))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def row(phase, lag=0.0):
    """One stroke of the oars. How far the fin is back against the body, 0..1, and how flat it is turned:
    it glides forward slowly with its edge first, then strikes back broad side on and rests there."""
    p = (phase - lag) % 1.0
    ease = lambda s: 0.5 - 0.5 * np.cos(np.pi * np.clip(s, 0, 1))
    back = 1 - ease(p / 0.42) if p < 0.42 else ease((p - 0.42) / 0.30)
    flat = np.sin(np.pi * p / 0.42) if p < 0.42 else 0.0
    return back, flat


def oars(clip, strokes, ahead, behind, feather):
    """Both pectoral fins row together, as this fish does, between the two angles."""
    for side, sign in (("right", 1), ("left", -1)):
        def turn(phase, s=sign):
            back, flat = row(phase * strokes)
            return feather * flat, s * (ahead + (behind - ahead) * back), s * 7 * (0.5 - back)
        clip.rotate(f"pectoral_{side}", turn)


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: slow small strokes of the oars, the body almost still, the wide mouth breathes.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 45), ("tail", 2.2, 95), ("caudal_fin", 3.6, 145)], cycles=2)
    oars(idle, 2, -26, 10, 12)
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (3 * sine(phase, 1), 0, s * 3 * sine(phase, 1, 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-1 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at half a length a second: one long stroke of the oars and a glide in two seconds, while the
    # tail beats gently once a second.
    swim = animkit.Clip(2.0, 64)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 2.6, 50), ("tail", 4.6, 105), ("caudal_fin", 7.0, 155)], cycles=2)
    oars(swim, 1, -42, 20, 20)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6 + 2 * sine(phase, 1), 0, s * 2))
    swim.rotate("dorsal_fin_2", lambda phase: (-3 + 1.5 * sine(phase, 1), 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.0, 50), ("tail", 14.5, 105), ("caudal_fin", 17.0, 155)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 6, 0))
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.8 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
