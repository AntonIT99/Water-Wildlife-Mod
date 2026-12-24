"""African butterflyfish (Pantodon buchholzi) of the forest waters of West and Central Africa: model, texture and animations.

    python tools/species/african_butterflyfish.py            writes the three asset files
    python tools/species/african_butterflyfish.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the chin to the tip of
the longest tail rays. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the lower jaw, `h` the height above it. The outline from the side is
measured from a living fish in an aquarium, the breadth and the spread wings from one seen from above.

It is built for a life right below the surface: a level back, a belly like the hull of a boat, a mouth that opens upwards,
pectoral fins like the wings of a butterfly, and pelvic fins that are nothing but a few long threads.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "african_butterflyfish"
WIDTH, HEIGHT = 384, 200
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a third of a millimetre of fish
SNOUT = 47.5            # height of the tip of the lower jaw, which puts the ends of the threads at y = 0
MIDDLE = SNOUT - 6.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower jaw: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.2, 3.00),
    (1.0, 1.7, -3.0, 3.50),
    (2.0, 2.1, -4.8, 3.95),
    (3.4, 2.4, -6.7, 4.60),
    (5.4, 2.6, -8.3, 5.30),
    (8.4, 2.8, -10.3, 6.05),
    (12.0, 2.95, -12.4, 6.75),
    (15.5, 3.05, -14.4, 7.20),
    (22.0, 3.3, -16.6, 7.75),
    (28.0, 3.45, -17.3, 7.90),
    (35.0, 3.5, -17.2, 7.70),
    (42.0, 3.35, -16.5, 7.05),
    (47.0, 3.1, -15.5, 6.30),
    (52.0, 2.9, -13.8, 5.45),
    (57.0, 2.6, -11.7, 4.45),
    (63.5, 1.7, -9.5, 3.20),
    (69.0, 1.3, -8.5, 2.10),
    (72.0, 1.2, -8.4, 0.0),
])
# The line where the jaws meet: it falls steeply from the tip of the snout to below the hind edge of the eye.
MOUTH = Profile(("m",), [(0.0, 0.2), (1.0, -0.9), (2.0, -2.5), (3.4, -4.4), (5.8, -6.4), (8.4, -7.9)])
MOUTH_CORNER = 8.4
JOINTS = (47.0, 63.5, 69.0)       # body | rear | tail | caudal fin; dorsal and anal fin stand on the rear
AXIS = SNOUT - 3.6                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The back is level, the belly a hull.
HEAD_SHAPE = [(0.56, 0.010), (0.90, 0.120), (1.00, 0.380), (0.93, 0.660), (0.56, 0.900)]
BODY_SHAPE = [(0.56, 0.015), (0.89, 0.105), (1.00, 0.330), (0.90, 0.645), (0.54, 0.895)]
REAR_SHAPE = [(0.54, 0.020), (0.86, 0.120), (1.00, 0.350), (0.88, 0.665), (0.50, 0.900)]
TAIL_SHAPE = [(0.78, 0.090), (0.78, 0.090), (1.00, 0.430), (0.72, 0.850), (0.72, 0.850)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
LIP = 4         # index of the point where the jaws meet
ANCHOR = 3      # index of the widest point, where the texture is anchored
STEP = (0.0, 0.0, 0.40, 0.75, 0.75, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    return SNOUT + MOUTH("m", d)


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def swept(d):
    """How far the sides of the foremost rings lie behind their middle: from above the mouth is a wide arch."""
    return float(np.interp(d, [0.0, 0.7, 3.4, MOUTH_CORNER], [1.9, 1.8, 1.2, 0.0]))


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    side = d + swept(d)
    w, m, b, low = half_width(d) * scale, mouth(side), bot(side), bot(d)
    return [(0.95 * w, m, z(side)), (0.62 * w, low + 0.25 * (min(m, mouth(d)) - low) + 0.35 * (b - low), z(d + 0.4 * swept(d))), (0, low, z(d))]


FRONT = (0.7, 3.4)       # the upper lip begins this far behind the chin; a second ring rounds the snout


def rings():
    front = []
    for d in FRONT:
        w, t, back = half_width(d), top(d), swept(d)
        lip = np.array((0.95 * w, mouth(d + back), z(d + back)))
        centre = np.array((0, mouth(d), z(d)))
        upper = [(fx * w, t - fy * (t - lip[1]), z(d + back * fx ** 2)) for fx, fy in ((0.54, 0.02), (0.88, 0.16), (1.00, 0.52))]
        front.append(np.array([(0, t, z(d)), *upper, lip, (lip + centre) / 2, centre]))
    front[0][:4, 2] += (0.9, 0.8, 0.5, 0.2)     # the snout slopes, so that light falls on the upper lip
    corner = section(MOUTH_CORNER, HEAD_SHAPE)
    corner[LIP:] = chin_points(MOUTH_CORNER)
    gill = section([13.0, 13.3, 14.6, 15.9, 15.5, 13.6, 11.4], [(0.56, 0.012), (0.90, 0.115), (1.03, 0.360), (0.96, 0.660), (0.57, 0.900)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.2, 0)], axis=1)
    end = section(72.0, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp, rounded edge on the fin
    end[:, 2] += (-1.6, -0.4, -0.4, 0.4, -0.4, -0.4, -1.6)
    return [
        *front,
        corner,
        gill,
        shoulder,
        section(22.5, BODY_SHAPE),
        section(33.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 7, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (228, 2), "jaw": (340, 2), "mouth": (340, 40), "gills": (350, 40), "lip": (360, 40), "nostril": (370, 40), "eye": (340, 52),
          "pectoral": (2, 112), "dorsal": (108, 112), "anal": (108, 148), "threads": (212, 100)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (56.0, 62.5)
ANAL_BASE = (51.0, 62.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Small and far back; its first rays are the longest and lean over the root of the tail."""
    tips = [(66.5, 10.0), (71.0, 11.4), (72.0, 9.6), (71.4, 7.6), (70.4, 5.8), (69.0, 4.2)]
    return [((d, float(top(d))), (p, SNOUT + q)) for d, (p, q) in zip(np.linspace(*DORSAL_BASE, 6), tips)]


def anal_rays():
    """Large; the first rays reach furthest down, the edge behind them is hollow."""
    tips = [(55.0, -20.0), (58.6, -22.8), (62.6, -23.4), (64.6, -21.4), (65.4, -18.6), (66.2, -16.2), (67.4, -14.0), (68.2, -11.8), (67.8, -10.0)]
    return [((d, float(bot(d))), (p, SNOUT + q)) for d, (p, q) in zip(np.linspace(*ANAL_BASE, 9), tips)]


def caudal_rays():
    """Rounded above and below, with the middle rays drawn out into a long point."""
    tips = [(77.0, 6.0), (81.6, 7.0), (85.4, 6.4), (87.2, 4.4), (87.6, 2.0), (90.2, -0.2), (95.4, -1.8), (99.2, -3.2),
            (100.0, -5.0), (97.4, -6.8), (92.4, -8.4), (88.8, -10.4), (87.4, -12.6), (84.6, -14.4), (80.6, -15.2), (76.4, -14.0)]
    return [((69.6, AXIS + q), (p, SNOUT + high)) for q, (p, high) in zip(np.linspace(4.4, -4.5, 16), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs outwards, q forwards. The spread wing as it is seen from above."""
    tips = [(12.0, 2.4), (19.0, -0.6), (24.2, -4.6), (27.4, -9.6), (24.6, -12.8), (21.0, -15.6), (17.0, -18.0), (12.6, -19.8), (8.0, -20.8), (3.2, -20.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(2.0, -2.0, 10), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 2, 5], **more),
        "anal": Fin(anal_rays(), [0, 2, 5, 8], **more),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 9, 12, 15], pad=0.4, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 3, 6, 9], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right wing at rest: half spread, raised a little and tilted, so that it shows from the side too.
PECTORAL_ORIGIN = np.array([6.3, SNOUT - 10.8, z(20.0)])
PECTORAL_ALONG = unit([0.86, 0.30, 0.42])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, unit([-0.42, 0.36, -0.84])), PECTORAL_ALONG))
CAMBER = 1.6        # how far the outer end of the wing's hind part hangs below the plane of its leading edge

# The free rays of a pelvic fin, seen from the side: distance behind the root of the fin and below it.
PELVIC_D = 25.5
FRONT_THREADS = [[(-1.0, 0), (-4.2, -8), (-9.6, -16.5), (-14.4, -23.0)], [(0.0, 0), (-1.5, -10), (-2.8, -20), (-0.8, -29.0)]]
REAR_THREADS = [[(1.0, 0), (2.8, -10), (6.0, -20), (11.0, -28.0)], [(2.0, 0), (4.6, -9), (9.4, -18), (15.6, -25.4)], [(3.0, 0), (7.6, -8.0), (14.2, -15.0), (22.0, -20.4)]]
# Their sheets: rows of (height, front edge, hind edge, how far out). Two hang on each side and bend outwards.
FRONT_SHEET = [(1.6, -2.4, 0.6, 0.0), (-11.0, -8.0, 0.0, 5.4), (-30.0, -20.0, 1.2, 9.4)]
REAR_SHEET = [(1.6, 0.6, 4.6, 0.3), (-10.0, 1.6, 11.0, 2.6), (-28.8, 4.5, 32.0, 5.6)]


def add_threads(model):
    """Two sheets a side with the threads painted on; they hang from the same root, one behind the other."""
    x0, y0 = LAYOUT["threads"]
    for name, sheet, shift in (("front", FRONT_SHEET, 20.5), ("rear", REAR_SHEET, 24.0)):
        def uv(p, q):
            return x0 + (p + shift) * DENSITY, y0 + (1.6 - q) * DENSITY
        for (qa, a0, a1, xa), (qb, b0, b1, xb) in zip(sheet, sheet[1:]):
            for side in (1, -1):
                flat = [(a0, qa), (a1, qa), (b1, qb), (b0, qb)]
                points = [(side * (1.7 + x), float(bot(PELVIC_D)) + q, float(z(PELVIC_D)) + p) for (p, q), x in zip(flat, (xa, xa, xb, xb))]
                model.mesh("pelvic_right" if side > 0 else "pelvic_left").add(points, [uv(*pq) for pq in flat], outward=(side, 0.3, 0), island="threads",
                                                                              attrs=flat, mirrored=side < 0)


EYE_AT, EYE_SIZE = (5.5, -1.35), 2.35


def eye_points():
    """The right eye: eight places on its rim and its middle, which stands out. The fish looks up a little."""
    normal = unit([0.93, 0.30, -0.20])
    along = unit(np.cross([0, 1, 0], normal))
    if along[2] < 0:
        along = -along
    up = unit(np.cross(normal, along))
    up = up if up[1] > 0 else -up
    centre = np.array([5.05, SNOUT + EYE_AT[1], z(EYE_AT[0])])
    angles = np.arange(8) * np.pi / 4 + np.pi / 8
    flat = [(EYE_SIZE * np.cos(a), EYE_SIZE * np.sin(a)) for a in angles]
    return [centre + p * along + q * up for p, q in flat], flat, centre + 0.95 * normal


def eye_uv(pq):
    x, y = LAYOUT["eye"]
    return x + 8 + pq[0] * DENSITY, y + 8 - pq[1] * DENSITY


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
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", np.array([1.7, float(bot(PELVIC_D)) + 0.6, float(z(PELVIC_D + 1))]))):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=ANCHOR)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= LIP:
            continue                        # the open mouth
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            inside = (0, SNOUT, float(z(6))) if i < CORNER_RING else axis(points)
            mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js, rows in (((0, 1, 5, 6), (0, 0, 1, 1)), ((1, 2, 4, 5), (0, 0, 1, 1)), ((2, 3, 4), (0, 0.5, 1))):
            x, y = LAYOUT["lip"]
            body.add([tip[j] * (side, 1, 1) for j in js], [(x + PATCH / 2, y + 0.5 + v * (PATCH - 1)) for v in rows], outward=(0, 0.3, -1), island="lip")
    # Palate, which follows the arch of the lip, and the throat behind the jaw, which shows below it when it drops.
    roof = [(ring[POINTS - 1] if i < CORNER_RING else np.array((0, hinge[LIP, 1], hinge[LIP, 2])), ring[LIP]) for i, ring in enumerate(loft.rings[:CORNER_RING + 1])]
    for (a_mid, a), (c_mid, c) in zip(roof, roof[1:]):
        for side in (1, -1):
            body.add([p * (side, 1, 1) for p in (a_mid, a, c, c_mid)], patch("mouth"), outward=(0, -1, 0), island="mouth")
    low, lower, lowest = (loft.flat[CORNER_RING][j] + corner + (1, 0) for j in (4, 5, 6))
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], [low, low, lower, lower], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([hinge[5], hinge[5] * flip, hinge[6]], [lower, lower, lowest], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 4, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a steep scoop whose tip is the foremost point of the fish.
    def jaw_ring(d, scale=1.0):
        return np.array(chin_points(d, scale)) - (0, 0.04, 0)
    chin = Loft([jaw_ring(0.0), jaw_ring(FRONT[1] - 0.2, 1.02), jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 3.0, float(z(7.0))), island="jaw", attrs=attrs, mirrored=side < 0)
    floor = [np.array((0, mouth(d) - deep, z(d))) for d, deep in ((0.0, 0.0), (FRONT[1], 0.9), (MOUTH_CORNER + 0.2, 0.6))]
    x, y = LAYOUT["lip"]
    rim_uvs = [(x + PATCH / 2, y + v) for v in (3.5, 3.5, 5.5, 5.5)]     # the rim shows even while the mouth is shut
    for (a_mid, a), (c_mid, c), uvs, name in zip(zip(floor, chin.rings), zip(floor[1:], chin.rings[1:]), (rim_uvs, patch("mouth")), ("lip", "mouth")):
        for side in (1, -1):
            jaw.add([p * (side, 1, 1) for p in (a_mid, a[0], c[0], c_mid)], uvs, outward=(0, 1, 0), island=name)
    front = chin.rings[0]
    for side in (1, -1):    # the front of the chin
        jaw.add([p * (side, 1, 1) for p in (floor[0], front[0], front[1], front[2])], [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)],
                outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes, standing out, and the two little tubes of the nostrils.
    rim, flat, pupil = eye_points()
    x, y = LAYOUT["nostril"]
    for side in (1, -1):
        for a in range(0, 8, 2):
            js = (a, a + 1, (a + 2) % 8)
            body.add([p * (side, 1, 1) for p in (pupil, *(rim[j] for j in js))], [eye_uv((0, 0)), *(eye_uv(flat[j]) for j in js)], outward=(side, 0, 0),
                     island="eye", attrs=[(0, 0), *(flat[j] for j in js)], mirrored=side < 0)
        root = np.array((2.5, float(top(2.2)) - 0.7, float(z(2.0))))
        body.add([(root + p) * (side, 1, 1) for p in ((0, 0, 0), (0, 0, 1.0), (1.00, 0.45, -0.20), (0.90, 0.50, -0.80))],
                 [(x + 0.5, y + 0.5), (x + 0.5, y + 3.5), (x + 5.5, y + 3.5), (x + 5.5, y + 0.5)], outward=(0, 1, 0), island="nostril")

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        mesh = model.mesh(f"pectoral_{side}")
        # lit from its upper side
        parts["pectoral"].add_to(mesh, PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(0, 1, 0),
                                 mirror=side == "left", mirrored=side == "left")
        for face in mesh.faces:     # the wing is not a board: it sags towards its hind edge
            face.points = [(px, py - CAMBER * float(np.clip(-q / 14, 0, 1.4) * np.clip(np.hypot(p, q) / 20, 0, 1)), pz) for (px, py, pz), (p, q) in zip(face.points, face.attrs)]
    add_threads(model)

    square = [0, 2, 4, 6]
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=[(rim[j] + (0.35, 0, 0), eye_uv(flat[j])) for j in square], keep=("caudal",), without=("jaw",), tolerance=0.0155)
    close_far_snout(model, loft, corner)
    return to_size(model), parts


def close_far_snout(model, loft, corner):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[LIP, 0] * tip[LIP, 0], tip[LIP, 1] + 0.4 * (hinge[k, 1] - hinge[LIP, 1]), tip[LIP, 2]]) for k in (LIP + 1, POINTS - 1))
    lip_uv = loft.flat[0][LIP] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[LIP], tip[POINTS - 1]], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([tip[POINTS - 1], tip[LIP], cheek, chin_tip], [lip_uv] * 4)):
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
# The game halves the light on a flank that faces east or west and gives the back all of it, so the flank is
# painted much lighter than the back.

SKIN = ([0.00, 0.12, 0.22, 0.34, 0.48, 0.62, 0.78, 0.90, 1.00],
        [(120, 84, 46), (130, 92, 50), (186, 134, 70), (236, 182, 102), (238, 184, 116), (242, 194, 142), (250, 214, 176), (250, 226, 198), (240, 216, 190)])
DARK, BLACK, GOLD, PALE, SILVER = (84, 52, 32), (34, 24, 22), (255, 210, 118), (255, 244, 214), (255, 246, 232)
SCALE, ROW = 5, 5       # length of a scale and distance of the rows of scales, in texels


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


def blob(d, h, at, size, turn=0.0):
    """1 in the middle of an oval spot, softly down to 0 at its edge."""
    a = np.radians(turn)
    p, q = d - at[0], h - at[1]
    r = np.hypot((p * np.cos(a) + q * np.sin(a)) / size[0], (q * np.cos(a) - p * np.sin(a)) / size[1])
    return step(1.0, 0.45, r)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    head = ring <= GILL_RING
    colour = ramp(t, *SKIN)
    rim, v, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    trunk = ~head * step(14.0, 17.0, d)

    # Two rows of scales along the upper flank shine like brass, the lower flank is silvery and rosy.
    brass = step(1.0, 0.45, np.abs(h - np.interp(d, [15, 30, 50, 70], [0.0, -0.6, -1.0, -1.4])) / 3.4) * trunk
    colour = mix(colour, GOLD, brass * np.where(chance > 0.30, 0.72, 0.18))
    colour = mix(colour, (232, 176, 164), 0.42 * step(1.0, 0.2, np.abs(h + 9.0) / 5.0) * step(14, 20, d) * step(52, 40, d))
    colour = mix(colour, SILVER, 0.60 * (chance > 0.72) * trunk * step(0.56, 0.68, t) * step(0.98, 0.90, t))

    # Dark marbling in clouds, denser on the hind part, which run together into faint bars.
    cloud = noise(d * 0.22, t * 6 + 40, 3) * 0.55 + noise(d * 0.60, t * 15 + 40, 8) * 0.45
    bars = np.max([step(1.0, 0.2, np.abs(d + 0.25 * h - at) / wide) for at, wide in ((19.5, 2.6), (30.0, 2.6), (41.0, 3.6), (52.0, 3.6), (61.5, 3.0), (69.5, 2.2))], axis=0)
    marble = step(0.52, 0.64, cloud + 0.17 * bars * step(0.10, 0.34, t) + 0.05 * step(34, 52, d)) * step(0.94, 0.62, t)
    colour = mix(colour, DARK, 0.52 * marble * trunk * np.where(brass > 0.5, 0.60, 1.0))
    # rims of the scales, softly, and pepper of dark dots, one or two texels each
    colour = mix(colour, (92, 60, 36), 0.21 * (rim <= 1.0) * trunk * step(0.90, 0.72, t))
    dots = paintkit.cell_random(np.floor(d * 1.5), np.floor(h * 1.5), 21) > 0.86
    colour = mix(colour, (84, 54, 42), 0.32 * dots * step(0.30, 0.45, t) * step(0.96, 0.80, t))

    # Head: brown crown, pale golden cheek.
    colour = mix(colour, (232, 184, 112), 0.55 * head * step(0.30, 0.45, t) * step(0.96, 0.84, t))
    colour = mix(colour, (134, 92, 50), 0.50 * head * step(0.26, 0.12, t) * (noise(d * 0.8, x * 0.8 + 9, 4) > 0.45))
    # bright patches behind the eye and on the upper edge of the gill cover, with the dark between them
    colour = mix(colour, GOLD, 0.85 * blob(d, h, (11.0, -0.2), (2.5, 1.7)))
    colour = mix(colour, GOLD, 0.75 * blob(d, h, (13.2, -3.4), (2.2, 1.2), -25))
    colour = mix(colour, BLACK, 0.70 * blob(d, h, (15.2, -1.9), (3.0, 0.9), -10))
    colour = mix(colour, BLACK, 0.80 * blob(d, h, (17.4, -0.2), (1.2, 1.1)))
    # the dark band: from the crown through the eye down to the corner of the mouth
    band, _ = polyline_distance(d, h, [(10.2, 2.9), (8.6, 1.4), (6.0, -1.4), (4.4, -4.4), (4.0, -6.0)])
    colour = mix(colour, BLACK, 0.88 * step(1.65, 1.0, band) * head * (t > 0.10))
    # pale bone of the upper jaw behind it, and before the eye
    bone, _ = polyline_distance(d, h, [(5.4, -5.0), (7.2, -6.6), (9.6, -8.0)])
    colour = mix(colour, PALE, 0.80 * step(0.75, 0.35, bone) * head)
    colour = mix(colour, (255, 222, 150), 0.65 * blob(d, h, (2.6, -1.2), (1.2, 1.7)))
    # gill cover: crease of the cheek, the red of the gills, the shaded free edge
    crease, _ = polyline_distance(d, h, [(9.8, -2.6), (11.0, -5.0), (10.9, -7.6), (9.4, -9.4)])
    colour = mix(colour, (140, 92, 58), 0.55 * step(0.50, 0.22, crease) * head)
    colour = mix(colour, (196, 56, 44), 0.72 * blob(d, h, (13.4, -6.2), (1.7, 2.9), 12) * head)
    colour = mix(colour, (255, 232, 180), 0.50 * head * (ring > GILL_RING - 0.22) * (k > 1.6) * (k < 5.6))
    colour = mix(colour, (96, 60, 40), 0.70 * head * (ring > GILL_RING - 0.08) * (k > 1.6) * (k < 5.7))
    colour = mix(colour, (120, 80, 56), 0.45 * ~head * (ring < GILL_RING + 1.10) * (k > 1.6) * (k < 5.6))
    # line of the mouth
    above = h - (mouth(d) - SNOUT)
    gape = (d < MOUTH_CORNER + 0.4) & (k <= LIP + 0.2)
    colour = mix(colour, (70, 44, 34), 0.75 * gape * (above < 0.42))
    # dark ring in which the eye sits
    socket = np.hypot(d - EYE_AT[0], h - EYE_AT[1])
    return mix(colour, (52, 34, 26), 0.70 * step(3.1, 2.5, socket) * head * (k > 0.8))


def paint_jaw(attrs):
    d, h, k = attrs[..., 2] + 50, attrs[..., 1] - SNOUT, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(238, 198, 136), (240, 206, 154), (240, 214, 176), (232, 208, 178)])
    colour = mix(colour, BLACK, 0.85 * step(1.35, 0.9, np.abs(d - 0.25 * (h + 6) - 4.0)))        # the band goes on over the chin
    colour = mix(colour, PALE, 0.70 * step(1.0, 0.5, np.abs(d - 0.25 * (h + 6) - 6.6)))
    colour = mix(colour, (176, 128, 80), 0.45 * step(2.0, 0.6, d))
    return mix(colour, (70, 44, 34), 0.60 * (k < 0.16))


def paint_eye(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    r = np.hypot(p, q)
    colour = ramp(np.clip(q / EYE_SIZE, -1, 1), [-1.0, -0.2, 0.5, 1.0], [(255, 244, 214), (250, 214, 140), (150, 98, 54), (78, 50, 36)])    # pale below, dark above
    colour = mix(colour, (24, 18, 26), step(1.42, 1.22, r))
    colour = mix(colour, (58, 38, 28), 0.75 * step(1.95, 2.15, r) * (q > -0.8))
    glint = (np.abs(p + 0.55) < 0.35) & (np.abs(q - 0.60) < 0.35)
    return mix(colour, (222, 230, 246), 0.92 * glint)


def ray_width(m):
    """Distance to the nearer of the two rays, in percent of the length."""
    return np.minimum(m.across, 1 - m.across) * m.gap


def paint_clear(m, name, seed):
    """Dorsal, anal and tail fin: clear skin between golden rays, which carry dark dashes in rows across the fin.
    A cut-out texture cannot show glass: the skin gets the dull olive of brown water behind it."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(226, 166, 94), (218, 176, 114), (216, 186, 140), (222, 198, 160)])
    ray = ray_width(m) < np.where(m.gap > 1.2, 0.34, 0.24)
    colour = mix(colour, (255, 224, 152), 0.95 * ray)
    rows = {"caudal": 6.0, "anal": 4.5}.get(name, 3.5)
    wave = m.along * rows + 0.35 * (noise(m.position * 9, m.along * 3, seed) - 0.5) + 0.75 * paintkit.cell_random(np.round(m.position * (m.count - 1)), 0, seed)
    dash = (wave % 1.0 < 0.38) & (m.along > 0.08)
    colour = mix(colour, (72, 46, 32), np.where(ray, 0.84, 0.22) * dash)
    return mix(colour, (120, 80, 44), 0.45 * step(0.14, 0.0, m.along))


def paint_wing(m, seed):
    """The wing: dark brown with golden rays, a barred leading edge, pale windows in the middle and a pale fringe."""
    along = m.along
    colour = ramp(along, [0.0, 0.16, 0.36, 0.8, 1.0], [(214, 152, 74), (150, 98, 52), (94, 60, 38), (72, 46, 34), (66, 42, 34)])
    # each window lies between two rays, begins and ends where it likes, and is crossed by dark spots
    begin, end = 0.36 + 0.16 * paintkit.cell_random(m.cell, 1, seed), 0.70 + 0.12 * paintkit.cell_random(m.cell, 2, seed)
    spots = (along * 11 + 0.5 * (m.cell % 2)) % 1.0 < 0.30
    window = (along > begin) & (along < end) & (m.cell > 1) & (np.abs(m.across - 0.5) < 0.40)
    colour = mix(colour, (236, 214, 166), np.where(spots, 0.25, 0.84) * window)
    colour = mix(colour, (222, 172, 96), 0.58 * (ray_width(m) < 0.24) * (along < 0.86) * (m.cell > 0))
    lead = m.cell == 0
    colour = mix(colour, np.where((along * 7 % 1.0 < 0.5)[..., None], (76, 48, 34), (242, 206, 138)), 0.80 * lead * (along > 0.14))
    return mix(colour, (236, 214, 172), 0.85 * (along > 0.955))


def edge_of(name, m):
    """How far the fin reaches between two rays: their tips stand free, most of all in the tail."""
    dip = {"caudal": 0.17, "anal": 0.10, "dorsal": 0.12}.get(name, 0.05)
    between = np.clip(2 * np.minimum(m.across, 1 - m.across), 0, 1)
    return 1 - dip * between * (ray_width(m) > 0.30)


def paint_threads(picture, alpha):
    """The free rays of the pelvic fins: pale, faintly ringed threads, joined by skin only at their root."""
    x0, y0 = LAYOUT["threads"]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    for threads, shift in ((FRONT_THREADS, 20.5), (REAR_THREADS, 24.0)):
        p, q = (xs - x0) / DENSITY - shift, 1.6 - (ys - y0) / DENSITY
        web = np.zeros(p.shape, bool)
        for a, b in zip(threads, threads[1:]):
            down = np.clip(-q, 0, None)
            left, right = (np.interp(down, [-c[1] for c in line], [c[0] for c in line]) for line in (a, b))
            dip = 5.4 - 2.2 * np.sin(np.pi * np.clip((p - left) / np.maximum(right - left, 1e-6), 0, 1))
            web |= (p >= left) & (p <= right) & (down < dip) & (q < 1.6)
        web |= (q >= 0) & (q < 1.6) & (p > threads[0][0][0] - 0.6) & (p < threads[-1][0][0] + 0.6)
        picture[web], alpha[web] = ramp(np.clip(-q, 0, 6), [0, 2, 6], [(214, 146, 108), (222, 172, 128), (228, 196, 160)])[web], True
        for line in threads:
            line = spread(smooth(line), 24)
            line = np.concatenate([line[:1] + (0, 1.6), line])
            distance, where = polyline_distance(p, q, line)
            on = distance < np.interp(where, [0, 0.25, 0.7, 1.0], [0.44, 0.34, 0.27, 0.24])
            tone = ramp(where, [0, 0.3, 1.0], [(196, 124, 82), (232, 200, 158), (246, 232, 208)])
            tone = mix(tone, (150, 104, 74), 0.55 * (where * 17 % 1.0 < 0.36))
            picture[on], alpha[on] = tone[on], True


def smooth(points):
    """A curve through a few points, as a hanging thread runs."""
    points = np.asarray(points, float)
    s, fine = np.arange(len(points)), np.linspace(0, len(points) - 1, 40)
    return np.stack([np.polyval(np.polyfit(s, points[:, c], len(points) - 1), fine) for c in (0, 1)], axis=1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (206, 128, 110)), ("gills", (112, 60, 44)), ("nostril", (236, 190, 116))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["lip"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = ramp(np.arange(PATCH), [0, 3, 5], [(140, 96, 54), (214, 164, 98), (150, 98, 62)])[:, None], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for seed, name in enumerate(("dorsal", "anal", "caudal", "pectoral")):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        colour[mask] = (paint_wing(m, seed + 7) if name == "pectoral" else paint_clear(m, name, seed + 7))[mask]
        alpha[mask] = (m.inside & (m.along <= edge_of(name, m)))[mask]
    paint_threads(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def wings(clip, angles, shut=None):
    """Turns both wings alike: `angles` gives pitch, fold (backwards) and lift of the right one at a phase.
    `shut` narrows the fan, as its rays close when it is laid back along the flank."""
    for side, sign in (("right", 1), ("left", -1)):
        def turn(phase, s=sign):
            pitch, fold, lift = angles(phase)
            return pitch, s * fold, s * lift
        clip.rotate(f"pectoral_{side}", turn)
        if shut:
            clip.hold(f"pectoral_{side}", "scale", shut)


def threads(clip, trail, sway, cycles, splay=0.0):
    """The threads hang, or stream backwards by `trail` degrees, and follow the water a little."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        clip.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (trail + sway * animkit.sine(phase, cycles, l), 0, s * (splay + 0.6 * sway * animkit.sine(phase, cycles, l + 90))))


def animations():
    clips = {}
    sine = animkit.sine

    # Lying in wait below the surface: the wings spread level and trembling, the threads hanging.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.1, 45), ("tail", 2.0, 95), ("caudal_fin", 3.4, 145)], cycles=1)
    wings(idle, lambda phase: (21 + 3 * sine(phase, 3, 60), -16 + 3 * sine(phase, 3), -16 + 5 * sine(phase, 3, 120)))
    threads(idle, 0, 3.5, 1)
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (1.5 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.010 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Swimming: the wings folded back along the flanks, the threads streaming.
    swim = animkit.Clip(1.0, 48)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 3.8, 50), ("tail", 6.4, 105), ("caudal_fin", 9.0, 155)], cycles=2)
    wings(swim, lambda phase: (-5, 12 + 2 * sine(phase, 2), 27 + 2 * sine(phase, 2, 60)), shut=(0.75, 0.7, 1.1))
    threads(swim, 34, 3, 2)
    swim.rotate("dorsal_fin_2", lambda phase: (-3 + 1.5 * sine(phase, 2), 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, everything pressed on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.0, 50), ("tail", 14.0, 105), ("caudal_fin", 16.0, 155)])
    wings(dart, lambda phase: (6, 1, 38), shut=(0.5, 0.5, 1.2))
    threads(dart, 64, 0, 1)
    dart.hold("dorsal_fin_2", "rotation", (-14, 0, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 8.6 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    wings(flop, lambda phase: (-5, 10 - 6 * max(0.0, curl(phase)), 28), shut=(0.75, 0.7, 1.1))
    threads(flop, 40, 3, 2)
    clips["flop"] = flop

    # Snapping at what falls on the water: the trapdoor of the lower jaw drops.
    clips["gape"] = animkit.Clip(1.0, 1).hold("jaw", "rotation", (34, 0, 0))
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
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
