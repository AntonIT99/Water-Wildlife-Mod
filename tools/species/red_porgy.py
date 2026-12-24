"""Red porgy, pagre commun (Pagrus pagrus): model, texture and animations.

    python tools/species/red_porgy.py            writes the three asset files
    python tools/species/red_porgy.py --layout   writes a texture that shows the layout instead

An adult of 36 cm total length at real size: 16 units to the block, so 5.76 units from the snout to
the tips of the tail. Places on the fish are percents of that length: `d` behind the tip of the snout,
heights `p` above the lowest point of the belly. They are measured from a fresh fish and a living one,
both photographed exactly from the side, and the posture is that of the living one: head 25 %, body 32 %
deep behind the head, the eye above the middle of the head, the mouth low, the tail stalk 7 %, the
scales end at 80 % and the tail is forked to 88 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_porgy"
WIDTH, HEIGHT = 512, 256
DENSITY = 78        # texels per unit: a texel is about 0.8 millimetres of fish
EYE_DENSITY = 124
LENGTH = 5.76
PERCENT = LENGTH / 100
BELLY = 0.2         # height of the lowest point of the belly


def z(d):
    return d - LENGTH / 2


def u(d):
    """Percents of the length in units."""
    return np.asarray(d, float) * PERCENT


def h(p):
    """Percents above the belly as height above the entity's origin."""
    return BELLY + np.asarray(p, float) * PERCENT


# Outline of head and trunk in percents: back and belly, half width.
STATIONS = np.array([
    (0.0, 9.6, 5.3, 1.75),
    (1.3, 13.0, 4.5, 2.65),
    (3.4, 16.3, 3.6, 3.45),
    (6.0, 19.7, 2.8, 4.15),
    (8.5, 22.4, 2.1, 4.75),
    (11.5, 24.9, 1.4, 5.35),
    (15.5, 27.4, 0.8, 5.95),
    (20.0, 29.6, 0.3, 6.40),
    (25.0, 31.3, 0.0, 6.75),
    (31.0, 32.3, 0.0, 6.85),
    (37.0, 32.4, 0.3, 6.75),
    (43.0, 31.8, 0.9, 6.45),
    (51.0, 30.0, 1.8, 5.75),
    (59.0, 26.8, 3.8, 4.70),
    (65.0, 23.4, 6.4, 3.60),
    (71.0, 19.6, 9.1, 2.50),
    (75.5, 17.7, 10.3, 1.75),
    (80.0, 17.6, 9.9, 1.05),
])
OUTLINE = Profile(("top", "bot", "w"), np.stack([u(STATIONS[:, 0]), h(STATIONS[:, 1]), h(STATIONS[:, 2]), u(STATIONS[:, 3])], axis=1))
CORNER = 7.6                      # of the mouth
MOUTH_CORNER = float(u(CORNER))
JOINTS = tuple(float(v) for v in u([51.0, 71.0, 80.0]))      # body | rear | tail | caudal fin
AXIS = float(h(13.75))            # height of the middle of the tail
DORSAL_START, ANAL_START = float(u(27.0)), float(u(53.0))
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is a blunt ridge that rounds
# off early, the widest point lies just below half height, and the belly is broad.
BODY_SHAPE = [(0.36, 0.035), (0.68, 0.132), (0.88, 0.295), (1.00, 0.54), (0.92, 0.75), (0.60, 0.940)]
REAR_SHAPE = [(0.38, 0.040), (0.70, 0.140), (0.90, 0.300), (1.00, 0.52), (0.91, 0.73), (0.58, 0.930)]
TAIL_SHAPE = [(0.46, 0.05), (0.80, 0.17), (0.97, 0.33), (1.00, 0.50), (0.94, 0.67), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.028, 0.046, 0.034, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, sloping down to below the front of the eye."""
    return h(7.3) - d * float(h(7.3) - h(4.9)) / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.92 * w, b + 0.42 * (m - b), z(d)), (0.56 * w, b + 0.10 * (m - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)),
                     (0.6 * w, m - 0.004, z(d)), (0.3 * w, m - 0.005, z(d)), (0, m - 0.005, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above.
    The sweep is linear, which leaves the front of each lip one flat face a side."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.12], [0.046, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    # In front of the eye the ring at the corner of the mouth leans forward, so that the whole eye finds
    # room on the flat cheek behind it.
    corner = section(u([6.0, 6.1, 6.3, 6.7, CORNER, CORNER, CORNER, CORNER]), [(0.43, 0.020), (0.79, 0.068), (0.98, 0.155), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section(u([17.6, 17.6, 17.5, 17.3, 17.3, 16.8, 14.8, 12.8]), [(0.38, 0.026), (0.72, 0.088), (0.95, 0.205), (1.0, 0.68), (0.88, 0.85), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section(u([11.8, 11.8, 11.8, 11.8, 11.8, 11.6, 10.6, 9.8]), [(0.40, 0.021), (0.75, 0.076), (0.96, 0.2), (1.0, 0.7), (0.90, 0.85), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * 0.46
    gill = section(u([24.2, 24.2, 24.2, 24.3, 25.4, 25.1, 20.8, 16.4]), [(0.36, 0.032), (0.69, 0.122), (0.89, 0.280), (1.0, 0.52), (0.92, 0.735), (0.57, 0.925)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.007, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.94
    fork[:, 2] += (0.15, 0.18, 0.22, 0.26, 0.26, 0.22, 0.18, 0.15)
    # The upper lip is a thick collar: its ring runs closer to the tip on top than at the sides.
    lip = snout(u(1.3), [(0.48, 0.05), (0.82, 0.19), (0.98, 0.48)])
    lip[:4] = [(0, h(11.0), z(u(0.45))), (u(1.35), h(10.85), z(u(0.55))), (u(2.2), h(10.4), z(u(0.85))), (u(2.63), mouth(u(1.3)) + u(1.75), z(u(1.35)))]
    return [
        snout(0.00, [(0.50, 0.10), (0.84, 0.30), (0.99, 0.62)]),
        lip,
        snout(u(3.4), [(0.45, 0.033), (0.80, 0.12), (0.97, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(u([32.5, 32.5, 32.5, 32.5, 32.8, 33.0, 32.0, 30.0]), BODY_SHAPE),
        section(u(42.5), BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(u(59.0), REAR_SHAPE),
        section(u(65.0), REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(u(75.5), TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 13, 15
EYE = dict(d=float(u(11.6)), y=float(h(17.5)), radius=float(u(2.75)))
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.28    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (386, 2), "eye": (336, 2), "jaw": (345, 118), "mouth": (440, 172), "gills": (450, 172),
          "pectoral": (276, 174), "pelvic": (276, 214), "dorsal_1": (2, 198), "dorsal_2": (144, 176), "anal": (412, 205)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 12, 10           # rays of the dorsal fin
SHARED = 8                      # the bones part behind this spine; both show its membrane, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """One long fin: the third to fifth spine are the highest, none of them drawn out into a thread."""
    spines = u([3.9, 6.6, 8.7, 9.1, 9.0, 8.7, 8.3, 7.9, 7.5, 7.1, 6.8, 6.6])
    soft = u([6.6, 6.7, 6.8, 6.8, 6.7, 6.5, 6.2, 5.8, 5.2, 4.3])
    bases = np.concatenate([np.linspace(DORSAL_START, u(56.6), SPINES), np.linspace(u(58.4), u(70.2), SOFT)])
    return lean(bases, [*spines, *soft], np.interp(np.arange(SPINES + SOFT), [0, 2, 6, 12, 21], [16, 33, 42, 50, 66]))


def anal_rays():
    lengths = u([2.4, 4.4, 5.5, 6.2, 6.3, 6.2, 6.0, 5.7, 5.3, 4.8, 4.0])
    bases = np.concatenate([[ANAL_START, u(54.5), u(56.1)], np.linspace(u(57.6), u(68.6), 8)])
    return lean(bases, lengths, np.interp(np.arange(11), [0, 3, 10], [38, 48, 68]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    spread = np.linspace(-1, 1, 19)
    shares = [0, 0.12, 0.35, 0.65, 0.85, 0.94, 1.0]
    far = u(np.interp(np.abs(spread), shares, [88.0, 88.5, 91.7, 97.0, 99.8, 100.4, 99.8]))     # the outermost texels of a tip are cut away
    wide = np.sign(spread) * u(np.interp(np.abs(spread), shares, [0, 1.8, 5.4, 10.1, 13.6, 15.2, 15.9]))
    caudal = [((u(79.7) + 0.05 * (1 - abs(t)), AXIS + 0.205 * t), (d, AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # long, pointed and curved: the upper rays reach over four times as far as the lowest
        length = u(np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.0, 8.2, 12.2, 17.0, 23.0, 28.0, 28.6]))
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-32, -11, -0.5, 2]))
        base = np.array([0.02 * t, 0.095 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = u([(13.4, 3.9), (15.9, 2.8), (15.3, 0.8), (13.6, -1.1), (11.2, -2.7), (8.4, -3.7)])
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.072, -0.072, 6), pelvic_tips)]
    first, second = dorsal[:SHARED + 2], dorsal[SHARED:]
    more = dict(pad=0.032)
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 5, SHARED + 1], embed=0.08, **more),
        "dorsal_2": Fin(second, [0, 4, 9, len(second) - 1], embed=0.08, **more),
        "anal": Fin(anal, [0, 2, 5, 10], embed=0.08, **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], embed=0.16, **more),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], embed=0.08, **more),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.08, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.352, float(h(8.6)), z(u(27.0))])
PECTORAL_ALONG = unit([0.25, 0.02, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.20, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.140, float(h(0.8)), z(u(29.2))])
PELVIC_ALONG = unit([0.30, -0.26, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.08, 0))
    body = model.bone("body", "root", (0, 1.08, z(u(37))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(4.6)), z(u(7.8))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.1)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= 4:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, 1.2, z(0.27)), island="mouth")
        elif i == GILL_RING:                # the step behind the edge of the gill cover
            mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.95, 1) + centre - (0, 0, 0.14), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2) if mesh is caudal else None):  # on the stalk the fin itself closes ridge and keel
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.036):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.004, z(d)), *below], d)
    chin = Loft([jaw_ring(0.012, 0.98, tongue=0.004), jaw_ring(0.09), jaw_ring(0.22), jaw_ring(MOUTH_CORNER + 0.02, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(h(5.2)), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][j] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=on_grid(name, parts[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim, dome = circle(SOCKET, -0.010), circle(EYE_RIM, 0.020), circle(0.66, 0.044)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, turned
# into percents of the length.

# A rosy back with a breath of lilac over pink silver. The flank stays very light and keeps some pink
# down to the belly: in the dim light on an upright flank, white would turn grey and a deeper pink would look like salmon.
BACK_TO_BELLY = ([0.00, 0.07, 0.17, 0.30, 0.45, 0.62, 0.80, 1.00],
                 [(142, 84, 106), (166, 104, 124), (199, 141, 158), (228, 176, 192), (245, 197, 211), (254, 203, 216), (255, 216, 225), (254, 240, 243)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.25, 0.42, 0.60, 0.78, 1.00],
                  [(132, 78, 98), (154, 94, 114), (190, 132, 150), (222, 170, 186), (244, 194, 208), (251, 213, 222), (253, 236, 240)])
BLUE = (172, 196, 246)
WINE = (150, 74, 96)
LATERAL_LINE = ([22.5, 25.0, 30.0, 36.0, 43.0, 50.0, 57.0, 64.0, 71.0, 76.0, 81.0],
                [23.2, 24.8, 26.0, 26.0, 25.1, 23.5, 21.1, 18.6, 16.1, 14.9, 14.4])
ROWS_ABOVE = 6      # rows of scales between the lateral line and the back
ROW = 1.70          # height of those below it at the shoulder
SCALE_LENGTH = 1.08


def percents(d, y):
    return d / PERCENT, (y - BELLY) / PERCENT


def rows(d, p, ring, t):
    """Number of the scale row at a place, 0 at the lateral line and negative above it: parallel to
    the back above the lateral line, levelling out below it."""
    half = rings()
    at_line, girth = [], []
    for points in half:
        share = Loft.share(points)
        line = h(np.interp((points[:, 2] + LENGTH / 2) / PERCENT, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / PERCENT)
    index = np.arange(len(half))
    line, girth = np.interp(ring, index, at_line), np.interp(ring, index, girth)
    narrow = np.interp(d, [34, 52, 72], [1.0, 0.90, 0.68])
    below = (t - line) * girth
    level = below - np.interp(d, *LATERAL_LINE) + max(LATERAL_LINE[1])
    deep = 0.7 * step(1.5, 19.0, below)
    below = (1 - deep) * below / narrow + deep * level
    return np.where(t < line, ROWS_ABOVE * (t / np.maximum(line, 0.05) - 1), below / ROW)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, p = percents(d + LENGTH / 2, y)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t + 0.03 * (noise(d * 0.13, t * 4, 8) - 0.5), *BACK_TO_BELLY)
    row = rows(d, p, ring, t)
    number = np.round(row)
    across = np.abs(row - number) * 2                     # 0 in the middle of a row, 1 between two
    along = d / SCALE_LENGTH + 0.5 * (number % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, number + 40, 5)
    scaled = step(0.99, 0.84, t) * step(80.0, 76.0, d) * (t > 0.02)
    # each scale: a silvery middle and a rosy hind edge
    colour *= (1 + scaled * (0.05 * step(0.80, 0.25, np.hypot((cx - 0.45) * 1.6, across)) + 0.045 * (chance - 0.5)))[..., None]
    edge = np.minimum(step(0.24, 0.06, np.abs(cx - 0.94 + 0.42 * across ** 2)) + 0.45 * step(0.75, 0.98, across), 1)
    colour = mix(colour, (176, 92, 118), scaled * np.interp(t, [0.0, 0.30, 0.55, 0.86], [0.22, 0.19, 0.13, 0.04]) * edge)
    # single scales and whole patches flash, as polished silver does
    flash = step(0.50, 0.80, noise(d * 0.13, p * 0.24, 6))
    middle = (across < 0.65) * (cx < 0.78)
    streak = noise(d * 0.10, number * 0.8, 7)     # whole stretches of a row shine more than the next
    colour = mix(colour, (253, 246, 251), scaled * (middle * (0.08 + 0.18 * (chance > 0.74) + 0.22 * step(0.40, 0.80, streak)) + 0.24 * step(0.45, 0.85, streak) + 0.18 * flash) * step(0.12, 0.30, t))
    # a lilac glance over the shoulder and the upper flank
    colour = mix(colour, (190, 152, 206), 0.26 * step(0.35, 0.75, noise(d * 0.11, t * 5, 9)) * step(0.58, 0.36, t) * step(72, 60, d))
    # faint blue dashes, one to a scale, in rows: a gleam rather than dots
    dash = (cx > 0.15) & (cx < 0.62) & (across < 0.36)
    often = paintkit.cell_random(column, number + 70, 18) < 0.30 + 0.35 * noise(d * 0.17, number * 0.9, 21)
    colour = mix(colour, BLUE, 0.54 * scaled * dash * often * (d > 27) * step(74, 64, d) * np.interp(t, [0.05, 0.16, 0.26, 0.40, 0.58], [0.35, 0.50, 1.0, 0.9, 0.0]))
    # lateral line: a thin row of rosy dashes, one to a scale, below a pale edge
    height = p - np.interp(d, *LATERAL_LINE)
    on_trunk = (d > 24.5) & (d < 80)
    colour = mix(colour, (156, 78, 92), 0.58 * ((np.abs(height) < 0.13) & on_trunk) * (cx < 0.72))
    colour = mix(colour, (255, 228, 224), 0.42 * ((height > 0.13) & (height < 0.40) & on_trunk) * (cx < 0.72))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.84, 0.93, 1.0, 1.04, 1.03, 1.0, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 0.16, t * 7, 1) - 0.5))[..., None]
    # stalk of the tail: rosier all round, turning into the pink of the fin
    colour = mix(colour, (220, 142, 156), 0.75 * step(72, 82, d) * step(1.0, 0.72, t) + 0.35 * step(76, 82, d) * step(0.72, 1.0, t))
    # a dark line where the fin stands on the back, and the wine-red spot at its last rays
    colour *= (1 - 0.14 * (t < 0.012) * (d > 27) * (d < 70.5))[..., None]
    spot = np.hypot((d - 68.8) / 4.2, (t - 0.030 - 0.012 * (d - 68.8)) / 0.095) + 0.35 * (noise(d * 1.1, t * 30, 23) - 0.5)
    colour = mix(colour, (116, 44, 60), 0.78 * step(1.10, 0.30, spot))
    # shadow behind the gill cover, pale skin around the root of the pectoral fin with the dark axil above it
    colour *= (1 - 0.28 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 3.4) * (k < 6.5))[..., None]
    colour = mix(colour, (250, 226, 224), 0.65 * step(1.05, 0.75, np.hypot((d - 26.9) / 2.0, (p - 8.4) / 2.6)))
    colour = mix(colour, (112, 40, 54), 0.70 * step(1.25, 0.70, np.hypot((d - 27.3) / 1.15, (p - 10.8 - 0.35 * (d - 27.3)) / 0.70)))
    # the darker nape runs a little way on over the shoulder
    colour = mix(colour, WINE, 0.30 * step(34, 25, d) * step(0.24, 0.10, t))
    head = paint_head(mask, d, p, k, ring, t, xs, ys)
    nape = step(17.0, 24.0, d + 2.0 * (noise(d * 0.8, t * 30, 28) - 0.5)) * step(0.36, 0.28, t)     # no seam: the scales begin little by little
    return np.where((ring <= GILL_RING)[..., None], mix(head, colour, nape), colour)


def paint_head(mask, d, p, k, ring, t, xs, ys):
    """Wine-red on top and between eye and mouth, pink silver on the cheek and the gill cover. Mottling
    comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.5, block(t) * 13, 2)
    head = ramp(t, *HEAD_TO_THROAT)
    # the bare front of the head: a wine-red veil from the forehead down to the upper jaw, up to below the eye
    ex, ey, er = EYE["d"] / PERCENT, (EYE["y"] - BELLY) / PERCENT, EYE["radius"] / PERCENT
    veil = step(14.8, 11.2, d - 0.25 * (p - 12)) * step(5.4, 7.4, p) * step(1.0, 3.0, d)
    head = mix(head, (188, 106, 136), (0.62 + 0.20 * (fleck - 0.5)) * veil)
    head = mix(head, WINE, 0.42 * step(0.30, 0.10, t) * step(4.0, 7.5, d) * step(20.0, 13.5, d))     # between and behind the eyes
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.86, 0.95, 1.04, 1.0, 0.99, 0.96, 1.0])[..., None]
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    # around the eye a soft violet, and above it a glance of blue
    away = np.hypot(block(d) - ex, block(p) - ey) / er
    head = mix(head, (184, 128, 164), 0.34 * step(1.75, 1.28, away))
    above = (block(p) - ey) / er / np.maximum(away, 0.1)
    head = mix(head, (140, 150, 224), 0.42 * np.round(3 * step(1.66, 1.34, away) * step(0.45, 0.85, above)) / 3)

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    edge = [(18.0, 19.0), (18.4, 14.5), (18.2, 10.0), (17.3, 6.4), (14.9, 4.0), (11.4, 3.5)]
    cheek_line, _ = paintkit.polyline_distance(d, p, edge)
    behind = (d > np.interp(p, [3.5, 4.0, 6.4, 10.0, 14.5, 19.0], [11.4, 14.9, 17.3, 18.2, 18.4, 18.0])) & (p < 19.0)
    sides = step(0.92, 0.80, t)     # on the level throat a height says nothing about the place
    cheek = ~behind & (d > 8.0) & (p < 14.5) & (p > 3.2)
    head *= (1 + cheek * sides * (0.07 * step(4.6, 0.6, np.hypot(d - 14.4, (p - 9.4) * 0.9)) - 0.10 * step(1.5, 0.25, cheek_line)))[..., None]
    head = mix(head, (255, 238, 240), 0.46 * behind * sides * step(0.25, 0.5, cheek_line) * step(2.2, 1.0, cheek_line) * step(19.0, 16.5, p))
    sheen = np.round(step(0.42, 0.78, noise(block(d) * 0.27, block(p) * 0.30, 4)) * 3) / 3
    head = mix(head, (255, 236, 238), 0.34 * (behind | (cheek & (d > 14))) * sides * sheen)
    head = mix(head, (158, 88, 104), 0.50 * sides * (cheek_line < 0.18) * step(18.8, 15.0, p))
    # scales on cheek, gill cover and nape; snout and the flange of the preopercle are bare
    scale_row = np.floor(ys / 6.0)
    in_row = np.abs(ys / 6.0 - scale_row - 0.5) * 2
    scale_along = (xs + 0.5) / 5.0 + 0.5 * (scale_row % 2)
    rim = step(0.26, 0.06, np.abs(scale_along - np.floor(scale_along) - 0.90 + 0.42 * in_row ** 2))
    scaly = sides * np.maximum(step(14.5, 16.5, d) * (p > ey - 3), (cheek & (away > 1.6) & (d > 13.5) & (cheek_line > 1.4)) | (behind & (cheek_line > 1.8)))
    head = mix(head, (196, 118, 134), 0.20 * scaly * rim)
    # upper hind corner of the gill cover: a dark wine-red edge; below it the pale membrane
    head = mix(head, (118, 38, 52), 0.78 * step(GILL_RING - 0.17, GILL_RING - 0.07, ring) * step(3.05, 3.35, k) * step(4.75, 4.35, k))
    head = mix(head, (252, 232, 230), 0.55 * (ring > GILL_RING - 0.10) * (k > 4.75) * (k < 6.6))
    head *= (1 - 0.05 * step(0.86, 0.90, t) * step(11, 14, d) * ((t * 26) % 1 < 0.3))[..., None]

    # Thick pale lips, a fold behind them, two nostrils in front of the eye.
    cleft = percents(0.0, mouth(d * PERCENT))[1]
    height = np.interp(d, [1.3, 3.4, 5.4, 7.6], [1.75, 1.60, 1.15, 0.50])   # the whole first ring, then a strip that narrows to the corner
    front = (p > cleft - 0.35) & (d < 7.7)
    lip = front & ((ring < 1) | (p < cleft + height))
    fold = front & ~lip & ((ring < 1.14) | (p < cleft + height + 0.32))
    head = mix(head, (240, 190, 192), 0.90 * lip)
    head = mix(head, (255, 226, 224), 0.50 * lip * (p > cleft + 0.55 * height))
    head = mix(head, (128, 58, 76), 0.55 * fold)
    head = mix(head, (118, 54, 66), 0.80 * step(7.9, 6.9, d) * (p > cleft - 0.55) * (p < cleft + 0.22))
    for at in ((7.0, 17.0), (7.9, 17.7)):
        head = mix(head, (74, 30, 44), 0.80 * (np.hypot(d - at[0], p - at[1]) < 0.30))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / PERCENT
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(251, 214, 219), (251, 216, 222), (250, 216, 222), (252, 228, 232), (253, 238, 240)])
    colour = mix(colour, (196, 130, 138), 0.42 * (np.abs(k - 1.72) < 0.13) * step(0.9, 1.7, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 0.46, k * 5, 6) - 0.5) - 0.14 * step(2.2, 0.8, d))[..., None]     # the tip looks forward and gets more light
    return mix(colour, (150, 82, 90), 0.40 * (k < 1.09))


def paint_eye(attrs):
    """Golden iris, coppery red above, a bright ring around the large dark pupil, one highlight; around
    it the raised rim of the socket, bluish on top."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, up = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(up, [-0.9, -0.3, 0.3, 0.85], [(240, 214, 176), (240, 206, 138), (226, 158, 84), (188, 92, 58)])
    colour = mix(colour, (140, 66, 56), 0.45 * step(0.74, 0.94, radius))
    colour = np.where(((radius > 0.47) & (radius < 0.60))[..., None], (255, 226, 142), colour)
    colour = np.where((radius <= 0.47)[..., None], (14, 13, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (96, 50, 62), colour)
    rim = ramp(up, [-1.3, -0.4, 0.35, 0.8, 1.3], [(240, 196, 198), (216, 158, 168), (178, 126, 162), (142, 146, 220), (134, 136, 208)])
    colour = np.where((radius > 1.03)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.036), np.abs(b - 0.036)) < 0.0125)[..., None], (252, 250, 246), colour)
    return colour, radius <= SOCKET


RAY = 0.0072        # half the width of a fin ray, just over a texel in all


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def paint_dorsal(m, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`: pale pink skin with a
    breath of lilac between stouter, rosier spines, rounded behind."""
    colour = ramp(m.along, [0.0, 0.45, 1.0], [(218, 150, 166), (236, 180, 194), (242, 194, 204)])
    colour = mix(colour, (196, 176, 222), 0.40 * step(0.35, 0.75, noise(m.position * 24, m.along * 3, 15)) * (m.cell < SPINES - 1))
    colour *= (1 + 0.06 * (noise(m.position * 60, m.along * 5, 7) - 0.5) - 0.16 * step(0.16, 0.0, m.along))[..., None]
    soft = m.cell + m.across >= SPINES - 0.5
    colour = np.where(soft[..., None], rays_of(m, colour, (204, 126, 144), RAY, 0.55, first=SPINES - 1), colour)
    colour = mix(colour, (200, 104, 122), 0.42 * step(0.86, 0.98, m.along) * soft)
    thick = np.interp(m.along, [0, 1], [0.0160, 0.0095])
    spine = (m.ray < thick) & ~soft
    colour = np.where(spine[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(212, 130, 146), (204, 110, 126), (190, 84, 100)]), colour)
    # behind each spine the membrane falls away from its tip: the pointed edge of the front half
    notch = np.interp(m.cell, [0, 1, 7, SPINES - 1], [0.42, 0.34, 0.25, 0.12])
    limit = np.where(m.cell >= SPINES, 1 - 0.03 * np.sin(np.pi * m.across), 1 - notch * np.clip(m.across, 0, 1) ** 0.7)
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(soft, RAY, thick)) & (m.along <= 1.03))


def paint_anal(m):
    """Pale pink, turning bluish white towards the edge; three stout spines in front."""
    colour = ramp(m.along, [0.0, 0.40, 0.75, 1.0], [(238, 186, 198), (240, 196, 210), (236, 212, 230), (232, 226, 248)])
    colour *= (1 + 0.06 * (noise(m.position * 40, m.along * 5, 11) - 0.5) - 0.12 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (218, 144, 158), RAY, 0.50, first=3)
    front = (m.ray < 0.0135) & (m.cell + m.across < 2.5)
    colour = np.where(front[..., None], (250, 224, 224), colour)
    limit = 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pelvic(m):
    """Bluish white with a touch of pink at the root and a white spine in front."""
    colour = ramp(m.along, [0.0, 0.30, 0.65, 1.0], [(212, 172, 184), (200, 176, 200), (190, 184, 216), (200, 202, 230)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (168, 148, 188), RAY, 0.50, first=1)
    colour = np.where(((m.cell == 0) & (m.across < 0.42))[..., None], (226, 224, 240), colour)
    limit = 1 - 0.05 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_caudal(m, rays):
    """Dark pink with white tips to both lobes: the mark by which the species is told from its
    relatives. The hind margin is only a little deeper in colour, never black."""
    rays = np.asarray(rays, float)
    length = np.interp(m.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1))
    left = (1 - m.along) * length                 # distance from the hind margin
    outwards = np.abs(2 * m.position - 1)         # 0 at the fork, 1 at the upper and the lower edge
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(224, 148, 160), (222, 146, 160), (214, 132, 150), (204, 116, 136)])
    colour *= (1 + 0.06 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    lines = (m.ray < RAY) | ((np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > 0.45))
    colour = mix(colour, (182, 86, 108), 0.40 * lines * step(0.10, 0.40, m.along))
    colour = mix(colour, (176, 72, 94), 0.40 * step(0.12, 0.03, left) * step(0.80, 0.55, outwards))
    edge = (1 - outwards) / 2 * (len(rays) - 1) * m.gap      # distance from the upper or lower edge
    colour = mix(colour, (250, 212, 214), 0.45 * (edge < 0.030) * step(0.05, 0.25, m.along))
    ragged = 0.05 * (paintkit.cell_random(np.floor(m.position * 54), 0, 33) - 0.5)
    tip = m.along * outwards ** 0.55 + ragged
    colour = mix(colour, (246, 206, 210), 0.80 * step(0.72, 0.80, tip) * (outwards > 0.5))
    colour = mix(colour, (255, 250, 251), 0.95 * step(0.78, 0.84, tip) * (outwards > 0.5))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint_pectoral(m):
    """Pale translucent pink, rosier along the upper edge and at the root."""
    colour = ramp(m.along, [0.0, 0.12, 0.5, 1.0], [(226, 152, 164), (238, 180, 192), (244, 198, 208), (249, 214, 222)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (218, 138, 156), RAY, 0.45, branch=0.62)
    colour = np.where(((m.ray < 0.016) & (m.cell + m.across < 0.45))[..., None], (218, 130, 148), colour)
    limit = 1 - 0.03 * (1 - np.abs(2 * m.across - 1))
    return colour, m.inside & (m.along <= limit) | (m.ray < RAY)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (188, 104, 110)), ("gills", (150, 74, 88))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 4, 0, 31)
    beyond = (xs > np.nonzero(mask)[1].max() - 4) & (ys > LAYOUT["eye"][1] + EYE_SIZE + 4) & (ys < LAYOUT["jaw"][1])
    alpha &= ~(beyond & ~mask)
    alpha &= ~(mask & (attrs[..., 4] > FIRST_CAUDAL + 0.30 + 0.62 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": lambda m: paint_caudal(m, parts["caudal"].rays), "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - DORSAL_START
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: 1.9 tail beats a second for 0.9 lengths. The deep front stays stiff and the drive comes
    # from the tail; the pectoral fins, laid half back, give a little with every beat.
    swim = animkit.Clip(0.52, 14)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.6, 50), ("tail", 9.8, 105), ("caudal_fin", 14.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, 0, sign * 5))
    fold_dorsal(swim, 0.14, 0.07)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 7, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 12, sign * 10))
    fold_dorsal(dart, 0.33, 0.20)
    dart.hold("anal_fin", "position", (0, 0.08, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.68 + 0.36 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -15), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (4 + 4 * max(0.0, curl(phase))), 0))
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
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.09)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
