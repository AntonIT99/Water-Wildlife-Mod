"""Antarctic spiny plunderfish (Harpagifer antarcticus): model, texture and animations.

    python tools/species/antarctic_spiny_plunderfish.py            writes the three asset files
    python tools/species/antarctic_spiny_plunderfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the upper lip to the edge
of the tail fin. All measures below are per cent of that length: `d` behind the lip, `h` above the ground the
fish lies on, `x` from the plane of symmetry. Proportions are measured on photographs of living fish from above, from
the side and in the hand: head to the edge of the gill cover 31 %, eye at 13 %, greatest width 31 % without and
some 40 % with the spines of the gill cover, depth 21 %, the trunk narrowing abruptly behind 45 %, tail stalk
5 %, first dorsal fin of four short spines at 33 to 41 %, second from 43 to 82 %, pectoral fin 21 %.

Every fish is patterned differently. This one is rusty orange with the big cream patch over nape and back and the cream
saddles on the tail that many of them have.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "antarctic_spiny_plunderfish"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.28
U = LENGTH / 100        # one per cent of the length
DENSITY = 1.95 / U      # texels per unit
EYE_DENSITY = 3.2 / U


def z(d):
    return (d - 50) * U


def at(x, h, d):
    return np.array([x * U, h * U, z(d)])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# The trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (28.0, 20.4, 1.0, 14.6),
    (33.0, 21.2, 1.0, 14.4),
    (39.0, 20.6, 1.0, 12.9),
    (47.0, 17.0, 1.7, 8.2),
    (56.0, 13.4, 3.0, 5.2),
    (66.0, 11.2, 4.1, 3.6),
    (78.0, 9.6, 4.7, 2.2),
    (85.0, 9.2, 4.6, 1.5),
])
JOINTS = (47.0, 66.0, 84.0)     # body | rear | tail | caudal fin
AXIS = 6.9                      # height of the middle of the tail fin
# Cross-sections: share of the half width and of the depth below the back. The trunk is widest low down and flat below.
BODY_SHAPE = [(0.42, 0.035), (0.78, 0.17), (0.96, 0.40), (1.00, 0.64), (0.72, 0.93)]
TAIL_SHAPE = [(0.72, 0.10), (0.72, 0.10), (1.00, 0.42), (0.80, 0.82), (0.80, 0.82)]     # doubled points make no faces
POINTS = 7      # of a half ring
WIDEST = 4      # the texture is anchored at this point
LIP = 5         # lower edge of the upper lip on the first rings; after it comes the palate

# The head, ring by ring, seven points of (d, x, h). Ring 0 is the profile of the snout on the plane of symmetry. Point 2 is
# the brow over the eye, higher than the hollow between the eyes; point 3 the ridge of the cheek, 4 the widest place or the upper lip.
HEAD = [
    [(5.2, 0, 12.6), (3.6, 0, 11.8), (2.0, 0, 10.8), (1.1, 0, 9.6), (0.0, 0, 8.6), (0.5, 0, 6.6), (2.6, 0, 7.2)],
    [(6.6, 0, 13.7), (6.4, 3.0, 14.0), (5.6, 5.3, 13.3), (4.2, 7.0, 10.8), (3.0, 7.7, 8.0), (3.2, 7.5, 5.9), (4.6, 0, 6.6)],
    [(9.8, 0, 15.9), (9.6, 3.6, 17.1), (8.8, 6.8, 18.2), (8.6, 10.4, 11.4), (8.2, 11.5, 7.2), (8.0, 11.2, 4.8), (8.6, 0, 5.2)],
    # through the hind part of the eye and just behind the corner of the mouth: from here on the last points are the throat
    [(17.2, 0, 17.3), (17.2, 4.2, 18.4), (17.0, 7.8, 18.6), (16.6, 12.9, 11.9), (14.2, 13.8, 7.6), (12.4, 11.0, 1.8), (10.0, 0, 1.0)],
    [(23.0, 0, 18.4), (23.0, 5.2, 18.4), (23.0, 10.0, 17.0), (22.6, 14.8, 13.0), (21.8, 15.6, 8.2), (18.4, 12.0, 1.5), (15.0, 0, 0.9)],
    [(29.6, 0, 20.4), (29.6, 6.2, 20.0), (29.6, 11.6, 17.6), (30.4, 15.3, 13.2), (30.8, 15.9, 8.4), (25.6, 12.0, 1.7), (20.0, 0, 0.9)],
]
MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 8, 10, 11
STEP = np.array([0, 0, 0.5, 1.6, 1.9, 1.3, 0])      # how far the gill cover stands out from the shoulder


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([at(fx * OUTLINE("w", d), OUTLINE("top", d) - fy * (OUTLINE("top", d) - OUTLINE("bot", d)), d)
                     for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([at(x, h, d) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP * U, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail ends in a wedge on the rays of its fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS * U + (end[:, 1] - AXIS * U) * 0.8
    end[:, 2] += np.array((2.0, 2.6, 2.6, 4.0, 2.6, 2.6, 2.0)) * U
    return [*head, shoulder,
            section([38.0, 38.0, 38.4, 39.4, 39.6, 37.0, 34.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE), section(56.0, TAIL_SHAPE), section(JOINTS[1], TAIL_SHAPE), section(JOINTS[2], TAIL_SHAPE), end]


# The lower jaw, a trough a little shorter than the upper jaw: middle of the floor, edge of the lip, side of the chin, middle of the chin.
JAW = [
    [(2.8, 0, 5.6), (1.0, 0, 6.9), (1.5, 0, 4.0), (3.4, 0, 2.6)],
    [(5.0, 0, 5.0), (3.4, 7.2, 6.3), (4.0, 7.0, 3.0), (6.0, 0, 1.6)],
    [(11.0, 0, 3.0), (10.4, 11.8, 5.1), (12.2, 11.0, 1.7), (12.2, 0, 0.8)],
]
JAW_PIVOT = at(0, 4.6, 13.6)
EYE = dict(d=12.7, h=15.1, radius=2.9)
EYE_RIM = 1.26      # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * U * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (188, 2), "caudal": (90, 99), "dorsal_2": (2, 88), "anal": (90, 86), "dorsal_1": (139, 101),
          "pelvic": (169, 101), "jaw": (198, 74), "eye": (218, 66), "mouth": (246, 88), "gills": (246, 80), "spike": (244, 2)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit
SPIKE = (8, 14)     # width and length of the texture of a spine


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    return np.stack([np.interp(np.linspace(0, arc[-1], count), arc, contour[:, i]) for i in range(2)], axis=1)


def upright(bases, heights, leans, edge):
    """Rays of a fin on the midline, in the plane (d - 50, h), as units. `heights` below 0 point down."""
    rays = []
    for d, height, lean in zip(bases, heights, leans):
        foot, way = np.array([d - 50, OUTLINE(edge, d)]), np.radians(lean)
        rays.append((foot * U, (foot + (abs(height) * np.sin(way), height * np.cos(way))) * U))
    return rays


SOFT, SOFT_SPLIT = np.linspace(43.0, 82.0, 23), 13       # the second dorsal fin; this ray stands nearly on the joint to the tail
ANAL, ANAL_SPLIT = np.linspace(50.0, 81.0, 18), 9
SOFT[SOFT_SPLIT], ANAL[ANAL_SPLIT] = JOINTS[1], JOINTS[1]
PECTORAL_RAYS = 16


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d - 50, h)."""
    heights = np.interp(SOFT, [43, 46, 52, 62, 72, 79, 82], [4.6, 6.4, 7.4, 7.0, 6.2, 5.2, 3.8])
    down = -np.interp(ANAL, [50, 54, 62, 72, 81], [2.6, 3.4, 3.9, 4.0, 3.2])
    half = along_contour([(50.0, 0), (49.8, 1.8), (49.0, 3.8), (47.4, 5.4), (45.0, 6.0), (42.0, 5.3)], 6)
    tips = [(p, AXIS - q) for p, q in half[:0:-1]] + [(p, AXIS + q) for p, q in half]
    caudal = [(np.array((35.6, AXIS + 1.7 * s)) * U, np.array(t) * U) for s, t in zip(np.linspace(-1, 1, 11), tips)]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [52, -62]))
    reach = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.86, 1], [15.0, 18.0, 20.2, 21.0, 19.6, 16.4, 12.0])
    pectoral = [((0, q * U), (r * np.cos(a) * U, (q + r * np.sin(a)) * U)) for q, a, r in zip(np.linspace(3.4, -3.4, PECTORAL_RAYS), turn, reach)]
    pelvic = [((0, q * U), (p * U, s * U)) for q, p, s in ((1.6, 9.2, 3.2), (0.8, 11.6, 1.8), (0, 12.2, 0), (-0.8, 11.0, -1.8), (-1.6, 8.4, -3.0))]
    return {
        "dorsal_1": Fin(upright(np.linspace(34.0, 41.6, 4), [2.8, 4.2, 4.0, 2.6], [30, 34, 42, 54], "top"), [0, 3], pad=0.5 * U, embed=2.8 * U),
        "dorsal_2": Fin(upright(SOFT, heights, np.interp(SOFT, [43, 82], [22, 48]), "top"), [0, SOFT_SPLIT, 22], pad=0.4 * U, embed=1.6 * U),
        "anal": Fin(upright(ANAL, down, np.interp(ANAL, [50, 81], [40, 54]), "bot")[::-1], [0, 17 - ANAL_SPLIT, 17], pad=0.4 * U, embed=1.6 * U),
        "caudal": Fin(caudal, [0, 3, 7, 10], pad=0.4 * U, embed=1.6 * U),
        "pectoral": Fin(pectoral, [0, 4, 8, 12, 15], pad=0.5 * U, embed=2.4 * U),
        "pelvic": Fin(pelvic, [0, 4], pad=0.5 * U, embed=1.6 * U),
    }


# The right pectoral spreads out to the side and back, leaning on the ground; rays that would reach below the ground bend along it.
PECTORAL_ORIGIN = at(10.9, 7.4, 33.2)
PECTORAL_BASE = unit([-0.10, 1.0, 0.16])
PECTORAL_ALONG = unit([0.80, -0.06, 0.60])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.05, 0.66, -0.75]), PECTORAL_ALONG))
GROUND = 0.45 * U
# The pelvics are splayed on the ground beside the throat.
PELVIC_ORIGIN = at(8.6, 1.5, 19.0)
PELVIC_ALONG = unit([0.86, -0.075, 0.50])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.5, 0.06, -0.86]), PELVIC_ALONG))


def open_front(loft):
    """Ring 0 lies on the plane of symmetry: give the front of the texture the size it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        u, v = loft.flat[1][k]
        loft.flat[0][k] = (u - np.hypot(dx, dz) * loft.density, loft.flat[1][loft.anchor][1] + 0.85 * (v - loft.flat[1][loft.anchor][1]))


def wall(loft, d, h):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side, in units."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(GILL_RING), range(1, LIP), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-12:
                weights = np.linalg.solve(matrix, [z(d), h * U, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def add_spine(body, feet, tip, faces):
    """A stout spine of the gill cover: a small pyramid. `feet` are its corners on the skin, `faces` the pairs of them to close."""
    u, v = LAYOUT["spike"]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        centre = (np.mean(feet, axis=0) + tip) / 2
        for i, j in faces:
            body.add([feet[i] * flip, feet[j] * flip, tip * flip], [(u + 0.5, v + SPIKE[1] - 0.5), (u + SPIKE[0] - 0.5, v + SPIKE[1] - 0.5), (u + SPIKE[0] / 2, v + 0.8)],
                     inside=centre * flip, island="spike", mirrored=True)


def eye_frame(loft):
    """Where the eye sits, and the directions out of it, backwards and up: it looks to the side and a good deal upwards."""
    spot = at(0, EYE["h"], EYE["d"])
    spot[0] = wall(loft, EYE["d"], EYE["h"])
    normal = unit([0.83, 0.54, -0.13])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    return spot, normal, back, up if up[1] > 0 else -up


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: at(0, float(OUTLINE("top", d) + OUTLINE("bot", d)) / 2, d)
    model.bone("root", None, at(0, 9, 50))
    body = model.bone("body", "root", at(0, 9, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", at(0, OUTLINE("top", 33), 33))
    model.bone("dorsal_fin_2", "rear", at(0, OUTLINE("top", 47), 47))
    model.bone("anal_fin", "rear", at(0, OUTLINE("bot", 50), 50))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    open_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:    # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            if k in (2, 3, 4):
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
            inside = (0, height, float(np.mean([p[2] for p in points])) + (8 * U if i == 0 else 0))
            if i == FIRST_CAUDAL:   # it begins a little inside the tail, so that no gap opens when the fin beats
                front = loft.rings[i][:, 2].max()
                points = [np.array([p[0] * 0.9, height + (p[1] - height) * 0.9, p[2] - 1.8 * U]) if p[2] <= front + 1e-9 else p for p in points]
            mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside the two wide joints, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.6 * U + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.78, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, _ in sleeve.quads(sectors=range(POINTS - 2)):
            mesh.add(points, [uv + corner for uv in flat], inside=centre, island="skin", mirrored=True)

    # Lower jaw.
    chin = Loft([[at(x, h, d) for d, x, h in ring] for ring in JAW], DENSITY, anchor=1)
    open_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, 4 * U, float(np.mean([p[2] for p in points])) + (6 * U if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a six-sided dome that stands out over cheek and brow.
    spot, normal, back, up = eye_frame(loft)
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    radius = EYE["radius"] * U

    def eye_point(share, angle, height):
        a, b = share * np.cos(angle), share * np.sin(angle)
        return spot + radius * (a * back + b * up) + height * U * normal, eye_corner + EYE_DENSITY * radius * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(6) * 60)
    outer, inner = [eye_point(EYE_RIM, a, -0.35) for a in angles], [eye_point(0.94, a, 1.25) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The two spines of the gill cover, by which the genus is known: the upper one strong and curved up, the lower one pointing out and back.
    add_spine(body, [at(13.0, 15.6, 26.4), at(15.4, 12.2, 28.0), at(12.6, 16.0, 29.8)], at(17.8, 18.4, 33.4), ((0, 1), (0, 2), (1, 2)))
    add_spine(body, [at(15.2, 9.4, 27.0), at(14.7, 6.4, 27.4), at(14.4, 8.0, 30.6)], at(18.8, 7.8, 32.2), ((0, 1), (0, 2)))

    # The fleshy knob over each eye.
    u, v = LAYOUT["spike"]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        body.add([at(*p) * flip for p in ((6.4, 17.6, 10.8), (7.8, 18.1, 15.6), (7.9, 19.8, 14.2))],
                 [(u + 0.5, v + 9), (u + SPIKE[0] - 0.5, v + 9), (u + SPIKE[0] / 2, v + 5)], outward=flip * (0.4, 1, 0), island="spike", mirrored=True)

    # Fins.
    parts = fins()
    for name, bone, split in (("dorsal_1", "dorsal_fin_1", None), ("dorsal_2", "dorsal_fin_2", 0), ("anal", "anal_fin", 0), ("caudal", "caudal_fin", None)):
        fin = parts[name]
        for index, quad in enumerate(fin.quads()):
            # The hind part of the two long fins stands on the tail and bends with it.
            on_tail = (name == "dorsal_2" and index > split) or (name == "anal" and index <= split)
            (tail if on_tail else model.mesh(bone)).add([(0, q, p) for p, q in quad], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq in quad],
                                                        outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in quad])
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(1.12, a, 1.4)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "dorsal_2", "anal"), without=("jaw",), tolerance=0.022)
    # The heavy chin makes the profile, so it stays, as a wedge of a few faces.
    for k in (1, 2):
        corners = [(0, k), (2, k), (2, k + 1), (0, k + 1)]
        for side in (1, -1):
            model.far["jaw"].add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                                 outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    for mesh in (*[bone.mesh for bone in model.bones.values()], *model.far.values()):
        split_well(mesh.faces)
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
                face.points, face.uvs = face.points[1:] + face.points[:1], face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_pectoral(mesh, fin, left):
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root, way = PECTORAL_ORIGIN + base[1] * PECTORAL_BASE, np.asarray(pq) - base
        middle = fin.rays[ray, 1] - base
        direction = unit(middle[0] * PECTORAL_ALONG + middle[1] * PECTORAL_ACROSS)
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            direction = unit(direction * (1, 0, 1)) * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * np.linalg.norm(way) * (-1 if np.dot(way, middle) < 0 else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.5, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get the
# least light in the game, so their colours are painted lighter and more saturated than they are to appear.

RUST = [(178, 74, 34), (190, 80, 36), (214, 92, 40), (236, 108, 48), (240, 124, 60), (238, 158, 100), (240, 196, 146)]     # from the back to the belly
CREAM = [(222, 200, 162), (230, 208, 170), (242, 222, 184), (252, 234, 198), (252, 234, 200), (250, 230, 198), (246, 226, 190)]
GIRTH = [0.0, 0.16, 0.34, 0.52, 0.68, 0.84, 1.0]
DARK, DARKER = (112, 44, 26), (70, 34, 24)
OCHRE, BROWN, WHITE, GREY = (232, 172, 78), (124, 74, 48), (255, 246, 226), (178, 160, 142)
RAY, TIP = (252, 186, 124), (255, 214, 164)


def ragged(d, s, seed, amount):
    """Shifts the edge of a patch by a few per cent, coarsely and finely."""
    return amount * (1.3 * (noise(d / 5.0, s / 5.0, seed) - 0.5) + 0.7 * (noise(d / 1.9, s / 1.9, seed + 1) - 0.5))


def specks(d, s, seed, cell, radius, chance):
    """Round marks strewn over a net of cells, 0 or 1."""
    ix, iy, found = np.floor(d / cell), np.floor(s / cell), np.zeros(np.shape(d), bool)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            r1, r2, r3, r4 = (paintkit.cell_random(ix + ox, iy + oy, seed + i) for i in range(4))
            found |= (np.hypot(d - (ix + ox + 0.15 + 0.7 * r1) * cell, s - (iy + oy + 0.15 + 0.7 * r2) * cell) < radius * (0.7 + 0.6 * r3)) & (r4 < chance)
    return found


def cream_at(d, s, t):
    """Where the pale patches lie, 0..1: over nape and back, on the bridge of the snout, two saddles on the tail."""
    shift = ragged(d, s, 11, 4.0)
    # the big patch ends in front in a line that runs from behind the eyes down and back over the cheek
    front, back = d - (17.4 + 0.12 * s) + 0.8 * shift, (45.8 - 0.05 * s + 0.6 * np.maximum(s - 9, 0)) - d + 0.7 * shift
    patch = np.minimum(np.minimum(front, back), (0.95 - t) * 34 + shift)
    snout = 3.6 - np.hypot((d - 6.4) / 1.0, (s - 3.0) / 1.7) + 0.6 * shift
    first = np.minimum(3.9 - np.abs(d - 56.2 + 0.30 * s) + 0.8 * shift, (0.80 - t) * 14 + 0.6 * shift)
    second = np.minimum(2.5 - np.abs(d - 72.8 - 0.20 * s) + 1.15 * shift, (0.80 - t) * 12 + 0.4 * shift)
    return np.maximum.reduce([patch, snout, first, second])


def paint_skin(mask, attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, h, d = x / U, h / U, d / U + 50
    girth = np.interp(ring, np.arange(len(rings())), [np.sum(np.hypot(*np.diff(ring_[:, :2], axis=0).T)) / U for ring_ in rings()])
    s = t * girth       # distance from the middle of the back along the skin
    patch = cream_at(d, s, t)

    rust = ramp(t, GIRTH, RUST)
    rust = mix(rust, DARK, 0.46 * step(0.50, 0.62, noise(d / 4.2, s / 3.4, 21)) * step(0.80, 0.60, t))
    rust = mix(rust, (255, 158, 78), 0.45 * step(0.56, 0.68, noise(d / 3.1 + 7, s / 2.8, 23)))
    rust = mix(rust, DARKER, 0.55 * specks(d, s, 25, 2.9, 0.62, 0.45) * step(0.86, 0.74, t))
    cream = ramp(t, GIRTH, CREAM)
    cream = mix(cream, OCHRE, 0.50 * step(0.50, 0.66, noise(d / 5.5 + 3, s / 4.6, 31)))
    cream = mix(cream, GREY, 0.40 * step(14, 18, d) * step(0.52, 0.70, noise(d / 4.4, s / 5.2 + 9, 33)))
    cream = mix(cream, BROWN, 0.72 * specks(d, s, 35, 3.6, 0.55, 0.42))
    colour = mix(rust, cream, step(-0.15, 0.25, patch))
    # A dark seam where rust meets cream, strongest on the tail.
    seam = step(-1.7, -0.5, patch) * (patch < -0.1)
    colour = mix(colour, DARKER, (0.30 + 0.36 * step(44, 48, d)) * seam * step(0.62, 0.50, t))
    # The belly is pale and bare.
    colour = mix(colour, (250, 232, 200), 0.85 * step(0.72, 0.86, t + 0.004 * ragged(d, s, 41, 8)) * step(54, 48, d))
    # A few large dark blots, as on nearly every one of them.
    for bd, bs, br in ((23.6, 9.8, 1.9), (25.6, 11.8, 1.1), (35.8, 12.6, 1.5), (31.0, 4.2, 1.0), (41.4, 7.4, 1.4), (27.0, 21.5, 1.4), (39.6, 16.5, 1.1), (56.4, 5.4, 1.1)):
        colour = mix(colour, DARKER, 0.80 * (np.hypot((d - bd) / 1.25, s - bs) + ragged(d, s, 51, 2.6) < br))

    # Form, painted softly and alike on both sides: each edge of the facets catches a little light.
    colour *= np.interp(k, [0, 0.8, 1.9, 2.1, 2.9, 3.1, 3.9, 4.1, 5, 6], [0.95, 1.0, 1.0, 1.04, 1.0, 1.05, 1.03, 0.97, 0.94, 0.95])[..., None]
    colour *= (0.955 + 0.09 * noise(d / 1.1, s / 1.1, 61))[..., None]

    # The lateral line: a row of pale pores high on the flank, running back from over the gill cover.
    line = np.abs(s - np.interp(d, [32, 45, 60], [11.5, 7.4, 4.4])) < 0.26
    colour = mix(colour, WHITE, 0.40 * line * (np.floor(d / 0.9) % 2 == 0) * (d > 33) * (d < 58))
    # Shadow behind the gill cover, where the pectoral fin springs from its fleshy base.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.45, 0.0, behind) * (behind >= 0) * step(1.9, 2.6, k) * step(5.9, 5.0, k))[..., None]
    colour *= (1 - 0.16 * (s < 0.6) * (d > 32) * (d < 83))[..., None]
    colour = mix(colour, DARK, 0.45 * step(82.4, 84.0, d))

    on_head = ring <= GILL_RING
    return np.where(on_head[..., None], paint_head(colour, x, h, d, k, ring, s), colour)


def stroke(d, s, points, half):
    return paintkit.polyline_distance(d, s, points)[0] < half


def paint_head(colour, x, h, d, k, ring, s):
    """Relief of the bony, warty head: thick lips, nostrils, cheek ridge, preopercle and the edge of the gill cover."""
    warts = specks(d, s, 71, 3.0, 0.62, 0.50) & (d > 5)
    under = specks(d - 0.5, s - 0.5, 71, 3.0, 0.62, 0.50) & (d > 5) & ~warts
    colour = mix(colour, WHITE, 0.30 * warts * (k < 4.4))
    colour = mix(colour, DARK, 0.26 * under * (k < 4.4))
    # A dark stripe from the eye to the corner of the mouth.
    colour = mix(colour, DARKER, 0.46 * (paintkit.polyline_distance(d, h, [(11.6, 11.8), (9.6, 9.4), (8.0, 8.2)])[0] + 0.5 * ragged(d, h, 75, 1.5) < 1.0) * (k > 2.2))
    # The hollow between the eyes and behind them.
    colour *= (1 - 0.16 * step(1.0, 0.3, np.hypot((d - 13.5) / 6.0, x / 3.0)) * (k < 1.6))[..., None]
    # Ridge of the cheek, then the groove in front of the gill cover.
    side = step(2.3, 2.8, k)
    colour *= (1 - 0.17 * side * step(0.10, 0.02, np.abs(ring - 4.12)) * step(5.8, 5.0, k))[..., None]
    colour = mix(colour, WHITE, 0.24 * side * step(0.10, 0.03, np.abs(ring - 3.92)) * step(5.6, 5.0, k))
    colour = mix(colour, WHITE, 0.34 * side * step(GILL_RING - 0.16, GILL_RING - 0.06, ring) * step(5.6, 5.0, k))
    # Around the socket the skin is darker.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    colour = mix(colour, DARK, 0.42 * (socket < 1.75) * (k > 1.7) * (k < 3.4))
    colour = mix(colour, DARKER, 0.80 * (np.hypot(d - 6.3, s - 5.6) < 0.52) * (ring < 2))     # nostril
    # The thick upper lip with a crease above it and loose bars.
    jaw = ring < MOUTH_RINGS - 0.35
    lip = ramp(k, [3.7, 4.0, 4.4, 5.0], [(206, 98, 52), (240, 146, 88), (246, 170, 116), (150, 70, 44)])
    lip = mix(lip, DARK, 0.55 * (noise((x + d * 0.9) / 1.7, 0 * x, 81) > 0.56))
    colour = np.where((jaw & (k > 3.72))[..., None], lip, colour)
    return mix(colour, DARKER, 0.52 * jaw * (np.abs(k - 3.62) < 0.13))


def paint_jaw(attrs):
    """A rolled lip barred like the upper one, below it the pale mottled chin."""
    x, h, d, k = attrs[..., 0] / U, attrs[..., 1] / U, attrs[..., 2] / U + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.25, 1.6, 1.95, 2.1, 2.6, 3.0], [(132, 60, 40), (238, 146, 92), (242, 160, 106), (178, 84, 52), (244, 196, 146), (250, 220, 178), (250, 226, 188)])
    colour = mix(colour, DARK, 0.52 * (noise((x + d * 0.9) / 1.7 + 4, 0 * x, 83) > 0.56) * (k > 1.15) * (k < 1.95))
    return mix(colour, (214, 112, 60), 0.50 * step(0.54, 0.62, noise(d / 2.0, x / 2.0, 85)) * (k > 2.0) * (k < 2.8))


def paint_eye(attrs):
    """A dark oval pupil in a coppery iris with a bright inner ring, set in a thick speckled rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(238, 140, 66), (206, 98, 46), (150, 66, 36)])
    colour = mix(colour, DARKER, 0.45 * (noise((np.arctan2(b, a) / np.pi + 1) * 4, 0 * a, 91) > 0.60) * (radius > 0.62))
    pupil = np.hypot(a / 1.12, b / 0.94)
    colour = np.where((pupil < 0.56)[..., None], (255, 190, 96), colour)
    colour = np.where((pupil < 0.43)[..., None], (14, 14, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.22)) < 0.10)[..., None], (244, 242, 236), colour)
    rim = mix(ramp(b, [-1.2, 0.2, 1.2], [(222, 118, 62), (196, 96, 50), (178, 88, 48)]), (250, 206, 156), 0.55 * (noise(a * 3.4, b * 3.4, 93) > 0.58))
    colour = np.where((radius > 0.92)[..., None], rim, colour)
    return np.where(((radius > 0.84) & (radius <= 0.95))[..., None], DARKER, colour)


def bars(m, count, seed, wander, duty):
    """Loose rows of blotches across the rays: each ray carries its own, a little out of step with the next."""
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    place = m.along * count + wander * (paintkit.cell_random(ray, 0 * ray, seed) - 0.5) + wander * (noise(m.position * 5, 0 * ray, seed + 1) - 0.5)
    return (place - np.floor(place) < duty) & (paintkit.cell_random(ray, np.floor(place), seed + 2) > 0.10)


def scalloped(m, notch):
    """Alpha of a fin whose rays end free: the membrane hangs in arcs between their tips."""
    return m.inside & (m.along <= 1.0 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.6)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin; a place in front of its first ray may otherwise be taken for one between two others."""
    outline, result = np.concatenate([fin.inner, fin.rays[::-1, 1]]), np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(name, m, p, q):
    base = np.broadcast_to(np.asarray((214, 92, 42), float), (*p.shape, 3))
    on_ray = m.ray < 0.30 * U
    if name in ("dorsal_2", "anal", "dorsal_1"):
        # The bands of the body run on into the long fins.
        d = p / U + 50 - (0.45 if name != "anal" else 0.8) * m.along * 5
        pale = step(-0.2, 0.3, cream_at(d, 0 * d, 0 * d)) if name != "anal" else step(4.4, 3.6, np.abs(d - 56)) + step(3.0, 2.4, np.abs(d - 72.6))
        colour = mix(mix(base, DARK, 0.45), (255, 206, 148), 0.92 * pale)
        dash = bars(m, 2.6 if name != "anal" else 1.9, 101, 0.9, 0.42) & (m.along > 0.18)
        colour = mix(colour, DARKER, dash * (0.62 - 0.14 * pale))
        colour = mix(colour, RAY, 0.42 * on_ray * ~dash)
        if name == "dorsal_1":
            colour = mix(mix(base, (255, 196, 124), step(0.75, 0.10, m.along)), DARKER, 0.55 * (noise(p / U / 1.6, q / U / 1.4, 105) > 0.60) + 0.25 * on_ray)
            return mix(colour, TIP, 0.6 * step(0.82, 0.9, m.along)), scalloped(m, 0.26)
        return mix(colour, TIP, 0.75 * step(0.82, 0.90, m.along)), scalloped(m, 0.24)
    if name == "caudal":
        colour = mix(base, (255, 150, 74), 0.5 * step(0.3, 0.9, m.along))
        colour = mix(colour, (255, 208, 150), 0.80 * bars(m, 2.7, 111, 0.35, 0.40) * (m.along > 0.22))
        colour = mix(colour, DARK, 0.45 * (m.ray > 0.34 * m.gap) * (m.along > 0.10))
        return mix(colour, TIP, 0.7 * step(0.90, 0.95, m.along)), scalloped(m, 0.10)
    if name == "pelvic":
        colour = mix(base, (250, 196, 142), 0.45 + 0.4 * on_ray)
        colour = mix(colour, DARK, 0.55 * bars(m, 3.2, 121, 0.4, 0.40))
        return mix(colour, TIP, 0.8 * step(0.84, 0.92, m.along)), scalloped(m, 0.28)
    # Pectoral: rusty, a pale fleshy base, thick rays with rows of dark dashes, free pale tips.
    colour = mix(base, DARK, 0.52 * step(0.20, 0.60, m.along))
    colour = mix(colour, (246, 150, 84), 0.66 * on_ray)
    colour = mix(colour, (252, 214, 162), 0.62 * bars(m, 4.6, 131, 0.7, 0.36) * (m.along > 0.26) * (m.ray < 0.55 * U))
    colour = mix(colour, (244, 196, 142), 0.75 * step(0.17, 0.08, m.along + 0.10 * (noise(p / U, q / U, 135) - 0.5)))
    return mix(colour, TIP, 0.85 * step(0.90, 0.95, m.along)) * 0.90, scalloped(m, 0.17)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("eye", lambda mask, attrs: paint_eye(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha = painter(mask, attrs)[mask], alpha | mask
    for name, plain in (("mouth", (150, 72, 58)), ("gills", (104, 44, 34))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["spike"]
    colour[py:py + SPIKE[1], px:px + SPIKE[0]] = ramp(np.linspace(1, 0, SPIKE[1]), [0, 0.45, 0.8, 1], [(232, 204, 160), (222, 132, 72), (240, 170, 104), (255, 232, 196)])[:, None]
    alpha[py:py + SPIKE[1], px:px + SPIKE[0]] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(p, q, fin.rays), p, q)
        if name == "dorsal_1":  # its foot reaches down into the simpler back that is seen from afar
            fin_alpha |= q / U < OUTLINE("top", p / U + 50)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying on belly and spread fins: only the breath moves, in the jaw and in the width of the gill covers.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (4.0 * breath(phase, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.024 * breath(phase, 70), 1, 1))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 1, 120), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.6 * animkit.sine(phase, 1, 200), 0))
    clips["idle"] = idle

    # A short, clumsy hop close to the ground: the broad pectorals row together, the thin tail beats behind.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -3.5, 0), ("rear", 9.0, 50), ("tail", 13.0, 105), ("caudal_fin", 14.0, 165)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 20 * animkit.sine(phase, 2)), s * (4 + 12 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * (18 + 4 * animkit.sine(phase, 2, 60)), 0))
    swim.track("root", "position", lambda phase: (0, 0.050 + 0.018 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst for the next stone: six beats a second, the short spines laid down, the pectorals pressed to the body.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 14.0, 50), ("tail", 18.0, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.50, 0.8, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 34, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("root", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause, gasping all the while.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.07 + 0.07 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -18), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.45, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 22 - 20 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    clash = int((paintkit.coverage(model.faces(), WIDTH, HEIGHT) > 1).sum())
    assert clash == 0, f"{clash} texels are claimed by two parts"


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
