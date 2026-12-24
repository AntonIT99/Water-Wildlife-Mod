"""Monkfish or angler (Lophius piscatorius): model, texture and animations.

    python tools/species/monkfish.py            writes the three asset files
    python tools/species/monkfish.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the tip of the lower jaw to
the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the ground the
fish lies on.

Proportions are measured on photographs of a swimming fish from the side, a resting one from above and a stranded
one from above: head disc 47 % of the total length wide and hardly longer, eyes at 20 % and 7 % off the middle,
pectorals at 45 %, second dorsal fin from 50 to 79 % and 14 % high, tail stalk 5 % high, tail fin 16 % long. The
three long spines stand at 12, 22 and 31 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import mix, noise, ramp, step

NAME = "monkfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 32        # texels per unit: a texel is about 2 mm of fish
PLAIN = 12          # the same for the plain underside
MOUTH_DENSITY = 14
EYE_DENSITY = 42
LENGTH = 14.4
GAPE, REAR_UP = 40, 10  # degrees the jaw drops in a strike, and the whole front lifts to make room for it above the ground


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. The skin of the upper side is a net of rings, each from the middle of the back (0) to the edge of the
# disc (RIM), every point (d, x, y). The first ring is no cross-section but the arc of the upper lip, and the next
# ones swing back from that arc to straight sections. Point 2 is the ridge that carries the eyes.

RIM = 6
SKIN = [
    [(0.95, 0, 1.12), (0.97, .55, 1.11), (1.06, 1.08, 1.08), (1.30, 1.60, 1.03), (1.68, 2.10, 0.97), (2.18, 2.52, 0.89), (2.78, 2.84, 0.78)],
    [(1.10, 0, 1.38), (1.12, .55, 1.37), (1.21, 1.05, 1.34), (1.43, 1.54, 1.27), (1.80, 2.02, 1.17), (2.30, 2.45, 1.05), (3.02, 3.06, 0.60)],
    [(1.55, 0, 1.52), (1.55, .46, 1.68), (1.62, .95, 1.66), (1.84, 1.45, 1.48), (2.20, 1.97, 1.29), (2.68, 2.52, 1.05), (3.36, 3.22, 0.48)],
    [(2.20, 0, 1.64), (2.20, .46, 1.86), (2.22, 1.00, 1.98), (2.36, 1.52, 1.70), (2.64, 2.08, 1.40), (3.04, 2.68, 1.04), (3.72, 3.32, 0.43)],
    [(2.95, 0, 1.74), (2.95, .48, 1.98), (2.95, 1.05, 2.22), (3.02, 1.64, 1.86), (3.22, 2.22, 1.48), (3.54, 2.82, 1.03), (4.12, 3.38, 0.41)],
    [(3.70, 0, 1.86), (3.70, .48, 1.98), (3.70, 1.00, 2.08), (3.74, 1.62, 1.84), (3.86, 2.24, 1.49), (4.10, 2.85, 1.02), (4.58, 3.39, 0.41)],
    [(4.60, 0, 2.06), (4.60, .48, 2.10), (4.60, 1.00, 2.00), (4.60, 1.60, 1.78), (4.64, 2.24, 1.45), (4.78, 2.82, 0.99), (5.10, 3.30, 0.43)],
    [(5.55, 0, 2.20), (5.55, .46, 2.15), (5.55, .95, 1.98), (5.55, 1.50, 1.73), (5.55, 2.08, 1.38), (5.58, 2.60, 0.96), (5.70, 3.00, 0.47)],
    [(6.55, 0, 2.18), (6.55, .42, 2.12), (6.55, .85, 1.92), (6.50, 1.30, 1.63), (6.45, 1.74, 1.28), (6.42, 2.12, 0.92), (6.42, 2.38, 0.52)],
    [(7.45, 0, 2.06), (7.45, .36, 2.00), (7.45, .70, 1.82), (7.42, 1.02, 1.55), (7.38, 1.30, 1.24), (7.35, 1.50, 0.92), (7.35, 1.60, 0.58)],
    [(8.45, 0, 1.92), (8.45, .30, 1.87), (8.45, .56, 1.72), (8.45, .78, 1.50), (8.45, .94, 1.24), (8.45, 1.02, 0.97), (8.45, 1.03, 0.68)],
    [(9.70, 0, 1.80), (9.70, .24, 1.76), (9.70, .43, 1.65), (9.70, .58, 1.49), (9.70, .67, 1.30), (9.70, .71, 1.10), (9.70, .70, 0.88)],
    [(10.95, 0, 1.72), (10.95, .17, 1.69), (10.95, .31, 1.61), (10.95, .41, 1.50), (10.95, .47, 1.37), (10.95, .49, 1.23), (10.95, .47, 1.08)],
    [(12.00, 0, 1.68), (12.00, .11, 1.66), (12.00, .20, 1.61), (12.00, .26, 1.53), (12.00, .29, 1.43), (12.00, .30, 1.32), (12.00, .28, 1.20)],
    [(12.40, 0, 1.66), (12.46, .02, 1.63), (12.52, .03, 1.57), (12.56, .03, 1.49), (12.58, .03, 1.40), (12.57, .03, 1.30), (12.54, .03, 1.19)],
]
# The underside: for each ring from the second on, the length `d` and height of its middle, and the height near the edge.
BELLY = [(2.55, .06, .10), (3.05, .02, .05), (3.60, 0, .02), (4.12, 0, 0), (4.58, 0, 0), (5.10, 0, 0), (5.70, 0, 0), (6.42, 0, 0), (7.35, .03, .06),
         (8.45, .18, .24), (9.70, .45, .52), (10.95, .76, .82), (12.00, .94, 1.00), (12.45, .98, 1.02)]
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 10, 12, 13
AXIS = 1.31  # height of the middle of the tail fin

# The lower jaw, a horseshoe that lies in front of the upper lip. For each station from the tip to behind the hinge: outer
# edge (d, x), direction (d, x) inwards, height of the lip, height of the chin's lower edge, breadth of the lip.
JAW = [
    ((0.00, 0.00), (1.00, 0.00), 1.16, 0.30, 0.50),
    ((0.10, 0.95), (0.95, -0.30), 1.14, 0.28, 0.49),
    ((0.48, 1.80), (0.80, -0.60), 1.09, 0.25, 0.46),
    ((1.20, 2.50), (0.55, -0.83), 1.00, 0.21, 0.40),
    ((2.05, 2.90), (0.30, -0.95), 0.91, 0.18, 0.32),
    ((2.85, 3.02), (0.10, -0.99), 0.80, 0.15, 0.24),
    ((3.25, 2.76), (0.00, -1.00), 0.50, 0.12, 0.16),  # hidden in the cheek
]
JAW_PIVOT = (0.0, 0.70, z(2.80))
EYE = dict(d=2.95, x=1.22, y=2.10, normal=unit((0.62, 0.78, -0.16)), foot=0.66, top=0.35, high=0.22)
SHOULDER = (2.20, 0.50, 6.42)  # pivot of the arm-like pectoral: x, y, d
WRIST = dict(x=3.18, y=0.42, d=6.50, half=0.74)

LAYOUT = {"skin": (1, 1), "dorsal_2": (222, 74), "pectoral": (388, 1), "eye": (456, 1), "spines_a": (456, 59), "spines_b": (436, 146),
          "jaw": (1, 143), "belly": (1, 208), "caudal": (156, 146), "fringe": (156, 237), "anal": (238, 148), "arm": (239, 180), "palate": (292, 190),
          "floor": (338, 190), "chin": (384, 150), "teeth_up": (320, 233), "teeth_low": (320, 246), "rod": (506, 60), "lure": (436, 222), "pelvic": (395, 185), "dark": (470, 226)}
PATCH = 8
FRINGE = (160, 18)  # width and height of the strip of skin flaps
TEETH = (150, 9)


def fins():
    """The fins in their own planes: (d, y) for those on the middle line, (outwards, forwards) for the pectoral."""
    share = np.linspace(0, 1, 12)
    base = np.linspace(7.35, 11.35, 12)
    back = np.interp(base, [ring[0][0] for ring in SKIN], [ring[0][2] for ring in SKIN])
    height = np.interp(share, [0, .12, .35, .6, .8, .92, 1], [0.70, 1.25, 1.68, 1.98, 2.02, 1.75, 1.20])
    lean = np.radians(np.interp(share, [0, .5, 1], [28, 32, 50]))
    dorsal = [((b, y), (b + h * np.sin(a), y + h * np.cos(a))) for b, y, h, a in zip(base, back, height, lean)]
    share = np.linspace(0, 1, 10)
    base = np.linspace(8.5, 11.4, 10)
    low = np.interp(base, [b[0] for b in BELLY], [b[1] for b in BELLY])
    # At rest the fin is laid back over the ground, so it is modelled low; swimming stretches it to its height.
    tips = np.interp(share, [0, .2, .8, 1], [0.03, 0.03, 0.10, 0.45])
    anal = [((b, y), (b + h, t)) for b, y, h, t in zip(base, low, np.interp(share, [0, .3, .8, 1], [0.45, .80, .95, .75]), tips)]
    angle = np.linspace(-1, 1, 9)
    caudal = [((12.32, AXIS + 0.30 * a), (LENGTH - 0.16 * a * a - 0.10 * abs(a) ** 4, AXIS + 1.24 * np.sign(a) * abs(a) ** 0.95)) for a in angle]
    share = np.linspace(0, 1, 19)
    turn = np.radians(np.interp(share, [0, 1], [58, -72]))
    reach = np.interp(share, [0, .12, .35, .6, .85, 1], [1.05, 1.45, 1.78, 1.92, 1.90, 1.55])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(WRIST["half"], -WRIST["half"], 19), turn, reach)]
    pelvic = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(.22, -.22, 5), np.radians([42, 22, 0, -20, -40]), (.75, .95, 1.0, .92, .72))]
    return {
        "dorsal_2": Fin(dorsal, [0, 2, 5, 8, 10, 11], embed=0.12, pad=0.04),
        "anal": Fin(anal[::-1], [0, 2, 5, 9], embed=0.10, pad=0.025),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8], embed=0.20, pad=0.03),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.10, pad=0.04),
        "pelvic": Fin(pelvic, [0, 2, 4], embed=0.05, pad=0.03),
    }


PECTORAL_ALONG = unit((1.0, -0.165, 0.0))
# Spines of the first dorsal fin: foot and tip (d, y); all but the first two carry a scrap of skin behind them.
SPINES_A = [((3.20, 1.66), (3.95, 3.95))]
SPINES_B = [((4.55, 1.95), (5.70, 3.95)), ((5.05, 2.05), (5.98, 3.15)), ((5.50, 2.10), (6.25, 2.78)), ((5.95, 2.10), (6.55, 2.50))]
SHEETS = {"spines_a": (3.00, 1.50, 1.12, 2.60), "spines_b": (4.38, 1.85, 2.30, 2.22)}  # d, y, length, height
ROD = [(1.72, 1.55), (1.42, 2.70), (0.70, 3.72)]  # the first spine, a rod that bends over the mouth
LURE = (0.62, 0.74)  # breadth and length of the flap at its tip


def grid():
    """All points of the skin, (ring, point, xyz), and their places on the texture."""
    top = np.array([[(x, y, z(d)) for d, x, y in ring] for ring in SKIN], float)
    flat = np.zeros((*top.shape[:2], 2))
    for i, ring in enumerate(top):
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])
        flat[i] = np.stack([ring[:, 2] - z(0.95), arc], axis=1) * DENSITY
    return top, flat + LAYOUT["skin"]


def underside(top):
    """Three points per ring from the second on: the edge, a point near it, the middle."""
    rows = []
    for ring, (d, middle, near) in zip(top[1:], BELLY):
        rim = ring[RIM]
        rows.append([rim, (rim[0] * 0.84, near, rim[2] * 0.75 + z(d) * 0.25), (0, middle, z(d))])
    return np.array(rows, float)


def belly_uv(point):
    return np.array(LAYOUT["belly"]) + (np.array([point[2] - z(2.5), point[0]]) * PLAIN)


def jaw_grid():
    """Points of the lower jaw: per station the foot of the inner wall, inner edge of the lip, crown of the lip, its outer edge, crease, lower edge."""
    rows = []
    for (d, x), (id_, ix), lip, low, broad in JAW:
        at = lambda inwards, y: (x + ix * inwards, y, z(d + id_ * inwards))
        rows.append([at(broad * 1.35, max(0.36, low + 0.12)), at(broad, lip - 0.07), at(broad * 0.45, lip + 0.03), at(0.0, lip - 0.17), at(0.03, (lip + low) / 2 - 0.02), at(0.26, low)])
    rows = np.array(rows, float)
    rows[0, :, 0] = 0
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rows[:, 3], axis=0), axis=1))])
    down = np.array([0, 0.62, 0.86, 1.14, 1.46, 1.82])
    flat = np.array([[(s, v) for v in down] for s in arc * 0.84]) * DENSITY + LAYOUT["jaw"]
    return rows, flat, arc, down


def height_of_skin(x, along):
    """Height of the upper side at a place seen from above."""
    top, _ = grid()
    for i in range(len(top) - 1):
        for k in range(RIM):
            a, b, c, e = top[i, k], top[i + 1, k], top[i + 1, k + 1], top[i, k + 1]
            for tri in ((a, b, c), (a, c, e)):
                matrix = np.array([[p[0] for p in tri], [p[2] for p in tri], [1, 1, 1]])
                if abs(np.linalg.det(matrix)) > 1e-9:
                    weights = np.linalg.solve(matrix, [x, along, 1])
                    if weights.min() > -1e-6:
                        return float(sum(w * p[1] for w, p in zip(weights, tri)))
    raise ValueError("beside the fish")


def eye_points(side_steps=8):
    """Foot and crown of the mound that carries an eye, with their places on the texture."""
    normal = EYE["normal"]
    spot = np.array([EYE["x"], EYE["y"], z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    out = np.cross(normal, back)
    out = out if out[0] > 0 else -out
    middle = np.array(LAYOUT["eye"]) + (EYE["foot"] + 0.03) * EYE_DENSITY

    def point(radius, angle, height):
        a, b = radius * np.cos(angle), radius * np.sin(angle)
        return spot + a * back + b * out + height * normal, middle + EYE_DENSITY * np.array([a, b]), (a, b)

    def on_skin(angle):
        """The foot of the mound lies on the skin all round, a little sunk in."""
        a, b = EYE["foot"] * np.cos(angle), EYE["foot"] * np.sin(angle)
        place = (EYE["x"] + b, z(EYE["d"]) + a)
        return np.array([place[0], height_of_skin(*place) - 0.03, place[1]]), middle + EYE_DENSITY * np.array([a, b]), (a, b)
    angles = np.radians(np.arange(side_steps) * 360 / side_steps + 180 / side_steps)
    return [on_skin(a) for a in angles], [point(EYE["top"], a, EYE["high"]) for a in angles]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.9, 0))
    body = model.bone("body", "root", (0, 0.6, z(6.2)))
    pivot = lambda ring: (0.0, (SKIN[ring][0][2] + BELLY[ring - 1][1]) / 2, z(SKIN[ring][0][0]))
    rear = model.bone("rear", "body", pivot(FIRST_REAR))
    tail = model.bone("tail", "rear", pivot(FIRST_TAIL))
    caudal = model.bone("caudal_fin", "tail", pivot(FIRST_CAUDAL))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    lure = model.bone("lure", "body", (0, ROD[0][1] + 0.1, z(ROD[0][0])))
    spines = {"spines_a": model.bone("dorsal_fin_1", "body", (0, 1.80, z(3.20))), "spines_b": model.bone("dorsal_fin_1b", "body", (0, 2.02, z(4.55)))}
    model.bone("dorsal_fin_2", "rear", (0, 1.95, z(8.45)))
    model.bone("anal_fin", "rear", (0, 0.50, z(9.4)))
    shoulder = np.array([SHOULDER[0], SHOULDER[1], z(SHOULDER[2])])
    pelvic_origin = np.array([0.80, 0.03, z(4.6)])
    for name, origin in (("pectoral", shoulder), ("pelvic", pelvic_origin)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    def both(mesh, points, uvs, outward, island, attrs=None, borrowed=False):
        """A face on each side of the fish; the left one shows the texels of the right one."""
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            mesh.add([np.asarray(p) * flip for p in points], list(uvs), outward=np.asarray(outward, float) * flip, island=island,
                     attrs=None if attrs is None else list(attrs), mirrored=borrowed or side < 0)

    bone_of = lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
    top, flat = grid()
    low = underside(top)

    def skin(mesh, rings, points, borrowed=False):
        for i, j in zip(rings, rings[1:]):
            target = mesh if mesh is not None else bone_of(i)
            for k, m in zip(points, points[1:]):
                corners = [(i, k), (j, k), (j, m), (i, m)]
                outward = np.cross(top[i, m] - top[i, k] + top[j, m] - top[j, k], top[j, k] - top[i, k] + top[j, m] - top[i, m])
                outward = -outward if outward[1] < 0 else outward  # everything on this side looks up
                both(target, [top[c] for c in corners], [flat[c] for c in corners], outward, "skin", [(*top[c], c[1], c[0]) for c in corners], borrowed)

    def belly(mesh, rings, points, borrowed=False):
        for i, j in zip(rings, rings[1:]):
            target = mesh if mesh is not None else bone_of(i + 1)
            for k, m in zip(points, points[1:]):
                corners = [low[i, k], low[j, k], low[j, m], low[i, m]]
                both(target, corners, [belly_uv(c) for c in corners], (0.3, -1, 0), "belly", [(c[0], c[2]) for c in corners], borrowed)

    skin(None, range(len(top)), range(RIM + 1))
    belly(None, range(len(low)), range(3))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = np.concatenate([top[index], low[index - 1][1:2]])
        uvs = [*flat[index], belly_uv(low[index - 1][1])]
        centre = np.array([0, (ring[:, 1].min() + ring[:, 1].max()) / 2, ring[0, 2]])
        inner = (ring - centre) * (0.82, 0.86, 1) + centre - (0, 0, 0.10 + 0.40 * ring[:, 0].max())
        for k in (0, 2, 4, 6):
            m = min(k + 2, 7)
            uv = [uvs[k], uvs[k], uvs[m], uvs[m]] if k < 6 else [uvs[7]] * 4
            shift = np.array([(-4, 0), (0, 0), (0, 0), (-4, 0)]) if k < 6 else np.zeros((4, 2))
            both(mesh, [inner[k], ring[k], ring[m], inner[m]], [a + b for a, b in zip(uv, shift)], (ring[k] + ring[m]) / 2 - centre + (0, 1e-3, 0), "skin" if k < 6 else "belly", None, True)

    # The mouth inside: palate and a dark throat behind it, which stay with the skull.
    plan = lambda name, p, d0=0.0: np.array(LAYOUT[name]) + np.array([p[2] - z(d0), p[0]]) * MOUTH_DENSITY
    hind = [np.array([x, 1.02 - 0.05 * x, z(3.35)]) for x in np.linspace(0, 2.62, RIM + 1)]
    dark = [np.array(LAYOUT["dark"]) + c for c in ((1.5, 1.5), (6.5, 1.5), (6.5, 6.5), (1.5, 6.5))]
    for k in range(RIM):
        corners = [top[0, k], top[0, k + 1], hind[k + 1], hind[k]]
        both(body, corners, [plan("palate", c, 0.9) for c in corners], (0, -1, 0), "palate", [(c[0], c[2]) for c in corners])
    both(body, [hind[0], hind[RIM], (2.62, 0.12, z(3.35)), (0, 0.05, z(3.35))], dark, (0, 0, -1), "dark")

    # The lower jaw.
    rows, jaw_flat, arc, _ = jaw_grid()
    last = len(rows) - 1
    throat = [np.array([x, 0.30, z(3.25)]) for x in np.linspace(0, 2.45, last)] + [np.array([2.40, 0.30, z(3.30)])]
    chin = [np.array([x, 0.09 + 0.03 * (x / 2.6), z(3.0)]) for x in np.linspace(0, 2.62, last)] + [np.array([2.50, 0.10, z(3.30)])]
    inward = [np.array([ix, 0, id_]) for _, (id_, ix), *_ in JAW]
    for i in range(last):
        towards = inward[i] + inward[i + 1]
        for k, outward in enumerate((towards + (0, 0.3, 0), towards * 0.2 + (0, 1, 0), -towards * 0.3 + (0, 1, 0), -towards, -towards + (0, -0.4, 0))):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            both(jaw, [rows[c] for c in corners], [jaw_flat[c] for c in corners], outward, "jaw", [(arc[c[0]], c[1], rows[c][0], rows[c][2]) for c in corners])
        corners = [rows[i, 0], rows[i + 1, 0], throat[i + 1], throat[i]]
        both(jaw, corners, [plan("floor", c, 0.4) for c in corners], (0, 1, 0), "floor", [(c[0], c[2]) for c in corners])
        corners = [rows[i, 5], rows[i + 1, 5], chin[i + 1], chin[i]]
        both(jaw, corners, [np.array(LAYOUT["chin"]) + np.array([c[2] - z(0.2), c[0]]) * PLAIN for c in corners], (0, -1, 0), "chin", [(c[0], c[2]) for c in corners])

    def strip(mesh, feet, tips, name, start=0.0, borrowed=False, density=DENSITY):
        """A row of teeth or skin flaps cut out of a strip that runs along `feet`."""
        (u, v), high = LAYOUT[name], (FRINGE if name == "fringe" else TEETH)[1]
        way = start
        for i in range(len(feet) - 1):
            on = way + np.linalg.norm(np.subtract(feet[i + 1], feet[i])) * density
            normal = np.cross(np.subtract(feet[i + 1], feet[i]), np.subtract(tips[i], feet[i]))
            both(mesh, [feet[i], feet[i + 1], tips[i + 1], tips[i]], [(u + way, v), (u + on, v), (u + on, v + high), (u + way, v + high)],
                 normal if normal[1] > 0 else -normal, name, [(way, 0), (on, 0), (on, high), (way, high)], borrowed)
            way = on

    # Teeth, all leaning back into the mouth: a row along each jaw.
    feet = [row[1] - (0, 0.03, 0) + n * 0.02 for row, n in zip(rows, inward)][:-2]
    strip(jaw, feet, [f + n * 0.17 + (0, 0.27, 0) for f, n in zip(feet, inward)], "teeth_low")
    feet = [top[0, k] + (0, 0.04, 0.02) for k in range(RIM)]
    strip(body, feet, [f + (-0.05 * f[0], -0.27, 0.13) for f in feet], "teeth_up")
    # The fringe of skin flaps along the lower jaw, round the disc and, smaller, along the tail.
    feet = [row[4] + (row[5] - row[4]) * 0.35 + n * 0.02 for row, n in zip(rows, inward)][:-1]
    strip(jaw, feet, [np.array([*(f - n * 0.42)[[0]], max(0.06, f[1] - 0.40), (f - n * 0.42)[2]]) for f, n in zip(feet, inward)], "fringe")
    feet = [top[i, RIM] + (-0.04, 0, 0) for i in range(1, 8)]
    strip(body, feet, [np.array([f[0] + 0.40, max(0.02, f[1] - 0.36), f[2] - 0.10]) for f in feet], "fringe", 8, True)
    for mesh, rings in ((body, (9, 10)), (rear, (10, 11, 12)), (tail, (12, 13))):
        feet = [top[i, RIM] + (-0.02, 0.03, 0) for i in rings]
        strip(mesh, feet, [f + (0.20, -0.17, 0.05) for f in feet], "fringe", 20, True)

    # Eyes on their mounds, looking up and outwards.
    foot, crown = eye_points()
    for j in range(8):
        face = [foot[j], foot[(j + 1) % 8], crown[(j + 1) % 8], crown[j]]
        both(body, [f[0] for f in face], [f[1] for f in face], np.mean([f[0] for f in face], axis=0) - (EYE["x"], EYE["y"] - 0.3, z(EYE["d"])), "eye", [f[2] for f in face])
    for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
        both(body, [crown[j][0] for j in quad], [crown[j][1] for j in quad], EYE["normal"], "eye", [crown[j][2] for j in quad])

    # The rod with its lure, crossed sheets so that it shows from every side.
    u, v = LAYOUT["rod"]
    way = [0.0, *np.cumsum(np.hypot(*np.diff(ROD, axis=0).T))]
    for across, outward in (((0, 0, 0.05), (1, 0, 0)), ((0.05, 0, 0), (0, 0.3, -1))):
        for i in range(2):
            (d0, y0), (d1, y1) = ROD[i], ROD[i + 1]
            a, b, c = np.array([0, y0, z(d0)]), np.array([0, y1, z(d1)]), np.array(across, float)
            uvs = [(u + 0.5, v + way[i] * 28), (u + 3.5, v + way[i] * 28), (u + 3.5, v + way[i + 1] * 28), (u + 0.5, v + way[i + 1] * 28)]
            lure.add([a - c, a + c, b + c, b - c], uvs, outward=outward, island="rod", attrs=[(0, way[i]), (1, way[i]), (1, way[i + 1]), (0, way[i + 1])], mirrored=outward[0] == 0)
    tip, (broad, long) = np.array([0, ROD[2][1] + 0.05, z(ROD[2][0])]), LURE
    hang = unit((0, -0.75, -0.66)) * long
    u, v = LAYOUT["lure"]
    for index, across in enumerate(((broad / 2, 0, 0), (0, broad * 0.33, -broad * 0.37))):
        c = np.array(across, float)
        lure.add([tip - c, tip + c, tip + c + hang, tip - c + hang], [(u, v), (u + broad * DENSITY, v), (u + broad * DENSITY, v + long * DENSITY), (u, v + long * DENSITY)],
                 outward=(0, 0.6, -1) if index == 0 else (1, 0, 0), island="lure", attrs=[(-1, 0), (1, 0), (1, 1), (-1, 1)], mirrored=index > 0)
    for name, (d, y, wide, high) in SHEETS.items():
        u, v = LAYOUT[name]
        corners = [(d, y), (d + wide * 0.42, y), (d + wide, y + high), (d + wide * 0.42, y + high)] if name == "spines_a" else [(d, y), (d + wide, y), (d + wide, y + high), (d + wide * 0.35, y + high)]
        spines[name].add([(0, b, z(a)) for a, b in corners], [(u + (a - d) * DENSITY, v + (y + high - b) * DENSITY) for a, b in corners], outward=(-1, 0, 0), island=name, attrs=corners)

    # Fins on the middle line.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The pectorals: a fan on a short, flat arm.
    wrist = np.array([WRIST["x"], WRIST["y"], z(WRIST["d"])])
    for side in ("right", "left"):
        left = side == "left"
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), wrist, PECTORAL_ALONG, (0, 0, -1), DENSITY, LAYOUT["pectoral"], "pectoral", outward=(0.1, 1, 0), mirror=left, mirrored=left)
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), pelvic_origin, unit((0.75, 0, -0.66)), unit((-0.66, 0, -0.75)), 28, LAYOUT["pelvic"], "pelvic",
                               outward=(0, -1, 0), mirror=left, mirrored=left)
    far_arm = add_arm(model, wrist)
    far_version(model, top, flat, low, rows, jaw_flat, chin, skin, belly, both, far_arm)
    return model, parts


def add_arm(model, wrist):
    half, corner = WRIST["half"], np.array(LAYOUT["arm"], float)
    root = [np.array([1.65, y, z(d)]) for d, y in ((5.62, 0.95), (7.25, 0.88), (7.20, 0.12), (5.62, 0.10))]
    end = [np.array([WRIST["x"] + 0.05, WRIST["y"] + dy, z(WRIST["d"] + dd)]) for dd, dy in ((-half - 0.04, 0.10), (half + 0.04, 0.10), (half + 0.04, -0.12), (-half - 0.04, -0.12))]
    dark = np.array(LAYOUT["belly"]) + (40, 10)
    result = []
    for (a, b), outward in (((0, 1), (0.4, 1, 0)), ((1, 2), (0, 0.2, 1)), ((2, 3), (0, -1, 0)), ((3, 0), (0, 0.2, -1))):
        corners = [root[a], root[b], end[b], end[a]]
        if (a, b) == (2, 3):
            uvs, island = [dark + c for c in ((0, 0), (8, 0), (8, 8), (0, 8))], "belly"
        else:
            place = lambda p: corner + np.array([(p[0] - 1.65), (p[2] - z(5.6)) if (a, b) == (0, 1) else (0.02 if a == 3 else 1.64) + (0.9 - p[1]) * (0.3 if a == 3 else -0.3)]) * DENSITY
            uvs, island = [place(p) for p in corners], "arm"
        for side in ("right", "left"):
            flip = np.array([-1.0 if side == "left" else 1.0, 1, 1])
            face = model.mesh(f"pectoral_{side}").add([p * flip for p in corners], uvs, outward=np.array(outward) * flip, island=island,
                                                      attrs=[(p[0], p[2]) for p in corners] if (a, b) == (0, 1) else None, mirrored=side == "left" or (a, b) != (0, 1))
            if (a, b) == (0, 1):
                result.append((side, face))
    return result


def far_version(model, top, flat, low, rows, jaw_flat, chin, skin, belly, both, far_arm):
    """The simple skin seen from afar. The flat disc with its two islands of texture is no loft around a girth, so
    the rings and points to keep are chosen here and not by Model.add_far."""
    for name, rings in (("body", (0, 2, 4, 6, 8, FIRST_REAR)), ("rear", (FIRST_REAR, FIRST_TAIL)), ("tail", (FIRST_TAIL, FIRST_CAUDAL)), ("caudal_fin", (FIRST_CAUDAL, 14))):
        mesh = model.far[name] = Mesh()
        skin(mesh, rings, (0, 2, 4, RIM) if name == "body" else (0, 3, RIM), True)
        belly(mesh, [max(0, i - 1) for i in rings], (0, 2), True)
    body = model.far["body"]
    _, crown = eye_points()
    both(body, [crown[j][0] - 0.16 * EYE["normal"] for j in (0, 2, 4, 6)], [crown[j][1] for j in (0, 2, 4, 6)], EYE["normal"], "eye", None, True)
    model.far["caudal_fin"].faces += [face for face in model.mesh("caudal_fin").faces if face.island == "caudal"]
    jaw = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 3), (3, 6)):
        for k, m, outward in ((1, 3, (0, 1, 0)), (3, 5, (rows[i, 3, 0] + 0.3, 0, -1 if i < 3 else 0))):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            both(jaw, [rows[c] for c in corners], [jaw_flat[c] for c in corners], outward, "jaw", None, True)
        corners = [rows[i, 5], rows[j, 5], chin[j], chin[i]]
        both(jaw, corners, [np.array(LAYOUT["chin"]) + np.array([c[2] - z(0.2), c[0]]) * PLAIN for c in corners], (0, -1, 0), "chin", None, True)
    # from this far the gap between the lips is a dark line
    for i, j, k, m in ((0, 2, 0, 3), (2, 3, 3, 5)):
        both(jaw, [rows[i, 1], rows[j, 1], top[0, m] - (0, 0.1, 0), top[0, k] - (0, 0.1, 0)], [np.array(LAYOUT["dark"]) + c for c in ((2, 2), (6, 2), (6, 6), (2, 6))], (0, 1, 0), "dark", None, True)
    for side in ("right", "left"):
        mesh = model.far[f"pectoral_{side}"] = Mesh()
        mesh.faces += [face for face in model.mesh(f"pectoral_{side}").faces if face.island == "pectoral"] + [face for which, face in far_arm if which == side]
        model.far[f"pelvic_{side}"] = Mesh()
    rod = model.far["lure"] = Mesh()
    rod.faces += [face for face in model.mesh("lure").faces if not face.mirrored]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SAND, PALE, OCHRE = (176, 143, 98), (216, 192, 146), (150, 108, 62)
OLIVE, BROWN, DARK = (128, 108, 66), (104, 72, 44), (62, 44, 31)
CREAM, WHITE, BELLY_WHITE = (226, 212, 172), (244, 238, 216), (232, 222, 206)


def mottle(a, b, form=1.0):
    """The camouflage of the upper side at a place on the skin: rusty brown clouds with ragged dark edges and
    pale sandy ones on olive brown, sprinkled with small dark grains and pale stars."""
    a, b = 0.80 * a - 0.60 * b + 50, 0.60 * a + 0.80 * b + 50  # aslant, so that the squares of the noise do not show
    broad = 0.62 * noise(a * 0.85 + 3, b * 0.95, 11) + 0.38 * noise(a * 2.3, b * 2.3, 12)
    ragged = broad + 0.16 * (noise(a * 5.5, b * 5.5, 13) - 0.5) + 0.10 * (noise(a * 12, b * 12, 14) - 0.5)
    colour = np.broadcast_to(np.array(OLIVE, float), (*np.shape(a), 3)).copy()
    colour = mix(colour, SAND, 0.80 * step(0.47, 0.41, ragged))
    colour = mix(colour, PALE, 0.60 * step(0.375, 0.33, ragged))
    colour = mix(colour, OCHRE, 0.55 * step(0.50, 0.62, noise(a * 1.4 + 7, b * 1.4, 15)))
    colour = mix(colour, BROWN, 0.80 * step(0.545, 0.575, ragged))
    colour = mix(colour, DARK, 0.72 * step(0.625, 0.66, ragged))
    # a broken dark net round the pale clouds
    net = step(0.050, 0.025, np.abs(ragged - 0.455)) * step(0.46, 0.54, noise(a * 3.4, b * 3.4, 16))
    colour = mix(colour, BROWN, 0.55 * net)
    grain = noise(a * 9 + 40, b * 9, 17)
    colour = mix(colour, DARK, 0.42 * step(0.70, 0.76, grain))
    colour = mix(colour, CREAM, 0.50 * step(0.26, 0.20, grain))
    return colour * np.asarray(form)[..., None] if np.ndim(form) else colour * form


def paint_skin(attrs):
    x, y, d, k, ring = (attrs[..., i] for i in range(5))
    d = d + LENGTH / 2
    colour = mottle(d, x + 0.35 * (2 - y) + 20)
    # Form: the hollow between the eyes and behind them, light ridges, a darker edge; the tail darker along the back.
    near = lambda cd, cx, rd, rx: step(1.0, 0.25, np.hypot((d - cd) / rd, (x - cx) / rx))
    colour *= (1 - 0.26 * near(2.7, 0.0, 1.25, 0.42))[..., None]
    colour *= (1 - 0.22 * near(4.35, 1.05, 0.55, 0.50))[..., None]
    colour *= (1 - 0.24 * near(2.95, 1.16, 0.95, 0.90))[..., None]
    colour *= (1 - 0.18 * near(4.6, 2.35, 1.1, 0.42))[..., None]
    ridge = paintkit.polyline_distance(d, x, [(1.55, 0.50), (2.2, 0.62), (2.5, 0.72)])[0]
    colour = mix(colour, PALE, 0.42 * step(0.12, 0.05, ridge))
    ridge = paintkit.polyline_distance(d, x, [(3.7, 1.05), (4.4, 0.92), (5.4, 1.20), (6.2, 1.50)])[0]
    colour = mix(colour, PALE, 0.24 * step(0.16, 0.05, ridge))
    colour *= np.interp(k, [0, 1, 2, 3.5, 5, 6], [0.96, 1.02, 1.05, 1.03, 0.98, 0.86])[..., None]
    # nostrils on short stalks, blunt spines of the skull
    for cd, cx, radius in ((1.62, 0.62, 0.07), (3.62, 0.86, 0.06), (4.05, 1.48, 0.06), (5.05, 1.05, 0.05), (5.1, 2.35, 0.06)):
        away = np.hypot(d - cd, x - cx)
        colour = mix(colour, DARK, 0.65 * step(radius + 0.10, radius + 0.04, away))
        colour = mix(colour, CREAM, 0.80 * step(radius + 0.02, radius - 0.02, away))
    # the upper lip: pale roll with dark bars, a crease above it
    lip = step(1.02, 0.85, ring)
    bars = noise(x * 3.2 + 2, 0 * x, 31)
    colour = mix(colour, mix(np.broadcast_to(np.array(SAND, float), colour.shape), BROWN, 0.85 * step(0.50, 0.58, bars)), 0.70 * lip)
    colour = mix(colour, CREAM, 0.60 * step(0.22, 0.10, ring))
    colour = mix(colour, DARK, 0.62 * step(0.16, 0.04, np.abs(ring - 1.08)) * step(6.0, 5.4, k))
    # the gill opening behind the arm, and the pale edge towards the belly
    colour = mix(colour, DARK, 0.60 * step(1.0, 0.7, np.hypot((d - 7.25) / 0.30, (y - 0.78) / 0.26)) * (x > 1))
    colour = mix(colour, (214, 186, 144), 0.50 * step(5.30, 5.95, k + 0.5 * (noise(d * 4, 0 * d, 33) - 0.5)) * step(6.9, 7.6, d))
    colour = mix(colour, BROWN, 0.55 * step(11.7, 12.3, d))
    return colour


def paint_jaw(attrs):
    """Thick mottled lip, paler on its crown, pink inside, dark crease under it."""
    s, k, x = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    skin = mottle(s + 30, k * 0.36 + 4)
    skin = mix(skin, mix(np.broadcast_to(np.array(SAND, float), skin.shape), PALE, 0.5), 0.40 * step(1.2, 1.7, k) * step(3.3, 2.6, k))
    skin = mix(skin, BROWN, 0.70 * step(0.53, 0.60, noise(s * 2.4, 0 * s + k * 0.3, 41)) * step(1.1, 1.5, k) * step(4.2, 3.6, k))
    skin *= np.interp(k, [1, 1.6, 2.4, 3, 3.8, 4.1, 5], [0.80, 1.04, 1.12, 1.16, 1.10, 1.06, 1.12])[..., None]
    skin = mix(skin, BELLY_WHITE, 0.55 * step(4.5, 5.0, k))
    inside = ramp(k, [0.0, 0.5, 0.85, 1.1], [(116, 78, 72), (170, 128, 118), (206, 180, 166), (196, 168, 146)])
    return mix(inside, skin, step(1.00, 1.16, k))


def paint_mouth(attrs, floor):
    x, d = np.abs(attrs[..., 0]), attrs[..., 1] + LENGTH / 2
    colour = ramp(d, [0.6, 1.5, 2.4, 3.3], [(206, 176, 164), (184, 142, 134), (128, 86, 82), (52, 32, 33)] if floor else [(204, 178, 164), (196, 158, 148), (140, 98, 94), (52, 32, 33)])
    if floor:
        colour = mix(colour, (216, 186, 176), 0.6 * step(1.05, 0.80, np.hypot((d - 1.75) / 0.85, x / 0.80)))
    return colour * (1 - 0.10 * (noise(d * 5, x * 5, 51) > 0.6))[..., None]


def paint_plain(attrs):
    x, d = attrs[..., 0], attrs[..., 1] + LENGTH / 2
    colour = np.broadcast_to(np.array(BELLY_WHITE, float), (*x.shape, 3)) * (0.95 + 0.09 * noise(d * 1.4, x * 1.4, 61))[..., None]
    edge = np.interp(d, [0.2, 1, 2, 3, 4, 5, 6, 7.35, 8.45, 9.7, 10.95, 12, 12.5], [0.2, 2.2, 2.7, 3.1, 3.36, 3.3, 2.7, 1.6, 1.03, .7, .47, .28, .05])
    brown = step(0.40, 0.05, edge - x + 0.35 * (noise(d * 3, x * 3, 62) - 0.5))
    return mix(mix(colour, SAND, 0.70 * brown), BROWN, 0.45 * step(11.3, 12.2, d))


def paint_arm(attrs):
    """Mottled as the back it grows out of, paler towards the fan."""
    x, d = attrs[..., 0], attrs[..., 1] + LENGTH / 2
    colour = mottle(d, x + 20.4)
    return mix(colour, (178, 160, 112), 0.75 * step(2.35, 3.15, x + 0.35 * (noise(d * 4, x * 4, 71) - 0.5)))


def paint_eye(attrs):
    """A golden iris with brown spokes round a small dark pupil, on a mottled mound with a pale ring."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = mottle(a + 61, b + 17)
    colour = mix(colour, SAND, 0.30)
    colour *= np.interp(radius, [0.30, 0.42, 0.60], [1.08, 1.02, 0.80])[..., None]
    iris = radius / 0.29
    ring = mix(np.broadcast_to(np.array((178, 150, 92), float), colour.shape), (104, 74, 42), 0.70 * (np.cos(angle * 8) > 0.15) * step(0.42, 0.52, iris))
    ring = np.where((iris > 0.86)[..., None], (150, 136, 118), ring)
    colour = np.where((iris < 1.0)[..., None], ring, colour)
    colour = np.where((np.abs(iris - 1.10) < 0.10)[..., None], np.array(DARK, float), colour)
    colour = np.where((iris < 0.46)[..., None], (16, 24, 26), colour)
    return np.where((np.maximum(np.abs(a + 0.05), np.abs(b - 0.05)) < 0.030)[..., None], (150, 206, 186), colour)


def paint_fan(m, p, q, seed, base, dark, rows, chance=0.55, rim=0.90):
    """A thick-skinned fin: pale rays, dark blotches in broken rows across them, a cream edge."""
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour *= (0.94 + 0.12 * noise(p * 3, q * 3, seed))[..., None]
    colour = mix(colour, CREAM, 0.42 * ((np.minimum(m.across, 1 - m.across) < 0.16) & m.inside))
    ray = np.floor(m.position * (m.count - 1) * 0.5 + 0.25)
    at = m.along * rows + 0.45 * paintkit.cell_random(ray, 0 * ray, seed + 1)
    blot = (paintkit.cell_random(ray, np.floor(at), seed + 2) < chance) & (np.abs(at - np.floor(at) - 0.5) < 0.36)
    ragged = noise(p * 6.5, q * 6.5, seed + 3)
    colour = mix(colour, dark, 0.80 * (blot & (ragged > 0.30)) * (m.along < rim - 0.04))
    colour = mix(colour, dark, 0.45 * step(0.62, 0.68, ragged) * (m.along < rim - 0.04))
    return mix(colour, WHITE, 0.80 * step(rim, rim + 0.04, m.along))


def scalloped(m, notch):
    return m.inside & (m.along <= 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.8)


def paint_dorsal(m, p, q, fin):
    colour = paint_fan(m, p, q, 101, (196, 176, 118), (92, 74, 44), 7.0, 0.46, 0.93)
    return mix(colour, OLIVE, 0.40 * step(0.30, 0.0, m.along)), scalloped(m, 0.06)


def paint_anal(m, p, q, fin):
    colour = paint_fan(m, p, q, 111, (196, 172, 128), (120, 88, 56), 3.5, 0.40, 0.92)
    return mix(colour, BELLY_WHITE, 0.45 * step(0.35, 0.0, m.along)), scalloped(m, 0.10)


def paint_caudal(m, p, q, fin):
    """Dark brown with pale streaks along the rays and a thin white edge."""
    colour = paint_fan(m, p, q, 121, (160, 124, 84), (84, 60, 40), 5.0, 0.52, 0.95)
    streak = (np.abs(m.across - 0.5) < 0.18) & (noise(m.along * 5, np.floor(m.position * (m.count - 1)) * 3.3, 124) > 0.48)
    colour = mix(colour, PALE, 0.55 * (streak & (m.along < 0.9)))
    return mix(colour, (124, 90, 58), 0.55 * step(0.28, 0.12, m.along)), scalloped(m, 0.04)


def paint_pectoral(m, p, q, fin):
    colour = paint_fan(m, p, q, 131, (178, 166, 116), (74, 60, 36), 6.0, 0.58, 0.92)
    return mix(colour, OCHRE, 0.50 * step(0.24, 0.04, m.along)), scalloped(m, 0.07)


def paint_pelvic(m, p, q, fin):
    return mix(np.broadcast_to(np.array(BELLY_WHITE, float), (*p.shape, 3)), (196, 168, 140), 0.6 * (np.abs(m.across - 0.5) < 0.2)), scalloped(m, 0.18)


FIN_PAINTERS = {"dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint_spines(d, y, spines, membrane):
    """Thin dark spines with pale rings and little tassels of skin; behind each a triangular scrap of membrane."""
    colour, alpha = np.broadcast_to(np.array(BROWN, float), (*d.shape, 3)).copy(), np.zeros(d.shape, bool)
    for index, (foot, tip) in enumerate(spines):
        away, t = paintkit.segment_distance(d, y, foot, tip)
        if membrane:
            tall = 0.42 * (tip[1] - foot[1])
            up = (y - foot[1]) / tall
            start = foot[0] + (tip[0] - foot[0]) * (y - foot[1]) / (tip[1] - foot[1])
            skin = (up < 1) & (d >= start) & (d < start + 0.55 * (1 - np.clip(up, 0, 1)) ** 1.3)
            colour = np.where(skin[..., None], mottle(d * 1.5 + 9, y * 1.5) * 0.85, colour)
            alpha |= skin
        rod = away < np.interp(t, [0, 0.5, 1], [0.065, 0.040, 0.030])
        tassel = (away < 0.095) & (np.abs((t * 5 + 0.3 * index) % 1 - 0.5) < 0.10) & (t > 0.35)
        colour = np.where((rod | tassel)[..., None], np.where(((t * 7) % 1 < 0.35)[..., None], CREAM, (148, 114, 72)), colour)
        alpha |= rod | tassel
    return colour, alpha


def paint_fringe(u, v):
    """Skin flaps like small weeds, each with two or three twigs, some large and some small."""
    edges = np.array([0, 9, 14, 24, 29, 37, 48, 53, 62, 68, 79, 84, 93, 104, 109, 119, 125, 134, 139, 150, 161])
    cell = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(edges) - 2)
    wide = edges[cell + 1] - edges[cell]
    lean = 2.6 * (paintkit.cell_random(cell, 0 * cell, 202) - 0.5)
    size = FRINGE[1] * np.where(wide > 7, 0.72 + 0.28 * paintkit.cell_random(cell, 0 * cell, 201), 0.42)
    h = v / size
    off = u - edges[cell] - wide / 2 - lean * h
    twig = np.zeros(np.shape(u), bool)
    for start, way in ((0.22, 1), (0.42, -1), (0.62, 1)):  # twigs that leave the stem by turns
        out = (h - start) * size * 0.75
        twig |= (np.abs(off * way - out) < 0.95) & (h > start) & (out < wide * 0.40)
    alpha = ((np.abs(off) < 1.0) & (h < 1)) | (twig & (wide > 7)) | (v < 1.6)
    colour = ramp(np.clip(v / FRINGE[1], 0, 1), [0, 0.35, 0.75, 1], [(122, 92, 58), (150, 124, 76), (194, 172, 118), (222, 206, 160)])
    return mix(colour, OCHRE, 0.40 * (paintkit.cell_random(cell, 0 * cell, 203) > 0.6)), alpha


def paint_teeth(u, v, seed):
    """Slender pointed teeth of uneven length, with gaps."""
    cell = np.floor(u / 5)
    r = paintkit.cell_random(cell, 0 * cell, seed)
    h = v / (TEETH[1] * (0.55 + 0.45 * r))
    off = np.abs(u - cell * 5 - 2.5)
    alpha = (off < 1.7 * (1 - h) + 0.35) & (h < 1) & (r > 0.12)
    return ramp(np.clip(h, 0, 1), [0, 0.3, 1], [(214, 186, 164), (240, 232, 212), (250, 247, 236)]), alpha


def paint_lure(a, b):
    """The fleshy flap: a leaf split in two lobes, frayed at the edge."""
    half = np.interp(b, [0, 0.15, 0.45, 0.75, 1.0], [0.16, 0.42, 0.86, 0.90, 0.40])
    alpha = (np.abs(a) < half) & ~((np.abs(a) < 0.16) & (b > 0.62)) & (b < 0.98)
    colour = ramp(b, [0, 0.4, 1], [(150, 116, 74), (214, 184, 130), (242, 226, 188)])
    return mix(colour, (164, 104, 72), 0.55 * (noise(a * 3.5, b * 6, 211) > 0.58)), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("palate", lambda a: paint_mouth(a, False)), ("floor", lambda a: paint_mouth(a, True)),
                          ("belly", paint_plain), ("chin", paint_plain), ("arm", paint_arm), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["dark"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (46, 28, 29), True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("spines_a", lambda d, y: paint_spines(d, y, SPINES_A, False)), ("spines_b", lambda d, y: paint_spines(d, y, SPINES_B, True)),
                          ("fringe", paint_fringe), ("teeth_up", lambda u, v: paint_teeth(u, v, 221)), ("teeth_low", lambda u, v: paint_teeth(u, v, 222)), ("lure", paint_lure),
                          ("rod", lambda a, b: (np.where(((b * 3.2) % 1 < 0.4)[..., None], CREAM, (126, 98, 62)), np.ones(a.shape, bool)))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        sheet, solid = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = np.asarray(sheet, float)[mask], solid[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    sine, clips = animkit.sine, {}
    both = (("right", 1), ("left", -1))

    # In wait on the ground: a slow breath, and every few seconds the rod flicks its lure to and fro over the mouth.
    idle = animkit.Clip(5.0, 100)

    def flick(phase, start, end, beats):
        share = (phase - start) / (end - start)
        return np.sin(2 * np.pi * beats * share) * np.sin(np.pi * share) if 0 < share < 1 else 0.0
    idle.rotate("lure", lambda phase: (3 * sine(phase, 1) + 16 * flick(phase, 0.12, 0.42, 4) + 11 * flick(phase, 0.62, 0.80, 3), 0, 5 * sine(phase, 2, 40) + 9 * flick(phase, 0.15, 0.45, 3)))
    idle.rotate("jaw", lambda phase: (1.2 + 1.2 * sine(phase, 2, 90), 0, 0))
    for name, lag in (("dorsal_fin_1", 120), ("dorsal_fin_1b", 160)):
        idle.rotate(name, lambda phase, l=lag: (1.5 * sine(phase, 1, l), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * sine(phase, 1, 60)))
    idle.rotate("caudal_fin", lambda phase: (0, 2.0 * sine(phase, 1, 150), 0))
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.5 * sine(phase, 1, 60), s * (1.0 + 1.0 * sine(phase, 2, 30))))
    clips["idle"] = idle

    # A clumsy, slow swimmer just above the ground: one beat in 1.4 s from the tail, the disc hardly turns.
    swim = animkit.Clip(1.4, 28)
    animkit.yaw_wave(swim, [("body", -2.5, 0), ("rear", 10.0, 45), ("tail", 13.0, 95), ("caudal_fin", 15.0, 150)])
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 10, s * (2 + 7 * sine(phase, 1, 90))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 20, 0))
    swim.rotate("lure", lambda phase: (-78 + 3 * sine(phase, 1, 60), 0, 3 * sine(phase, 1, 90)))
    for name in ("dorsal_fin_1", "dorsal_fin_1b"):
        swim.hold(name, "rotation", (-14, 0, 0))
    swim.hold("anal_fin", "scale", (1, 1.9, 1))
    swim.hold("caudal_fin", "scale", (1, 1.25, 1))
    swim.track("root", "position", lambda phase: (0, 1.10 + 0.10 * sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # Fleeing: three hard beats a second, spines and fans laid back.
    dart = animkit.Clip(0.34, 16)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 15.0, 45), ("tail", 18.0, 95), ("caudal_fin", 19.0, 150)])
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, sign * -3))
        dart.hold(f"pectoral_{side}", "scale", (0.75, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 40, 0))
    dart.hold("lure", "rotation", (-98, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-58, 0, 0))
    dart.hold("dorsal_fin_1b", "rotation", (-46, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.60, 1))
    dart.hold("anal_fin", "scale", (1, 1.4, 1))
    dart.hold("root", "position", (0, 0.90, 0))
    clips["dart"] = dart

    # Out of the water the flat fish stays on its belly: twice head and tail are thrown up and slap down, then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def beat(phase):
        return np.sin(np.pi * ((phase * 3) % 1.0)) ** 1.5 * (phase < 2 / 3)
    swing = lambda phase: beat(phase) * (1 if phase < 1 / 3 else -1)
    flop.rotate("body", lambda phase: (-6 * beat(phase), -7 * swing(phase), 5 * swing(phase)))
    flop.rotate("rear", lambda phase: (14 * beat(phase), 20 * swing(phase), 0))
    flop.rotate("tail", lambda phase: (12 * beat(phase), 22 * swing(phase), 0))
    flop.rotate("caudal_fin", lambda phase: (0, 18 * swing(phase), 0))
    flop.track("root", "position", lambda phase: (0, 0.45 * beat(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * beat(phase) + 5 * max(0.0, sine(phase, 3)) * (phase >= 2 / 3), 0, 0))
    flop.rotate("lure", lambda phase: (-70 + 12 * beat(phase), 0, 14 * swing(phase)))
    for name in ("dorsal_fin_1", "dorsal_fin_1b"):
        flop.hold(name, "rotation", (-28, 0, 0))
    flop.hold("dorsal_fin_2", "scale", (1, 0.60, 1))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 6, s * 14 * beat(phase)))
    clips["flop"] = flop

    # The strike: the jaw drops as far as the ground allows, and the whole front rears up over it. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    gape.hold("body", "rotation", (-REAR_UP, 0, 0))
    gape.hold("rear", "rotation", (REAR_UP, 0, 0))
    gape.hold("root", "position", (0, 0.38, 0))
    clips["gape"] = gape
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    shade = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * shade[mask][:, None]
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
    points = np.array([p for bone in fish.bones.values() for mesh in (bone.mesh, fish.far.get(bone.name, Mesh())) for face in mesh.faces for p in face.points])
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, from {points.min(axis=0).round(3)} to {points.max(axis=0).round(3)}")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1.2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
