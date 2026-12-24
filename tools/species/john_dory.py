"""John Dory or Saint-Pierre (Zeus faber): model, texture and animations.

    python tools/species/john_dory.py            writes the three asset files
    python tools/species/john_dory.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the tip
of the tail; the threads of the dorsal fin do not count. Everything below is in percent of that length: `d`
behind the tip of the closed mouth, `h` above it. Outlines were measured on a photograph of a living fish
exactly from the side; `at` takes a place on that photograph to (d, h).

The mouth is nearly upright. Lower jaw and upper jaw are two strips that run from the tip of the snout down to
a hinge under the cheek. To strike, both swing forward about that hinge like the ribs of a fan (bones `jaw` and
`upper_jaw`), and the skin between them unfolds into a tube.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, newell, write_json
from paintkit import FinMap, mix, noise, polyline_distance, ramp, step

NAME = "john_dory"
WIDTH, HEIGHT = 512, 256
DENSITY = 3.0       # texels per percent of the length: a texel is 1.3 mm of fish
EYE_DENSITY = 4.6
UNIT = 0.064        # units of the game per percent


def z(d):
    return np.asarray(d, float) - 50.0


def at(*places):
    """Places on the photograph, in its pixels, as (d, h)."""
    return (np.asarray(places, float) - (155, 312)) * (1, -1) / 7.35


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def smooth(points, closed=False, rounds=2):
    """Cuts the corners of a line, which keeps its course and takes away its kinks."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        a, b = (p, np.roll(p, -1, axis=0)) if closed else (p[:-1], p[1:])
        cut = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], axis=1).reshape(-1, 2)
        p = cut if closed else np.concatenate([p[:1], cut, p[-1:]])
    return p


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the flesh: height of back and belly.
BACK = np.array([(0.0, 0.0), (1.4, 2.0), (3.7, 3.7), (4.9, 5.7), (9.3, 8.7), (13.4, 11.0), (16.0, 12.9), (19.7, 15.4), (23.4, 17.6), (27.0, 18.8), (30.6, 18.6), (37.4, 17.0),
                 (47.0, 14.2), (55.0, 10.0), (62.0, 4.4), (68.0, -2.0), (70.5, -3.5), (75.5, -3.7), (78.0, -3.7)])
BELLY = np.array([(9.4, -18.0), (11.0, -18.6), (13.5, -19.7), (19.7, -22.4), (25.2, -25.3), (29.7, -27.1), (36.5, -27.8), (42.0, -27.2), (47.0, -25.8), (55.0, -22.6), (62.0, -18.0),
                  (68.0, -12.2), (70.5, -11.0), (75.5, -11.3), (78.0, -11.3)])
AXIS = -7.5                     # height of the middle of the tail
JOINTS = (47.0, 68.0, 75.5)     # body | rear | tail | caudal fin
HINGE = (9.2, -15.0)

# Shares of depth and of half width for the points of a half ring, from the middle of the back to that of the belly.
DOWN = (0.0, 0.035, 0.15, 0.32, 0.50, 0.68, 0.85, 0.955, 1.0)
HEAD_X = (0.0, 0.42, 0.76, 0.96, 1.0, 0.95, 0.82, 0.52, 0.0)
BODY_X = (0.0, 0.25, 0.57, 0.86, 1.0, 0.92, 0.70, 0.39, 0.0)
TAIL_X = (0.0, 0.42, 0.76, 0.95, 1.0, 0.95, 0.76, 0.42, 0.0)
POINTS, WIDEST = 9, 4
# Rings follow the bones of the head, so those in front lie as steep as the mouth: the line of each from back
# to belly, its half width, and the shares of the half width.
RINGS = [
    ([(0.0, -0.9), (1.1, -3.3), (2.9, -7.0), (5.6, -11.6), (7.7, -15.8), (9.4, -18.0)], 1.25, HEAD_X),                # front of the lower jaw
    ([(0.3, 0.4), (2.6, -2.2), (5.2, -7.0), (7.6, -11.6), (9.0, -14.6), (11.0, -18.6)], 2.15, HEAD_X),                # the gape
    ([(3.7, 3.7), (5.0, 0.6), (7.1, -4.8), (9.0, -10.0), (10.0, -14.4), (12.2, -19.1)], 2.75, HEAD_X),
    ([(4.9, 5.7), (6.3, 1.6), (8.6, -4.0), (10.2, -9.6), (11.0, -14.4), (13.0, -19.4)], 3.05, HEAD_X),                # front of the cheek
    ([(9.6, 8.9), (10.6, 4.0), (11.8, -2.0), (12.2, -9.0), (12.6, -14.6), (14.6, -20.2)], 3.85, HEAD_X),
    ([(16.4, 13.2), (16.9, 7.5), (16.7, 2.0), (15.2, -4.0), (13.7, -10.0), (13.8, -15.6), (16.2, -20.9)], 4.75, HEAD_X),   # edge of the preopercle
    ([(17.6, 14.0), (18.3, 7.5), (18.0, 1.8), (16.5, -4.4), (14.9, -10.4), (14.9, -15.8), (17.2, -21.3)], 4.55, HEAD_X),
    ([(21.4, 16.5), (21.9, 9.0), (22.1, 2.6), (20.8, -3.4), (18.0, -9.6), (17.0, -15.8), (18.8, -22.0)], 5.35, HEAD_X),    # edge of the gill cover
    ([(21.9, 16.8), (22.4, 9.0), (22.6, 2.6), (21.3, -3.6), (18.5, -9.8), (17.5, -16.0), (19.3, -22.2)], 4.95, HEAD_X),
    ([(28.0, 18.8), (28.4, 8.0), (27.6, -4.0), (25.2, -16.0), (24.4, -24.9)], 5.30, BODY_X),
    ([(37.4, 17.0), (37.2, 4.0), (36.6, -10.0), (35.4, -27.7)], 5.30, BODY_X),
    ([(47.0, 14.2), (47.0, -25.8)], 4.70, BODY_X),
    ([(54.5, 10.3), (54.5, -22.8)], 3.90, BODY_X),
    ([(62.0, 4.4), (62.0, -18.0)], 2.85, BODY_X),
    ([(68.0, -2.0), (68.0, -12.2)], 1.85, TAIL_X),
    ([(71.0, -3.5), (71.0, -11.0)], 1.45, TAIL_X),
    ([(75.5, -3.7), (75.5, -11.3)], 0.42, TAIL_X),      # thins out slowly, or its end would catch other light than the stalk
    ([(78.2, -4.0), (78.8, -7.5), (78.2, -11.0)], 0.0, TAIL_X),
]
GAPE, CHEEK, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 11, 14, 16
JAW_SECTORS = 6                 # the upper jaw ends at the hinge; what lies below belongs to the throat
FAN = (0, 2, 4, 6)              # points of the ring that carry the folded skin of the mouth

EYE = dict(d=13.3, h=7.0, radius=2.75)
EYE_SIZE = int(np.ceil(EYE["radius"] * 1.15 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (240, 2), "pelvic": (322, 2), "spiny": (240, 100), "soft": (330, 100), "anal": (420, 100),
          "pectoral": (409, 2), "eye": (448, 2), "spurs": (446, 40), "front": (496, 2), "thread": (240, 196), "buckler": (240, 208), "membrane": (240, 222), "mouth": (270, 222), "spike": (282, 222)}
PATCH = 8


def back(d):
    return np.interp(d, BACK[:, 0], BACK[:, 1])


def belly(d):
    return np.interp(d, BELLY[:, 0], BELLY[:, 1])


def along(line, shares):
    """Points at shares of the way along a line."""
    line = np.asarray(line, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.stack([np.interp(np.asarray(shares) * way[-1], way, line[:, i]) for i in range(2)], axis=1)


def rings():
    result = []
    for line, half, shape in RINGS:
        places = along(line, DOWN)
        result.append(np.stack([np.array(shape) * half, places[:, 1], z(places[:, 0])], axis=1))
    return result


# --- the spiny dorsal fin -------------------------------------------------------------------

# Ten spines: length, direction at the root and at the tip in degrees above the horizontal, leaning back.
SPINES = [(17, 78, 48), (39, 70, 24), (46, 65, 16), (45, 60, 13), (41, 55, 11), (35, 50, 10), (28, 46, 10), (20, 43, 12), (13, 41, 16), (8, 40, 22)]
SPINE_AT = np.linspace(27.6, 47.2, len(SPINES))
WEB = [6.0, 12.0, 14.0, 14.0, 13.0, 11.6, 10.0, 8.6, 7.2, 5.6]     # how far the skin behind each spine follows it


def spine(i, ways):
    """Places along a spine and its thread, which bends back in an arc."""
    length, start, end = SPINES[i]
    fine = np.linspace(0, 1, 61)
    angle = np.radians(start + (end - start) * fine)
    step_ = length / 60
    d = SPINE_AT[i] + np.concatenate([[0], np.cumsum(np.cos(angle[:-1]) * step_)])
    h = back(SPINE_AT[i]) + np.concatenate([[0], np.cumsum(np.sin(angle[:-1]) * step_)])
    share = np.asarray(ways, float) / length
    return np.stack([np.interp(share, fine, d), np.interp(share, fine, h)], axis=1)


def webs():
    """The skin behind each spine: a flap that narrows into the thread."""
    flaps = []
    for i in range(len(SPINES)):
        front = spine(i, np.linspace(0, WEB[i], 7))
        if i + 1 < len(SPINES):
            foot = spine(i + 1, [0])[0]
            notch = spine(i + 1, [WEB[i + 1] * 0.42])[0]
        else:
            foot, notch = np.array([50.2, back(50.2)]), np.array([50.8, back(50.8) + 1.6])
        tip = front[-1]
        inner = notch * 0.45 + front[4] * 0.55
        rear = smooth([tip + (0.55, -0.35), inner + (0.5, -0.5), notch])
        flaps.append(np.concatenate([front + (-0.45, 0.15), rear, [foot + (0, -1.6), front[0] + (-0.45, -1.6)]]))
    return flaps


SPINY_RAYS = [((b, float(back(b))), tuple(spine(i, [WEB[i]])[0])) for i, b in enumerate(SPINE_AT)] + [((50.4, float(back(50.4))), (51.2, float(back(51.2)) + 2.2))]


# --- the soft fins ----------------------------------------------------------------------------

def soft(first, last, base, contour, count):
    edge = along(smooth(contour), np.linspace(0, 1, count))
    return [((float(b), float(base(b))), tuple(t)) for b, t in zip(np.linspace(first, last, count), edge)]


SOFT_DORSAL = soft(48.6, 67.6, back, [(50.8, 17.4), (54.0, 20.6), (59.0, 20.4), (64.5, 17.0), (69.5, 12.0), (73.0, 6.8), (74.2, 3.0), (72.8, -0.6)], 23)
SOFT_ANAL = soft(50.8, 67.6, belly, [(53.0, -28.6), (56.5, -31.8), (61.0, -32.0), (66.0, -29.2), (70.4, -24.8), (73.4, -19.8), (74.3, -16.0), (72.8, -13.0)], 21)
SEAM = 11       # the ray at which each soft fin is cut in two, so that a ripple can run along it
SPURS = soft(40.8, 47.6, belly, [(46.4, -36.4), (49.6, -35.6), (52.6, -33.8), (54.4, -31.0), (52.2, -27.4)], 5)
CAUDAL = [((75.6, float(q)), tuple(t)) for q, t in zip(np.linspace(AXIS + 3.4, AXIS - 3.4, 15), along(
    smooth([(92.4, AXIS + 13.2), (95.6, AXIS + 12.2), (98.6, AXIS + 7.6), (100.0, AXIS + 2.6), (100.0, AXIS - 2.6), (98.6, AXIS - 7.6), (95.6, AXIS - 12.2), (92.4, AXIS - 13.2)]), np.linspace(0, 1, 15)))]
# The paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
PELVIC = [((0.0, float(q)), tuple(t)) for q, t in zip(np.linspace(1.7, -1.7, 9), along(
    smooth([(18.5, 6.4), (22.8, 5.8), (25.2, 3.0), (25.0, -0.6), (22.4, -4.0), (18.0, -6.4), (12.5, -7.0)]), np.linspace(0, 1, 9)))]
PECTORAL = [((0.0, float(q)), tuple(t)) for q, t in zip(np.linspace(2.0, -2.0, 13), along(
    smooth([(5.4, 5.8), (7.6, 4.2), (8.7, 1.4), (8.6, -1.6), (7.2, -4.4), (5.0, -5.8)]), np.linspace(0, 1, 13)))]


def plane(origin, direction, across):
    direction = unit(direction)
    return np.array(origin, float), direction, unit(np.cross(np.cross(direction, across), direction))


PELVIC_PLANE = plane((1.9, -21.6, z(18.6)), [0.30, -0.72, 0.64], [0.10, -0.58, -0.76])
PECTORAL_PLANE = plane((4.95, -9.2, z(20.4)), [0.52, 0.06, 0.85], [0.12, 1.0, 0.20])


def fins():
    return {"spiny": Fin(SPINY_RAYS, [0, 1, 3, 5, 7, 10], pad=0.7, embed=1.6),
            "soft": Fin(SOFT_DORSAL, [0, 4, 8, SEAM, 15, 19, 22], pad=0.35, embed=1.6),
            "anal": Fin(SOFT_ANAL, [0, 4, 8, SEAM, 14, 17, 20], pad=0.35, embed=1.6),
            "spurs": Fin(SPURS, [0, 2, 4], pad=0.5, embed=1.6),
            "caudal": Fin(CAUDAL, [0, 2, 5, 7, 9, 12, 14], pad=0.3, embed=1.2),
            "pelvic": Fin(PELVIC, [0, 2, 4, 6, 8], pad=0.4, embed=1.2),
            "pectoral": Fin(PECTORAL, [0, 3, 6, 9, 12], pad=0.3, embed=0.5)}


SNOUT = -min(PELVIC_PLANE[0][1] + p * PELVIC_PLANE[1][1] + q * PELVIC_PLANE[2][1] for _, (p, q) in PELVIC)     # the pelvic fins just touch the ground


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(back(d) + belly(d)) / 2, z(d))
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, -4, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    hinge = (0, HINGE[1], z(HINGE[0]))
    jaw = model.bone("jaw", "body", hinge)
    upper = model.bone("upper_jaw", "body", hinge)
    model.bone("dorsal_fin_1", "body", (0, float(back(SPINE_AT[0])) - 1.0, z(SPINE_AT[0])))
    model.bone("dorsal_threads", "dorsal_fin_1", (0, 28.0, z(41.0)))
    # Both halves of a soft fin turn about its base, so they stay in the body.
    for name, parent, rays in (("dorsal_fin", "rear", SOFT_DORSAL), ("anal_fin", "rear", SOFT_ANAL)):
        first, second = (f"{name}_2", f"{name}_3") if name == "dorsal_fin" else (name, f"{name}_2")
        for bone in (first, second):
            d, h = rays[SEAM][0]
            model.bone(bone, parent, (0, h, z(d)))
    for name, (origin, _, _) in (("pectoral", PECTORAL_PLANE), ("pelvic", PELVIC_PLANE)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low = loft.bounds()[0]
    corner = np.array(LAYOUT["skin"]) - (np.floor(low[0]), low[1])
    flip = np.array([-1, 1, 1])

    def add(mesh, points, uvs, side, borrowed=False, **more):
        """Quads of a loft are wound outwards on the right side, and the other way round on the left."""
        if side < 0:
            points, uvs = points[::-1], uvs[::-1]
            if more.get("attrs") is not None:
                more["attrs"] = more["attrs"][::-1]
        mesh.add(points, uvs, mirrored=side < 0 or borrowed, **more)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < GAPE:
            mesh = jaw
        elif i < CHEEK and k < JAW_SECTORS:
            mesh = upper
        else:
            mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        add(mesh, points, [uv + corner for uv in flat], side, island="skin", attrs=attrs)

    # Front of the lower jaw, from the lip to the chin.
    front = loft.rings[0]
    x, y = LAYOUT["front"]
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(front[:, 1:], axis=0), axis=1))]) * DENSITY
    for k in range(POINTS - 1):
        corners = [(front[k], k, 1), (front[k] * flip, k, -1), (front[k + 1] * flip, k + 1, -1), (front[k + 1], k + 1, 1)]
        jaw.add([p for p, _, _ in corners], [(x + 6 + p[0] * DENSITY, y + 1 + way[m]) for p, m, _ in corners], outward=(0, -0.45, -0.9), island="front",
                attrs=[(p[0], p[1], way[m] / way[-1]) for p, m, _ in corners])

    # The skin of the mouth. Folded away inside the head while it is closed, it unfolds as the jaws swing forward.
    def turned(points, degrees, narrow):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        rel = points - np.array(hinge)
        return np.stack([points[:, 0] * narrow, hinge[1] + c * rel[:, 1] - s * rel[:, 2], hinge[2] + s * rel[:, 1] + c * rel[:, 2]], axis=1)

    x, y = LAYOUT["membrane"]
    for mesh, ring, degrees, narrow in ((upper, loft.rings[CHEEK], 30, 0.86), (jaw, loft.rings[GAPE] * (0.97, 1, 1), 46, 0.86)):
        outer = ring[list(FAN)]
        inner = turned(outer, degrees, narrow)
        for k in range(len(FAN) - 1):
            uvs = [(x + 1, y + 1 + 9 * k), (x + 27, y + 1 + 9 * k), (x + 27, y + 10 + 9 * k), (x + 1, y + 10 + 9 * k)]
            for side in (1, -1):
                add(mesh, [p * (side, 1, 1) for p in (outer[k], inner[k], inner[k + 1], outer[k + 1])], uvs, side, island="membrane")
            if mesh is jaw:     # the dark gullet
                px, py = LAYOUT["mouth"]
                mesh.add([inner[k], inner[k] * flip, inner[k + 1] * flip, inner[k + 1]], [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)],
                         outward=(0, 0, -1), island="mouth")

    # A dark sheet in the middle closes the view through the hinge while the mouth is open.
    px, py = LAYOUT["mouth"]
    body.add([(0, h, z(d)) for d, h in ((9.6, -12.0), (14.5, -12.0), (14.5, -18.5), (10.6, -17.4))], [(px + 1.5, py + 1.5), (px + PATCH - 1.5, py + 1.5), (px + PATCH - 1.5, py + PATCH - 1.5), (px + 1.5, py + PATCH - 1.5)],
             outward=(-1, 0, 0), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, narrow, chosen in ((FIRST_REAR, rear, 0.90, range(POINTS)), (FIRST_TAIL, tail, 0.74, (0, 2, 4, 6, 8)), (FIRST_CAUDAL, caudal, 0.70, (0, 2, 4, 6, 8))):
        chosen = list(chosen)
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (narrow, 0.5 + narrow / 2, 1) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):
                add(mesh, [p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], side, island="skin", borrowed=True)

    eye = add_eyes(body)

    # Two small spikes on the nape.
    x, y = LAYOUT["spike"]
    for side in (1, -1):
        points = [np.array(p) * (side, 1, 1) for p in ((1.6, 13.4, z(17.4)), (1.3, 14.9, z(19.7)), (1.9, 16.7, z(18.9)))]
        body.add(points, [(x + 1, y + 6), (x + 6, y + 6), (x + 4, y + 1)], outward=(side, 0, 0), island="spike", mirrored=side < 0)

    # Fins on the midline.
    parts = fins()

    def upright(mesh, name, chosen=None):
        for index, quad in enumerate(parts[name].quads()):
            if chosen is None or index in chosen:
                mesh.add([(0, h, z(d)) for d, h in quad], [parts[name].pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in quad])
    upright(model.mesh("dorsal_fin_1"), "spiny")
    upright(model.mesh("dorsal_fin_2"), "soft", (0, 1, 2))
    upright(model.mesh("dorsal_fin_3"), "soft", (3, 4, 5))
    upright(model.mesh("anal_fin"), "anal", (0, 1, 2))
    upright(model.mesh("anal_fin_2"), "anal", (3, 4, 5))
    upright(body, "spurs")
    upright(caudal, "caudal")
    for name, (origin, direction, across) in (("pelvic", PELVIC_PLANE), ("pectoral", PECTORAL_PLANE)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, direction, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    add_threads(model)
    add_bucklers(body, rear)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=eye, keep=("caudal", "spurs"), without=("jaw", "upper_jaw"), tolerance=0.016)
    return to_size(model)


def add_threads(model):
    """The threads in which the spines end. They are cut out by their faces, not by the alpha of the texture, so
    their edges cannot flicker. Each is an upright and a level ribbon, and they lean out to either side in turn."""
    near, far = model.mesh("dorsal_threads"), Mesh()
    x, y = LAYOUT["thread"]
    for i, (length, _, _) in enumerate(SPINES):
        start = 0.62 * WEB[i]
        count = 1 if length < 15 else 2 if length < 22 else 4 if length < 37 else 5
        for mesh, pieces, wide, crossed in ((near, count, 1.0, True), (far, min(count, 2), 1.5, False)):
            if mesh is far and i in (0, 7, 8, 9):
                continue
            ways = np.linspace(start, length, pieces + 1)
            line = spine(i, ways)
            slope = np.gradient(line, axis=0)
            across = np.stack([-slope[:, 1], slope[:, 0]], axis=1) / np.linalg.norm(slope, axis=1)[:, None]
            half = np.interp(ways / length, [0, 0.35, 1], [0.95, 0.60, 0.34]) * wide
            lean = (1 if i % 2 else -1) * 3.2 * (ways / 46) ** 1.6
            shares = (ways - start) / (length - start)
            for j in range(pieces):
                for level in (False, True)[:1 + crossed]:
                    points, uvs = [], []
                    for m, s in ((j, 1), (j + 1, 1), (j + 1, -1), (j, -1)):
                        d, h = line[m] + (0 if level else s * half[m] * across[m])
                        points.append((lean[m] + (s * half[m] * 0.8 if level else 0), h, z(d)))
                        uvs.append((x + 1 + shares[m] * 70, y + 6.5 if level else y + 2.5 - s * 1.4))
                    mesh.add(points, uvs, outward=(0, 1, 0) if level else (-1, 0, 0), island="thread", mirrored=True)
    model.far["dorsal_threads"] = far


def add_bucklers(body, rear):
    """The rows of thorny plates beside the bases of both soft fins and along the belly."""
    x, y = LAYOUT["buckler"]
    for mesh, stops, line, sign, foot, lean, high in ((rear, (48.5, 55.0, 62.0, 67.0), back, 1, 0.75, 1.3, 1.7), (rear, (51.0, 57.0, 62.0, 67.0), belly, -1, 0.75, 1.3, 1.7), (body, (20.5, 25.2, 30.5, 36.5, 41.5), belly, -1, 0.5, 0.7, 1.2)):
        way = 0.0
        for a, b in zip(stops, stops[1:]):
            ends = np.array([(a, line(a)), (b, line(b))], float)
            long = np.hypot(*(ends[1] - ends[0]))
            normal = np.array([-(ends[1] - ends[0])[1], (ends[1] - ends[0])[0]]) / long * sign
            for side in (1, -1):
                points = [(side * foot * 1.5, *(p - 0.9 * normal)[::-1]) for p in ends] + [(side * (foot + lean), *(p + high * normal)[::-1]) for p in ends[::-1]]
                points = [(px, h, z(d)) for px, h, d in points]
                u0, u1 = x + 1 + way * DENSITY, x + 1 + (way + long) * DENSITY
                mesh.add(points, [(u0, y + 11), (u1, y + 11), (u1, y + 1), (u0, y + 1)], outward=(side, 0, 0), island="buckler", mirrored=True)
            way += long


def to_size(model):
    """From percent of the length, counted from the snout, to the units of the game."""
    place = lambda p: (p[0] * UNIT, (p[1] + SNOUT) * UNIT, p[2] * UNIT)
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model


def on_skin(mesh, d, h):
    """Point and normal of the right flank at a place seen from the side."""
    for face in mesh.faces:
        p = np.array(face.points)
        if face.island != "skin" or p[:, 0].min() < 0 or p[:, 0].max() <= 0:
            continue
        for a, b, c in ((p[0], p[j], p[j + 1]) for j in range(1, len(p) - 1)):
            m = np.array([[a[2], b[2], c[2]], [a[1], b[1], c[1]], [1, 1, 1]])
            if abs(np.linalg.det(m)) > 1e-9:
                share = np.linalg.solve(m, [z(d), h, 1])
                if share.min() >= -1e-9:
                    normal = unit(newell([a, b, c]))
                    return share @ np.array([a, b, c]), normal if normal[0] > 0 else -normal
    raise ValueError("no skin there")


def add_eyes(body):
    """Eyes: a low eight-sided dome on the side of the head. Returns the corners of the plain eye seen from afar."""
    around = [on_skin(body, EYE["d"] + 1.9 * np.cos(a), EYE["h"] + 1.9 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
    spot, normal = np.mean([p for p, _ in around], axis=0), unit(np.mean([n for _, n in around], axis=0))
    hind = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(hind, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        points = []
        for angle in np.radians(angles):
            a, b = EYE["radius"] * share * np.cos(angle), EYE["radius"] * share * np.sin(angle)
            points.append((spot + a * hind + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(1.12, -0.40), circle(0.72, 0.50)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.1, 0.6, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. The game halves the light on a flank that faces east or west, so the colours are bright.

GOLD = (212, 168, 92)
BROWN = (144, 106, 56)
DARK = (92, 72, 46)
PALE = (252, 238, 200)
SILVER = (250, 242, 218)
BONE = (222, 204, 160)
BLACK = (34, 30, 34)
RING = (255, 244, 176)
IVORY = (246, 238, 208)

SPOT = (36.0, -2.4)
LATERAL = smooth(at((309, 214), (330, 214), (365, 222), (400, 240), (440, 268), (485, 303), (530, 334), (575, 352), (630, 361), (712, 366)))
MOUTH_LINE = [(0.3, 0.2), (2.6, -2.2), (5.2, -7.0), (7.6, -11.6), (9.2, -15.0)]
MAXILLA = [(4.9, 4.6), (6.3, 1.4), (8.6, -4.0), (10.4, -9.6), (10.9, -13.6), (9.8, -15.6)]
PREOPERCLE = smooth([(17.4, 8.0), (17.2, 3.0), (15.8, -3.0), (13.9, -8.4), (12.3, -13.2), (11.2, -16.4)])
OPERCLE = smooth([(21.0, 12.0), (22.0, 8.0), (22.2, 2.6), (21.0, -3.4), (18.2, -9.6), (17.0, -15.8), (17.6, -19.0)])


def inside(d, h, polygon):
    """Which places lie in a polygon."""
    within = np.zeros(np.shape(d), bool)
    for (ax, ay), (bx, by) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if ay != by:
            within ^= ((ay > h) != (by > h)) & (d < ax + (h - ay) * (bx - ax) / (by - ay))
    return within


def stroke(colour, tone, d, h, line, half, strength=1.0):
    """A line whose edges are blended over half a texel to either side."""
    distance, _ = polyline_distance(d, h, line)
    return mix(colour, tone, np.asarray(strength) * step(half + 0.2, half - 0.2, distance))


def blob(d, h, place, wide, high):
    return np.exp(-((d - place[0]) / wide) ** 2 - ((h - place[1]) / high) ** 2)


def marbling(d, h):
    """-1 in the dark bands, 1 in the pale ones. They run lengthwise, close up towards the tail and part round the spot."""
    centre, half = (back(d) + belly(d)) / 2, np.maximum((back(d) - belly(d)) / 2, 1)
    y = (h - centre) / half * 23.2
    away = np.hypot(d - SPOT[0], (h - SPOT[1]) * 1.05)
    spot_y = (SPOT[1] - (back(SPOT[0]) + belly(SPOT[0])) / 2) / ((back(SPOT[0]) - belly(SPOT[0])) / 2) * 23.2
    flow = (y - spot_y) * (1 - 22.0 / np.maximum(away, 4.9) ** 2)
    warp = 6.0 * (noise(d * 0.10, y * 0.13, 3) - 0.5) + 3.4 * (noise(d * 0.27, y * 0.27, 5) - 0.5)
    wave = np.cos(2 * np.pi * (flow + warp - 2.9) / 6.4)
    strength = 0.25 + 1.1 * noise(d * 0.17, y * 0.20, 40)       # here and there a band fades or breaks off
    return np.clip(wave * strength + 1.9 * (noise(d * 0.16, y * 0.34, 8) - 0.5), -1, 1)


def paint_skin(attrs):
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    ground = ramp(t, [0.0, 0.10, 0.45, 0.72, 1.0], [(176, 134, 72), (196, 152, 82), GOLD, (222, 192, 128), (236, 220, 178)])
    band = marbling(d, h)
    tone = mix(ground, BROWN, 0.66 * step(0.15, -0.95, band))
    pale = ramp(t, [0, 0.4, 0.7, 1], [(222, 194, 140), PALE, SILVER, (250, 242, 222)])
    tone = mix(tone, pale, 0.80 * step(0.0, 0.95, band))
    # blurred dark clouds: one behind the spot, one below it, one on the hind body
    cloud = 0.75 * blob(d, h, (49, -14), 9, 4.5) + 0.60 * blob(d, h, (37, -15.5), 6, 3.6) + 0.45 * blob(d, h, (50, 6), 8, 3.2) + 0.45 * blob(d, h, (61, -9), 6, 3)
    tone = mix(tone, DARK, 0.62 * np.clip(cloud, 0, 1) * (0.7 + 0.6 * noise(d * 0.3, h * 0.3, 21)))
    # peduncle: plain and golden
    tone = mix(tone, (206, 164, 96), 0.55 * step(66, 71, d))
    # its end takes on the colours of the rays, so that no edge shows where the fin begins
    tone = mix(tone, (206, 166, 102), step(72.5, 76.0, d))
    tone = mix(tone, FIN_PAINTERS["caudal"](d, h)[0], step(75.8, 77.8, d))
    # the lateral line, then the spot with its dark court, its pale ring
    tone = stroke(tone, (96, 72, 44), d, h, LATERAL, 0.16, 0.62 * step(76.0, 73.5, d))
    away = np.hypot(d - SPOT[0], h - SPOT[1])
    tone = mix(tone, (120, 96, 52), 0.75 * step(7.4, 4.8, away))
    tone = mix(tone, RING, step(4.55, 4.2, away))
    tone = mix(tone, ramp(away, [0, 1.6, 3.4], [(74, 70, 78), (46, 41, 46), BLACK]), step(3.7, 3.35, away))
    # a shadow behind the gill cover, and the fold of skin over the shoulder
    edge, _ = polyline_distance(d, h, OPERCLE)
    rim = np.interp(-h, -OPERCLE[:, 1], OPERCLE[:, 0])
    behind = (d > rim) & (h < 14)
    tone = mix(tone, DARK, 0.50 * behind * step(1.7, 0.2, edge))
    head = ((d <= rim) & (h <= 12.0)) | (d < 19.0 + 0.2 * (h - 12))
    tone = mix(tone, (186, 142, 78), 0.8 * step(22.5, 19.0, d) * step(10, 13, h))
    tone = np.where(head[..., None], paint_head(x, h, d, t, edge), tone)
    # form: the edge of the back dark, the keel of the belly softly shaded; the skin is finely granular
    tone = tone * (1 - (0.16 * step(0.10, 0.0, t) + 0.12 * step(0.90, 1.0, t)) * step(77.5, 75.0, d))[..., None]
    return tone * (0.965 + 0.07 * noise(d * 1.4, h * 1.4, 31))[..., None]


def paint_head(x, h, d, t, edge):
    """Bones under thin skin: pale ridges, hollows between them, and the long drooping mouth."""
    tone = ramp(t, [0.0, 0.14, 0.4, 0.75, 1.0], [(158, 120, 68), (186, 146, 82), (208, 172, 108), (216, 188, 132), (224, 208, 168)])
    lines = d * 0.35 + h       # the marbling runs on over the cheek, down towards the hinge
    mottled = 0.6 * noise(d * 0.22, lines * 0.42, 12) + 0.4 * noise(d * 0.5, h * 0.45, 17)
    tone = mix(tone, BROWN, 0.60 * step(0.50, 0.28, mottled) * step(15, 11, h))
    tone = mix(tone, PALE, 0.75 * step(0.52, 0.72, mottled) * step(14, 9, h))
    # the golden cheek under the eye
    tone = mix(tone, (222, 162, 66), 0.60 * np.clip(blob(d, h, (12.6, -1.6), 3.0, 4.2), 0, 1))
    tone = mix(tone, BROWN, 0.40 * blob(d, h, (13.0, 2.4), 3.6, 1.3))
    # the gill cover between its two ridges
    tone = mix(tone, (150, 116, 66), 0.45 * blob(d, h, (19.2, 1.0), 1.6, 5.0))
    tone = stroke(tone, (104, 78, 48), d, h, PREOPERCLE[3:] + (1.15, -0.2), 0.40, 0.60)
    tone = mix(tone, BONE, 0.80 * step(1.0, 0.5, polyline_distance(d, h, PREOPERCLE)[0]) * step(8.5, 4.5, h))
    tone = stroke(tone, (128, 96, 58), d, h, PREOPERCLE[3:] - (1.2, 0.1), 0.22, 0.50)
    tone = mix(tone, BONE, 0.65 * step(1.2, 0.5, edge) * step(10, 6, h))
    tone = mix(tone, (90, 68, 44), 0.70 * step(0.42, 0.12, edge) * step(11, 8, h))
    # socket of the eye, nostril in front of it, the dark stroke from eye to nape
    tone = mix(tone, (124, 92, 54), 0.70 * step(3.9, 2.9, np.hypot(d - EYE["d"], h - EYE["h"])))
    tone = mix(tone, (70, 52, 38), 0.80 * step(0.75, 0.40, np.hypot(d - 9.2, (h - 5.6) * 1.2)))
    # upper jaw: a pale strap of bone, set off from the cheek by a fold
    before = d < np.interp(-h, [-6, -4.6, -1.4, 4.0, 9.6, 13.6, 15.6], [5.6, 4.9, 6.3, 8.6, 10.4, 10.9, 9.8])
    before &= h > -15.6
    tone = np.where(before[..., None], mix(tone, (226, 206, 164), 0.62), tone)
    tone = stroke(tone, (112, 84, 54), d, h, MAXILLA, 0.26, 0.70)
    tone = stroke(tone, (170, 136, 92), d, h, [(2.9, 2.4), (4.2, -0.4), (6.7, -5.4), (8.7, -10.6)], 0.20, 0.55)
    # lower jaw, paler still; between them the cleft of the mouth, whose corner hangs down
    cleft = np.interp(-h, [-0.2, 2.2, 7.0, 11.6, 15.0, 18.6], [0.3, 2.6, 5.2, 7.6, 9.2, 11.0])
    lower = d < cleft
    tone = np.where(lower[..., None], ramp(-h, [0, 6, 14, 18], [(228, 208, 168), (220, 196, 148), (206, 176, 122), (178, 144, 92)]), tone)
    tone = stroke(tone, (62, 44, 36), d, h, MOUTH_LINE, 0.36, 0.95)
    return stroke(tone, (96, 70, 46), d, h, [(9.2, -15.0), (10.4, -16.2)], 0.30, 0.75)


def paint_front(attrs):
    x, h, share = (attrs[..., i] for i in range(3))
    tone = ramp(share, [0, 0.08, 0.5, 1], [(238, 220, 184), (226, 204, 158), (212, 184, 132), (178, 144, 92)])
    return mix(tone, (132, 100, 62), 0.55 * step(0.45, 0.15, np.abs(x)) * step(0.10, 0.2, share))


def paint_eye(attrs):
    """Yellow, with the blue sheen of the pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    tone = ramp(b / EYE["radius"], [-0.9, 0.9], [(238, 202, 104), (214, 172, 78)])
    tone = mix(tone, (255, 236, 150), step(0.66, 0.52, radius))
    tone = mix(tone, (22, 24, 42), step(0.49, 0.43, radius))
    tone = mix(tone, (48, 132, 214), 0.85 * step(0.36, 0.12, np.hypot(a - 0.15, b + 0.1) / EYE["radius"]))
    tone = mix(tone, (146, 110, 62), step(0.74, 0.90, radius))
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.68)) < 0.25)[..., None], (244, 248, 252), tone)


def paint_spiny(d, h):
    shown = np.zeros(d.shape, bool)
    colour = np.zeros((*d.shape, 3))
    # from the last to the first, so that every flap lies over the root of the next
    for i, flap in reversed(list(enumerate(webs()))):
        here = inside(d, h, flap)
        distance, where = polyline_distance(d, h, spine(i, np.linspace(0, WEB[i], 9)))
        tone = ramp(where, [0, 0.35, 0.8, 1.0], [(168, 132, 76), (192, 160, 102), (216, 190, 136), (236, 220, 174)])
        tone = mix(tone, BROWN, 0.55 * step(0.55, 0.30, noise(d * 0.45, h * 0.45, 14)))
        tone = mix(tone, (108, 84, 52), 0.55 * step(1.6, 3.0, distance) * step(0.9, 0.3, where))
        tone = mix(tone, IVORY, 0.85 * step(0.75, 0.40, distance))
        colour, shown = np.where(here[..., None], tone, colour), shown | here
    return colour, shown


def soft_painter(rays, edge_cut, root, web, ray, dark_rays=False):
    """A clear fin: its skin a little darker than its rays, which stand free at the margin."""
    def paint(p, q):
        fan = FinMap(p, q, rays)
        beside = np.minimum(fan.across, 1 - fan.across) * fan.gap
        tone = ramp(fan.along, [0, 0.35, 1.0], [root, web, mix(np.array(web, float), (255, 250, 230), 0.12)])
        tone = mix(tone, ray, (0.85 * step(0.10, 0.45, fan.along) if dark_rays else 0.70) * step(0.42, 0.18, beside))
        limit = 1.0 - edge_cut * np.clip(1.4 * np.minimum(fan.across, 1 - fan.across), 0, 1)
        shown = fan.inside & (fan.along <= limit + 0.02)
        return tone, shown
    return paint


FIN_PAINTERS = {
    "spiny": paint_spiny,
    "soft": soft_painter(SOFT_DORSAL, 0.26, (182, 146, 86), (156, 142, 104), (220, 204, 154)),
    "anal": soft_painter(SOFT_ANAL, 0.26, (190, 160, 106), (156, 142, 104), (220, 204, 154)),
    "spurs": soft_painter(SPURS, 0.55, (166, 134, 84), (122, 102, 66), (218, 200, 152)),
    "caudal": soft_painter(CAUDAL, 0.12, (206, 166, 102), (196, 178, 130), (118, 94, 60), True),
    "pelvic": soft_painter(PELVIC, 0.14, (168, 132, 78), (112, 92, 58), (182, 150, 96)),
    "pectoral": soft_painter(PECTORAL, 0.20, (232, 200, 132), (206, 178, 118), (112, 88, 56), True),
}


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("front", paint_front), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain, wide, high in (("mouth", (84, 48, 44), PATCH, PATCH), ("spike", BONE, PATCH, PATCH)):
        x, y = LAYOUT[name]
        colour[y:y + high, x:x + wide], alpha[y:y + high, x:x + wide] = plain, True
    x, y = LAYOUT["membrane"]
    ys, xs = np.mgrid[0:29, 0:28]
    colour[y:y + 29, x:x + 28] = mix(ramp(xs / 27, [0, 0.06, 0.16, 0.5, 1], [(80, 56, 44), (92, 66, 50), (222, 202, 164), (214, 182, 146), (150, 104, 88)]), (184, 150, 116), 0.4 * ((xs // 3) % 2))
    alpha[y:y + 29, x:x + 28] = True
    x, y = LAYOUT["thread"]
    xs = np.arange(73)
    tone = ramp(xs / 72, [0, 0.12, 0.3, 1], [(206, 184, 134), (226, 208, 160), IVORY, (255, 250, 230)])
    for row in range(8):
        colour[y + row, x:x + 73], alpha[y + row, x:x + 73] = tone * (0.80 if row > 4 else 1.0), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # Bucklers: a plate, and on its hind end a thorn that points backwards.
    x, y = LAYOUT["buckler"]
    ys, xs = np.mgrid[0:12, 0:92]
    period = 7
    share = ((xs - 1) % period) / period
    high = np.interp(share, [0, 0.15, 0.62, 0.86, 1.0], [3.2, 4.0, 6.0, 10.5, 3.0])
    rows = 11.5 - ys
    colour[y:y + 12, x:x + 92] = mix(ramp(rows, [2, 9], [(196, 158, 94), (238, 216, 162)]), (134, 104, 64), 0.5 * (share < 0.14))
    alpha[y:y + 12, x:x + 92] = rows < high
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def ripple(clip, cycles, degrees):
    """A wave that runs back along both soft fins. Each half swings about the line of its base: two small turns, about
    Y and about Z, add up to one about that slanting line."""
    for rays, bones, lag in ((SOFT_DORSAL, ("dorsal_fin_2", "dorsal_fin_3"), 0), (SOFT_ANAL, ("anal_fin", "anal_fin_2"), 30)):
        (d0, h0), (d1, h1) = rays[0][0], rays[-1][0]
        dh, dz = unit([h1 - h0, d1 - d0])
        for bone, late in zip(bones, (0, 110)):
            clip.rotate(bone, lambda phase, l=lag + late, v=dh, w=dz: (0, -v * degrees * animkit.sine(phase, cycles, l), w * degrees * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}

    # Hovering: the body hangs quite still, only the soft fins ripple and the threads sway slowly.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.35, 0), ("rear", 0.5, 50), ("tail", 1.3, 100), ("caudal_fin", 2.4, 150)])
    ripple(idle, 4, 11)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 15 * animkit.sine(phase, 5, l)), s * 8 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.4: (2.0 * animkit.sine(phase, 1, l), 0, s * 2.0 * animkit.sine(phase, 1, l + 70)))
    idle.rotate("dorsal_fin_1", lambda phase: (1.2 * animkit.sine(phase, 1, 40), 0, 1.6 * animkit.sine(phase, 1, 0)))
    idle.rotate("dorsal_threads", lambda phase: (1.8 * animkit.sine(phase, 1, 110), 1.2 * animkit.sine(phase, 1, 90), 3.4 * animkit.sine(phase, 1, 75)))
    idle.rotate("jaw", lambda phase: (1.6 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Stalking: the body stiff, the tail almost still. Two waves a second along the soft fins push it on.
    swim = animkit.Clip(2.0, 48)
    animkit.yaw_wave(swim, [("body", -0.3, 0), ("rear", 0.7, 40), ("tail", 2.2, 95), ("caudal_fin", 3.8, 150)], cycles=2)
    ripple(swim, 4, 16)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-2 + 12 * animkit.sine(phase, 4, l)), s * 7 * animkit.sine(phase, 4, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag * 0.4: (8 + 1.5 * animkit.sine(phase, 1, l), 0, s * (-2 + 1.0 * animkit.sine(phase, 1, l + 60))))
    swim.rotate("dorsal_fin_1", lambda phase: (-11 + 0.8 * animkit.sine(phase, 1, 40), 0, 1.0 * animkit.sine(phase, 1, 0)))
    swim.rotate("dorsal_threads", lambda phase: (-0.5 + 1.4 * animkit.sine(phase, 1, 110), 1.0 * animkit.sine(phase, 1, 90), 2.4 * animkit.sine(phase, 1, 75)))
    clips["swim"] = swim

    # Fleeing: now the tail beats, six times a second; the spines lie back and the threads trail.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -2.4, 0), ("rear", 6.0, 45), ("tail", 15.0, 100), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (34, 0, sign * -8))
    dart.hold("dorsal_fin_1", "rotation", (-33, 0, 0))
    dart.rotate("dorsal_threads", lambda phase: (-1, -1.5 * animkit.sine(phase, 1, 60), 0))
    for bone in ("dorsal_fin_2", "dorsal_fin_3", "anal_fin", "anal_fin_2"):
        dart.rotate(bone, lambda phase: (0, -3.0 * animkit.sine(phase, 1, 45), 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests
    # on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -(SNOUT - 4) * UNIT + 0.24 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -11), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("upper_jaw", lambda phase: (1 + 3 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-20, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (24, 0, sign * 10))
    clips["flop"] = flop

    # The strike: both jaws swing forward and make a tube.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (46, 0, 0))
    gape.hold("upper_jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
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
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, snout at {SNOUT:.1f} % of the length")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1.2, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
