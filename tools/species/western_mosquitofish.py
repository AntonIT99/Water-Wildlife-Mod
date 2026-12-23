"""Western mosquitofish (Gambusia affinis): model, both textures and animations.

    python tools/species/western_mosquitofish.py            writes the four asset files
    python tools/species/western_mosquitofish.py --layout   writes textures that show the layout instead

A fish of 4 cm total length at real size: 16 units to the block, so 0.64 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. The outline is measured from two living
females exactly from the side, the fullness of the belly from two pregnant ones, the male from drawings.

A plain fish, yellowish grey-brown under a net of dark scale edges, with a dark wedge below the eye and rows
of dots on the dorsal and the tail fin. The female is deep in the belly and has a black spot above the vent.
The male has another belly (`belly_male`), pelvic fins that sit on it, and in place of the anal fin a long
thin rod. The belly hangs on a bone of its own, which nothing moves, so that both sexes share the head.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "western_mosquitofish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 160
LENGTH = 0.64
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 21.4            # height of the lower lip, which puts the tip of the anal fin at y = 0
MIDDLE = SNOUT - 2.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.4, -0.1, 1.80),
    (0.8, 1.7, -1.0, 2.70),
    (2.8, 2.6, -3.0, 3.90),
    (5.0, 3.5, -4.5, 4.80),
    (8.4, 4.5, -5.8, 5.60),
    (13.0, 5.6, -7.7, 6.25),
    (18.0, 6.7, -9.6, 6.55),
    (22.0, 7.4, -11.1, 6.70),
    (26.0, 7.9, -12.3, 6.75),
    (34.0, 8.4, -13.2, 6.65),
    (40.0, 8.4, -12.6, 6.20),
    (46.0, 8.1, -10.3, 5.55),
    (50.0, 7.9, -9.0, 5.05),
    (54.0, 7.4, -8.0, 4.55),
    (57.0, 6.5, -7.8, 4.20),
    (62.0, 4.9, -7.7, 3.65),
    (66.0, 4.2, -7.6, 3.20),
    (71.0, 3.6, -7.6, 2.60),
    (77.0, 3.3, -7.7, 1.75),
    (81.5, 3.3, -7.7, 0.0),
])
MOUTH_CORNER = 2.8
JOINTS = (46.0, 66.0, 77.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT - 2.2                # height of the middle of the tail
MALE_BELLY = dict(d=34.0, top=7.9, bot=-10.0, w=5.50)    # the one ring in which the male's trunk differs
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.50, 0.022), (0.82, 0.120), (0.97, 0.320), (1.00, 0.610), (0.68, 0.900)]
REAR_SHAPE = [(0.46, 0.026), (0.76, 0.125), (0.94, 0.300), (1.00, 0.590), (0.66, 0.900)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.520), (1.00, 0.520), (0.78, 0.900)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.40, 0.65, 0.65, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the very top of the snout and falls steeply."""
    return SNOUT + 1.0 - np.asarray(d) * 2.3 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


UPPER_LIP = 0.8     # the upper lip begins this far behind the lower one
CHEEK_AT = 13.4
EYE = dict(d=8.5, y=SNOUT + 0.35, radius=3.3)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.55, 0.05), (0.88, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    # The top of the head is broad and nearly level from the lips to the gill covers.
    corner = section(MOUTH_CORNER, [(0.58, 0.015), (0.92, 0.10), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [12.8, 11.6], [(0.56, 0.015), (0.90, 0.115), (0.95, 0.42), (1.0, 0.66), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.57, 0.012), (0.90, 0.11), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([17.0, 17.3, 18.2, 19.4, 19.8, 18.8, 16.6], [(0.52, 0.022), (0.84, 0.125), (0.99, 0.340), (1.03, 0.620), (0.72, 0.905)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(81.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.6, -0.6, 0.2, 0.2, -0.9, -2.0)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(26.0, BODY_SHAPE),
        section(MALE_BELLY["d"], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, SHOULDER, BELLY_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 5, 7, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (254, 2), "eye": (336, 2), "jaw": (336, 38), "mouth": (336, 62), "gills": (346, 62), "rod": (336, 74),
          "dorsal": (2, 98), "anal": (72, 98), "pelvic": (136, 98), "pectoral": (170, 98)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit
ROD_SIZE = (24, 4)  # the patch the three sides of the male's rod share: from root to tip

DORSAL_BASE = (54.0, 61.8)
ANAL_BASE = (46.8, 53.6)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def dorsal_rays():
    """A small rounded fan, which begins well behind the first ray of the anal fin."""
    return standing(DORSAL_BASE, top, [(61.4, 14.0), (64.4, 15.4), (67.4, 14.6), (69.6, 12.0), (70.4, 8.8), (69.4, 5.8)], 8)


def anal_rays():
    """The female's: a rounded blade. The male's is `add_rod`."""
    return standing(ANAL_BASE, bot, [(49.6, -18.0), (52.4, -20.7), (55.6, -21.2), (58.6, -19.6), (60.6, -16.6), (60.6, -13.0)], 7)


# The male's anal fin, the gonopodium: from the vent backwards under the body. Places (d, h) and half its breadth.
ROD = [((47.4, -9.4), 1.35), ((51.0, -11.9), 0.62), ((68.5, -14.4), 0.30)]


def caudal_rays():
    """A broad rounded fan."""
    ts = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [100.0, 99.3, 97.0, 93.4, 89.8])
    high = np.interp(np.abs(ts), [0.0, 0.35, 0.65, 0.88, 1.0], [0.0, 4.4, 8.2, 10.8, 11.4]) * np.sign(ts)
    return [((78.0, AXIS + 5.2 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(11.6, 2.8), (12.8, 1.2), (12.4, -1.4), (10.2, -3.4), (7.6, -4.2)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.5, -1.5, 6), tips)]


def pelvic_rays():
    tips = spread([(6.2, 1.6), (6.8, 0.4), (6.0, -1.0), (4.4, -1.7)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.8, -0.8, 4), tips)]


def rays():
    return {"dorsal": dorsal_rays(), "anal": anal_rays(), "caudal": caudal_rays(), "pectoral": pectoral_rays(), "pelvic": pelvic_rays()}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    shapes = rays()
    return {
        "dorsal": Fin(shapes["dorsal"], [0, 2, 5, 7], **more),
        "anal": Fin(shapes["anal"], [0, 3, 6], pad=0.2, embed=1.5),
        "caudal": Fin(shapes["caudal"], [0, 4, 7, 10, 14], pad=0.3, embed=1.6),
        "pectoral": Fin(shapes["pectoral"], [0, 5], **more),
        "pelvic": Fin(shapes["pelvic"], [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.1, SNOUT - 2.9, z(21.0)])
PECTORAL_ALONG = unit([0.42, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9, SNOUT - 12.2, z(37.0)])
PELVIC_ALONG = unit([0.20, -0.30, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))
MALE_PELVIC_ORIGIN = PELVIC_ORIGIN + (-0.2, 3.1, 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(32))))
    belly = model.bone("belly", "body", (0, MIDDLE, float(z(32))))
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
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CHEEK_RING and k in (2, 3):   # the flat side of the head: one face from point 2 to point 4
            if k == 3:
                continue
            corners = [(i, 2), (i + 1, 2), (i + 1, 4), (i, 4)]
            points, flat = [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners]
            attrs = [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners]
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < SHOULDER else belly if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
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

    # Lower jaw: a tiny wedge of its own that ends in front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.35       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.0, float(z(2.2))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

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

    model.add_far(loft, corner, {"body": (0, SHOULDER), "belly": (SHOULDER, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    close_far_snout(model, loft, corner)
    add_male(model, loft, corner, axis, parts)
    return to_size(model), parts


def add_male(model, loft, corner, axis, parts):
    """What differs on a male. Its slimmer trunk shows the same texels as the female's and joins the same rings."""
    belly = model.male["belly"] = Mesh()
    own = MALE_BELLY
    high, low = SNOUT + own["top"], SNOUT + own["bot"]
    slim = np.array([(fx * own["w"], high - fy * (high - low), z(own["d"])) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])
    stations = [(loft.rings[SHOULDER], loft.flat[SHOULDER]), (slim, loft.flat[BELLY_RING]), (loft.rings[FIRST_REAR], loft.flat[FIRST_REAR])]
    for (front, near), (back, far) in zip(stations, stations[1:]):
        for k in range(POINTS - 1):
            points, uvs = [front[k], back[k], back[k + 1], front[k + 1]], [near[k], far[k], far[k + 1], near[k + 1]]
            for side in (1, -1):
                belly.add([p * (side, 1, 1) for p in points], [uv + corner for uv in uvs], inside=axis(points), island="skin", mirrored=True)
    for side in ("right", "left"):
        mesh = model.male[f"pelvic_{side}"] = Mesh()
        parts["pelvic"].add_to(mesh, MALE_PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.2, 1, 0), mirror=side == "left", mirrored=True)
    model.male["anal_fin"] = Mesh()
    add_rod(model.male["anal_fin"])


def add_rod(mesh):
    """A thin three-sided rod in two stretches, flat below its root and pointed at the end."""
    x, y = LAYOUT["rod"]
    (root, _), (_, _), (end, _) = ROD
    circles = []
    for (d, h), half in ROD:
        circles.append(([np.array((half * a * 0.8, SNOUT + h + half * b, float(z(d)))) for a, b in ((0, 1), (0.87, -0.5), (-0.87, -0.5))],
                        x + 1 + (ROD_SIZE[0] - 2) * (d - root[0]) / (end[0] - root[0]), np.array((0, SNOUT + h, float(z(d))))))
    for (front, u0, a), (back, u1, b) in zip(circles, circles[1:]):
        for k in range(3):
            n = (k + 1) % 3
            mesh.add([front[k], back[k], back[n], front[n]], [(u0, y + 1), (u1, y + 1), (u1, y + 3), (u0, y + 3)], inside=(a + b) / 2, island="rod", mirrored=True)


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
    meshes = (*(bone.mesh for bone in model.bones.values()), *model.far.values(), *model.male.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], float(z(EYE["d"]))])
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

    foot, dome = circle(EYE_RIM, -0.35), circle(0.80, 0.50)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so everything is painted much brighter than
# it shall look, the silver close to white.

# From the back to the belly: the scales themselves, and the net of their edges.
STOPS = [0.00, 0.09, 0.18, 0.32, 0.46, 0.60, 0.74, 0.86, 1.00]
SKIN = {
    "female": ([(92, 87, 62), (106, 100, 72), (144, 135, 100), (184, 173, 130), (208, 196, 152), (222, 214, 184), (240, 238, 228), (250, 250, 246), (252, 252, 248)],
               [(56, 50, 34), (62, 55, 37), (78, 69, 46), (94, 84, 58), (116, 105, 76), (164, 153, 122), (222, 218, 204), (242, 242, 236), (248, 248, 244)]),
    "male": ([(92, 86, 60), (108, 100, 70), (146, 135, 97), (188, 174, 127), (210, 196, 150), (222, 212, 178), (236, 232, 216), (246, 244, 236), (248, 246, 238)],
             [(56, 50, 34), (62, 55, 37), (80, 70, 46), (100, 88, 60), (124, 111, 80), (166, 153, 120), (214, 208, 188), (236, 232, 220), (242, 240, 230)]),
}
SCALE, ROW = 7, 4       # length of a scale and distance of the rows of scales, in texels


def scales():
    """The scale each texel belongs to: the texels to its rear edge, the numbers of column and row, and how far
    away its middle lies along the texture and across it. Every other row is shifted by half a scale, and the
    rounded rear edges of neighbouring rows meet, which draws the net of diamonds."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        shift = 0.5 * (j % 2)
        reach = 1 - 0.5 * np.abs(row - j) ** 1.35
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([(i + shift + reach - xs / SCALE) * SCALE, i, j, (i + shift + 0.5) * SCALE - xs, j * ROW + 1 - ys])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a narrow soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    rim, i, j, dx, dy = scales()
    chance = paintkit.cell_random(i, j, 5)
    # The tail stalk has no pale belly: there the flank's colour reaches nearly round.
    deep = t * (1 - 0.30 * step(44, 58, d))
    plate, net = (ramp(deep, STOPS, colours) for colours in SKIN[form])
    plate = plate * (1 + 0.07 * (chance - 0.5))[..., None]
    # a bluish silver shine over the body cavity, scale by scale, from the gill cover to the vent
    shine = step(0.34, 0.50, t) * step(0.86, 0.70, t) * step(18, 23, d) * step(50, 38, d) * (0.7 + 0.6 * chance)
    plate = mix(plate, (206, 224, 250), 0.62 * np.clip(shine, 0, 1))
    colour = mix(plate, net, (rim <= 1.0) * 0.62)
    # single dark dots on the scales of the upper flank
    dot = (np.abs(dx) < 1) & (np.abs(dy) < 1) & (paintkit.cell_random(i, j, 23) > 0.74) & (t > 0.12) & (t < 0.46) & (d > 24)
    colour = mix(colour, (62, 52, 40), 0.60 * dot)
    # the dark line along the middle of the back, and a faint one where the sides of the tail meet
    colour = mix(colour, (50, 44, 30), 0.70 * step(0.045, 0.02, t))
    colour = mix(colour, (120, 104, 80), 0.32 * (np.abs(h + 1.6) < 0.45) * step(48, 58, d) * step(80, 76, d))
    if form == "female":
        colour = gravid_spot(colour, d, h, t)

    # Form, painted softly and alike on both sides: shade behind the gill cover, the dusky root of the tail fin.
    colour *= (1 - 0.20 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour = mix(colour, (150, 134, 94), 0.35 * step(78, 81, d))
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.13 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.15, ring))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


def gravid_spot(colour, d, h, t):
    """Black above the vent, where the dark wall of the body cavity shows, and a yellowish patch before it."""
    colour = mix(colour, (255, 226, 150), 0.50 * spot(d, h, (39.2, -8.3), (3.4, 2.5), 10, 0.45))
    ragged = 0.7 * (noise(d * 0.9, h * 0.9, 31) - 0.5)
    dark = np.maximum(spot(d, h, (44.6, -6.7), (2.4 + ragged, 3.0 + ragged), 25, 0.30), spot(d, h, (46.0, -8.4), (2.0, 1.2), -30, 0.35))
    return mix(colour, (34, 30, 38), 0.92 * dark * step(0.98, 0.86, t))


CROWN = [(86, 81, 58), (96, 90, 65), (130, 122, 94), (186, 176, 146), (224, 222, 212), (244, 246, 246), (250, 251, 250)]


def paint_head(form, d, h, k, ring, t):
    """Smooth: an olive crown, a bluish silver cheek with a dusky wedge below the eye, a gill cover like mother-of-pearl."""
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN)
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (142, 128, 88), 0.70 * step(5.0, 3.0, d))      # the dusky snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-8.0, -6.4, -4.0, -1.2, 1.6, 3.4], [10.4, 12.2, 13.2, 13.5, 13.5, 13.2]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.4) & (h > -8.6)
    head = mix(head, (212, 228, 250), 0.60 * sides * spot(d, h, (11.4, -3.8), (2.4, 2.4), 0, 0.5))
    plate = np.hypot((d - 16.6) / 2.7, (h + 2.4) / 4.6)
    pearl = ramp(h, [-6.5, -2.5, 1.5], [(214, 232, 255), (222, 246, 232), (238, 236, 200)])
    head = mix(head, pearl, (0.85 * behind * sides * step(1.2, 0.6, plate)))
    head = mix(head, (134, 120, 92), 0.55 * sides * step(0.50, 0.20, crease))
    # the wedge: broad at the eye, running down and a little backwards to the throat
    way = step(-2.4, -7.0, h)
    wedge = step(1.25, 0.75, np.abs(d - (8.6 + 1.6 * way)) / (1.5 * (1 - 0.70 * way))) * step(-7.0, -5.4, h)
    head = mix(head, (92, 82, 66), 0.62 * wedge * (h < -1.5) * sides)
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (246, 238, 218), 0.5 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 5.6))
    head = mix(head, (112, 94, 72), 0.75 * (ring > GILL_RING - 0.11) * (k > 1.8) * (k < 5.0))

    # the dark line of the back begins behind the head; a nostril, and the lips around the slanting mouth
    head = mix(head, (62, 54, 38), 0.55 * step(0.05, 0.02, t) * step(13, 17, d))
    head = mix(head, (66, 57, 40), 0.8 * (np.hypot((d - 4.3) / 0.42, (h - 1.9) / 0.34) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (168, 152, 108), 0.80 * (d < 3.0) * (above > 0) * (above < 1.0))
    return mix(head, (66, 54, 40), 0.85 * (d < 3.1) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    """The projecting lower lip is olive, the chin paler."""
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(166, 150, 104), (170, 155, 110), (200, 188, 152), (226, 220, 198)])
    return mix(colour, (66, 54, 40), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil in a silver iris with a thin golden inner ring, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(246, 246, 244), (232, 230, 220), (194, 184, 152), (120, 108, 78)])
    iris = mix(iris, (240, 216, 156), 0.55 * (radius < 0.56))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(206, 206, 200), (160, 152, 126), (92, 84, 60)])
    colour = np.where((radius < 0.92)[..., None], iris, socket)
    colour = np.where((radius < 0.46)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.60)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = dict(base=(190, 180, 138), clear=(212, 214, 190), ray=(150, 144, 112), front=(134, 126, 94))
DOT = (58, 50, 42)


def membrane(m, seed):
    colour = ramp(m.along, [0.0, 0.30, 1.0], [FIN["base"], FIN["clear"], FIN["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, FIN["ray"], 0.55 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, FIN["ray"], 0.28 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))


def dots(colour, m, rows, half):
    """Rows of dark dots across the fin, one on each ray, not all of them equally strong."""
    ray = np.rint(m.cell + m.across)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    for number, row in enumerate(rows):
        chance = paintkit.cell_random(ray, number, 37)
        place = row + 0.07 * (paintkit.cell_random(ray, number, 41) - 0.5)
        colour = mix(colour, DOT, (0.35 + 0.40 * chance) * (np.abs(m.along - place) < half) * (near < 0.36))
    return colour


def paint_dorsal(m, p, q):
    colour = dots(membrane(m, 7), m, (0.34, 0.62), 0.055)
    return mix(colour, FIN["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_anal(m, p, q):
    return mix(membrane(m, 11), FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = mix(membrane(m, 13), (164, 148, 104), 0.45 * step(0.20, 0.0, m.along))
    colour = dots(colour, m, (0.36, 0.57, 0.78), 0.028)
    return mix(colour, FIN["front"], 0.55 * step(0.90, 0.99, outer))


def paint_paired(m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(m, seed) * 0.84
    return mix(colour, FIN["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda m, p, q: paint_paired(m, 17), "pelvic": lambda m, p, q: paint_paired(m, 19)}
PLAIN = {"mouth": (112, 84, 66), "gills": (128, 104, 84)}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["rod"]
    colour[y:y + ROD_SIZE[1], x:x + ROD_SIZE[0]] = ramp(np.linspace(0, 1, ROD_SIZE[0]), [0.0, 0.25, 0.8, 1.0], [(214, 202, 162), (184, 170, 126), (150, 136, 98), (104, 92, 66)])
    alpha[y:y + ROD_SIZE[1], x:x + ROD_SIZE[0]] = True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, rays()[name])
        shown = place.inside & (place.along <= 1)
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > 1    # no texel stands out alone
        colour[mask], alpha[mask] = painter(place, p, q)[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering below the surface: the pectoral fins scull, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.5, 100)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.4, 95), ("caudal_fin", 6.0, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 19 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.008 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two lengths a second: the head stays steady, the deep tail part beats.
    swim = animkit.Clip(0.8, 40)
    animkit.yaw_wave(swim, [("body", 1.8, 0), ("rear", 5.5, 50), ("tail", 9.0, 100), ("caudal_fin", 13.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 12 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 3 * sine(phase, 2, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.28, 18)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 18.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 6, 0))
    dart.hold("dorsal_fin_2", "rotation", (-20, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.6 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.2 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    simple, full = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the far bones hold {simple} faces in place of {full}; "
          f"a male has {sum(len(mesh.faces) for mesh in fish.male.values())} of its own")
    assert 2 * simple < full, "the version seen from afar needs fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
