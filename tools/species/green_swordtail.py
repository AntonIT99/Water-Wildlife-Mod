"""Green swordtail, wild form (Xiphophorus hellerii): model, both textures and animations.

    python tools/species/green_swordtail.py            writes the four asset files
    python tools/species/green_swordtail.py --layout   writes textures that show the layout instead

A fish of 9 cm total length at real size, the male's sword not counted: 16 units to the block, so 1.44 units from
the snout to the end of the tail fin. Everything below is written in percent of that length and scaled at the very
end: `d` is the distance behind the tip of the lower lip, `h` the height above it. The outline is measured from a
living female and a living male exactly from the side, both turned so that the band along the flank lies level.

The female is deep, olive over silver, with a zigzag band of brownish red along the flank and an anal fin like a
fan. The male has a slimmer trunk (`belly_male`) with a straight red band between blue green scales, a rod in place
of the anal fin, longer pelvic fins, and the lowest rays of his tail fin run out into the sword (`sword_male`).
Tail stalk and head are common to both and lie between the two. The trunk hangs on a bone of its own, `belly`,
which nothing moves.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "green_swordtail"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 384, 192
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 27.0            # height of the lower lip, which puts the female's belly 0.2 units above the origin
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -0.2, 1.50),
    (0.8, 1.8, -0.8, 2.10),
    (2.8, 2.7, -2.2, 3.10),
    (5.0, 3.5, -3.5, 3.90),
    (9.2, 5.0, -5.4, 4.80),
    (14.5, 7.2, -7.4, 5.50),
    (20.0, 9.3, -9.2, 5.95),
    (28.0, 12.2, -12.0, 6.40),
    (34.0, 13.6, -13.0, 6.45),
    (39.0, 14.2, -12.9, 6.20),
    (45.0, 13.9, -11.0, 5.60),
    (51.0, 12.7, -8.2, 4.85),
    (60.0, 10.8, -5.6, 3.70),
    (67.0, 9.9, -5.0, 2.90),
    (75.5, 9.6, -5.0, 1.75),
    (79.5, 9.8, -5.2, 0.0),
])
MOUTH_CORNER = 2.8
JOINTS = (51.0, 67.0, 75.5)       # body | rear | tail | caudal fin
AXIS = SNOUT + 2.3                # height of the middle of the tail
MALE_BELLY = dict(d=39.0, top=12.9, bot=-9.3, w=5.45)    # the one ring in which the male's trunk differs
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.42, 0.030), (0.76, 0.140), (0.96, 0.350), (1.00, 0.650), (0.68, 0.910)]
REAR_SHAPE = [(0.44, 0.030), (0.76, 0.135), (0.95, 0.330), (1.00, 0.630), (0.68, 0.910)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.550), (1.00, 0.550), (0.80, 0.905)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.35, 0.55, 0.55, 0.40, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the very top of the snout and falls steeply."""
    return SNOUT + 1.0 - np.asarray(d) * 1.8 / MOUTH_CORNER


def band(d, male):
    """Height of the band along the flank, from the lower lip. The male's is nearly straight."""
    return np.interp(d, [15, 25, 38, 50, 60, 78], [0.9, 1.5, 1.8, 1.9, 1.9, 1.8] if male else [0.8, 1.7, 2.4, 2.4, 2.2, 1.9])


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
CHEEK_AT = 14.2
EYE = dict(d=9.2, y=SNOUT + 0.55, radius=2.75)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.55, 0.05), (0.88, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    # The top of the head is broad and level across from the lips to the gill covers.
    corner = section(MOUTH_CORNER, [(0.60, 0.010), (0.92, 0.10), (0.94, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [13.6, 12.4], [(0.54, 0.015), (0.88, 0.120), (0.95, 0.42), (1.0, 0.66), (0.70, 0.90)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.58, 0.010), (0.90, 0.11), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([17.8, 18.1, 19.0, 20.1, 20.5, 19.4, 17.2], [(0.48, 0.022), (0.81, 0.130), (0.98, 0.345), (1.03, 0.630), (0.72, 0.910)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(79.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.6, -0.5, -0.5, 0.2, 0.2, -0.8, -1.6)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(28.0, BODY_SHAPE),
        section(MALE_BELLY["d"], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, SHOULDER, BELLY_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 5, 7, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (250, 2), "eye": (342, 2), "jaw": (342, 36), "mouth": (342, 58), "gills": (352, 58), "rod": (342, 70),
          "sword": (2, 112), "dorsal": (200, 112), "anal": (302, 112), "pelvic": (200, 168), "pectoral": (302, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit
ROD_SIZE = (30, 4)  # the patch the three sides of the male's rod share: from root to tip

DORSAL_BASE = (41.0, 58.5)
ANAL_BASE = (51.4, 57.6)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def dorsal_rays(form):
    """High in front, falling to a point behind; the male's is larger and reaches further back."""
    if form == "male":
        return standing(DORSAL_BASE, top, [(45.6, 21.6), (48.6, 23.6), (52.0, 23.6), (58.0, 21.2), (63.6, 17.8), (68.0, 14.4), (66.0, 12.2)], 13)
    return standing(DORSAL_BASE, top, [(46.0, 21.2), (49.0, 22.6), (52.4, 22.0), (57.6, 19.0), (62.4, 15.4), (64.6, 13.0), (63.4, 11.6)], 13)


def anal_rays():
    """The female's: a pointed fan. The male's is `add_rod`."""
    return standing(ANAL_BASE, bot, [(58.6, -14.6), (61.4, -15.6), (64.2, -14.6), (65.8, -11.6), (65.6, -8.2)], 8)


# The male's anal fin, the gonopodium: from the vent straight backwards under the body. Places (d, h) and half its breadth.
ROD = [((44.2, -7.2), 1.30), ((50.0, -9.9), 0.90), ((62.0, -9.2), 0.32)]


def caudal_rays():
    """A broad fan with a rounded edge. The male's texture leaves out what lies below the upper edge of the sword."""
    ts = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(ts), [0.0, 0.3, 0.6, 0.85, 1.0], [100.0, 99.6, 98.2, 95.6, 92.0])
    high = np.interp(np.abs(ts), [0.0, 0.3, 0.6, 0.85, 1.0], [0.0, 4.2, 8.4, 11.4, 12.4]) * np.sign(ts)
    return [((77.0, AXIS + 7.2 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


# The sword: heights of its upper and its lower edge. It begins as the lower rays of the fin and is straight.
SWORD = Profile(("top", "bot"), [(75.0, 0.9, -5.2), (79.5, 0.2, -5.6), (88.0, -1.7, -7.0), (100.0, -4.7, -9.0), (118.0, -9.3, -11.8), (131.0, -12.6, -13.7), (137.0, -14.2, -14.6)])
SWORD_SHEET = [(75.5, 1.6, -6.0), (99.0, -3.6, -9.8), (138.0, -13.4, -15.3)]     # the quads that carry it
SWORD_ROOT = 77.0


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(12.6, 2.8), (13.8, 1.2), (13.2, -1.4), (10.8, -3.6), (8.0, -4.6)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.4, -1.4, 6), tips)]


def pelvic_rays(form):
    """The male's are drawn out into a point."""
    tips = spread([(12.6, 1.5), (13.0, 0.9), (9.4, -0.8), (6.4, -1.9)] if form == "male" else [(9.2, 1.9), (9.8, 0.7), (8.6, -1.0), (6.4, -2.0)], 5)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.9, -0.9, 5), tips)]


def rays(form):
    return {"dorsal": dorsal_rays(form), "anal": anal_rays(), "caudal": caudal_rays(), "pectoral": pectoral_rays(), "pelvic": pelvic_rays(form)}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y).
    That of the dorsal fin reaches round the fins of both sexes."""
    more = dict(pad=0.4, embed=1.5)
    return {
        "dorsal": Fin(dorsal_rays("male"), [0, 3, 8, 12], pad=0.4, embed=2.2),
        "anal": Fin(anal_rays(), [0, 3, 7], pad=0.3, embed=1.5),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 5], **more),
        "pelvic": Fin([((0.0, 0.9), (12.6, 1.9)), ((0.0, -0.9), (9.4, -2.8))], [0, 1], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.5, SNOUT - 2.6, z(21.8)])
PECTORAL_ALONG = unit([0.42, -0.14, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8, SNOUT - 12.0, z(40.5)])
PELVIC_ALONG = unit([0.20, -0.30, 0.93])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))
MALE_PELVIC_ORIGIN = PELVIC_ORIGIN + (-0.2, 3.4, -2.6)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(32))))
    belly = model.bone("belly", "body", (0, MIDDLE, float(z(32))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    model.bone("sword", "caudal_fin", (0, SNOUT - 2.6, float(z(SWORD_ROOT))))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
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
        inner = (ring - centre) * (0.80, 0.94, 1) + centre - (0, 0, 2.4)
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, SHOULDER), "belly": (SHOULDER, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.013)
    close_far_snout(model, loft, corner)
    add_male(model, loft, corner, axis, parts)
    return to_size(model), parts


def add_male(model, loft, corner, axis, parts):
    """What differs on a male. Its slimmer trunk shows the same texels as the female's and joins the same rings."""
    belly = model.male["belly"] = Mesh()
    own = MALE_BELLY
    high, low = SNOUT + own["top"], SNOUT + own["bot"]
    slim = np.array([(fx * own["w"], high - fy * (high - low), z(own["d"])) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])
    stations = [(loft.rings[SHOULDER], loft.flat[SHOULDER], SHOULDER), (slim, loft.flat[BELLY_RING], BELLY_RING), (loft.rings[FIRST_REAR], loft.flat[FIRST_REAR], FIRST_REAR)]
    for (front, near, i), (back, far, j) in zip(stations, stations[1:]):
        a, b = Loft.share(front), Loft.share(back)
        for k in range(POINTS - 1):
            points, uvs = [front[k], back[k], back[k + 1], front[k + 1]], [near[k], far[k], far[k + 1], near[k + 1]]
            attrs = [(*front[k], k, i, a[k]), (*back[k], k, j, b[k]), (*back[k + 1], k + 1, j, b[k + 1]), (*front[k + 1], k + 1, i, a[k + 1])]
            for side in (1, -1):
                belly.add([q * (side, 1, 1) for q in points], [uv + corner for uv in uvs], inside=axis(points), island="skin", attrs=list(attrs), mirrored=side < 0)
    for side in ("right", "left"):
        mesh = model.male[f"pelvic_{side}"] = Mesh()
        parts["pelvic"].add_to(mesh, MALE_PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.2, 1, 0), mirror=side == "left", mirrored=True)
    model.male["anal_fin"] = Mesh()
    add_rod(model.male["anal_fin"])
    model.male["sword"] = Mesh()
    add_sword(model.male["sword"], parts["caudal"])


def add_sword(mesh, fan):
    """The lowest rays of the male's tail fin, as a sheet of its own that joins the fan. Its texels lie on the same grid
    as those of the fan, so that the two pictures meet without a gap."""
    x, y = LAYOUT["sword"]
    left, high = fan.low[0] + np.floor((SWORD_SHEET[0][0] - fan.low[0]) * DENSITY) / DENSITY, fan.high[1] - np.floor((fan.high[1] - SNOUT - SWORD_SHEET[0][1]) * DENSITY) / DENSITY
    for (d0, t0, b0), (d1, t1, b1) in zip(SWORD_SHEET, SWORD_SHEET[1:]):
        corners = [(d0, SNOUT + t0), (d1, SNOUT + t1), (d1, SNOUT + b1), (d0, SNOUT + b0)]
        mesh.add([(0, q, float(z(p))) for p, q in corners], [(x + (p - left) * DENSITY, y + 1 + (high - q) * DENSITY) for p, q in corners],
                 outward=(-1, 0, 0), island="sword", attrs=corners)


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

# From the back to the belly.
STOPS = [0.00, 0.10, 0.20, 0.28, 0.36, 0.44, 0.56, 0.70, 0.84, 1.00]
SKIN = {
    "female": [(100, 90, 56), (114, 104, 64), (140, 130, 82), (182, 178, 104), (228, 226, 150), (238, 238, 190), (226, 242, 240), (238, 248, 255), (252, 252, 252), (255, 253, 246)],
    "male": [(100, 86, 46), (118, 102, 54), (142, 126, 68), (142, 172, 116), (122, 232, 192), (160, 244, 232), (186, 230, 255), (212, 230, 255), (246, 248, 255), (255, 253, 248)],
}
EDGE = {
    "female": [(70, 62, 36), (80, 72, 42), (98, 88, 52), (134, 124, 66), (182, 168, 92), (200, 186, 126), (190, 206, 206), (206, 220, 230), (234, 236, 236), (248, 246, 240)],
    "male": [(72, 60, 30), (82, 70, 36), (98, 88, 46), (96, 122, 76), (82, 176, 146), (112, 190, 192), (142, 182, 226), (170, 188, 232), (220, 226, 242), (242, 242, 244)],
}
RED = {"female": (156, 80, 40), "male": (186, 32, 22)}
CELL = 7        # texels from scale to scale, along the rows and from row to row


def scales():
    """For each texel its place in the cell of its scale, from the front and from above, and the numbers of
    column and row. The rows run straight along the body, and every other one is shifted by half a scale."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    j = (ys + 2) // CELL
    shifted = xs + (CELL // 2) * (j % 2)
    return shifted % CELL, (ys + 2) % CELL, shifted // CELL, j


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a narrow soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    male = form == "male"
    across, down, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    # The tail stalk has no pale belly: there the flank's colour reaches nearly round.
    deep = t * (1 - 0.22 * step(48, 62, d))
    plate, net = ramp(deep, STOPS, SKIN[form]), ramp(deep, STOPS, EDGE[form])
    colour = plate * (1 + 0.08 * (chance - 0.5))[..., None]
    # the hind edge of a scale is round: above and below its middle it lies further forward
    slope = np.abs(down - 3)
    edge = across == 6 - (slope > 1) - (slope > 2)
    colour = mix(colour, net, 0.62 * edge * step(0.97, 0.82, t) * step(20, 24, d))
    if male:
        # single scales shine turquoise above the band and pale lilac below it
        shine = (across > 1) & (across < 5) & (slope < 3) & (chance > 0.45) & (d > 22)
        colour = mix(colour, (166, 255, 226), 0.45 * shine * step(0.27, 0.33, t) * step(0.45, 0.41, t))
        colour = mix(colour, (226, 232, 255), 0.55 * shine * step(0.48, 0.52, t) * step(0.84, 0.72, t))
    else:
        shine = (across > 1) & (across < 5) & (slope < 3) & (chance > 0.40) & (d > 22)
        colour = mix(colour, (226, 250, 160), 0.50 * shine * step(0.24, 0.30, t) * step(0.42, 0.38, t))
        colour = mix(colour, (214, 252, 246), 0.45 * shine * step(0.48, 0.54, t) * step(0.80, 0.68, t))
        # warmer over the full belly, and the dusky place of the brood above the vent
        colour = mix(colour, (255, 238, 226), 0.35 * spot(d, h, (34, -6.0), (11, 5.5), 0, 0.5))
        colour = mix(colour, (146, 140, 146), 0.45 * spot(d, h, (47.5, -6.6), (3.4, 2.4), 25, 0.5))
    colour = paint_bands(colour, male, d, h, t, across)

    # the dark line along the lower edge of the tail stalk, which the male's sword goes on with
    low = step(0.86, 0.93, t) * step(54 if male else 59, 60 if male else 63, d)
    colour = mix(colour, (44, 42, 48), (0.88 if male else 0.70) * low)
    # the dark line along the middle of the back
    colour = mix(colour, (62, 54, 32), 0.60 * step(0.045, 0.02, t))

    # Form, painted softly and alike on both sides: shade behind the gill cover and at the foot of the dorsal fin.
    colour *= (1 - 0.20 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.6))[..., None]
    colour *= (1 - 0.16 * (t < 0.03) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.15, ring))[..., None]
    # the skin runs out into the rays of the tail fin
    colour = mix(colour, (232, 190, 96) if male else (190, 180, 138), 0.62 * step(76.0, 79.0, d) * (t < 0.88))
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


def paint_bands(colour, male, d, h, t, across):
    """The band along the middle of the flank with its thin light borders, and the fainter ones beside it."""
    s = h - band(d, male)
    begins, ends = step(17, 21, d), step(79.5, 78, d)
    if male:
        s = s + 0.16 * np.where(across < 3, 1, -1)        # its edges follow the scales
        colour = mix(colour, (214, 255, 244), 0.80 * begins * ends * (np.abs(s - 1.30) < 0.46))
        colour = mix(colour, (232, 238, 255), 0.70 * begins * ends * (np.abs(s + 1.30) < 0.42))
        colour = mix(colour, (170, 70, 44), 0.55 * step(28, 40, d) * ends * (np.abs(s - 4.0) < 0.38))
        return mix(colour, RED["male"], 0.94 * begins * ends * (np.abs(s) < 0.86))
    # on each scale the bands rise to its middle and fall again, which strings them into a zigzag
    zigzag = 1.5 * np.abs((d * DENSITY / CELL) % 1 - 0.5) - 0.35
    rough = 0.35 * (noise(d * 1.1, h * 1.1, 29) - 0.5)
    colour = mix(colour, (246, 246, 196), 0.60 * begins * ends * (np.abs(s - 1.9) < 0.5))
    colour = mix(colour, (206, 132, 44), 0.55 * step(24, 30, d) * ends * step(0.95, 0.45, np.abs(s + zigzag - 4.1 + rough)))
    colour = mix(colour, (170, 124, 92), 0.42 * step(42, 50, d) * step(74, 66, d) * step(0.75, 0.25, np.abs(s + zigzag + 3.2)))
    return mix(colour, RED["female"], 0.84 * begins * ends * step(1.05, 0.60, np.abs(s + zigzag + rough)))


CROWN = {"female": [(96, 86, 56), (106, 96, 62), (138, 128, 88), (196, 188, 146), (234, 240, 236), (250, 253, 255), (255, 255, 252)],
         "male": [(86, 72, 42), (98, 82, 46), (132, 114, 66), (186, 176, 122), (214, 230, 246), (236, 240, 255), (252, 252, 255)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth: a brown crown and snout, a silver blue cheek, a gill cover with a golden patch above."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.52, 0.74, 1.0], CROWN[form])
    head = head * (1 + 0.06 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (112, 90, 62) if male else (132, 112, 88), 0.75 * step(7.0, 3.6, d) * step(-4.2, -2.4, h - 0.2 * (d - 4)))      # the dusky snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-7.6, -6.2, -4.0, -1.2, 1.8, 3.8], [10.8, 12.8, 14.0, 14.4, 14.4, 14.0]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 4.2) & (h > -8.4)
    head = mix(head, (196, 214, 255), 0.65 * sides * spot(d, h, (11.4, -3.6), (3.0, 1.7), -20, 0.5))
    plate = np.hypot((d - 17.4) / 2.8, (h + 2.2) / 4.8)
    pearl = ramp(h, [-6.5, -2.5, 1.0], [(232, 236, 255), (216, 244, 252), (232, 248, 206)])
    head = mix(head, pearl, 0.85 * behind * sides * step(1.2, 0.6, plate))
    head = mix(head, (250, 232, 116), 0.80 * sides * spot(d, h, (16.2, 2.6), (2.6, 1.2), 0, 0.4))
    head = mix(head, (124, 114, 122), 0.42 * sides * step(0.50, 0.20, crease))
    # the band begins as a short dark streak on the gill cover
    head = mix(head, (142, 62, 36), (0.60 if male else 0.40) * step(0.75, 0.45, np.abs(h - 1.0)) * step(16.4, 17.6, d))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (250, 244, 232), 0.5 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 5.6))
    head = mix(head, (116, 94, 86), 0.55 * (ring > GILL_RING - 0.11) * (k > 1.8) * (k < 5.0))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (54, 42, 28), 0.8 * (np.hypot((d - 4.9) / 0.42, (h - 2.5) / 0.36) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (92, 72, 50) if male else (128, 108, 82), 0.80 * (d < 3.0) * (above > 0) * (above < 1.0))
    return mix(head, (46, 34, 26), 0.85 * (d < 3.1) * (np.abs(above) < 0.24))


def paint_jaw(form, attrs):
    """The projecting lower lip is dark, the chin paler."""
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(92, 72, 50), (104, 84, 60), (146, 128, 104), (196, 186, 172)] if form == "male" else
                  [(130, 110, 84), (142, 122, 96), (188, 174, 152), (226, 218, 208)])
    return mix(colour, (46, 34, 26), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(form, attrs):
    """Round pupil with a thin golden ring, in a dusky iris that is silver below."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, -0.2, 0.45, 0.85], [(244, 244, 252), (214, 208, 200), (172, 158, 130), (112, 98, 68)])
    iris = mix(iris, (255, 232, 158), 0.90 * (radius < 0.62))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(206, 212, 236), (146, 132, 112), (84, 72, 46)])
    colour = np.where((radius < 0.90)[..., None], iris, socket)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.55)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone between water and flesh.
FIN = {"female": dict(base=(198, 188, 144), clear=(232, 230, 202), ray=(168, 160, 124), front=(126, 116, 84)),
       "male": dict(base=(222, 196, 112), clear=(248, 230, 150), ray=(204, 172, 84), front=(150, 124, 62))}
BLACK = (30, 28, 34)


def membrane(form, m, seed):
    fin = FIN[form]
    colour = ramp(m.along, [0.0, 0.30, 1.0], [fin["base"], fin["clear"], fin["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, fin["ray"], 0.55 * (near < 0.24) * (m.gap > 0.85) * (m.along > 0.05))
    # twigs of the split rays, between the others towards the edge
    twig = np.abs(m.across - 0.5) * m.gap
    return mix(colour, fin["ray"], 0.28 * (twig < 0.22) * (m.gap > 1.3) * (m.along > 0.55))


def paint_dorsal(form, m, p, q):
    """Rows of spots between the rays: red ones on the male's yellow fin, faint dusky ones on the female's."""
    male = form == "male"
    colour = membrane(form, m, 7)
    middle = np.abs(m.across - 0.5) * m.gap
    for number, row in enumerate((0.26, 0.50, 0.74)):
        place = row + 0.05 * (m.cell % 2) - 0.10 * (m.position - 0.4)
        dot = np.hypot(middle / 0.52, (m.along - place) / (0.075 if male else 0.055)) < 1
        shown = paintkit.cell_random(m.cell, number, 43) > (0.12 if male else 0.35)
        colour = mix(colour, (214, 78, 26) if male else (112, 98, 72), (0.90 if male else 0.55) * dot * shown)
    return mix(colour, FIN[form]["front"], 0.8 * (m.cell == 0) * (m.across * m.gap < 0.55))


def paint_anal(form, m, p, q):
    return mix(membrane(form, m, 11), FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(form, m, 13)
    if form == "male":      # amber in the middle, clear yellow towards the edges
        colour = mix(colour, (250, 184, 56), 0.75 * step(0.95, 0.30, m.along) * step(0.95, 0.45, outer))
        colour = mix(colour, (216, 140, 40), 0.40 * (np.minimum(m.across, 1 - m.across) * m.gap < 0.24) * step(0.9, 0.5, m.along))
        below = q - SNOUT - SWORD("top", p)
        return mix(colour, BLACK, 0.85 * (below < 0.34) * (p > 80))
    colour = mix(colour, (164, 152, 108), 0.45 * step(0.24, 0.0, m.along))
    return mix(colour, FIN[form]["front"], 0.50 * step(0.90, 0.99, outer))


def paint_sword(p, h):
    """Yellow with a black edge, broad below and thin above, and a dark ray inside its root."""
    high, low = SWORD("top", p), SWORD("bot", p)
    share = (h - low) / np.maximum(high - low, 0.1)
    colour = ramp(p, [76, 84, 100, 125, 137], [(232, 226, 140), (242, 226, 104), (252, 212, 78), (250, 214, 96), (214, 178, 84)])
    colour = mix(colour, (255, 244, 170), 0.40 * step(0.30, 0.45, share) * step(0.75, 0.6, share))
    colour = mix(colour, (120, 96, 44), 0.60 * (np.abs(share - 0.74) * (high - low) < 0.18) * step(79, 82, p) * step(104, 98, p))
    colour = mix(colour, BLACK, 0.90 * (high - h < np.interp(p, [80, 90, 137], [0.0, 0.42, 0.42])))
    colour = mix(colour, BLACK, 0.94 * (h - low < np.interp(p, [76, 84, 110, 137], [0.95, 1.20, 0.95, 0.40])))
    return mix(colour, BLACK, 0.85 * step(132.5, 134.5, p))


def paint_paired(form, m, seed):
    """They face upwards and get more light than the flank, so they are painted darker. The male's too are nearly clear."""
    colour = mix(membrane("female", m, seed), (236, 222, 160), 0.35 if form == "male" else 0.0) * 0.86
    return mix(colour, FIN["female"]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda form, m, p, q: paint_paired(form, m, 17), "pelvic": lambda form, m, p, q: paint_paired(form, m, 19)}
PLAIN = {"mouth": (112, 78, 66), "gills": (132, 100, 90)}


def every_face(model, form="female"):
    """The faces to paint: those of the female or, where a male has his own, of the male, and the sword."""
    own = model.male if form == "male" else {}
    parts = {name: own[name] if name == "belly" and own else bone.mesh for name, bone in model.bones.items()}
    return [face for mesh in (*parts.values(), model.male["sword"]) for face in mesh.faces]


def paint(form, model, parts):
    faces = every_face(model, form)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["rod"]
    colour[y:y + ROD_SIZE[1], x:x + ROD_SIZE[0]] = ramp(np.linspace(0, 1, ROD_SIZE[0]), [0.0, 0.25, 0.8, 1.0], [(236, 226, 196), (222, 206, 150), (196, 172, 110), (140, 116, 74)])
    alpha[y:y + ROD_SIZE[1], x:x + ROD_SIZE[0]] = True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, rays(form)[name])
        shown = place.inside & (place.along <= 1)
        if name == "caudal" and form == "male":
            shown &= q - SNOUT > SWORD("top", p)
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > 1    # no texel stands out alone
        colour[mask], alpha[mask] = painter(form, place, p, q)[mask], shown[mask]
    if form == "male":
        mask, attrs = paintkit.bake(faces, "sword", WIDTH, HEIGHT)
        p, h = attrs[..., 0], attrs[..., 1] - SNOUT
        colour[mask], alpha[mask] = paint_sword(p, h)[mask], ((h <= SWORD("top", p)) & (h >= SWORD("bot", p)) & (p < 137))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def lower(clip, share):
        """Folds the dorsal fin down to a share of its height. The back falls behind the fin's pivot: a fin that is
        only made lower would lift its hind end off it, so it is tilted along. It also sinks a little, as the male's back lies lower."""
        clip.hold("dorsal_fin_1", "scale", (1, share, 1)).hold("dorsal_fin_1", "position", (0, -1.7 * (1 - share) * UNIT, 0))
        return clip.hold("dorsal_fin_1", "rotation", (round(-9.0 * (1 - share), 2), 0, 0))

    # Hovering: the pectoral fins scull, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.5, 100)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.7, 45), ("tail", 3.0, 95), ("caudal_fin", 5.0, 145), ("sword", 2.0, 200)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 19 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-1 + sine(phase, 1), 1.0 * sine(phase, 2, 90), 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.4 lengths a second, two beats a second. The sword trails: it turns against the fin that carries it.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", 1.7, 0), ("rear", 4.8, 50), ("tail", 7.6, 100), ("caudal_fin", 11.0, 150), ("sword", 3.5, 235)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 13 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 3 * sine(phase, 2, l), 0, s * 3))
    lower(swim, 0.72)
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150), ("sword", 4.0, 250)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 6, 0))
    lower(dart, 0.36)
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
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18), ("sword", 10)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    lower(flop, 0.5)
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in every_face(model):
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(every_face(model), WIDTH, HEIGHT)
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
        for part in sorted({face.island for face in every_face(fish)}):
            every = np.concatenate([face.uvs for face in every_face(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
