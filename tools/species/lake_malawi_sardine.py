"""Lake Malawi sardine or usipa (Engraulicypris sardella): model, texture and animations.

    python tools/species/lake_malawi_sardine.py            writes the three asset files
    python tools/species/lake_malawi_sardine.py --layout   writes a texture that shows the layout instead

No sardine but a small, very slender carp relative. An adult of 10 cm total length at real size: 16 units to
the block, so 1.6 units from the snout to the tips of the tail. Everything below is written in percent of that
length and scaled at the very end: `d` is the distance behind the snout, `h` the height above the middle of
the tail stalk. Outline, eye, gill cover, the bases of all fins and the course of the silver band are measured
from a photograph of a fresh fish seen from the side: 13.5 % deep, the head 18 % and the eye 4.6 % long, the
pelvic fins at 40 %, the dorsal fin from 53 %, the anal fin from 55.5 %.

No picture shows the fish from above or with spread fins. The width of 7.6 % is that of a moderately compressed
body; the free edges of the fins are those usual in small open water cyprinids, the length of the pectoral fin
follows a second photograph.

It lives in huge shoals, so it gets few faces: twelve round the body, the edge of the gill cover, the eye and
the outline of the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "lake_malawi_sardine"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.6
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.8           # texels per percent, so a texel is a third of a millimetre of fish
EYE_DENSITY = 5.5
SNOUT = 20.8            # height of h = 0, which puts the belly at y = 0.2
MIDDLE = SNOUT - 1.2    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.35, 0.0, 0.85),
    (0.8, 1.75, -0.7, 1.30),
    (4.8, 2.8, -3.3, 2.35),
    (7.4, 3.3, -4.5, 2.80),
    (12.8, 4.0, -6.1, 3.35),
    (18.0, 4.5, -7.0, 3.60),
    (25.0, 4.9, -7.8, 3.80),
    (33.0, 5.25, -8.3, 3.80),
    (42.0, 5.45, -8.0, 3.72),
    (50.0, 5.5, -7.2, 3.50),
    (56.0, 5.2, -6.2, 2.95),
    (61.0, 4.8, -5.2, 2.70),
    (67.0, 4.3, -4.3, 2.05),
    (71.0, 4.0, -3.8, 1.70),
    (77.0, 3.4, -3.3, 1.20),
    (82.0, 3.1, -3.2, 0.72),
    (85.6, 2.7, -2.8, 0.0),
])
MOUTH_CORNER = 4.8
UPPER_JAW = 0.45                  # the lower jaw reaches this far beyond the upper one
JOINTS = (50.0, 71.0, 82.0)       # body | rear | tail | caudal fin; dorsal and anal fin both stand on the rear
AXIS = SNOUT + 0.0                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies below the middle, so that the silver flank leans back and catches light.
BODY_SHAPE = [(0.44, 0.030), (0.76, 0.130), (0.90, 0.330), (1.00, 0.740), (0.64, 0.930)]
REAR_SHAPE = [(0.44, 0.035), (0.75, 0.140), (0.90, 0.340), (1.00, 0.720), (0.58, 0.920)]
TAIL_SHAPE = [(0.48, 0.045), (0.78, 0.170), (0.92, 0.390), (1.00, 0.710), (0.66, 0.900)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.22, 0.30, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


SLOPE = 0.50


def mouth(d):
    """Height of the line where the jaws meet: it reaches almost to the eye and rises to the tip of the lower jaw."""
    return SNOUT + 0.65 - np.asarray(d) * SLOPE


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge
    of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.66 * w, b + 0.22 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.9):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above, and
    down along the steep line of the mouth, or the jaws would overlap."""
    ring = np.array(ring, float)
    back = np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    ring[:, 2] += back
    ring[:, 1] -= back * SLOPE
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.48, 0.030), (0.85, 0.13), (1.0, 0.0), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    gill_at = np.array([15.4, 15.8, 16.7, 18.0, 18.0, 15.8, 12.6])
    gill = section(gill_at, [(0.42, 0.036), (0.75, 0.150), (0.9, 0.4), (1.0, 0.75), (0.66, 0.930)])
    # The side of the head stays flat between the points 2 and 4, so that the eye can sit on it.
    for ring in (corner, gill):
        ring[3] = (ring[2] + ring[4]) / 2
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # The ring through the eye bends forehead and throat only.
    eye = section([10.1, 10.1, 10.1, 10.1, 10.1, 9.4, 8.6], [(0.46, 0.035), (0.84, 0.13), (1.0, 0.4), (1.0, 0.70), (0.70, 0.90)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (10.1 - MOUTH_CORNER) / (gill[k, 2] - corner[k, 2])
    end = section(85.6, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (0.6, 0.2, -0.4, -0.9, -0.9, -0.2, 0.6)
    return [
        snout(UPPER_JAW, [(0.46, 0.10), (0.84, 0.40), (0.95, 0.70)]),
        corner,
        eye,
        gill,
        shoulder,
        section([33, 33, 33, 33, 33, 32, 30], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 6, 8, 9
EYE = dict(d=7.4, h=-0.45, radius=2.35)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 68), "dorsal": (62, 68), "anal": (62, 98), "eye": (134, 68), "jaw": (166, 68), "mouth": (186, 68),
          "gills": (194, 68), "pectoral": (134, 102), "pelvic": (190, 102)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


DORSAL_BASE, ANAL_BASE = (53.5, 61.0), (55.5, 68.0)


def dorsal_rays():
    """Short, set far back above the anal fin, with a straight, sloping rear edge."""
    tips = spread([(59.0, 11.0), (60.2, 11.6), (61.6, 10.7), (63.0, 9.0), (64.6, 7.0), (65.4, 5.9)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    """Long and low, highest in front, its edge slightly hollow."""
    tips = spread([(59.6, -11.0), (60.9, -11.5), (62.6, -10.0), (65.2, -8.0), (68.2, -6.5), (71.6, -5.2)], 15)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 15), tips)]


def caudal_rays():
    """Deeply forked into two slender, pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.88, 1.0], [89.0, 90.4, 94.6, 98.0, 100.0, 98.8]) - 0.3 * max(-t, 0)
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.88, 1.0], [0, 1.1, 3.3, 5.6, 8.1, 8.9]) * (0.97 if t < 0 else 1.0) * np.sign(t)
        rays.append(((82.6 + 0.9 * (1 - s), AXIS + 2.9 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(13.2, 1.7), (13.3, 0.6), (11.4, -0.9), (8.4, -2.0), (5.2, -2.5)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 5), tips)]


def pelvic_rays():
    tips = [(6.6, 1.5), (7.0, 0.7), (6.5, -0.5), (5.2, -1.5), (3.5, -2.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.9, -0.9, 5), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.3)
    return {
        "dorsal": Fin(dorsal_rays(), [0, 3, 8], pad=0.4, embed=1.6),
        "anal": Fin(anal_rays(), [0, 2, 7, 14], pad=0.4, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.4, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 2, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.15, SNOUT - 4.4, z(18.6)])
PECTORAL_ALONG = unit([0.34, -0.20, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.60, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.7, SNOUT - 7.55, z(40.0)])
PELVIC_ALONG = unit([0.26, -0.50, 0.83])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.83, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(37))))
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
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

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
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = {FIRST_REAR: [0, 2, 3, 4, 6], FIRST_TAIL: [0, 2, 4, 6], FIRST_CAUDAL: [0, 3, 6]}[index]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()          # short and slim on the thin tail stalk, or it would come out at the side
        inner = (ring - centre) * (0.70 if wide > 1 else 0.45, 0.86, 1) + centre - (0, 0, min(2.3, 0.5 + 0.85 * wide))
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (6, 0), flat[k], flat[k + 1], flat[k + 1] - (6, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.0), jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.2, float(z(2.6))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, -0.3), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1] + 0.5, front[2][2])), *(front * (side, 1, 1))]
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return to_size(model), parts


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (GILL_RING, 2), (GILL_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], float(z(EYE["d"]))])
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

    # The foot goes deep enough to meet the head where it turns away to forehead and throat.
    foot, dome = circle(EYE_RIM, -0.30), circle(0.80, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    # It shows a little less of the texture than it covers, so that the bright iris still counts at a few pixels.
    corners = np.array([45, 135, 225, 315])
    return [(place, uv) for (place, _, _), (_, uv, _) in zip(circle(1.24, 0.45, corners), circle(1.10, 0, corners))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so silver is painted almost white and the
# blue band far lighter and purer than it shall look.

# From the middle of the back (0) to the middle of the belly (1): the scales, and the net of their edges.
SKIN = ([0.00, 0.10, 0.19, 0.235, 0.27, 0.33, 0.42, 0.55, 0.75, 0.88, 1.00],
        [(94, 110, 116), (104, 121, 126), (128, 144, 142), (196, 206, 186), (240, 248, 248), (252, 255, 255), (244, 250, 255), (226, 237, 247), (238, 243, 248), (250, 250, 248), (255, 255, 252)])
# On the head by the corners of the rings instead of by girth: the dusky crown ends right above the eye.
HEAD = ([0.0, 1.0, 1.7, 2.1, 2.6, 4.0, 6.0],
        [(96, 108, 110), (110, 122, 122), (142, 153, 150), (206, 214, 208), (240, 247, 248), (250, 252, 255), (255, 254, 250)])
MUSCLE = 2.3            # the muscles shine through as blocks this long, parted by fine pale lines


def texels():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    xs, ys = texels()
    speck = cell_random(xs, ys, 5)

    # The seam between back and silver is not ruled: it steps up and down by a texel.
    edge = 0.035 * (cell_random(xs // 2, 0 * xs, 40) - 0.5) * step(0.05, 0.15, t) * step(0.45, 0.35, t)
    # Towards the tail the bright band widens until it covers the whole stalk.
    wide = step(52, 74, d)
    colour = ramp(np.clip(t + edge, 0, 1), *SKIN)
    colour = mix(colour, (250, 254, 255), 0.75 * wide * step(0.27, 0.33, t))
    back = step(0.25, 0.20, t + edge)
    colour = mix(colour, (126, 142, 112), 0.40 * back * step(0.3, 0.75, noise(d * 0.15, t * 5, 9)))
    colour = mix(colour, (78, 92, 98), 0.26 * back * (speck > 0.72))
    # Where the band begins it glints in gold and green, with a cool blue below.
    seam = np.exp(-((t + edge - 0.235) / 0.022) ** 2) * step(17, 22, d)
    colour = mix(colour, (236, 232, 180), 0.45 * seam * (cell_random(xs // 2, 0 * xs, 41) > 0.4))
    colour = mix(colour, (198, 222, 255), 0.42 * step(0.36, 0.42, t) * step(0.60, 0.48, t) * np.interp(noise(d * 0.12 + 3, t * 4, 19), [0.3, 0.7], [0.15, 1]))
    colour = mix(colour, (255, 232, 232), 0.35 * step(0.50, 0.60, t) * step(0.90, 0.78, t) * step(0.45, 0.75, noise(d * 0.12 + 9, t * 4, 29)))
    # Muscle blocks: pale lines that bend forward on the middle of the flank and run back towards the belly.
    bend = 7.0 * np.abs(t - 0.40) ** 1.15
    place = (d - 19 - bend) / MUSCLE
    part = place - np.floor(place)
    flank = step(0.34, 0.42, t) * step(0.93, 0.80, t) * step(19, 23, d) * step(84, 78, d)
    colour = mix(colour, (255, 255, 255), 0.75 * flank * (part * MUSCLE * DENSITY < 1.1))
    colour = mix(colour, (200, 217, 232), 0.34 * flank * step(0.30, 0.95, part))
    # The silver sac round the belly, seen through the skin.
    colour = mix(colour, (255, 255, 255), 0.45 * step(0.74, 0.84, t) * step(48, 40, d))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.14, 0.32, 0.60, 0.80, 0.93, 1.0], [0.92, 0.98, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 + 0.03 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # The silver of the stalk ends in a ragged, rounded edge on the clear root of the tail fin.
    flesh = ramp(t, [0.0, 0.25, 0.4, 1.0], [(120, 128, 120), (150, 156, 142), (224, 226, 206), (232, 232, 214)])
    colour = mix(colour, flesh, 0.75 * step(83.0, 84.6, d + 1.2 * (speck - 0.5) + 0.25 * np.abs(h)))
    # The end of the stalk turns towards the light behind; without this it would stand out as a pale patch.
    colour *= (1 - 0.09 * step(FIRST_CAUDAL - 0.04, FIRST_CAUDAL + 0.04, ring) * step(0.12, 0.2, t))[..., None]
    # A dark line where the fins stand on the body, and the shadow behind the gill cover.
    colour *= (1 - 0.16 * (t < 0.022) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]) - 0.07 * (t > 0.985) * (d > ANAL_BASE[0]) * (d < ANAL_BASE[1]))[..., None]
    colour *= (1 - 0.26 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.7))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a dusky crown, cheek and gill cover like polished silver."""
    fleck = noise(d * 0.7, t * 13, 2)
    head = ramp(k + 0.22 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.05 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.95, 0.86, t)
    # The nape shines reddish through the skin.
    head = mix(head, (158, 128, 108), 0.34 * step(1.9, 1.2, k) * step(9.5, 11.5, d) * step(17, 14.5, d))
    # Gill cover behind the edge of the preopercle, which swings forward below.
    heights, lengths = [-6.0, -5.0, -3.6, -1.6, 0.6, 2.4], [9.6, 11.2, 12.3, 12.8, 13.0, 12.6]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 2.6)
    head *= (1 - ~behind * sides * (h < 1.6) * (d > 8) * 0.12 * step(1.3, 0.1, crease))[..., None]
    sheen = np.round(step(0.35, 0.75, noise(d * 0.45, h * 0.5, 4)) * 3) / 3
    head = mix(head, (186, 212, 232), 0.50 * step(2.4, 0.9, h) * sheen * sides * (d > 9))
    head = mix(head, (186, 226, 190), 0.45 * step(1.3, 0.3, np.hypot(d - 11.0, h + 0.2)))      # a green glint behind the eye
    head = mix(head, (130, 140, 150), 0.45 * sides * step(-5.6, -4.6, h) * (crease < 0.21) * step(2.4, 1.4, h))
    seam, _ = polyline_distance(d, h, [(12.6, -3.6), (14.8, -4.3), (16.8, -3.6)])
    head = mix(head, (166, 176, 186), 0.38 * (seam < 0.21) * sides)
    head = mix(head, (116, 126, 136), 0.45 * (np.abs(ring - GILL_RING + 0.08) < 0.026) * (k > 1.9) * (k < 5.6))
    # fine dark specks on the crown
    xs, ys = texels()
    head = mix(head, (78, 86, 86), 0.34 * (cell_random(xs, ys, 17) > 0.80) * step(1.7, 1.2, k) * (d > 3))

    # A dusky tip of the snout above the oblique mouth, thin lips, a nostril in front of the eye.
    above_mouth = h + SNOUT - mouth(d)
    head = mix(head, (112, 118, 118), 0.75 * step(4.0, 1.6, d) * step(0.0, 0.8, above_mouth))
    lip = ring <= CORNER_RING + 0.10
    above = (WIDEST - k) * np.interp(ring, [0, CORNER_RING], [0.7, 4.0])
    head = mix(head, (178, 184, 182), 0.80 * lip * (above < 0.95) * (k < 4.1))
    head = mix(head, (62, 66, 68), 0.80 * lip * (above < 0.42) * (k < 4.1))
    return mix(head, (52, 56, 56), 0.75 * (np.hypot((d - 3.6) / 0.40, (h - 1.75) / 0.34) < 1))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(196, 202, 200), (226, 232, 232), (244, 247, 246), (254, 253, 248)])
    colour = mix(colour, (124, 130, 130), 0.75 * step(3.0, 0.6, d))    # the dusky tip
    return mix(colour, (74, 78, 80), 0.70 * (k < 0.16))


def paint_eye(attrs):
    """Large and white: a black pupil in a broad ring of silver, a dusky edge above, with one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.25, 0.65, 0.95], [(255, 255, 252), (255, 255, 252), (255, 254, 246), (240, 243, 238), (176, 184, 180)])
    colour = mix(colour, (206, 208, 202), 0.40 * step(0.74, 0.94, radius))
    colour = np.where((radius < 0.54)[..., None], (224, 224, 214), colour)
    colour = np.where((radius < 0.45)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (126, 132, 134), colour)
    rim = ramp(b, [-1.2, -0.4, 0.4, 0.9], [(240, 246, 250), (222, 230, 232), (166, 174, 170), (96, 104, 100)])
    colour = np.where((radius > 0.99)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.20)) < 0.11)[..., None], (250, 252, 252), colour)


THIN = 0.60 / DENSITY   # half the thickness of a drawn ray


# Clear fins cannot be drawn see-through. An upright sheet gets little light, so they are painted pale.
def paint_fin(m, root, sheet, edge, ray, strength=0.34, seed=7):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [root, sheet, sheet, edge])
    colour *= (1 + 0.06 * (noise(m.position * 24, m.along * 5, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.62) & m.inside
    colour = mix(colour, ray, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.6 / DENSITY, m.gap))
    colour = mix(colour, tuple(0.92 * c for c in ray), 0.50 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 0.5)))     # the firm ray in front
    shape = m.inside & ((m.along <= 1 - 0.025 * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.01))
    return colour, shape


def paint_caudal(m):
    """Clear with a dusky veil that thickens towards the edge, a breath of yellow at its root."""
    colour, shape = paint_fin(m, (246, 246, 220), (242, 245, 230), (206, 212, 208), (186, 192, 182), 0.30, seed=13)
    return colour, shape & (m.along < 0.975)


PAINTERS = {
    "dorsal": lambda m: paint_fin(m, (206, 210, 184), (232, 236, 224), (222, 228, 222), (164, 170, 156), seed=7),
    "anal": lambda m: paint_fin(m, (248, 250, 246), (240, 245, 244), (226, 233, 234), (184, 194, 196), seed=11),
    "caudal": paint_caudal,
    # these face upwards and get more light than the flank
    "pectoral": lambda m: paint_fin(m, (190, 192, 178), (180, 184, 176), (168, 173, 168), (136, 142, 138), 0.36, seed=14),
    "pelvic": lambda m: paint_fin(m, (190, 193, 184), (178, 183, 178), (166, 172, 168), (140, 146, 142), 0.36, seed=12),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (176, 158, 150)), ("gills", (128, 134, 136))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering below the surface, never quite still: the tail keeps working while the pectoral fins scull in turn.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 50), ("tail", 4.2, 100), ("caudal_fin", 6.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 14 * animkit.sine(phase, 5, l)), s * 8 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.7 lengths a second: a little over two quick beats a second.
    swim = animkit.Clip(0.48, 12)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.2, 50), ("tail", 11.0, 105), ("caudal_fin", 14.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 9, sign * 6))
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.010, 0))
    dart.hold("anal_fin", "position", (0, 0.014, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (3.9 - MIDDLE) * UNIT + 0.090 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    xs, ys = texels()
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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
