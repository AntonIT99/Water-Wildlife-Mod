"""Silver cyprinid of Lake Victoria (Rastrineobola argentea; dagaa, omena, mukene): model, texture and animations.

    python tools/species/silver_cyprinid.py            writes the three asset files
    python tools/species/silver_cyprinid.py --layout   writes a texture that shows the layout instead

An adult of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the tips
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the snout, `h` the height above the middle of the tail stalk. Outline, eye, gill cover, tail
fin and the bases of dorsal and anal fin are measured from the one photograph of a fresh fish: 17 % deep, the
head 17 % and the eye 5.3 % long, dorsal and anal fin both from 53 %, the tail stalk a long 8 % deep.

No picture shows the fish from above or with spread fins. Its width of 8 % follows from its being called
strongly compressed; paired fins and the free edges of dorsal and anal fin are those usual in small open water
cyprinids. The low course of the lateral line is described, not seen on the photograph.

It lives in huge shoals, so it gets few faces: twelve round the body, the edge of the gill cover, the eye and
the outline of the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "silver_cyprinid"
WIDTH, HEIGHT = 256, 128
LENGTH = 0.96
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.8           # texels per percent, so a texel is a fifth of a millimetre of fish
EYE_DENSITY = 5.0
SNOUT = 14.8            # height of h = 0, which puts the belly at y = 0.05: higher, it would leave its box
MIDDLE = SNOUT - 0.8    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.3, -0.2, 1.15),
    (0.7, 2.8, -1.2, 1.55),
    (3.6, 4.3, -3.2, 2.60),
    (7.5, 5.3, -4.7, 3.25),
    (12.8, 6.5, -6.8, 3.70),
    (18.0, 6.9, -8.1, 3.95),
    (25.0, 7.1, -9.0, 4.10),
    (33.0, 7.5, -9.5, 4.10),
    (39.0, 7.5, -9.6, 3.95),
    (45.0, 7.1, -9.6, 3.70),
    (49.0, 6.8, -9.5, 3.45),
    (53.0, 6.5, -9.1, 3.15),
    (58.0, 5.8, -7.8, 2.70),
    (64.0, 4.7, -6.1, 2.10),
    (71.0, 4.1, -4.3, 1.60),
    (78.0, 3.9, -4.0, 1.15),
    (82.0, 4.1, -3.9, 0.66),
    (86.3, 3.8, -3.5, 0.0),
])
MOUTH_CORNER = 3.6
UPPER_JAW = 0.7                   # the lower jaw reaches this far beyond the upper one
JOINTS = (49.0, 71.0, 82.0)       # body | rear | tail | caudal fin; dorsal and anal fin both stand on the rear
AXIS = SNOUT + 0.1                # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies very low, so that the silver flank leans back and catches light.
BODY_SHAPE = [(0.40, 0.028), (0.69, 0.115), (0.87, 0.370), (1.00, 0.775), (0.62, 0.940)]
REAR_SHAPE = [(0.42, 0.035), (0.71, 0.140), (0.90, 0.380), (1.00, 0.730), (0.54, 0.920)]
TAIL_SHAPE = [(0.48, 0.045), (0.76, 0.170), (0.93, 0.410), (1.00, 0.720), (0.66, 0.900)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.32, 0.45, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


SLOPE = 0.75


def mouth(d):
    """Height of the line where the jaws meet: short, and rising steeply to the tip of the lower jaw."""
    return SNOUT + 1.2 - np.asarray(d) * SLOPE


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
    gill_at = np.array([14.4, 14.8, 15.6, 17.0, 17.0, 14.6, 11.4])
    gill = section(gill_at, [(0.42, 0.036), (0.75, 0.150), (0.9, 0.4), (1.0, 0.74), (0.66, 0.925)])
    # The side of the head stays flat between the points 2 and 4, so that the eye can sit on it.
    for ring in (corner, gill):
        ring[3] = (ring[2] + ring[4]) / 2
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    # The ring through the eye bends forehead and throat only.
    eye = section([8.2, 8.2, 8.2, 8.2, 8.2, 7.6, 6.9], [(0.46, 0.035), (0.84, 0.13), (1.0, 0.4), (1.0, 0.70), (0.70, 0.90)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (gill[k] - corner[k]) * (8.2 - MOUTH_CORNER) / (gill[k, 2] - corner[k, 2])
    end = section(86.3, TAIL_SHAPE)     # the flesh of the tail stalk ends in a thin edge on the fin
    end[:, 2] += (0.6, 0.2, -0.4, -0.9, -0.9, -0.2, 0.6)
    return [
        snout(UPPER_JAW, [(0.46, 0.10), (0.84, 0.40), (0.95, 0.70)]),
        corner,
        eye,
        gill,
        shoulder,
        section([30, 30, 30, 30, 30, 29, 27], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 2, 3, 6, 8, 9
EYE = dict(d=5.4, h=1.1, radius=2.65)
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


DORSAL_BASE, ANAL_BASE = (53.0, 61.0), (52.8, 69.8)


def dorsal_rays():
    """Short, set far back above the anal fin, with a straight, sloping rear edge."""
    tips = spread([(58.6, 13.4), (59.8, 14.0), (61.2, 13.0), (62.8, 10.8), (64.4, 8.6), (65.4, 7.2)], 9)
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*DORSAL_BASE, 9), tips)]


def anal_rays():
    """Long and low, highest in front, its edge slightly hollow."""
    tips = spread([(57.6, -13.7), (59.0, -14.2), (60.8, -12.9), (63.4, -10.7), (66.6, -8.8), (70.2, -7.1), (73.6, -5.9)], 15)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*ANAL_BASE, 15), tips)]


def caudal_rays():
    """Deeply forked into two slender, pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.15, 0.4, 0.65, 0.88, 1.0], [89.4, 90.5, 94.4, 97.6, 100.0, 99.2]) - 0.3 * max(-t, 0)
        high = np.interp(s, [0, 0.15, 0.4, 0.65, 0.88, 1.0], [0, 1.2, 3.8, 6.2, 8.6, 9.2]) * (0.97 if t < 0 else 1.0) * np.sign(t)
        rays.append(((82.6 + 0.9 * (1 - s), AXIS + 3.5 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(12.8, 1.7), (12.9, 0.6), (11.2, -1.0), (8.4, -2.3), (5.2, -2.8)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.0, -1.0, 5), tips)]


def pelvic_rays():
    tips = [(8.2, 1.9), (8.8, 0.9), (8.2, -0.6), (6.6, -1.8), (4.4, -2.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.0, -1.0, 5), tips)]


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
PECTORAL_ORIGIN = np.array([3.5, SNOUT - 4.7, z(17.4)])
PECTORAL_ALONG = unit([0.34, -0.20, 0.92])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.60, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.7, SNOUT - 8.7, z(37.0)])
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
PLATE = ([0.00, 0.10, 0.18, 0.24, 0.29, 0.36, 0.55, 0.72, 0.86, 1.00],
         [(148, 148, 108), (160, 160, 120), (202, 202, 160), (232, 232, 198), (244, 248, 238), (244, 250, 254), (250, 252, 255), (255, 252, 242), (255, 253, 244), (255, 255, 252)])
NET = ([0.00, 0.10, 0.18, 0.24, 0.29, 0.36, 0.55, 0.72, 0.86, 1.00],
       [(112, 110, 74), (118, 118, 80), (154, 154, 112), (184, 186, 150), (200, 208, 200), (198, 212, 228), (212, 220, 232), (232, 226, 210), (242, 238, 224), (250, 250, 246)])
# On the head by the corners of the rings instead of by girth: the pale olive crown ends right above the eye.
HEAD = ([0.0, 1.0, 1.7, 2.1, 2.6, 4.0, 6.0],
        [(140, 136, 88), (152, 148, 98), (180, 174, 122), (214, 212, 172), (242, 246, 240), (252, 253, 255), (255, 254, 250)])
BLUE = (204, 224, 255)
BAND = ([18.0, 30.0, 45.0, 60.0, 72.0, 86.0], [1.8, 1.6, 1.0, 0.4, 0.2, 0.1])       # middle of the flank, where the silver has its blue sheen
# It falls steeply behind the gill cover, follows the belly and stays below the middle of the tail stalk.
LATERAL_LINE = [(17.4, 1.6), (20.5, -1.6), (25.0, -4.2), (32.0, -5.8), (42.0, -6.2), (52.0, -5.6), (62.0, -4.0), (72.0, -2.4), (82.0, -1.9)]
FIRST_SCALE = 16.0      # where the columns of scales are counted from
SCALE = 4               # length of a scale in texels: whole ones keep the net regular
ROW = ([18, 36, 57, 72, 82], [1.50, 1.60, 1.40, 1.20, 1.10])        # distance of the rows of scales


def texels():
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return xs, ys


def rows(d, ring, t):
    """Number of the scale row at a place, 0 in the middle of the blue band and negative above it."""
    at_line, girth = [], []
    for points in rings():
        share, line = Loft.share(points), SNOUT + np.interp(points[:, 2] + 50, *BAND)
        at_line.append(np.interp(0.0, line - points[:, 1], share))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes out
    from under its neighbours to that edge, `v` its distance from the middle of the row, and its numbers."""
    place = (xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)) / SCALE
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([(i + shift + reach - place) * SCALE, np.abs(v), j, i, i + shift])
        best = found if best is None else np.where(found[4] < best[4], found, best)
    rim, v, j, i, _ = best
    return rim, np.clip(1 - rim / SCALE, 0, 1), v, j, i


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = d + 50, h - SNOUT
    xs, _ = texels()
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = cell_random(i, j + 40, 5)

    tone = np.clip(t + 0.020 * (chance - 0.5) * (t > 0.05), 0, 1)
    colour, dark = ramp(tone, *PLATE), ramp(tone, *NET)
    back = step(0.31, 0.25, tone)
    # The back shines through greenish, with a pale gold seam where the silver begins.
    colour = mix(colour, (168, 182, 132), 0.40 * back * step(0.35, 0.75, noise(d * 0.16, t * 5, 9)))
    colour = mix(colour, (250, 240, 176), 0.42 * np.exp(-((t - 0.25) / 0.028) ** 2) * (0.35 + 0.65 * chance))
    # Mother-of-pearl in large soft patches: blue above, cream and a breath of pink towards the belly.
    colour = mix(colour, (200, 222, 255), 0.55 * step(0.30, 0.38, t) * step(0.70, 0.52, t) * np.interp(noise(d * 0.11 + 3, t * 4, 19), [0.3, 0.7], [0.25, 1]))
    colour = mix(colour, (255, 240, 200), 0.50 * step(0.56, 0.66, t) * step(0.96, 0.84, t) * step(56, 46, d) * np.interp(noise(d * 0.10, t * 4, 23), [0.3, 0.7], [0.2, 1]))
    colour = mix(colour, (255, 224, 224), 0.40 * step(0.50, 0.60, t) * step(0.86, 0.74, t) * step(0.55, 0.8, noise(d * 0.13 + 9, t * 4, 29)))
    # The blue sheen along the middle draws together to a soft band on the tail stalk.
    off = (h - np.interp(d, *BAND)) / np.interp(d, [24, 50, 72, 84], [2.6, 2.2, 1.7, 1.5])
    band = step(1.35, 0.55, np.abs(off + 0.45 * (chance - 0.5))) * np.interp(d, [18, 30, 46, 58, 86], [0.15, 0.30, 0.50, 0.70, 0.70])
    colour, dark = mix(colour, BLUE, band), mix(dark, (150, 176, 226), band)
    # Each scale is a bright plate with a fine, darker edge.
    colour *= (1 + 0.07 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 255, 255), 0.60 * step(0.30, 0.55, u) * step(0.45, 0.20, v) * step(0.32, 0.42, t) * (1 - 0.55 * band))
    colour = mix(colour, dark, np.interp(t, [0.05, 0.25, 0.4, 0.7, 0.95], [0.30, 0.34, 0.32, 0.26, 0.10]) * step(15.5, 19, d) * (rim <= 1.0))
    line, _ = polyline_distance(d, h, LATERAL_LINE)
    colour = mix(colour, (176, 186, 198), 0.55 * (line < 0.22))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.14, 0.32, 0.60, 0.80, 0.93, 1.0], [0.90, 0.97, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 + 0.03 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # The root of the tail fin is yellowish and without silver.
    flesh = ramp(t, [0.0, 0.25, 0.4, 1.0], [(176, 164, 88), (196, 182, 98), (255, 238, 132), (255, 240, 142)])
    colour = mix(colour, flesh, 0.80 * step(80.2, 83.8, d + 4.0 * (chance - 0.5)))
    # The end of the stalk turns towards the light behind; without this it would stand out as a pale patch.
    colour *= (1 - 0.08 * step(FIRST_CAUDAL - 0.04, FIRST_CAUDAL + 0.04, ring) * step(0.12, 0.2, t))[..., None]
    # A dark line where the fins stand on the body, and the shadow behind the gill cover.
    colour *= (1 - 0.16 * (t < 0.022) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]) - 0.07 * (t > 0.985) * (d > ANAL_BASE[0]) * (d < ANAL_BASE[1]))[..., None]
    colour *= (1 - 0.28 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.7))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: an olive crown, cheek and gill cover like polished silver."""
    fleck = noise(d * 0.7, t * 13, 2)
    head = ramp(k + 0.22 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.05 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.95, 0.86, t)
    # Gill cover behind the edge of the preopercle, which swings forward below.
    heights, lengths = [-6.4, -5.2, -3.6, -1.6, 1.0, 3.2], [7.6, 9.2, 10.2, 10.8, 11.2, 11.2]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.4)
    head *= (1 - ~behind * sides * (h < 2.2) * (d > 5) * 0.12 * step(1.3, 0.1, crease))[..., None]
    sheen = np.round(step(0.35, 0.75, noise(d * 0.45, h * 0.5, 4)) * 3) / 3
    head = mix(head, (184, 206, 246), 0.50 * step(3.0, 1.4, h) * sheen * sides * (d > 7))
    head = mix(head, (250, 226, 130), 0.50 * np.exp(-((h - 3.9) / 0.9) ** 2) * step(9.0, 11.0, d))   # golden flecks above the gill cover
    head = mix(head, (136, 146, 156), 0.42 * sides * step(-5.6, -4.8, h) * (crease < 0.21) * step(3.0, 1.8, h))
    seam, _ = polyline_distance(d, h, [(10.0, -4.0), (12.8, -4.7), (15.4, -3.8)])
    head = mix(head, (166, 174, 184), 0.40 * (seam < 0.21) * sides)
    head = mix(head, (124, 132, 140), 0.42 * (np.abs(ring - GILL_RING + 0.10) < 0.026) * (k > 2.1) * (k < 5.6))
    # fine dark specks on the crown
    xs, ys = texels()
    head = mix(head, (104, 98, 62), 0.36 * (cell_random(xs, ys, 17) > 0.82) * step(1.7, 1.2, k) * (d > 4))

    # A clear, yellowish snout above the steep mouth, thin lips, a nostril in front of the eye.
    above_mouth = h + SNOUT - mouth(d) + 0.8 * step(3.0, 1.2, d)
    head = mix(head, (176, 164, 104), 0.80 * step(4.4, 2.4, d) * step(0.2, 1.2, above_mouth))
    lip = ring <= CORNER_RING + 0.06
    above = (WIDEST - k) * np.interp(ring, [0, CORNER_RING], [0.8, 5.4])
    head = mix(head, (206, 194, 136), 0.80 * lip * (above < 0.95) * (k < 4.1))
    head = mix(head, (78, 74, 54), 0.80 * lip * (above < 0.42) * (k < 4.1))
    return mix(head, (62, 58, 38), 0.75 * (np.hypot((d - 2.3) / 0.40, (h - 3.0) / 0.34) < 1))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(222, 210, 150), (240, 230, 184), (248, 244, 222), (254, 253, 246)])
    colour = mix(colour, (176, 162, 100), 0.70 * step(2.2, 0.4, d))    # the dusky tip
    return mix(colour, (92, 88, 66), 0.70 * (k < 0.16))


def paint_eye(attrs):
    """Large and white: a black pupil in a broad ring of silver, a dusky edge above, with one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.25, 0.65, 0.95], [(255, 255, 252), (255, 255, 252), (255, 254, 246), (244, 240, 218), (196, 188, 146)])
    colour = mix(colour, (206, 208, 202), 0.40 * step(0.74, 0.94, radius))
    colour = np.where((radius < 0.54)[..., None], (224, 224, 214), colour)
    colour = np.where((radius < 0.45)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (136, 134, 118), colour)
    rim = ramp(b, [-1.2, -0.4, 0.4, 0.9], [(240, 246, 250), (222, 230, 232), (178, 180, 150), (118, 112, 70)])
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
    """Yellow, deepest around the fork and along both margins."""
    colour, shape = paint_fin(m, (255, 243, 160), (255, 244, 136), (252, 230, 104), (222, 194, 82), 0.40, seed=13)
    deep = np.maximum(step(0.24, 0.05, np.abs(m.position - 0.5)) * step(0.35, 0.9, m.along), 0.7 * step(0.80, 0.97, np.abs(m.position * 2 - 1)))
    return mix(colour, (240, 208, 66), 0.60 * deep), shape & (m.along < 0.975)


PAINTERS = {
    "dorsal": lambda m: paint_fin(m, (236, 232, 200), (248, 247, 226), (236, 233, 208), (190, 184, 150), seed=7),
    "anal": lambda m: paint_fin(m, (252, 251, 240), (252, 249, 226), (236, 231, 202), (200, 192, 150), seed=11),
    "caudal": paint_caudal,
    # these face upwards and get more light than the flank
    "pectoral": lambda m: paint_fin(m, (196, 188, 154), (182, 179, 154), (168, 165, 140), (140, 134, 102), 0.36, seed=14),
    "pelvic": lambda m: paint_fin(m, (192, 189, 168), (178, 177, 158), (166, 164, 144), (142, 137, 110), 0.36, seed=12),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (176, 158, 140)), ("gills", (128, 134, 136))):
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
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.8 lengths a second: a little over two quick beats a second.
    swim = animkit.Clip(0.45, 12)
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
    dart.hold("dorsal_fin_2", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.006, 0))
    dart.hold("anal_fin", "position", (0, 0.010, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (4.2 - MIDDLE) * UNIT + 0.055 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
