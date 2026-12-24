"""Blotched picarel (Spicara maena): model, texture and animations.

    python tools/species/blotched_picarel.py            writes the four asset files
    python tools/species/blotched_picarel.py --layout   writes textures that show the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline, eye, lateral line, blotch and the place of every fin are
the mean of three fish seen exactly from the side, one in the hand and two swimming, which agree within two
hundredths of the length; the breadth is estimated from fish seen obliquely. Rays: D XI,12; A III,9-10.

One model carries two textures: the silver dress with the dark blotch, which females and most males wear, and
the breeding male, olive gold with bright blue lines.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "blotched_picarel"
WIDTH, HEIGHT = 512, 256
DENSITY = 166       # texels per unit: a texel is about 0.4 millimetres of fish
EYE_DENSITY = 210
LENGTH = 2.56
SNOUT = 0.489       # height of the tip of the snout
PERCENT = LENGTH / 100


def z(d):
    return d - LENGTH / 2


def place(d, y):
    """A point measured on the photographs, in hundredths of the total length behind and above the tip of the snout."""
    return d * PERCENT, SNOUT + y * PERCENT


AXIS = place(0, -0.35)[1]        # height of the middle of the tail stalk
FLESH_END = 2.235

# Outline of head and trunk without the fins: place, height of back and belly in hundredths of the length; half width in units.
OUTLINE = Profile(("top", "bot", "w"), [(place(d, 0)[0], place(0, top)[1], place(0, bot)[1], w) for d, top, bot, w in [
    (0.0, 1.2, -1.1, 0.030),
    (2.0, 2.3, -2.4, 0.055),
    (4.3, 3.5, -3.8, 0.076),
    (7.0, 5.0, -5.2, 0.095),
    (11.0, 6.9, -7.0, 0.114),
    (15.0, 8.8, -8.4, 0.129),
    (20.0, 10.8, -9.6, 0.143),
    (25.0, 12.1, -10.5, 0.152),
    (30.0, 12.6, -11.1, 0.158),
    (36.0, 12.7, -11.3, 0.160),
    (44.0, 12.1, -11.3, 0.158),
    (52.0, 10.7, -10.8, 0.149),
    (60.0, 8.6, -9.4, 0.132),
    (68.0, 5.9, -7.1, 0.106),
    (74.0, 4.2, -5.1, 0.083),
    (79.0, 3.25, -3.95, 0.064),
    (83.0, 3.2, -3.85, 0.052),
    (87.5, 3.7, -4.3, 0.029),
]])
MOUTH_CORNER = 0.105
JOINTS = (1.42, 1.93, 2.13)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.030), (0.69, 0.135), (0.83, 0.340), (1.00, 0.655), (0.93, 0.830), (0.57, 0.960)]
TAIL_SHAPE = [(0.46, 0.050), (0.73, 0.165), (0.85, 0.360), (1.00, 0.640), (0.93, 0.815), (0.62, 0.940)]
HEAD_SHAPE = [(0.46, 0.018), (0.79, 0.075), (0.90, 0.340), (1.00, 0.640), (0.92, 0.805), (0.60, 0.935)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.002, 0.008, 0.013, 0.013, 0.011, 0.007, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very tip, slanting down to its corner."""
    return SNOUT - np.asarray(d) * 0.055 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.09], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.75 * w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


GILL_SWEEP = [0.440, 0.460, 0.510, 0.580, 0.614, 0.600, 0.530, 0.42]  # the rear edge of the gill cover


def rings():
    corner = section(MOUTH_CORNER, HEAD_SHAPE)
    lip_end, low, throat = np.array(chin_points(MOUTH_CORNER))
    corner[WIDEST:] = lip_end, (lip_end + low) / 2, low, throat
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([0.345, 0.350, 0.360, 0.368, 0.368, 0.362, 0.345, 0.30], HEAD_SHAPE)
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: the side of the head stays flat for the eye.
    eye = section(EYE["d"], HEAD_SHAPE)
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (eye[k, 2] - corner[k, 2]) / (cheek[k, 2] - corner[k, 2])
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.005)], axis=1)
    end = section(FLESH_END, TAIL_SHAPE)     # the flesh of the tail stalk runs out thin over the base of the fin
    end[:, 2] += (0.016, 0.00, -0.020, -0.036, -0.036, -0.028, -0.008, 0.016)
    tip = snout(0.0, [(0.48, 0.10), (0.84, 0.36), (0.97, 0.70)])
    tip[:4, 2] += (0.0, 0.002, 0.003, 0.002)     # the lips are the foremost part of the fish
    lip = snout(0.05, [(0.46, 0.05), (0.82, 0.24), (0.96, 0.62)])
    # the edge of the upper lip runs straight, as the lower jaw and the palate do, which leaves no gap between them
    lip[WIDEST] = tip[WIDEST] + (corner[WIDEST] - tip[WIDEST]) * (lip[WIDEST, 2] - tip[WIDEST, 2]) / (corner[WIDEST, 2] - tip[WIDEST, 2])
    return [
        tip,
        lip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(0.86, BODY_SHAPE),
        section(1.13, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.68, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(2.03, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 13
EYE = dict(d=0.240, y=0.519, radius=0.083)
EYE_RIM = 1.07  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (460, 150), "jaw": (426, 150), "mouth": (426, 180), "gills": (436, 180), "cap": (426, 190), "nape": (436, 190),
          "dorsal_1": (2, 142), "dorsal_2": (188, 142), "anal": (296, 142), "pectoral": (2, 208), "pelvic": (100, 208)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_SPINES, ANAL_SPINES = 11, 3
DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 0.665, 1.82, 1.29, 1.80


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin: eleven thin spines, highest at the fourth, then twelve soft rays without a notch. The first
    # soft ray ends the front part and begins the rear part, which hinges on it at the joint of the body.
    spines = [0.128, 0.182, 0.214, 0.228, 0.230, 0.226, 0.219, 0.211, 0.203, 0.196, 0.190]
    soft = [0.188, 0.189, 0.189, 0.187, 0.184, 0.180, 0.175, 0.169, 0.163, 0.157, 0.151, 0.146]
    dorsal_1 = lean([*np.linspace(DORSAL_START, 1.36, DORSAL_SPINES), JOINTS[0]], [*spines, soft[0]], [*np.linspace(26, 47, DORSAL_SPINES), 48])
    dorsal_2 = lean(np.linspace(JOINTS[0], DORSAL_END, 12), soft, np.linspace(48, 62, 12))
    below = [0.065, 0.110, 0.142, 0.158, 0.160, 0.157, 0.152, 0.146, 0.140, 0.134, 0.129, 0.125, 0.122]
    anal = lean(np.linspace(ANAL_START, ANAL_END, 13), below, np.linspace(38, 62, 13), down=True)

    # Tail fin: a fan from the end of the tail stalk, deeply forked, with slender pointed lobes.
    spread = np.linspace(-1, 1, 19)
    reach = np.interp(np.abs(spread), [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0.225, 0.250, 0.315, 0.405, 0.490, 0.530])
    angle = np.radians(37 * spread)
    hub = LENGTH - np.max(reach * np.cos(angle))  # the longest rays end exactly at the total length
    caudal = [((2.150, AXIS + 0.082 * t), (hub + r * np.cos(a), AXIS + r * np.sin(a))) for t, r, a in zip(spread, reach, angle)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is long and pointed.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [0.13, 0.20, 0.30, 0.395, 0.440, 0.425])
        angle = np.radians(-5 + 11 * t)
        base = np.array([0.010 * t, 0.040 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.295, 0.050), (0.320, 0.026), (0.300, 0.002), (0.262, -0.020), (0.215, -0.038), (0.165, -0.050)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.024, -0.024, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 11], pad=0.010),
        "dorsal_2": Fin(dorsal_2, [0, 6, 11], pad=0.010),
        "anal": Fin(anal, [0, 2, 6, 12], pad=0.010, embed=0.035),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.010, embed=0.05),
        "pectoral": Fin(pectoral, [0, 4, 10], pad=0.010, embed=0.025),
        "pelvic": Fin(pelvic, [0, 5], pad=0.010, embed=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.142, 0.396, z(0.650)])
PECTORAL_ALONG = unit([0.27, 0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.22, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.056, 0.232, z(0.730)])
PELVIC_ALONG = unit([0.15, -0.24, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.50, 0))
    body = model.bone("body", "root", (0, 0.50, z(0.9)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(1.05)), z(1.05)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_END)) - 0.02, z(DORSAL_END)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    loft.girth[:CORNER_RING] = [loft.girth[CORNER_RING]] * CORNER_RING  # the palate is no part of the girth
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])

    def patch(name="mouth"):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step under the edge of the gill cover, in its own shadow
            mesh.add(points, patch("nape" if k < 2 else "gills"), outward=(0, 0, 1), island="nape" if k < 2 else "gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in (tip[0], tip[1], tip[2], tip[4])], [loft.flat[0][j] + corner + (1, 0) for j in (0, 1, 2, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([p * (side, 1, 1) for p in (tip[2], tip[3], tip[4])], [loft.flat[0][j] + corner + (1, 0) for j in (2, 3, 4)], outward=(side, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[4], tip[4] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[6] * flip, hinge[6]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve of fewer faces inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.065), (FIRST_TAIL, tail, 0.045), (FIRST_CAUDAL, caudal, 0.03)):
        chosen = [0, 2, 4, 5, 6, 7] if index < FIRST_CAUDAL else [0, 2, 4, 7]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.93, 0.97, 1) + centre - (0, 0, depth)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (depth * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (depth * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    stump = loft.rings[FIRST_CAUDAL] + (0, 0, 0.004)
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
            caudal.add([stump[j] * (side, 1, 1) for j in corners], patch("cap")[:len(corners)], outward=(0, 0, 1), island="cap")

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.0015, 0)) for p in np.array(chin_points(d, scale))], d)
    chin = Loft([jaw_ring(0.016), jaw_ring(0.05), jaw_ring(MOUTH_CORNER + 0.005, 1.012)], DENSITY, anchor=0)
    chin.rings[1][0] = (chin.rings[0][0] + chin.rings[2][0]) / 2  # as straight as the upper lip
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.458, z(0.06)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings[0], chin.rings[-1]
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that side of the head looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 4), (CORNER_RING, 4))])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.005) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.017) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, 0.5, z(EYE["d"])), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.15, a, 0.014)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.012)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 2, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. `male` paints
# the breeding dress.
#
# Silver is painted as light, slightly blue tones with wide soft bands of shine, never as neutral grey. The
# game lights the back fully and the flanks at about half, so the flanks are painted lighter than they appear.
# Scales lie in rows parallel to the lateral line, four texels long and high. Everything finer than a patch of shine keeps
# to them: the blotch, the yellow lines of the silver dress and the blue ones of the male, which are one row wide.
GIRTH = [0.00, 0.08, 0.17, 0.25, 0.32, 0.42, 0.55, 0.70, 0.82, 0.92, 1.00]
SILVER = [(70, 90, 98), (80, 104, 114), (104, 134, 146), (146, 176, 186), (206, 224, 230), (228, 240, 247), (230, 242, 250),
          (226, 241, 251), (230, 244, 253), (240, 249, 255), (247, 253, 255)]
OLIVE = [(70, 86, 62), (78, 98, 66), (112, 116, 66), (156, 144, 74), (206, 184, 96), (224, 202, 112), (222, 204, 126),
         (212, 200, 144), (202, 198, 160), (200, 200, 174), (204, 206, 188)]
GOLD = (240, 212, 118)
AZURE, VIOLET = (92, 160, 255), (142, 160, 255)     # the male's blue, high and low on the flank
SCALE = 4           # texels: about 64 scales along the lateral line

# Runs high on the flank, parallel to the back, and only on the tail stalk down to its middle.
LATERAL_LINE = [place(*p) for p in [(23, 4.6), (27, 6.0), (31, 6.8), (36, 7.0), (42, 6.8), (50, 5.7), (56, 4.4), (62, 2.8), (68, 1.2), (74, 0.2), (80, -0.2), (88, -0.3)]]
BLOTCH, BLOTCH_SIZE = place(40.5, 3.95), (0.091, 0.052)      # middle and half length and height of the dark blotch
YELLOW_ROWS = (3, 6, 9, 12, 15)     # rows of scales below the lateral line with a faint yellow line in the silver dress
# The male's blue rows: row below the lateral line, how much of its length is blue, strength, share of violet.
BLUE_ROWS = [(-1, 0.42, 0.95, 0.0), (0, 0.66, 1.0, 0.1), (3, 0.56, 0.80, 0.5), (6, 0.88, 1.0, 0.6), (9, 0.70, 0.90, 0.8), (12, 0.72, 0.92, 1.0), (15, 0.48, 0.75, 1.0)]
# The blue lines on the male's head: along the upper lip and below the eye, over the eye, and three that run on from behind it.
HEAD_LINES = [([place(*p) for p in points], half) for points, half in [
    ([(1.4, 0.5), (4.0, -1.0), (6.5, -2.4), (9.0, -3.1), (12.0, -2.8), (13.6, -1.6)], 0.0085),
    ([(6.0, 3.1), (7.6, 4.2), (9.6, 5.0), (11.6, 4.7), (13.0, 3.6)], 0.0085),
    ([(14.2, 4.7), (18.5, 5.2), (24.0, 5.2)], 0.0105),
    ([(13.8, 2.6), (17.0, 3.0), (20.0, 2.7)], 0.0080),
    ([(13.8, 0.6), (18.0, 1.0), (24.0, 0.6)], 0.0100),
    ([(16.8, -1.6), (20.0, -1.9), (24.0, -1.7)], 0.0080),
    ([(17.0, -4.2), (22.0, -4.4)], 0.0080)]]


def lateral(d):
    return np.interp(d, *np.transpose(LATERAL_LINE))


def rows_from(height, mask, d, y):
    """Distance of every texel below a line `height(d)`, measured round the body in units. A column of the
    unrolled skin is one length `d`, so the line crosses it in one row; counting rows from there keeps the
    line equally wide where the body turns away from the viewer."""
    away, rows = np.full(mask.shape, 9.0), np.arange(HEIGHT)
    for column in np.where(mask.any(axis=0))[0]:
        on = rows[mask[:, column]]
        ys = y[on, column]
        line = height(d[on, column].mean())
        if ys.min() <= line <= ys.max():
            away[:, column] = (rows + 0.5 - np.interp(-line, -ys, on + 0.5)) / DENSITY
    return away


def nape(colour, d, t):
    """The male's back: olive on the crown, blue on the nape, turquoise behind it, then olive gold; each fades far into the next."""
    tone = ramp(d, [0.30, 0.55, 0.80, 1.20], [(70, 96, 96), (56, 98, 168), (52, 126, 166), (70, 132, 138)])
    return mix(colour, tone, 0.80 * step(0.38, 0.14, t) * np.interp(d, [0.24, 0.52, 0.85, 1.70], [0, 1, 1, 0]))


def paint_skin(mask, attrs, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(t, GIRTH, OLIVE if male else SILVER)
    if male:
        colour = nape(colour, d, t)
    # Scales: whole texels counted from the lateral line, so that every row runs along it.
    below = np.floor(rows_from(lateral, mask, d, y) * DENSITY + 0.5)
    row = np.floor(below / SCALE)
    across = (below - row * SCALE + 0.5) / SCALE
    along = (xs + 0.5) / SCALE + 0.5 * (row % 2)
    column = np.floor(along)
    cx = along - column
    chance = cell_random(column, row, 5)
    trunk = step(GILL_RING + 1.0, GILL_RING + 1.12, ring) * step(FIRST_CAUDAL + 0.8, FIRST_CAUDAL + 0.2, ring)
    scaled = step(0.99, 0.88, t) * step(FIRST_CAUDAL + 0.7, FIRST_CAUDAL, ring)
    edge = np.maximum(cx > 0.75, 0.55 * (across > 0.75))       # the shaded rear and lower edge of each scale
    glint = (cx > 0.25) & (cx < 0.75) & (np.abs(across - 0.5) < 0.3)
    # broad patches of warm and cool shine
    tide = noise(d * 3.2, t * 5, 9)
    warm, cool = ((246, 206, 104), (176, 190, 150)) if male else ((255, 240, 200), (184, 216, 250))
    colour = mix(colour, warm, 0.34 * step(0.55, 0.85, tide) * step(0.24, 0.36, t) * step(0.92, 0.75, t))
    colour = mix(colour, cool, 0.42 * step(0.45, 0.15, tide) * step(0.24, 0.36, t) * step(0.95, 0.80, t))
    # olive gold on the tail stalk
    colour = mix(colour, (214, 184, 92) if male else (226, 216, 156), 0.36 * step(1.55, 2.0, d) * step(0.06, 0.26, t) * step(0.98, 0.75, t))
    colour *= (1 + scaled * 0.07 * (chance - 0.5))[..., None]
    if male:
        colour = mix(colour, (120, 78, 34), scaled * np.interp(t, [0.0, 0.3, 0.7, 0.95], [0.20, 0.30, 0.24, 0.12]) * edge)
        colour = mix(colour, (255, 236, 160), scaled * np.interp(t, [0.05, 0.3, 0.5, 0.9], [0.05, 0.26, 0.34, 0.16]) * glint * step(0.25, 0.9, chance))
    else:
        colour = mix(colour, (116, 142, 162), scaled * np.interp(t, [0.0, 0.3, 0.7, 0.95], [0.26, 0.21, 0.15, 0.06]) * edge)
        colour = mix(colour, (255, 255, 255), scaled * np.interp(t, [0.05, 0.22, 0.4, 0.9], [0.07, 0.24, 0.80, 0.60]) * glint * step(0.15, 0.8, chance))
        for line in YELLOW_ROWS:    # fine and faint, on the upper half of a row of scales
            colour = mix(colour, GOLD, 0.40 * trunk * step(2.1, 1.7, d) * step(0.90, 0.78, t) * (row == line) * (across < 0.6) * (0.6 + 0.4 * chance))

    # the flank darkens a little towards its lower edge, so that the turn to the shaded belly goes in small steps
    colour *= np.interp(k, [3.2, 4.0, 4.001, 5.0], [1.0, 0.94, 1.0, 0.97])[..., None]

    # The lateral line: one texel, a little heavier where each of its scales has its pore.
    colour = mix(colour, (70, 92, 108), trunk * ((0.34 + 0.22 * (cx < 0.5)) * (below == 0) + 0.20 * (below == 1) * (cx < 0.5)) * (0.7 if male else 1))

    # The mark of the species: a rounded spot, uneven by whole scales, that fades out over two texels.
    off = np.hypot((d - BLOTCH[0]) / BLOTCH_SIZE[0], (y - BLOTCH[1]) / BLOTCH_SIZE[1]) + 0.26 * (chance - 0.5) + 0.05 * edge
    dark = step(1.14, 0.80, off) * (ring > GILL_RING + 1)
    colour = mix(colour, (86, 58, 30) if male else (36, 40, 50), dark * (0.66 - 0.10 * glint if male else 0.92 - 0.10 * glint))

    if male:
        # each blue row wavers by a texel or two and is broken into pieces of whole scales, uneven in length and strength
        for index, (line, share, strength, violet) in enumerate(BLUE_ROWS):
            sway = np.rint(1.4 * np.sin(d * 7 + 2.3 * index) + 0.8 * np.sin(d * 17 + index))
            inside = below - line * SCALE - sway
            piece = noise(column * 0.17 + 13 * index, 0.5 + 0 * d, 40 + index) + 0.16 * (cell_random(column, index, 41) - 0.5)
            on = trunk * (piece < 0.14 + 0.72 * share) * strength * (0.78 + 0.22 * cell_random(column, index, 42)) * step(0.99, 0.93, t)
            blue = mix(np.broadcast_to(np.array(AZURE, float), colour.shape), VIOLET, violet)
            colour = mix(colour, blue * (1 - 0.14 * edge)[..., None], on * (inside >= 0) * (inside < 3))
            colour = mix(colour, (178, 220, 255), 0.45 * on * (inside == 1))
            colour = mix(colour, blue, 0.22 * on * ((inside == -1) | (inside == 3)))      # a shimmer beside it, which holds the row together from afar
        # on the back blue scales run together in patches
        # (the crown gets the full light, so they are painted quieter there); towards the tail they thin out
        patch = 0.55 * noise(column * 0.37 + row * 0.21, row * 0.43 - column * 0.11, 51) + 0.45 * chance - 0.22 * step(1.0, 1.9, d)
        crown = step(0.20, 0.13, t)[..., None]
        colour = mix(colour, np.array((78, 148, 244)) * (1 - crown) + np.array((58, 128, 196)) * crown, trunk * (below < -5) * step(0.50, 0.62, patch) * (0.74 - 0.24 * edge))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.10 * step(0.024, 0.006, t) * step(DORSAL_START - 0.05, DORSAL_START + 0.05, d) * (d < DORSAL_END + 0.03) - 0.10 * (t > 0.984) * (d > ANAL_START) * (d < ANAL_END + 0.03))[..., None]

    # the stalk runs out into the fin: it breaks up between the bases of the rays, each strip at its own length
    base = CAUDAL_BASE[male]
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    strip = np.floor(y * 42)
    colour = mix(colour, base, 0.9 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.75, ring + 0.3 * (noise(y * 50, d * 12, 23) - 0.5)))
    colour = mix(colour, base, 0.6 * into * (((y * 42) % 1 < 0.45) | (noise(y * 50, d * 12, 23) < into)))
    colour *= (1 - 0.34 * into * step(0.26, 0.16, t))[..., None]     # its upper side gets more light than the fin
    SKIN_CUT[:] = (into > 0.35 + 0.60 * cell_random(strip, 0, 24)) & mask

    # shadow under the edge of the gill cover, and the dark crescent in the armpit of the pectoral fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 0.8) * (k < 6.4))[..., None]
    root = np.hypot((d - PECTORAL_ORIGIN[2] - LENGTH / 2 - 0.016) / 0.040, (y - PECTORAL_ORIGIN[1] - 0.012) / 0.046)
    colour = mix(colour, (40, 46, 56), 0.88 * step(1.05, 0.80, root) * (ring > GILL_RING + 0.9))

    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys, male), colour)


CAUDAL_BASE = {False: (222, 212, 158), True: (206, 184, 104)}
PREOPERCLE = [place(*p) for p in [(15.6, 5.0), (16.4, 1.5), (16.2, -2.0), (15.0, -5.0), (12.6, -6.6), (9.5, -5.8)]]  # its edge, from the temple down and forward
HEAD_GIRTH = [0.00, 0.10, 0.19, 0.28, 0.38, 0.60, 0.82, 1.00]
HEAD_SILVER = [(72, 90, 98), (84, 104, 112), (116, 138, 146), (184, 204, 212), (218, 232, 240), (226, 240, 248), (230, 244, 252), (246, 252, 255)]
HEAD_OLIVE = [(66, 74, 48), (78, 86, 50), (108, 112, 62), (150, 146, 74), (186, 176, 92), (198, 190, 108), (208, 206, 146), (222, 226, 200)]


def paint_head(mask, y, d, k, ring, t, xs, ys, male):
    """Smooth plates: cheek, preopercle and gill cover, each with its own tone; dark skin on the crown and
    snout. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    fleck = noise(bd * 22, block(t) * 14, 2)
    head = ramp(t, HEAD_GIRTH, HEAD_OLIVE if male else HEAD_SILVER)
    near = np.interp(t, [0.10, 0.35], [0.43, 0.58])       # where the head ends at this height
    head = mix(head, ramp(t, GIRTH, OLIVE if male else SILVER), step(near - 0.18, near, d))     # no seam at the nape
    if male:
        head = nape(head, d, t)
    head = mix(head, (92, 88, 58) if male else (126, 134, 134), 0.55 * step(0.17, 0.05, d) * step(0.46, 0.25, t))   # the snout is dusky down to the lip
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    edge_line, _ = polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[:-1][::-1]], [p[0] for p in PREOPERCLE[:-1][::-1]])
    behind = (d > edge_d) & (y < place(0, 6)[1])
    # scales on the gill cover, as large as those of the body
    plate_row = np.floor(ys / 4.0)
    plate_along = xs / 4.0 + 0.5 * (plate_row % 2)
    plate_rim = step(0.40, 0.78, np.hypot(plate_along - np.floor(plate_along) - 0.27, (ys / 4.0 - plate_row - 0.5) * 0.9))
    plate = behind & (t > 0.24) & (t < 0.86)
    head *= (1 + plate * (0.02 - 0.08 * plate_rim))[..., None]
    sheen = np.round(step(0.35, 0.80, noise(bd * 11, by * 11, 4)) * 3) / 3
    head = mix(head, (206, 184, 96) if male else (160, 200, 238), 0.36 * sheen * (t > 0.28) * (t < 0.88))
    # relief: the edge of the preopercle with its crease and a bright rim in front of it
    low = y < place(0, 5)[1]
    head *= (1 - 0.12 * behind * step(0.042, 0.007, edge_line))[..., None]
    head = mix(head, (84, 80, 40) if male else (124, 146, 164), 0.45 * (edge_line < 0.0056) * low)
    head = mix(head, (214, 202, 128) if male else (252, 254, 255), 0.45 * (edge_line > 0.0056) * (edge_line < 0.016) * ~behind * low * (socket > 1.2))
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (210, 200, 130) if male else (250, 253, 255), 0.45 * step(GILL_RING - 0.30, GILL_RING - 0.18, ring) * step(2.0, 2.8, k) * (k < 6.6))
    head = mix(head, (76, 78, 60) if male else (96, 112, 126), 0.55 * (ring > GILL_RING - 0.07) * step(1.6, 2.4, k) * step(6.8, 5.6, k))
    if male:
        for points, half in HEAD_LINES:
            away = polyline_distance(d, y, points)[0]
            broken = 0.55 + 0.45 * step(0.30, 0.42, noise(d * 14, 9 * points[0][1], 61))
            head = mix(head, AZURE, 0.95 * broken * step(half + 0.003, half - 0.002, away) * step(2.0, 2.25, k))
            head = mix(head, (178, 220, 255), 0.45 * broken * (away < 0.0035) * step(2.0, 2.25, k))
        # from eye to eye across the snout; the crown gets the full light, so the blue is painted darker there
        head = mix(head, (66, 122, 200), 0.85 * (k <= 2.0) * step(0.013, 0.007, np.abs(d - HEAD_LINES[1][0][0][0])))
    # the eye sits in a shallow dusky ring
    head = mix(head, (84, 80, 60) if male else (104, 122, 132), 0.60 * (socket < 1.08))
    head *= (1 - 0.12 * (socket >= 1.08) * step(1.36, 1.08, socket))[..., None]

    # Upper jaw: a thin pale lip above the cleft of the mouth, the nostril before the eye.
    cleft = mouth(np.clip(d, 0, MOUTH_CORNER))
    lip = (d < 0.108) & (y < cleft + 0.022) & (y > cleft)
    head = mix(head, (186, 168, 132) if male else (218, 216, 208), 0.70 * lip)
    head = mix(head, (70, 62, 60), 0.75 * (d < 0.110) * (y < cleft + 0.0068) * (t > 0.2) * (t < 0.70))
    nostril = place(5.4, 2.55)
    return mix(head, (48, 54, 54), 0.75 * (np.hypot((d - nostril[0]) / 1.3, y - nostril[1]) < 0.0070))


def paint_jaw(attrs, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    tones = [(160, 146, 104), (160, 150, 98), (168, 160, 108), (184, 180, 132), (204, 206, 180)] if male else [(196, 200, 196), (204, 212, 214), (210, 226, 236), (224, 240, 250), (240, 250, 255)]
    colour = ramp(k, [0.0, 0.35, 0.6, 1.0, 2.0], tones)
    colour *= (1 + 0.05 * (noise(d * 26, k * 5, 6) - 0.5))[..., None]
    colour *= (1 - 0.18 * (d < 0.02))[..., None]  # the front of the chin faces the light
    return mix(colour, (112, 100, 96), 0.40 * (k < 0.12))


def paint_eye(attrs, male):
    """A silver ring, gold towards the pupil and copper in the breeding male, dusky above, and a large black pupil
    drawn out a little to the front, with one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = EYE["radius"]
    radius = np.hypot(a, b) / r
    tones = [(246, 226, 176), (242, 214, 156), (232, 196, 136), (186, 152, 98), (122, 108, 78)] if male else [(255, 255, 248), (250, 251, 242), (242, 242, 224), (196, 202, 190), (132, 144, 146)]
    colour = ramp(b / r, [-0.9, -0.2, 0.35, 0.75, 0.95], tones)
    colour = mix(colour, (244, 170, 92) if male else (250, 232, 172), 0.80 * step(0.72, 0.62, radius))
    pupil = np.hypot(np.where(a < 0, a * 0.88, a), b) / r
    colour = np.where((pupil < 0.50)[..., None], (10, 14, 24), colour)
    colour = np.where((radius > 0.92)[..., None], (84, 82, 66) if male else (92, 106, 114), colour)
    colour = np.where((np.maximum(np.abs(a + 0.018), np.abs(b - 0.017)) < 0.0085)[..., None], (250, 253, 255), colour)
    return colour, radius <= 1.03


def blue_spots(m, colour, spacing, strength=0.70):
    """Rows of light blue spots on the membranes of the breeding male, every second one in the next row."""
    rows = m.along * spacing
    row = np.floor(rows)
    spot = np.hypot((m.across - 0.5) * m.gap, (rows - row - 0.5) * 0.045) < 0.0125
    return mix(colour, (140, 204, 255), strength * spot * ((m.cell + row) % 2 == 0) * (m.along > 0.10) * (m.along < 0.92))


def paint_dorsal(m, spines, male):
    """Clear greyish membrane, cut in between the tips of the thin spines."""
    tones = [(208, 190, 100), (170, 156, 128), (146, 140, 162), (138, 142, 184)] if male else [(178, 188, 184), (206, 212, 200), (220, 224, 206), (206, 208, 188)]
    colour = ramp(m.along, [0.0, 0.3, 0.6, 1.0], tones)
    colour *= (1 + 0.07 * (noise(m.position * 40, m.along * 5, 7) - 0.5))[..., None]
    ray = m.ray < 0.0046
    hard = ray & (np.where(m.across > 0.5, m.cell + 1, m.cell) < spines)
    colour = np.where(hard[..., None], (176, 172, 172) if male else (246, 248, 238), mix(colour, (86, 84, 96) if male else (164, 172, 162), 0.55 * ray))
    if male:
        colour = blue_spots(m, colour, 4.0)
    dip = np.where(m.cell < spines - 1, 0.16, 0.03)
    return colour, m.inside & (m.along <= 1 - dip * np.sin(np.pi * m.across)) | ray & (m.along <= 1)


def paint_anal(m, male):
    tones = [(186, 200, 210), (150, 178, 220), (128, 156, 216)] if male else [(228, 236, 240), (216, 226, 228), (200, 210, 206)]
    colour = ramp(m.along, [0.0, 0.3, 1.0], tones)
    ray = m.ray < 0.0046
    hard = ray & (m.position < (ANAL_SPINES - 0.6) / (m.count - 1))
    colour = np.where(hard[..., None], (190, 208, 236) if male else (250, 252, 252), mix(colour, (84, 106, 156) if male else (168, 182, 184), 0.5 * ray))
    if male:
        colour = blue_spots(m, colour, 3.0)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across)) | ray


def paint_pelvic(m, male):
    """White, or bluish in the male. It catches more light than the anal fin, so it is painted darker to look the same."""
    tones = [(132, 146, 160), (96, 122, 166), (78, 100, 156)] if male else [(172, 182, 190), (166, 178, 186), (156, 168, 174)]
    colour = ramp(m.along, [0.0, 0.3, 1.0], tones)
    ray = m.ray < 0.0042
    colour = mix(colour, (70, 88, 134) if male else (136, 148, 156), 0.5 * ray)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across)) | ray


def paint_caudal(m, male):
    """Pale yellowish grey with fine rays, dusky along the rear edge; olive with blue spots in the male."""
    outer = np.abs(m.position - 0.5) * 2
    tones = [CAUDAL_BASE[True], (200, 184, 116), (184, 176, 132), (168, 162, 136)] if male else [CAUDAL_BASE[False], (232, 228, 186), (240, 238, 204), (226, 224, 190)]
    colour = ramp(m.along, [0.0, 0.20, 0.55, 1.0], tones)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    fine = (m.ray < 0.0038) | ((np.abs(m.across - 0.5) * m.gap < 0.0034) & (m.along > 0.45))
    colour = np.where(fine[..., None], colour * 0.87, colour)
    from_edge = (1 - m.along) * np.interp(outer, [0, 0.5, 1], [0.16, 0.26, 0.44])  # roughly in units
    colour = mix(colour, (92, 92, 92) if male else (160, 160, 138), 0.60 * step(0.028, 0.010, from_edge))
    colour = mix(colour, (104, 104, 96) if male else (176, 176, 152), 0.55 * (outer > 0.93))
    if male:
        colour = blue_spots(m, colour, 5.0, 0.55)
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.ray < 0.0038)


def paint_pectoral(m, male):
    """Pale and clear, with slits between the rays that let the flank show through."""
    tones = [(170, 154, 92), (186, 174, 118), (200, 190, 142), (206, 200, 164)] if male else [(206, 200, 160), (222, 220, 190), (230, 232, 212), (236, 240, 228)]
    colour = ramp(m.along, [0.0, 0.15, 0.6, 1.0], tones)
    ray = m.ray < 0.0040
    colour = mix(colour, (140, 126, 78) if male else (176, 178, 156), 0.6 * ray)
    colour = mix(colour, (118, 110, 76) if male else (136, 140, 122), 0.5 * (m.position < 0.06))
    slit = (m.along > 0.42) & (m.along < 0.92) & (m.ray > 0.0055) & (m.cell % 2 == 1)
    return colour, m.inside & (m.along <= 1 - 0.06 * (1 - np.abs(2 * m.across - 1))) & ~slit | ray


FIN_PAINTERS = {"dorsal_1": lambda m, male: paint_dorsal(m, DORSAL_SPINES, male), "dorsal_2": lambda m, male: paint_dorsal(m, 0, male), "anal": paint_anal,
                "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
PLAIN = {False: (("mouth", (96, 74, 76)), ("nape", (78, 98, 106)), ("gills", (116, 130, 144)), ("cap", (170, 166, 128))),
         True: (("mouth", (96, 70, 68)), ("nape", (58, 88, 104)), ("gills", (92, 94, 66)), ("cap", (152, 138, 78)))}


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs, male)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs, male)[mask]
    alpha |= mask
    for name, plain in PLAIN[male]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, male)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body by the given distances. Sinking both halves of the
        dorsal fin equally keeps them one fin; a picarel lays it into a groove of its back."""
        clip.hold("dorsal_fin_1", "position", (0, -back, 0))
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.4, 40)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 50), ("tail", 3.5, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 14 * animkit.sine(phase, 4, l)), s * 8 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 5 * animkit.sine(phase, 2, l + 60))))
    fold(idle, 0.030, 0.01)
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at a little over one length a second, two beats a second: light and nimble, driven by the tail, in a
    # wave that grows evenly towards it. The dorsal fin is half lowered.
    swim = animkit.Clip(0.5, 10)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.5, 55), ("tail", 10.5, 110), ("caudal_fin", 15.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 4))
    fold(swim, 0.085, 0.03)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.5, 0), ("rear", 10.0, 55), ("tail", 15.0, 110), ("caudal_fin", 20.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 10, sign * 8))
    fold(dart, 0.145, 0.07)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.50 + 0.160 + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.07, 0.03)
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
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
    for suffix, breeding in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, breeding)))
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        low, high = Loft(rings(), DENSITY).bounds()
        print("skin", high - low, "eye", EYE_SIZE)
    check_layout(fish)
