"""Big-scale sand smelt, or joel (Atherina boyeri): model, texture and animations.

    python tools/species/big_scale_sand_smelt.py            writes the three asset files
    python tools/species/big_scale_sand_smelt.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Outline, eye, fins and the silver band are measured from a living fish exactly from
the side, made a little slimmer after others; the breadth is that of fish seen from above.

It comes in shoals of dozens, so faces are few. What tells it from a sardine gets them: the huge eye, two
small dorsal fins far apart and a body nearly as broad as deep. The silver band lies on a facet of its own
that looks slightly upwards, because the game leaves an upright flank in half shade and white turns grey there.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "big_scale_sand_smelt"
WIDTH, HEIGHT = 384, 128
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent, so a texel is a quarter of a millimetre of fish
EYE_DENSITY = 4.0
SNOUT = 12.3            # height of the snout, which puts the belly at y = 0.05
MIDDLE = SNOUT - 0.4    # height about which the whole fish turns


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.7, -0.6, 1.7),
    (1.6, 3.0, -3.3, 2.7),
    (4.0, 4.4, -5.0, 3.5),
    (9.2, 5.75, -6.7, 4.55),
    (14.0, 6.4, -7.7, 5.10),
    (20.0, 6.95, -8.25, 5.55),
    (30.0, 7.25, -8.4, 5.80),
    (37.0, 7.25, -8.3, 5.75),
    (44.0, 6.95, -7.75, 5.40),
    (50.0, 6.50, -7.1, 4.90),
    (57.0, 5.75, -6.2, 4.20),
    (64.0, 4.60, -5.2, 3.35),
    (72.0, 3.25, -4.2, 2.40),
    (80.0, 2.25, -3.5, 1.60),
    (85.0, 2.05, -3.4, 1.15),
    (89.0, 2.15, -3.5, 0.0),
])
MOUTH_CORNER = 4.0
JOINTS = (57.0, 72.0, 85.0)       # body | rear | tail | caudal fin
AXIS = SNOUT - 0.7                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The third facet carries the silver band.
BODY_SHAPE = [(0.44, 0.040), (0.79, 0.200), (1.00, 0.66), (0.68, 0.910)]
TAIL_SHAPE = [(0.50, 0.060), (0.82, 0.220), (1.00, 0.65), (0.70, 0.890)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it opens at the very tip and falls steeply, as the mouth is turned up."""
    return SNOUT + 0.9 - np.asarray(d) * 3.1 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.5], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


CHEEK_AT = 19.0
# Where the back ends and the silver begins: height at each length.
BAND = [(18, 0.7), (24, 0.75), (43, 0.45), (57, 0.0), (72, -0.35), (86, -0.5)]


def band(d):
    return np.interp(d, *np.transpose(BAND))


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.03), (0.84, 0.15), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([18.5, 18.7, 20.0, 21.5, 20.0, 17.0], [(0.45, 0.038), (0.82, 0.180), (1.0, 0.66), (0.68, 0.910)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.48, 0.030), (0.86, 0.12), (1.0, 0.66), (0.70, 0.905)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (eye[k, 2] - corner[k, 2]) / (cheek[k, 2] - corner[k, 2])
    end = section(89.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (0.6, -0.4, -1.2, -1.6, -0.6, 0.6)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.5, 0.35, 0.15)     # the lips are the foremost part of the fish
    lip = snout(1.6, [(0.44, 0.06), (0.84, 0.30)])
    # the edge of the upper lip runs straight, as the lower jaw and the palate do, which leaves no gap between them
    share = (lip[WIDEST, 2] - tip[WIDEST, 2]) / (corner[WIDEST, 2] - tip[WIDEST, 2])
    lip[WIDEST] = tip[WIDEST] + (corner[WIDEST] - tip[WIDEST]) * share
    return [
        tip,
        lip,
        corner,
        eye,
        cheek,
        section(31.0, BODY_SHAPE),
        section(44.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 8, 9
EYE = dict(d=9.3, y=SNOUT - 1.2, radius=3.75)
EYE_RIM = 1.06      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (276, 2), "eye": (334, 2), "jaw": (334, 40), "mouth": (360, 40),
          "spines": (2, 80), "dorsal": (52, 80), "anal": (112, 80), "pectoral": (184, 80), "pelvic": (240, 80)}
PATCH = 6  # side of the plain patch for the inside of the mouth


def spines():
    """First dorsal fin: seven thin spines, the first ones longest, behind the base of the pelvic fins."""
    tips = [(47.6, 14.0), (49.8, 13.9), (51.6, 13.0), (53.0, 11.7), (54.0, 10.3), (54.6, 8.9), (54.8, 7.6)]
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(43.0, 51.0, 7), tips)]


def dorsal_rays():
    """Second dorsal fin: high in front, with a hollow rear edge."""
    tips = [(63.6, 10.6), (66.0, 11.2), (68.0, 10.0), (69.6, 8.6), (71.0, 7.5), (72.4, 6.6), (73.8, 5.9), (75.2, 5.3), (76.4, 4.7)]
    return [((d, float(top(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(60.0, 70.0, 9), tips)]


def anal_rays():
    """As the second dorsal fin, but longer at its base and a little deeper."""
    tips = [(62.0, -11.4), (64.6, -12.6), (66.6, -11.8), (68.2, -10.4), (69.6, -9.3), (71.0, -8.4), (72.4, -7.7), (73.8, -7.1), (75.2, -6.6), (76.6, -6.2), (77.8, -5.7)]
    return [((d, float(bot(d))), (a, SNOUT + b)) for d, (a, b) in zip(np.linspace(58.0, 71.6, 11), tips)]


def caudal_rays():
    """Forked, with two equal pointed lobes."""
    rays = []
    for t in np.linspace(-1, 1, 17):
        s = abs(t)
        far = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [92.8, 93.6, 95.6, 98.2, 100.0, 99.6])
        high = np.interp(s, [0, 0.2, 0.45, 0.7, 0.88, 1.0], [0, 1.7, 4.3, 7.0, 9.0, 9.9]) * np.sign(t)
        rays.append(((85.6, AXIS + 2.5 * t), (far, AXIS + high)))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = [(11.4, 2.0), (11.6, 0.7), (10.4, -0.7), (8.6, -1.8), (6.6, -2.4)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 5), tips)]


def pelvic_rays():
    tips = [(8.6, 1.9), (9.0, 0.5), (7.8, -0.9), (5.8, -1.9)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(0.8, -0.8, 4), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.2)
    return {
        "spines": Fin(spines(), [0, 2, 6], pad=0.4, embed=1.0),
        "dorsal": Fin(dorsal_rays(), [0, 2, 8], pad=0.4, embed=1.3),
        "anal": Fin(anal_rays(), [0, 2, 10], pad=0.4, embed=1.3),
        "caudal": Fin(caudal_rays(), [0, 4, 8, 12, 16], pad=0.4, embed=1.4),
        "pectoral": Fin(pectoral_rays(), [0, 4], **more),
        "pelvic": Fin(pelvic_rays(), [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectoral fins sit
# high, at the upper corner of the gill cover.
PECTORAL_ORIGIN = np.array([5.3, SNOUT - 0.6, z(22.6)])
PECTORAL_ALONG = unit([0.40, 0.17, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.35, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, SNOUT - 7.5, z(35.5)])
PELVIC_ALONG = unit([0.20, -0.24, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.80, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, z(34)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(43.0)), z(43.0)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(60.0)), z(60.0)))
    model.bone("anal_fin", "rear", (0, float(bot(58.0)), z(58.0)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count=4):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + min(bot(d), top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in tip[:4]], [uv + corner + (1, 0) for uv in loft.flat[0][:4]], outward=(0, 0, -1), island="skin", mirrored=True)
    body.add([tip[0], tip[3], tip[3] * flip], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve of fewer faces inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = [0, 2, 3, 4, 5] if index < FIRST_CAUDAL else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (2.2 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (2.2 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 2.0, z(2.8)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("spines", "dorsal_fin_1"), ("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.016)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    # The eye is higher than the flat of the head: its foot goes deep enough to meet the throat below.
    foot, dome = circle(EYE_RIM, -0.7), circle(0.78, 0.55)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game lights the back fully and a flank facing east or west at little more than half. So the band is
# all but white with a breath of blue, and it shines because what lies around it is darker.

BACK = ([0.0, 1.2, 3.0, 5.0, 7.5], [(164, 190, 124), (154, 172, 114), (144, 152, 106), (130, 130, 96), (122, 122, 92)])     # by height above the band
SILVER = ([0.0, 0.5, 2.9, 3.5, 5.0, 8.0], [(236, 252, 255), (250, 255, 255), (242, 252, 255), (216, 234, 247), (228, 242, 254), (240, 249, 255)])   # by depth below its upper edge
DOT = (46, 46, 38)


def grid():
    return np.mgrid[0:HEIGHT, 0:WIDTH]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    ys, xs = grid()
    above = y - band(d)
    # Large scales in rows along the fish, every other row shifted.
    row = ys // 4
    along = xs + 3 * (row % 2)
    column, cx, cy = along // 6, along % 6, ys % 4
    chance = cell_random(column, row, 5)
    trunk = step(20, 23, d) * step(87, 84, d)

    back = ramp(above, *BACK)
    back = mix(back, (164, 172, 78), 0.55 * step(48, 74, d) * step(4.5, 1.0, above))          # yellower towards the tail
    back = mix(back, (108, 188, 148), 0.55 * step(40, 22, d) * step(3.6, 0.6, above))          # emerald behind the head
    back *= (1 + 0.05 * (chance - 0.5) * trunk)[..., None]
    # Fine black dots on the free edges of the scales, larger ones scattered between, a row along the ridge.
    dots = (cx == 5) & ((cy == 1) | (cy == 3)) & (cell_random(xs, ys, 3) < 0.80) & (above > 0.9)
    dots |= (cell_random(xs, ys, 6) < 0.03 + 0.05 * step(40, 70, d)) & (above > 0.9)     # the rest anywhere
    large = (cx >= 4) & (cy >= 2) & (chance > 0.91) & (above > 1.2) & (t > 0.07)
    back = mix(back, DOT, trunk * np.where(large, 0.62, 0.50 * dots))
    ridge = (t < 0.035) & (xs % 13 < 2) & (d > 24) & (d < 84)
    back = mix(back, DOT, 0.7 * ridge)

    flank = ramp(-above, *SILVER)
    # each scale of the band is a small mirror: blue, green or rose at its edge, never grey
    shine = np.where((chance < 0.33)[..., None], (178, 226, 255), np.where((chance < 0.66)[..., None], (190, 246, 236), (232, 214, 250)))
    flank = mix(flank, shine, trunk * (0.55 * (cx == 5) + 0.08) * step(3.6, 3.0, -above))
    flank = mix(flank, (176, 192, 202), 0.35 * trunk * (cx == 5) * step(3.0, 3.6, -above) * step(7.5, 6.0, -above))
    # a row of single dots below the band, over the belly
    low = np.abs(-above - 3.7) < 0.17
    flank = mix(flank, (88, 96, 96), 0.75 * low * (xs % 6 == 2) * (d > 31) * (d < 52))
    colour = np.where((above > 0)[..., None], back, flank)
    # Above the band a thin line of blue with sparks of turquoise, and over it one of yellow green.
    line = np.clip(1 - np.abs(above - 0.17) * DENSITY, 0, 1) * step(21, 25, d) * step(87, 83, d)
    colour = mix(colour, np.where((xs % 7 < 4)[..., None], (34, 70, 122), (92, 190, 206)), 0.92 * line)
    glint = np.clip(1 - np.abs(above - 0.55) * DENSITY, 0, 1) * step(24, 30, d) * step(86, 80, d)
    colour = mix(colour, (190, 218, 124), 0.65 * glint)
    # dusky dots where the tail fin begins
    colour = mix(colour, (120, 128, 100), 0.5 * step(84.5, 87.5, d))
    return paint_face(colour, d, y, t, xs, ys)


def paint_face(colour, d, y, t, xs, ys):
    """Clear snout, green crown, pearly cheek and gill cover."""
    rear = np.interp(y, [-8.2, -6.0, -3.0, 0.0, 2.2], [17.0, 20.2, 21.6, 21.2, 19.5])     # rear edge of the gill cover
    head = d < rear
    crown = 1.4 + 0.05 * d
    face = ramp(y, [-8.0, -5.0, -1.0, 1.4, 2.4, 4.2, 6.5], [(238, 247, 253), (236, 247, 254), (232, 244, 250), (204, 224, 214), (124, 162, 122), (130, 142, 102), (120, 122, 91)])
    colour = np.where((head | ((d < 20.5) & (y >= 2.2)))[..., None], face, colour)
    # emerald and blue shine behind and above the eye
    shine = np.hypot((d - 15.6) / 4.2, (y - 2.5) / 1.7)
    colour = mix(colour, (72, 178, 150), 0.75 * step(1.1, 0.4, shine))
    colour = mix(colour, (70, 128, 190), 0.55 * step(1.0, 0.7, np.hypot((d - 12.6) / 2.6, (y - 3.1) / 0.5)))
    # the brain shows through as a dark patch on the crown
    colour = mix(colour, (66, 74, 62), 0.55 * step(1.1, 0.6, np.hypot((d - 14.0) / 3.4, (t - 0.0) / 0.11)))
    colour = mix(colour, DOT, 0.6 * ((cell_random(xs, ys, 8) < 0.13) & (y > crown + 0.6) & (d < 22)))
    # snout: clear, olive to its tip, a dark line where the jaws meet
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (164, 172, 134), 0.8 * step(6.0, 3.8, d) * (y > cleft))
    colour = mix(colour, (84, 92, 62), 0.75 * step(1.6, 0.6, d) * (y > cleft))
    colour = mix(colour, DOT, 0.55 * ((cell_random(xs, ys, 9) < 0.16) & (d < 5.2) & (y > cleft + 0.5)))
    colour = mix(colour, (70, 74, 62), 0.75 * ((np.abs(y - cleft) < 0.24) & (d < MOUTH_CORNER + 0.2)))
    # edge of the cheek, bluish mirror on the gill cover, dark crease behind it
    front, _ = polyline_distance(d, y, [(14.4, 0.6), (15.0, -2.6), (13.8, -5.4), (10.6, -6.6)])
    colour = mix(colour, (158, 178, 190), 0.6 * step(0.50, 0.20, front))
    plate = np.hypot((d - 17.8) / 2.6, (y + 2.9) / 2.9)
    colour = mix(colour, (252, 255, 255), 0.85 * step(1.05, 0.6, plate))
    colour = mix(colour, (166, 214, 246), 0.25 * step(1.0, 0.7, np.hypot((d - 18.6) / 0.8, (y + 2.4) / 2.6)))
    crease = np.abs(d - rear - 0.15)
    colour = mix(colour, (116, 134, 144), 0.65 * step(0.42, 0.16, crease) * (y < 1.8) * (y > -8.0))
    # the dark corner where the pectoral fin is rooted
    return mix(colour, (74, 70, 58), 0.7 * step(1.0, 0.6, np.hypot((d - 22.2) / 0.8, (y - 0.1) / 1.0)))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(196, 208, 186), (228, 236, 232), (244, 247, 245)])
    colour = mix(colour, (128, 138, 96), 0.8 * step(1.6, 0.5, d))
    return mix(colour, (70, 74, 62), 0.6 * (k < 0.12))


def paint_eye(attrs):
    """Huge silver iris, blue green above, around a rather small black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, 0.0, 0.40, 0.62, 0.9], [(250, 253, 252), (246, 252, 252), (222, 242, 236), (112, 190, 186), (62, 116, 116)])
    iris = mix(iris, (255, 250, 214), 0.7 * step(0.64, 0.52, radius))
    colour = np.where((radius < 0.93)[..., None], iris, ramp(height, [-0.6, 0.3], [(196, 208, 212), (58, 84, 82)]))
    colour = np.where((radius < 0.44)[..., None], (10, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.62), np.abs(b - 0.62)) < 0.27)[..., None], (244, 250, 252), colour)


# The fins are clear as glass. A cut-out texture knows no glass, so they are pale thin sheets with fine rays, whose
# edge is notched between the tips of the rays.

def glass(m, tone, ray_colour, closed):
    """Colour and shape of a clear fin whose membrane reaches up to the share `closed` of its rays."""
    ray = (m.ray < 0.17) | ((m.cell == 0) & (m.across * m.gap < 0.36))
    colour = np.broadcast_to(np.array(tone, float), (*m.along.shape, 3))
    colour = mix(colour, ray_colour, 0.8 * ray)
    return colour, m.inside & (m.along <= 1) & (ray | (m.along < closed))


def paint_spines(m):
    return glass(m, (198, 212, 204), (140, 152, 138), 0.80)


def paint_dorsal(m):
    return glass(m, (200, 214, 204), (156, 170, 156), 0.93)


def paint_anal(m):
    return glass(m, (206, 222, 230), (246, 252, 255), 0.93)


def paint_paired(m):
    return glass(m, (196, 214, 222), (236, 246, 250), 0.90)


def paint_pelvic(m):
    """These catch the full light from above and are painted as dark as they are to look."""
    return glass(m, (132, 146, 152), (164, 178, 184), 0.90)


def paint_caudal(m):
    outer = np.abs(m.position - 0.5) * 2
    colour, shape = glass(m, (204, 218, 208), (160, 174, 158), 0.95)
    colour = mix(colour, (150, 156, 122), 0.6 * step(0.22, 0.0, m.along))
    return mix(colour, (136, 148, 132), 0.6 * (outer > 0.90)), shape | (m.inside & (m.along <= 1) & (outer > 0.87))


PAINTERS = {"spines": paint_spines, "dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 126, 118), True
    # From afar the eye is a plain square, whose corners show the head around it.
    x, y = LAYOUT["eye"]
    around = np.zeros((HEIGHT, WIDTH), bool)
    around[y:y + EYE_SIZE, x:x + EYE_SIZE] = True
    around &= ~alpha
    height = np.broadcast_to((y + EYE_SIZE / 2 - np.arange(HEIGHT) - 0.5)[:, None] / (EYE["radius"] * EYE_DENSITY), around.shape)
    colour[around] = ramp(height, [0.4, 0.9], [(234, 245, 251), (150, 180, 144)])[around]
    alpha |= around
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, shape = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], shape[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering in the shoal: the pectoral fins flutter, the tail trembles.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.6, 45), ("tail", 3.4, 95), ("caudal_fin", 6.0, 145)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 160)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 18 * sine(phase, 6, l)), s * 11 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-4 + 4 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.014 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: three beats a second in short bursts, so every second beat pushes harder. The front stays stiff.
    swim = animkit.Clip(1.3333, 64)
    for bone, amplitude, lag in (("body", 1.1, 0), ("rear", 4.8, 50), ("tail", 9.0, 100), ("caudal_fin", 13.0, 150)):
        swim.rotate(bone, lambda phase, a=amplitude, l=lag: (0, a * (0.82 + 0.28 * sine(phase, 1, l / 4)) * sine(phase, 4, l), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 - 7 * sine(phase, 1)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 4, 0))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second, wide; the spines folded down, the paired fins pressed on.
    dart = animkit.Clip(0.2857, 16)
    animkit.yaw_wave(dart, [("body", 3.0, 0), ("rear", 9.5, 50), ("tail", 14.5, 100), ("caudal_fin", 18.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-36, 0, 0))
    dart.hold("dorsal_fin_2", "rotation", (-14, 0, 0))
    dart.hold("anal_fin", "rotation", (12, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 6.0 + 4.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 10), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
