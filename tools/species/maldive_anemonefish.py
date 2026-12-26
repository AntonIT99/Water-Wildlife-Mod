"""Maldive anemonefish (Amphiprion nigripes): model, texture and animations.

    python tools/species/maldive_anemonefish.py            writes the three asset files
    python tools/species/maldive_anemonefish.py --layout   writes a texture that shows the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the
tips of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are measured from photographs of living fish from the side.

So small a fish gets few faces. They are spent on the round cross-section, the steep head and the
outline of the fins; gill cover, lips and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "maldive_anemonefish"
WIDTH, HEIGHT = 256, 192
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.0           # texels per percent: a texel is half a millimetre of fish
EYE_DENSITY = 3.4
SNOUT = 27.0            # height of the snout, which puts the tips of the pelvic fins at the origin


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.8, -2.1, 2.7),
    (1.6, 4.7, -4.6, 4.1),
    (4.6, 9.0, -7.1, 5.5),
    (8.0, 12.6, -9.2, 6.5),
    (11.0, 15.1, -10.7, 7.0),
    (14.0, 17.1, -12.0, 7.4),
    (18.0, 19.2, -13.4, 7.7),
    (22.0, 20.7, -14.5, 8.0),
    (27.0, 21.8, -15.4, 8.1),
    (32.0, 22.2, -15.8, 8.1),
    (38.0, 22.0, -15.5, 7.9),
    (44.0, 21.2, -14.6, 7.5),
    (50.0, 19.8, -13.4, 6.9),
    (55.0, 18.1, -12.2, 6.3),
    (60.0, 15.9, -10.7, 5.5),
    (65.0, 13.3, -8.8, 4.6),
    (70.0, 10.7, -6.5, 3.6),
    (75.0, 9.0, -4.5, 2.7),
    (79.0, 8.4, -3.8, 2.0),
    (82.6, 8.4, -3.8, 0.0),
])
MOUTH_CORNER = 4.6
JOINTS = (46.0, 70.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 2.3                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.46, 0.055), (0.86, 0.230), (1.00, 0.52), (0.72, 0.870)]
REAR_SHAPE = [(0.50, 0.060), (0.88, 0.230), (1.00, 0.51), (0.72, 0.865)]
TAIL_SHAPE = [(0.60, 0.070), (0.92, 0.240), (1.00, 0.50), (0.78, 0.830)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, sloping down a little."""
    return SNOUT - 0.1 - np.asarray(d) * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.3):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.0], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.82, 0.17), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([18, 18, 18, 18, 17, 16], [(0.44, 0.040), (0.85, 0.160), (1.0, 0.55), (0.74, 0.87)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.44, 0.030), (0.84, 0.12), (1.0, 0.55), (0.72, 0.87)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (18 - MOUTH_CORNER)
    end = section(82.6, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.8, 0.0, 0.4, -0.6, -2.0)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.7, 0.5, 0.2)       # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([26, 26, 26, 26.5, 25, 23], BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(53.0, BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 7, 10, 11
EYE = dict(d=9.6, y=SNOUT + 4.3, radius=2.6)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (178, 2), "pectoral": (178, 72), "pelvic": (66, 156), "eye": (178, 132), "jaw": (206, 132), "mouth": (224, 132),
          "dorsal_1": (2, 109), "dorsal_2": (80, 109), "anal": (2, 149)}
PATCH = 6  # side of the plain patch for the inside of the mouth

SPINES, SOFT = 10, 17           # rays of the dorsal fin
DORSAL, DORSAL_END = 22.6, 71.4 # where its base begins and ends
SPLIT = SPINES - 2              # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Low, raked spines over the front of the back, then the higher, rounded soft part."""
    spines = spread([(24.4, 22.8), (27.0, 25.4), (31.0, 27.2), (36.0, 27.8), (42.0, 27.3), (48.0, 26.1), (53.0, 24.7), (56.8, 24.0)], SPINES)
    soft = spread([(58.4, 24.3), (62.5, 24.8), (67.0, 24.2), (71.8, 22.0), (75.6, 18.6), (77.5, 15.2), (77.4, 12.6), (75.6, 10.6)], SOFT)
    bases = np.concatenate([np.linspace(DORSAL, JOINTS[0], SPLIT + 1), [48.8], np.linspace(50.6, DORSAL_END, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


ANAL = 52.0


def anal_rays():
    """Two spines and thirteen soft rays, low and rounded, opposite the soft part of the dorsal fin."""
    tips = spread([(53.4, -16.0), (56.2, -18.2), (60.4, -19.6), (65.0, -19.4), (69.6, -17.6), (73.8, -14.4), (76.8, -10.6), (77.6, -7.4), (76.0, -5.0)], 15)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(ANAL, 71.4, 15), tips)]


def caudal_rays():
    """Cut off almost straight, with blunt corners; the outermost rays are the upper and lower margin."""
    upper = spread([(96.8, 12.4), (99.4, 12.3), (100.0, 10.8), (99.4, 8.2), (98.9, 5.2), (98.6, 2.4), (98.5, 0.0)], 10)
    tips = [(d, AXIS + h) for d, h in upper] + [(d, AXIS - h) for d, h in upper[-2::-1]]
    return [((78.5, AXIS + 5.9 * t), tip) for t, tip in zip(np.linspace(1, -1, len(tips)), tips)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A broad fan like a paddle."""
    rays = []
    for t in np.linspace(1, -1, 15):
        length, angle = np.interp(abs(t), [0, 0.4, 0.75, 1], [20.0, 19.4, 17.6, 14.6]), np.radians(36 * t)
        base = np.array([0.0, 2.6 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    tips = [(14.6, 5.8), (18.4, 5.2), (19.6, 2.6), (18.0, -1.2), (14.4, -4.4), (9.6, -5.6)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.7, embed=1.4)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 1, 3, 5, SPLIT], pad=0.7, embed=2.6),
        "dorsal_2": Fin(second, [0, 5, 10, 13, len(second) - 1], pad=0.7, embed=2.6),
        "anal": Fin(anal_rays(), [0, 4, 9, 14], **more),
        "caudal": Fin(caudal_rays(), [0, 2, 9, 16, 18], pad=0.4, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 3, 7, 11, 14], **more),
        "pelvic": Fin(pelvic_rays(), [0, 1, 3, 5], pad=0.4, embed=1.4),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.5, SNOUT - 5.0, z(26.0)])
PECTORAL_ALONG = unit([0.42, -0.06, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, SNOUT - 13.8, z(30.0)])
PELVIC_ALONG = unit([0.20, -0.42, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.95, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 2, 0))
    body = model.bone("body", "root", (0, SNOUT + 2, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL)), z(DORSAL)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL)), z(ANAL)))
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
    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, 5)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, lip[3] * flip, lip[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[3], lip[3] * flip, hinge[3] * flip, hinge[3]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = list(range(POINTS)) if index < FIRST_CAUDAL else [0, 3, 5]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.88, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4.8, 0), flat[k], flat[k + 1], flat[k + 1] - (4.8, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can move.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.3)
    foremost[0, 1] += 0.3       # closes behind the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.3, 1.01)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.6, z(3)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.026)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [uv + corner for uv in (loft.flat[0][0] + (1, 0), loft.flat[0][WIDEST] + (1, 0), loft.flat[CORNER_RING][-1] + (1, -1), loft.flat[0][WIDEST] + (1, 0))],
                          outward=(0, 0, -1), island="skin", mirrored=True)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CORNER_RING + 2, 2), (CORNER_RING + 2, 3), (CORNER_RING, 3))])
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

    foot, dome = circle(EYE_RIM, -0.35), circle(0.74, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.14, 0.3, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the orange there is a good deal brighter
# than it looks in the water, and the fins lean towards orange, as a darkened yellow would look olive.

DARK = (92, 40, 26)             # the thin edge of the bar
BLACK = (34, 25, 30)
WHITE = (246, 250, 252)
BLUISH = (210, 228, 244)        # the bar towards its edges and on the back
# From the belly (0) to the ridge of the back (1), before the black of the underside is laid over it.
GROUND = ([0.0, 0.25, 0.50, 0.75, 1.0], [(252, 156, 74), (255, 148, 78), (252, 134, 74), (226, 110, 64), (184, 88, 58)])
FACE = ([0.0, 0.35, 0.65, 1.0], [(252, 178, 88), (248, 160, 78), (236, 134, 72), (206, 112, 72)])
PALE = (250, 208, 170)          # the snout
STALK = (253, 164, 66)          # the yellowish stalk of the tail
# Height, as a share of the depth of the body, up to which the underside is black.
SOLE = ([22, 27, 32, 40, 50, 58, 66, 72, 77], [-0.10, 0.02, 0.10, 0.15, 0.19, 0.21, 0.20, 0.10, -0.12])

# The two edges of the white bar: places (height above the snout, d), from the back down to its rounded end. As
# they depend on nothing but the place seen from the side, it runs on over the nape.
BAR = ([(24, 14.6), (17.0, 14.3), (12.0, 14.2), (6.0, 14.5), (0.0, 14.9), (-5.0, 15.6), (-9.0, 16.4), (-10.9, 17.2), (-11.8, 18.4)],
       [(24, 16.8), (18.0, 17.6), (14.0, 18.6), (9.0, 19.3), (3.0, 19.5), (-3.0, 19.4), (-8.0, 19.4), (-10.8, 19.5), (-11.8, 18.4)])
LINE = 0.55                     # half a dark line, from its middle to where it has faded out


def bar(colour, d, y, white):
    """Lays the white bar with its thin dark edge over a colour. `y` counts from the snout."""
    front, back = BAR
    inside = (d > np.interp(-y, [-h for h, _ in front], [at for _, at in front])) & (d < np.interp(-y, [-h for h, _ in back], [at for _, at in back])) & (y > -11.8)
    colour = np.where(inside[..., None], white, colour)
    for edge in BAR:
        distance, _ = polyline_distance(d, y, [(at, h) for h, at in edge])
        colour = mix(colour, DARK, 0.70 * step(LINE, LINE - 0.4, distance))
    return colour


def smooth(t):
    return t * t * (3 - 2 * t)


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 50
    height = np.clip((y - bot(d)) / np.maximum(top(d) - bot(d), 1), 0, 1)
    y = y - SNOUT
    colour = mix(ramp(height, *FACE), ramp(height, *GROUND), step(12, 26, d))
    colour = mix(colour, STALK, 0.90 * smooth(step(60, 84, d + 6 * (height - 0.5))))
    colour = mix(colour, PALE, 0.80 * smooth(step(8.0, 0.5, d - 0.10 * y)))
    colour *= (1 - 0.045 * scales() * step(21, 26, d) * step(0.02, 0.08, t))[..., None]
    deep = np.array([0.90, 0.78, 0.70])
    # behind the gill cover, and the root of the pectoral fin
    colour = mix(colour, (250, 168, 60), 0.8 * step(5.4, 1.4, np.hypot((d - 26.4) * 1.2, y + 5.0)))
    gill, _ = polyline_distance(d, y, [(20.6, 7.0), (22.0, 2.0), (22.2, -4.0), (21.0, -9.0), (18.0, -12.4), (14.0, -13.4)])
    colour = mix(colour, colour * deep, 0.75 * step(1.3, 0.3, gill))
    # the black underside, which rises towards the anal fin
    sole = np.interp(d, *SOLE)
    colour = mix(colour, (140, 62, 44), 0.75 * smooth(step(sole + 0.17, sole + 0.02, height)) * step(24, 34, d))
    colour = mix(colour, BLACK, 0.96 * smooth(step(sole + 0.07, sole - 0.05, height)))
    colour = paint_face(colour, d, y)
    white = mix(np.broadcast_to(np.array(WHITE, float), colour.shape), BLUISH, 0.8 * step(10, 19, y))
    return bar(colour, d, y, white)


def paint_face(colour, d, y):
    """Lips, cheek and nostril, in shades of the same orange."""
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0, 1.6, 4.6, 6.2], [1.8, 1.7, 1.2, 0.6])
    upper = (y >= cleft - 0.3) & (d < 5.8)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (255, 222, 190), 0.75 * lip)
    colour = mix(colour, (208, 132, 92), 0.35 * (upper & ~lip & (y < cleft + height + 0.6)))
    colour = mix(colour, (120, 58, 40), 0.85 * ((np.abs(y - cleft) < 0.16) & (d < 4.7)))
    # fold round the corner of the mouth, the edge of the cheek
    fold, _ = polyline_distance(d, y, [(5.8, -0.6), (7.0, -2.4), (6.6, -4.4), (5.2, -5.4)])
    colour = mix(colour, (212, 128, 72), 0.55 * step(0.85, 0.3, fold))
    cheek, _ = polyline_distance(d, y, [(12.4, 0.8), (12.4, -3.0), (11.2, -6.4), (8.8, -8.2)])
    colour = mix(colour, (212, 122, 60), 0.55 * step(0.85, 0.3, cheek))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (214, 122, 48), 0.60 * step(1.65, 1.1, socket))
    return mix(colour, (160, 88, 58), 0.6 * (np.hypot(d - 5.0, y - 4.2) < 0.42))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(255, 224, 194), (253, 208, 164), (252, 192, 126), (252, 180, 96)])
    colour = mix(colour, (214, 136, 84), 0.40 * (np.abs(k - 0.74) < 0.14) * step(0.6, 1.4, d))      # fold under the lower lip
    colour = mix(colour, (250, 160, 82), 0.7 * step(1.6, 5.0, d))       # as the throat behind it
    return mix(colour, (120, 58, 40), 0.6 * (k < 0.10))


def paint_eye(attrs):
    """Black pupil, a narrow orange ring, a dark brown iris with an orange rim, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.where((radius < 1.0)[..., None], (206, 112, 40), (222, 128, 52))
    colour = np.where((radius < 0.84)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(104, 56, 36), (70, 38, 30)]), colour)
    colour = np.where((radius < 0.62)[..., None], (196, 116, 52), colour)
    colour = np.where((radius < 0.52)[..., None], (12, 10, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.58), np.abs(b - 0.58)) < 0.30)[..., None], (236, 240, 246), colour)


YELLOW_FIN = ([0.0, 0.18, 0.55, 1.0], [(250, 172, 58), (250, 184, 60), (255, 196, 62), (255, 206, 70)])
SPINY_FIN = ([0.0, 0.25, 0.65, 1.0], [(218, 112, 60), (236, 136, 68), (246, 160, 74), (250, 176, 84)])
SOFT_FIN = ([0.0, 0.18, 0.50, 1.0], [(222, 122, 56), (238, 162, 58), (255, 192, 60), (255, 206, 70)])
PECTORAL_FIN = ([0.0, 0.18, 0.50, 1.0], [(248, 152, 56), (250, 172, 56), (255, 190, 58), (255, 204, 70)])
CAUDAL_FIN = ([0.0, 0.22, 0.60, 1.0], [(253, 164, 66), (252, 172, 62), (255, 190, 60), (255, 206, 70)])
BLACK_FIN = ([0.0, 0.30, 0.70, 1.0], [(34, 25, 30), (40, 30, 36), (36, 28, 36), (28, 22, 30)])


def paint_fin(m, p, q, rays, colours=YELLOW_FIN):
    """A membrane with paler rays, deeper between them and at the very edge."""
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    colour = ramp(m.along, *colours)
    # Rays: every second texel or so, therefore kept close to the tone of the membrane.
    middle = np.abs(m.across - 0.5) * 2         # 1 on a ray, 0 half way to the next
    colour = mix(colour, colour * (0.90, 0.80, 0.64), 0.85 * step(0.60, 0.15, middle) * step(0.7, 1.2, m.gap) * step(0.05, 0.25, m.along))
    return mix(colour, colour * (0.90, 0.86, 0.76), 0.8 * step(0.8, 0.3, edge) * (m.along > 0.5))


def paint_dorsal(m, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour = mix(paint_fin(m, p, q, dorsal_rays(), SPINY_FIN), paint_fin(m, p, q, dorsal_rays(), SOFT_FIN), step(SPINES - 3, SPINES + 2, m.cell + m.across))
    # the membrane falls away a little behind the tip of each spine
    limit = np.where(m.cell < SPINES - 1, 1 - 0.08 * np.clip(m.across, 0, 1) * (1 - np.clip(m.across, 0, 1)) * 4, 1.0)
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > DORSAL + 0.3) & (p < DORSAL_END)
    colour = np.where((root & (m.cell < 0))[..., None], SPINY_FIN[1][0], colour)
    return colour, root | (m.cell >= first) & (m.cell <= last) & (m.along <= limit) & (m.along > -0.15)


def paint_plain(rays, colours=YELLOW_FIN):
    return lambda m, p, q: (paint_fin(m, p, q, rays, colours), m.inside & (m.along <= 1))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (170, 92, 70), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "caudal": paint_plain(parts["caudal"].rays, CAUDAL_FIN),
                **{name: paint_plain(parts[name].rays, BLACK_FIN) for name in ("anal", "pelvic")},
                "pectoral": paint_plain(parts["pectoral"].rays, PECTORAL_FIN)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, whole if name.startswith("dorsal") else parts[name].rays), p, q)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other. In percent."""
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - DORSAL))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def row(clip, cycles, out, sweep, twist):
    """The pectoral fins row by turns: a slow, flat stroke out and forward, then back to the body."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-out + sweep * animkit.sine(phase, cycles, l)), s * twist * animkit.sine(phase, cycles, l + 80)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its anemone it is never still: big pectoral fins scull, and the body answers them.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 3.5, 0), ("rear", 3.0, 40), ("tail", 4.5, 85), ("caudal_fin", 6.5, 130)], cycles=3)
    row(idle, 3, 20, 26, 16)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * (-3 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.030 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.5 * sine(phase, 1, 120), 0, 1.8 * sine(phase, 3, 60)))
    clips["idle"] = idle

    # Cruising: the whole body waggles about its middle, the head going one way while the tail goes the
    # other, and the pectoral fins row by turns in the same beat, two in a second.
    swim = animkit.Clip(1.0, 36)
    animkit.yaw_wave(swim, [("body", 7.0, 0), ("rear", 5.0, 40), ("tail", 8.0, 85), ("caudal_fin", 11.0, 130)], cycles=2)
    row(swim, 2, 24, 34, 18)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.rotate("root", lambda phase: (3.0 * sine(phase, 1, 90), 0, 2.5 * sine(phase, 2, 60)))
    swim.track("root", "position", lambda phase: (0, 0.022 * sine(phase, 1), 0))
    fold_dorsal(swim, 1.4, 1.0)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", 5.0, 0), ("rear", 10.0, 50), ("tail", 15.0, 100), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, sign * 8))
    fold_dorsal(dart, 6.0, 4.6)
    dart.hold("anal_fin", "position", (0, 2.4 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 2) + 8.2 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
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
