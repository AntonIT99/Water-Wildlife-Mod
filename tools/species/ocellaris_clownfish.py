"""Ocellaris clownfish (Amphiprion ocellaris): model, texture and animations.

    python tools/species/ocellaris_clownfish.py            writes the three asset files
    python tools/species/ocellaris_clownfish.py --layout   writes a texture that shows the layout instead

An adult of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the
end of the tail. Everything below is written in percent of that length and scaled at the very end:
`d` is the distance behind the tip of the snout, `y` the height above the entity's origin, and the
snout lies at SNOUT. Proportions are measured from photographs of living fish from the side.

So small a fish gets few faces. They are spent on the round cross-section, the blunt head and the
outline of the fins; gill cover, lips and fin rays are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "ocellaris_clownfish"
WIDTH, HEIGHT = 256, 192
LENGTH = 1.28
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.0           # texels per percent: a texel is 0.4 mm of fish
EYE_DENSITY = 3.6
SNOUT = 30.0            # height of the snout, which puts the belly at 0.2 units


def z(d):
    return d - 50.0


# Outline of head and trunk, heights from the snout: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 3.2, -2.6, 3.4),
    (1.6, 6.0, -4.3, 4.8),
    (4.2, 8.8, -6.1, 5.8),
    (7.0, 10.9, -7.5, 6.3),
    (10.0, 12.6, -8.7, 6.8),
    (13.0, 14.2, -9.8, 7.2),
    (17.0, 16.1, -10.9, 7.5),
    (21.0, 18.3, -12.4, 7.8),
    (26.0, 20.4, -13.7, 7.9),
    (31.0, 21.6, -14.3, 7.9),
    (36.0, 21.9, -14.3, 7.7),
    (41.0, 21.5, -13.7, 7.3),
    (46.0, 20.4, -12.7, 6.8),
    (50.0, 19.1, -11.7, 6.3),
    (55.0, 17.2, -10.3, 5.6),
    (60.0, 15.0, -8.6, 4.9),
    (65.0, 12.7, -6.9, 4.1),
    (69.0, 11.0, -5.7, 3.4),
    (74.5, 10.0, -5.0, 2.6),
    (79.0, 9.8, -5.0, 1.9),
    (82.4, 9.6, -4.8, 0.0),
])
MOUTH_CORNER = 4.2
JOINTS = (50.0, 69.0, 79.0)       # body | rear | tail | caudal fin
AXIS = SNOUT + 2.4                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking a clearly
# different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.52, 0.045), (0.90, 0.215), (1.00, 0.50), (0.71, 0.880)]
REAR_SHAPE = [(0.54, 0.050), (0.90, 0.220), (1.00, 0.50), (0.72, 0.870)]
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
    return SNOUT + 0.5 - np.asarray(d) * 1.1 / MOUTH_CORNER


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
    cheek = section([17, 17, 17, 17, 16, 15], [(0.46, 0.028), (0.86, 0.125), (1.0, 0.55), (0.74, 0.87)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the side of
    # the head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.46, 0.022), (0.84, 0.10), (1.0, 0.55), (0.72, 0.87)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (17 - MOUTH_CORNER)
    end = section(82.4, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-2.0, -0.8, 0.0, 0.4, -0.6, -2.0)
    tip = snout(0.0, [(0.48, 0.10), (0.86, 0.42)])
    tip[:3, 2] += (0.7, 0.5, 0.2)       # the lips are the foremost part of the fish
    return [
        tip,
        snout(1.6, [(0.44, 0.06), (0.84, 0.30)]),
        corner,
        eye,
        cheek,
        section([25, 25, 25, 25.5, 24, 22], BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 7, 9, 10
EYE = dict(d=10.0, y=SNOUT + 6.6, radius=2.75)
EYE_RIM = 1.12      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (178, 2), "pectoral": (178, 56), "pelvic": (60, 156), "eye": (178, 102), "jaw": (206, 102), "mouth": (220, 104),
          "dorsal_1": (2, 116), "dorsal_2": (74, 116), "anal": (2, 154)}
PATCH = 6  # side of the plain patch for the inside of the mouth

SPINES, SOFT = 11, 15           # rays of the dorsal fin
SPLIT = 9                       # the spine that stands on the joint between body and rear
SHARED = SPLIT - 1              # both parts show the membrane in front of it, so no slit opens between them


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def dorsal_rays():
    """Low spines in a rounded sail, a dip in the white band, then the taller, rounded soft part."""
    spines = spread([(25.6, 20.6), (27.6, 24.8), (30.2, 28.4), (33.2, 30.3), (36.5, 30.5), (40.0, 29.2), (43.0, 26.8), (45.6, 24.6), (48.6, 23.6), (52.0, 23.4)], SPINES - 1)
    spines = np.vstack([spines, (54.6, 23.9)])
    soft = spread([(56.8, 24.6), (60.0, 25.4), (63.5, 25.4), (67.0, 24.0), (69.8, 21.4), (71.4, 18.2), (71.8, 15.2), (71.0, 12.6)], SOFT)
    bases = np.concatenate([np.linspace(25.0, 25.0 + 25.0 / SPLIT * (SPINES - 1), SPINES), np.linspace(54.3, 69.0, SOFT)])
    return [((d, float(top(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(bases, np.vstack([spines, soft]))]


def anal_rays():
    """Two spines and twelve soft rays, rounded, opposite the soft part of the dorsal fin."""
    tips = spread([(54.4, -11.9), (56.2, -13.8), (59.0, -15.4), (62.5, -16.4), (66.0, -16.4), (69.4, -15.2), (71.8, -12.8), (72.7, -10.0), (72.2, -7.2)], 14)
    return [((d, float(bot(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(53.6, 69.0, 14), tips)]


def caudal_rays():
    """A round fan."""
    rays = []
    for t in np.linspace(-1, 1, 19):
        angle = np.radians(112 * t)
        rays.append(((78.5, AXIS + 6.6 * t), (87.6 + 12.4 * np.cos(angle), AXIS + 11.4 * np.sin(angle))))
    return rays


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it. A broad fan like a paddle."""
    rays = []
    for t in np.linspace(1, -1, 15):
        length, angle = np.interp(abs(t), [0, 0.4, 0.75, 1], [18.2, 17.6, 15.6, 13.0]), np.radians(33 * t)
        base = np.array([0.0, 2.5 * t])
        rays.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return rays


def pelvic_rays():
    tips = [(9.6, 7.0), (13.2, 6.4), (15.2, 3.0), (15.0, -0.8), (12.6, -3.8), (9.0, -5.0)]
    return [((0.0, q), tip) for q, tip in zip(np.linspace(1.8, -1.8, 6), tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    more = dict(pad=0.7, embed=1.4)
    first, second = dorsal[:SPLIT + 1], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 2, 5, SPLIT], pad=0.7, embed=2.6),
        "dorsal_2": Fin(second, [0, 3, 9, 13, len(second) - 1], pad=0.7, embed=2.6),
        "anal": Fin(anal_rays(), [0, 4, 9, 13], **more),
        "caudal": Fin(caudal_rays(), [0, 3, 6, 12, 15, 18], pad=0.7, embed=1.5),
        "pectoral": Fin(pectoral_rays(), [0, 4, 10, 14], **more),
        "pelvic": Fin(pelvic_rays(), [0, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.5, SNOUT - 2.6, z(27.5)])
PECTORAL_ALONG = unit([0.42, -0.06, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.12, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.2, SNOUT - 13.0, z(30.0)])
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
    model.bone("root", None, (0, SNOUT + 4, 0))
    body = model.bone("body", "root", (0, SNOUT + 4, z(36)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(top(25)), z(25)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(53.6)), z(53.6)))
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
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.020)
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
    return [point[:2] for point in circle(1.24, 0.5, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the orange is as bright as it can
# be, and its shades are lighter and deeper oranges, never brown or grey.

BLACK = (20, 15, 20)
WHITE = (247, 250, 255)
PALE = (206, 218, 240)          # the clear, bluish outer edge of the fins
SKIN = ([0.00, 0.10, 0.25, 0.48, 0.72, 0.90, 1.00],
        [(228, 88, 16), (241, 101, 20), (252, 115, 26), (255, 123, 32), (255, 129, 38), (255, 138, 48), (255, 148, 58)])
FACE = ([0.00, 0.15, 0.45, 0.75, 1.00], [(246, 116, 24), (255, 132, 30), (255, 140, 40), (255, 147, 48), (255, 156, 60)])

# The edges of the three white bands: places (height above the snout, d), from the back downwards. As they
# depend on nothing but the place seen from the side, they run on over back, belly and fins.
BAND_1 = ([(30, 7.0), (12.0, 9.6), (9.5, 12.6), (6.5, 15.0), (3.0, 16.4), (0.0, 16.6), (-3.0, 15.9), (-6.0, 14.6), (-8.2, 14.4), (-9.8, 15.2), (-10.6, 17.0), (-30, 17.0)],
          [(30, 13.0), (16.0, 15.6), (13.5, 18.8), (10.0, 21.6), (6.0, 23.4), (2.5, 23.6), (-1.0, 22.6), (-4.5, 21.4), (-7.5, 20.2), (-9.6, 18.9), (-10.6, 17.0), (-30, 17.0)])
BAND_2 = ([(32, 46.0), (26.0, 44.6), (21.0, 43.4), (17.0, 41.0), (13.5, 37.6), (10.5, 35.2), (8.0, 34.6), (5.5, 35.6), (3.0, 38.2), (0.0, 41.0), (-4.0, 43.0), (-9.0, 44.4), (-30, 46.0)],
          [(32, 55.0), (24.0, 53.4), (17.0, 51.6), (9.0, 50.6), (1.0, 50.8), (-5.0, 52.0), (-11.0, 53.6), (-30, 55.0)])
BAND_3 = ([(30, 72.0), (11.0, 71.0), (6.5, 69.9), (1.0, 70.0), (-3.0, 71.2), (-6.0, 72.4), (-30, 73.0)],
          [(16.0, 88.0), (11.5, 82.6), (8.5, 79.8), (5.0, 78.3), (2.4, 78.0), (0.0, 78.3), (-3.6, 79.8), (-6.8, 82.6), (-11, 88.0)])
LINE = 0.72                     # half a black line, from its middle to where it has faded out


def plain(colour, like):
    """One colour for every texel."""
    return np.broadcast_to(np.array(colour, float), (*np.shape(like), 3))


def bands(colour, d, y, which, white=WHITE, lines=1.0):
    """Lays white bands with their thin black edges over a colour. `y` counts from the snout."""
    for front, back in which:
        inside = (d > np.interp(-y, [-h for h, _ in front], [at for _, at in front])) & (d < np.interp(-y, [-h for h, _ in back], [at for _, at in back]))
        colour = np.where(inside[..., None], white, colour)
        for edge in (front, back):
            distance, _ = polyline_distance(d, y, [(at, h) for h, at in edge])
            colour = mix(colour, BLACK, lines * step(LINE, LINE - 0.45, distance))
    return colour


def scales():
    """The free edges of the small scales, texel by texel: four long, three high, every other row shifted."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return (xs + 2 * (ys // 3 % 2)) % 4 == 3


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + 50, y - SNOUT
    face = step(17.0, 11.0, d)
    colour = mix(ramp(t, *SKIN), ramp(t, *FACE), face)
    girth = t * 45
    colour *= (1 - 0.05 * scales() * step(16, 24, d) * step(0.02, 0.08, t))[..., None]
    colour *= (1 + 0.05 * (noise(d * 0.35, girth * 0.3, 1) - 0.5))[..., None]
    # deeper orange behind the gill cover and round the root of the pectoral fin
    deep = np.array([1.0, 0.86, 0.60])
    root = step(5.5, 1.5, np.hypot((d - 27.3) * 1.3, (y + 2.6)))
    colour = mix(colour, colour * deep, 0.75 * root)
    colour = mix(colour, colour * deep, 0.55 * step(28.0, 24.0, d) * step(21.5, 23.0, d) * step(12, 8, y) * step(0.95, 0.85, t))
    # where the fins stand on the body
    colour = mix(colour, colour * deep, 0.6 * step(0.05, 0.02, t) * (d > 25) + 0.5 * step(0.95, 0.985, t) * (d > 53))
    colour = paint_face(colour, d, y, k, ring, t)
    # The first band ends on either side of the throat; below there the orange runs through.
    white = ramp(t, [0.0, 0.08, 0.30, 0.65, 0.88, 1.0], [(222, 231, 247), (238, 244, 254), WHITE, WHITE, (236, 242, 253), (228, 236, 250)])
    return bands(np.where((y > -10.7)[..., None], bands(colour, d, y, [BAND_1], white), colour), d, y, [BAND_2, BAND_3], white)


def paint_face(colour, d, y, k, ring, t):
    """Lips, cheek and nostril, in shades of the same orange."""
    cleft = mouth(d) - SNOUT
    height = np.interp(d, [0, 1.6, 4.2], [2.0, 1.7, 0.8])
    upper = (y >= cleft - 0.3) & (d < 4.4)
    lip = upper & (y < cleft + height)
    colour = mix(colour, (255, 178, 92), 0.75 * lip)
    colour = mix(colour, (214, 92, 18), 0.55 * (upper & ~lip & (y < cleft + height + 0.6)))
    colour = mix(colour, (120, 44, 14), 0.8 * ((np.abs(y - cleft) < 0.32) & (d < 5.0)))
    # fold from the corner of the mouth, and the edge of the cheek
    fold, _ = polyline_distance(d, y, [(5.2, 0.6), (6.0, -1.2), (5.8, -3.2)])
    colour = mix(colour, (222, 98, 18), 0.45 * step(0.75, 0.25, fold))
    cheek, _ = polyline_distance(d, y, [(12.9, 3.4), (13.2, 0.0), (12.0, -3.6), (9.4, -5.4)])
    colour = mix(colour, (226, 102, 18), 0.40 * step(0.8, 0.25, cheek))
    socket = np.hypot(d - EYE["d"], y + SNOUT - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (214, 90, 16), 0.45 * step(1.55, 1.15, socket))
    return mix(colour, (132, 52, 14), 0.8 * (np.hypot(d - 5.6, y - 4.9) < 0.42))


def paint_jaw(attrs):
    y, d, k = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(255, 182, 98), (255, 172, 82), (255, 156, 44), (255, 166, 58)])
    colour = mix(colour, (216, 94, 18), 0.45 * (np.abs(k - 0.72) < 0.14) * step(0.6, 1.4, d))      # fold under the lower lip
    return mix(colour, (120, 44, 14), 0.6 * (k < 0.10))


def paint_eye(attrs):
    """Black pupil, a thin orange-brown ring, a dark iris round it, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = np.where((radius < 1.0)[..., None], (74, 33, 14), (236, 112, 22))
    colour = np.where((radius < 0.80)[..., None], ramp(b / EYE["radius"], [-0.7, 0.7], [(238, 134, 40), (206, 98, 26)]), colour)
    colour = np.where((radius < 0.64)[..., None], (12, 10, 14), colour)
    return np.where((np.maximum(np.abs(a + 0.65), np.abs(b - 0.65)) < 0.29)[..., None], (240, 242, 246), colour)


ORANGE_FIN = ([0.0, 0.25, 0.7, 1.0], [(240, 102, 20), (252, 118, 28), (255, 134, 38), (255, 142, 46)])
YELLOW_FIN = ([0.0, 0.25, 0.7, 1.0], [(248, 112, 24), (255, 134, 34), (255, 150, 46), (255, 158, 54)])


def paint_fin(m, p, q, rays, black, pale=0.0, colours=ORANGE_FIN, seed=0):
    """Orange membrane with paler rays, a broad black margin and outside of it, where the fin has
    one, a thin pale edge. Returns the distance from the edge too."""
    edge, _ = polyline_distance(p, q, [tip for _, tip in rays])
    colour = ramp(m.along, *colours)
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 3, seed) - 0.5))[..., None]
    # Rays: every second texel or so, therefore kept close to the tone of the membrane.
    middle = np.abs(m.across - 0.5) * 2         # 1 on a ray, 0 half way to the next
    colour = mix(colour, colour * (0.93, 0.83, 0.66), 0.75 * step(0.55, 0.15, middle) * step(0.8, 1.3, m.gap) * step(0.08, 0.3, m.along))
    # the black runs in along the rays a little
    colour = mix(colour, BLACK, step(pale + black + 0.55 * middle, pale + black - 0.35 + 0.55 * middle, edge))
    if pale:
        colour = np.where((edge < pale)[..., None], mix(plain(PALE, p), (178, 192, 220), 0.6 * (middle < 0.4)), colour)
    return colour, edge


def paint_dorsal(m, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    rays, y = dorsal_rays(), q - SNOUT
    front, _ = paint_fin(m, p, q, rays, np.interp(p, [26, 33, 42], [0.9, 1.5, 1.5]), seed=7)
    back, _ = paint_fin(m, p, q, rays, np.interp(p, [53, 58, 64], [0.9, 1.9, 2.3]), 1.0, seed=8)
    colour = np.where((p < 50)[..., None], front, back)
    colour = bands(colour, p, y, [BAND_2])
    # the membrane falls away a little behind the tip of each spine
    limit = np.where(m.cell < SPINES - 1, 1 - 0.07 * np.clip(m.across, 0, 1) * (1 - np.clip(m.across, 0, 1)) * 4, 1.0)
    ahead = p < 25 + 0.45 * (y - top(25) + SNOUT)       # nothing stands in front of the first spine
    # Below its base the sheet goes on into the back: from afar the back is simpler and lies a little lower.
    root = (q < top(p) + 0.3) & (p > 25.3) & (p < 69)
    colour = np.where((root & (m.cell < 0))[..., None], bands(plain(ORANGE_FIN[1][0], p), p, y, [BAND_2]), colour)
    return colour, root | (m.cell >= first) & (m.cell <= last) & (m.along <= limit) & ~ahead


def paint_anal(m, p, q):
    colour, _ = paint_fin(m, p, q, anal_rays(), np.interp(p, [54, 58, 66], [0.9, 1.6, 2.2]), 0.8, YELLOW_FIN, seed=11)
    return bands(colour, p, q - SNOUT, [BAND_2]), m.inside & (m.along <= 1)


def paint_caudal(m, p, q):
    colour, edge = paint_fin(m, p, q, caudal_rays(), np.interp(p, [80, 88, 96], [1.3, 2.2, 3.4]), 1.35, seed=13)
    white = mix(plain(WHITE, p), PALE, step(1.6, 0.8, edge))
    colour = bands(colour, p, q - SNOUT, [BAND_3], white)
    outside = (edge < 1.35) & (p > 82)          # the pale edge starts in the white of the band
    return np.where(outside[..., None], mix(plain(WHITE, p), PALE, step(82, 88, p)), colour), m.inside & (m.along <= 1)


def paint_pectoral(m, p, q):
    colour, _ = paint_fin(m, p, q, pectoral_rays(), np.interp(np.abs(q), [0, 6, 9], [2.3, 2.0, 1.4]), 0, YELLOW_FIN, seed=14)
    return colour, m.inside & (m.along <= 1)


def paint_pelvic(m, p, q):
    colour, _ = paint_fin(m, p, q, pelvic_rays(), np.interp(p, [9, 13], [1.6, 2.8]), 0, YELLOW_FIN, seed=12)
    return colour, m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 62, 40), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda *at: paint_dorsal(*at, 0, SHARED), "dorsal_2": lambda *at: paint_dorsal(*at, SHARED, len(whole)),
                "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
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
    clip.hold("dorsal_fin_1", "position", (0, -front * UNIT, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, JOINTS[0] - 25))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * UNIT, 0))


def row(clip, cycles, out, sweep, twist):
    """The pectoral fins row by turns: a slow, flat stroke out and forward, then back to the body."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        clip.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-out + sweep * animkit.sine(phase, cycles, l)), s * twist * animkit.sine(phase, cycles, l + 80)))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its anemone it is never still: the waddle of swimming, only gentler.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 4.5, 0), ("rear", 3.5, 40), ("tail", 5.0, 85), ("caudal_fin", 7.0, 130)], cycles=3)
    row(idle, 3, 20, 24, 14)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 1, l), 0, s * (-4 + 5 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.016 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.5 * sine(phase, 1, 120), 0, 2.0 * sine(phase, 3, 60)))
    clips["idle"] = idle

    # Cruising: the waddle. The whole body wags about its middle, the head going one way while the tail goes
    # the other, and the pectoral fins row by turns in the same beat, five in two seconds.
    swim = animkit.Clip(0.8, 32)
    animkit.yaw_wave(swim, [("body", 9.0, 0), ("rear", 5.0, 40), ("tail", 8.0, 85), ("caudal_fin", 11.0, 130)], cycles=2)
    row(swim, 2, 24, 36, 18)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (10 + 3 * sine(phase, 2, 90 * s), 0, s * 4))
    swim.rotate("root", lambda phase: (0, 0, 3.0 * sine(phase, 2, 60)))
    fold_dorsal(swim, 1.2, 0.8)
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", 5.0, 0), ("rear", 11.0, 50), ("tail", 16.0, 100), ("caudal_fin", 18.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, sign * 8))
    fold_dorsal(dart, 5.6, 4.0)
    dart.hold("anal_fin", "position", (0, 2.0 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch. The root is lowered so that the flank rests on the
    # ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-(SNOUT + 4) + 8.2 + 5.5 * max(0.0, -curl(phase))) * UNIT, 0))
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
