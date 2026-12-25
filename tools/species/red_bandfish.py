"""Red bandfish (Cepola macrophthalma): model, texture and animations.

    python tools/species/red_bandfish.py            writes the three asset files
    python tools/species/red_bandfish.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, or above the axis of
the body where it says so. Proportions, eye, mouth and fins are measured on photographs of fresh and living fish.
A bandfish is a ribbon with the head of a perch: rounded in front, thinner and thinner behind. Its fins on the midline
run along nearly the whole body, so each bone carries its own piece of them, hinged exactly where the body bends.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_bandfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 130       # texels per unit on the body
HEAD_DENSITY = 174
EYE_DENSITY = 190
FIN_DENSITY = 92
PAIRED_DENSITY = 120
FAR_DENSITY = 30    # of the strip seen from afar
LENGTH = 6.4
AXIS = 0.49


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

BONES = ("body", "neck", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = (0.78, 1.40, 2.00, 2.60, 3.20, 3.80, 4.40, 5.00, 5.60)
SAND = BONES.index("trunk_2")       # this bone and those behind it stay in the burrow

# The head, ring by ring: d, half width x, height above the axis, from the middle of the back to the middle of the
# belly; `rings` adds one more point that rounds the back. The fourth point is the lip as far as the third ring, which is
# the corner of the steep mouth; the last ring is the hind edge of the gill cover.
HEAD = [
    [(0.045, 0.000, 0.055), (0.045, 0.050, 0.040), (0.035, 0.078, 0.005), (0.020, 0.070, -0.020), (0.000, 0.050, -0.060), (0.000, 0.000, -0.072)],
    [(0.115, 0.000, 0.155), (0.120, 0.078, 0.125), (0.120, 0.128, -0.015), (0.105, 0.118, -0.100), (0.085, 0.082, -0.155), (0.080, 0.000, -0.172)],
    [(0.250, 0.000, 0.226), (0.250, 0.100, 0.180), (0.250, 0.156, -0.022), (0.215, 0.150, -0.180), (0.215, 0.100, -0.232), (0.210, 0.000, -0.250)],
    [(0.410, 0.000, 0.264), (0.410, 0.110, 0.206), (0.410, 0.172, -0.020), (0.410, 0.168, -0.165), (0.390, 0.108, -0.250), (0.380, 0.000, -0.276)],
    [(0.660, 0.000, 0.286), (0.690, 0.116, 0.220), (0.730, 0.182, 0.030), (0.725, 0.180, -0.130), (0.640, 0.116, -0.246), (0.600, 0.000, -0.290)],
]
CORNER = 2          # ring at the corner of the mouth
LIP = 4             # point of the ring, with the added one
# Height of back and belly above and below the axis, and half the width.
TRUNK = [(0.78, 0.288, 0.290, 0.162), (1.40, 0.280, 0.276, 0.154), (2.00, 0.262, 0.254, 0.143), (2.60, 0.234, 0.226, 0.128), (3.20, 0.200, 0.193, 0.110),
         (3.80, 0.165, 0.159, 0.091), (4.40, 0.129, 0.124, 0.071), (5.00, 0.092, 0.088, 0.050), (5.60, 0.053, 0.051, 0.029), (6.00, 0.006, 0.006, 0.0)]
ROUND = [(0.00, 1.00), (0.50, 0.86), (0.86, 0.50), (1.00, 0.02), (0.90, -0.46), (0.54, -0.84), (0.00, -1.00)]     # share of width, of height
POINTS = len(ROUND)
ANCHOR = 3


def section(d, up, down, width):
    return np.array([(x * width, AXIS + y * (up if y > 0 else down), z(d)) for x, y in ROUND])


def rings():
    head = []
    for ring in HEAD:
        (d, _, y), (e, x, v) = ring[:2]
        head.append(np.array([(a, AXIS + b, z(c)) for c, a, b in (ring[0], ((d + e) / 2, 0.56 * x, v + 0.74 * (y - v)), *ring[1:])]))
    return head + [section(*row) for row in TRUNK]


FIRST = [len(HEAD) + i for i in range(len(JOINTS))]     # the ring at each joint
LAST = len(HEAD) + len(TRUNK) - 1
EYE = dict(d=0.262, y=AXIS + 0.082, radius=0.115)
EYE_RIM = 1.10      # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"head": (2, 2), "trunk": (160, 2), "rear": (2, 138), "far": (160, 104), "eye": (364, 96), "mouth": (420, 100), "pectoral": (430, 100), "pelvic": (474, 100),
          "caudal": (390, 152), "dorsal_1": (2, 204), "anal_1": (258, 204), "dorsal_2": (2, 232), "anal_2": (234, 232)}
PARTS = {"head": (0, FIRST[0], HEAD_DENSITY), "trunk": (FIRST[0], FIRST[4], DENSITY), "rear": (FIRST[4], LAST, DENSITY)}


class SplitLoft(Loft):
    """A skin that lies on the texture in three pieces. The rings between two of them have a place in each."""

    def __init__(self):
        super().__init__(rings(), 1.0, anchor=ANCHOR)
        self.pieces = {}
        for name, (first, last, density) in PARTS.items():
            flat = np.stack(self.flat[first:last + 1]) * density
            low = flat.reshape(-1, 2).min(axis=0)
            self.pieces[name] = dict(enumerate(flat - low + LAYOUT[name], start=first))

    def piece(self, segment):
        return next(name for name, (first, last, _) in PARTS.items() if first <= segment < last)


def far_loft():
    loft = Loft(rings(), FAR_DENSITY, anchor=ANCHOR)
    return loft, np.array(LAYOUT["far"]) - loft.bounds()[0]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The long fins: where they are cut, and their height above the skin. `sheet` is the height of the mesh, out of which
# the texture cuts the `fin`.
HEMS = {
    "dorsal": dict(way=1, at=(0.60, *JOINTS), fin=[(0.60, 0.00), (0.64, 0.12), (0.72, 0.200), (0.90, 0.232), (1.40, 0.232), (2.60, 0.205), (4.40, 0.165), (5.60, 0.115)]),
    "anal": dict(way=-1, at=(1.10, *JOINTS[1:]), fin=[(1.10, 0.00), (1.18, 0.075), (1.40, 0.140), (2.00, 0.170), (3.20, 0.168), (4.40, 0.150), (5.60, 0.115)]),
}
PAD, EMBED = 0.012, 0.035
HEM_SPLIT = 3.20
# Each piece reaches over its joints by this share of the distance from the axis, which closes the wedge that opens when
# the back bends; the texture keeps room for the longest reach.
LAP = 0.14
SPARE = 0.08


def fin_height(name, d):
    return np.interp(d, *np.array(HEMS[name]["fin"]).T)


def sheet_height(name, d):
    # flat in front, where the fin rises steeply
    return fin_height(name, max(d, {"dorsal": 0.90, "anal": 1.60}[name])) + PAD


def outline(d, way):
    """Distance of back or belly from the axis, as straight between the rings as the skin is."""
    column = 0 if way > 0 else -1
    at = [ring[column, 2] + LENGTH / 2 for ring in rings()]
    return np.interp(d, at, [way * (ring[column, 1] - AXIS) for ring in rings()])


def tail_height(d):
    """Half the height of the pointed tail with the ends of the long fins."""
    return np.interp(d, [5.60, 5.90, 6.15, 6.32, 6.40], [0.167, 0.120, 0.066, 0.024, 0.004])


def bone_at(d):
    return BONES[sum(d >= joint - 1e-9 for joint in JOINTS)]


PECTORAL = dict(root=np.array([0.176, AXIS - 0.085, z(0.715)]), along=unit([0.36, -0.10, 0.92]) * 0.27, across=np.array([-0.012, 0.050, 0.006]), size=(33, 17))
PELVIC = dict(root=np.array([0.050, AXIS - 0.262, z(0.62)]), along=unit([0.16, -0.50, 0.85]) * 0.25, across=np.array([0.004, 0.030, 0.017]), size=(30, 11))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    # The head turns about its rear end: then the fish sinks straight into its burrow while two clips blend.
    trunk = [model.bone("body", "root", (0, AXIS, z(JOINTS[0])))]
    for name, parent, joint in zip(BONES[1:], BONES, JOINTS):
        trunk.append(model.bone(name, parent, (0, AXIS, z(joint))))
    body = trunk[0]
    loft = SplitLoft()
    hinge = loft.rings[CORNER][LIP]
    jaw = model.bone("jaw", "body", (0, hinge[1], hinge[2]))
    left = np.array([-1, 1, 1])

    for i, k, side, points, _, attrs in loft.quads():
        name = loft.piece(i)
        flat = loft.pieces[name]
        axis = (0.0, AXIS if i >= 2 else AXIS - 0.03, float(np.mean([p[2] for p in points])))
        mesh = jaw if i < CORNER and k >= LIP else trunk[sum(i >= first for first in FIRST)]
        mesh.add(points, [flat[a][b] for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))], inside=axis, island=name, attrs=attrs, mirrored=side < 0)
    # The blunt end of the snout.
    tip, flat = loft.rings[0], loft.pieces["head"][0] + (0.6, 0)
    for k in range(POINTS - 1):
        corners = [(tip[k], k), (tip[k + 1], k + 1), (tip[k + 1] * left, k + 1), (tip[k] * left, k)]
        (jaw if k >= LIP else body).add([p for p, _ in corners], [flat[j] for _, j in corners], outward=(0, 0, -1), island="head", mirrored=True)
    # Palate and floor of the mouth, for the slit that breathing opens.
    mx, my = LAYOUT["mouth"]
    for mesh, way in ((body, -1), (jaw, 1)):
        for i in range(CORNER):
            a, b = loft.rings[i][LIP], loft.rings[i + 1][LIP]
            mesh.add([a, b, b * left, a * left], [(mx + 1, my + 1), (mx + 5, my + 1), (mx + 5, my + 5), (mx + 1, my + 5)], outward=(0, way, 0), island="mouth", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. It shows
    # the skin just behind the joint.
    for index, row, mesh in zip(FIRST, TRUNK, trunk[1:]):
        name = loft.piece(index)
        ring, flat = loft.rings[index], loft.pieces[name][index]
        centre = np.array([0, AXIS, ring[0, 2]])
        reach = 0.012 + 0.42 * row[3]
        front = (ring - centre) * (0.92, 0.96, 1) + centre - (0, 0, reach)
        behind = np.array([reach * PARTS[name][2], 0])
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] + behind, flat[k], flat[k + 1], flat[k + 1] + behind], inside=centre, island=name, mirrored=True)

    # Eyes: very large, low domes.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (3, 2), (3, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(reach, angle, height):
        offset = reach * np.cos(angle) * back + reach * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * reach * np.array([np.cos(angle), -np.sin(angle)]), (reach * np.cos(angle), reach * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, 0.000) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.030) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The long fins, one piece for each bone. Pieces meet on the joint itself, so turning sideways never parts them.
    for name, hem in HEMS.items():
        at, way = hem["at"], hem["way"]
        for a, b in zip(at, at[1:]):
            island = f"{name}_1" if a < HEM_SPLIT - 1e-9 else f"{name}_2"
            px, py = LAYOUT[island]
            start = at[0] if island.endswith("1") else HEM_SPLIT - SPARE
            high = max(sheet_height(name, d) for d in (*at, 2.0) if (d < HEM_SPLIT) == (a < HEM_SPLIT) or d == HEM_SPLIT)
            slope = (outline(b, way) - outline(a, way)) / (b - a)
            rise = (sheet_height(name, b) - sheet_height(name, a)) / (b - a)
            points, uvs, attrs = [], [], []
            for joint, h, turn in ((a, -EMBED, -1), (b, -EMBED, 1), (b, sheet_height(name, b), 1), (a, sheet_height(name, a), -1)):
                over = turn * LAP * (outline(joint, way) + h) if joint > at[0] else 0.0
                d, h = joint + over, h + (rise * over if h > 0 else 0.0)
                points.append((0.0, AXIS + way * (outline(a, way) + slope * (d - a) + h), z(d)))
                uvs.append((px + (d - start) * FIN_DENSITY, py + (high + 0.01 - h) * FIN_DENSITY))
                attrs.append((d, h))
            model.mesh(bone_at(a)).add(points, uvs, outward=(-1, 0, 0), island=island, attrs=attrs)
    # Tail fin, with the ends of the long fins.
    px, py = LAYOUT["caudal"]
    high = 0.185
    ends = [(5.60, high), (6.05, 0.115), (LENGTH, 0.026)]
    for (a, h), (b, g) in zip(ends, ends[1:]):
        corners = ((a, h), (b, g), (b, -g), (a, -h))
        model.mesh("caudal_fin").add([(0.0, AXIS + y, z(d)) for d, y in corners], [(px + (d - 5.60) * FIN_DENSITY, py + (high - y) * FIN_DENSITY) for d, y in corners],
                                     outward=(-1, 0, 0), island="caudal", attrs=corners)

    # Paired fins, each a sheet folded once along its length.
    for name, fin in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        px, py = LAYOUT[name]
        wide, tall = fin["size"]
        root, along, across = fin["root"], fin["along"], fin["across"]
        spread = 1.55 if name == "pectoral" else 1.1
        bend = np.array([0.020, 0, 0]) if name == "pectoral" else np.zeros(3)
        stations = [(0.0, 1.0, 0 * bend), (0.5, spread, bend), (1.0, spread * 0.9, 0 * bend)] if name == "pectoral" else [(0.0, 1.0, bend), (1.0, spread, bend)]
        for side, word in ((-1, "left"), (1, "right")):
            flip = np.array([side, 1, 1])
            mesh = model.bone(f"{name}_{word}", "body", root * flip)
            for (s, w, off), (r, v, shift) in zip(stations, stations[1:]):
                corners = ((s, w, off, 1), (r, v, shift, 1), (r, v, shift, -1), (s, w, off, -1))
                mesh.add([(root + along * s_ + across * w_ * q + o) * flip for s_, w_, o, q in corners], [(px + s_ * wide, py + (0.5 - 0.5 * q) * tall) for s_, w_, o, q in corners],
                         outward=(side, 0, 0), island=name, attrs=[(s_, q) for s_, w_, o, q in corners], mirrored=side < 0)

    # From afar the skin comes from a strip of its own, without the small pattern.
    simple, corner = far_loft()
    eye = [eye_point(EYE["radius"] * 1.05, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])]
    ends = [0, *FIRST, LAST]
    # `mouth` keeps the ring at the forehead, which gives the head its blunt outline.
    model.add_far(simple, corner, {name: (a, b) for name, a, b in zip(BONES, ends, ends[1:])}, mouth=1, lip=ANCHOR, eye=eye,
                  keep=("dorsal_1", "dorsal_2", "anal_1", "anal_2", "caudal"), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, simple, corner


FAR_TOLERANCE = 0.0058

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK, FLANK, LOW, BELLY = (228, 86, 48), (254, 134, 88), (255, 176, 136), (255, 192, 158)
SILVER, PALE = (255, 228, 216), (255, 192, 162)


def body_colour(d, t):
    """Orange-red, paler below; throat and front of the belly are silvery white."""
    colour = ramp(t, [0.0, 0.16, 0.42, 0.66, 0.84, 1.0], [BACK, (238, 100, 58), FLANK, (255, 156, 112), LOW, BELLY])
    # the silvery belly ends in a slant at the front of the anal fin
    front = step(1.75, 1.10, d + 1.1 * (0.85 - t)) * step(0.52, 0.80, t)
    colour = mix(colour, SILVER, 0.90 * front)
    # towards the tail the flesh is one even orange with a yellow tinge
    return mix(colour, (250, 142, 78), 0.55 * step(3.6, 5.8, d))


def easing(t):
    """Makes up for a part of the difference in light between the upper and the lower faces."""
    return np.interp(t, [0.0, 0.2, 0.45, 0.7, 1.0], [0.97, 1.0, 1.03, 1.05, 1.05])[..., None]


def paint_trunk(attrs):
    d, t = attrs[..., 2] + LENGTH / 2, attrs[..., 5]
    colour = body_colour(d, t)
    # pale clouds, taller than long, as on living fish
    cloud = noise(d * 7.5 + 1.2 * t, t * 3.6, 17) * 0.65 + noise(d * 13.0, t * 6.0, 12) * 0.35
    band = step(0.12, 0.28, t) * step(0.86, 0.66, t) * step(0.75, 1.2, d) * step(5.4, 4.0, d)
    colour = mix(colour, PALE, 0.50 * step(0.46, 0.62, cloud) * band)
    # faint seams between the muscles, pointing forward in the middle
    seam = np.abs(((d - 0.16 * np.abs(t - 0.48) / 0.48) / 0.115) % 1 - 0.5) * 2
    colour = mix(colour, (214, 84, 56), 0.15 * step(0.70, 0.95, seam) * band)
    # The lateral line climbs behind the gill cover and follows the base of the dorsal fin.
    line = np.interp(d, [0.70, 1.0, 1.5, 6.0], [0.27, 0.155, 0.125, 0.14])
    colour = mix(colour, (255, 172, 136), 0.55 * step(0.022, 0.008, np.abs(t - line)) * step(5.2, 3.8, d))
    # shade where the long fins rise
    colour = colour * (1 - 0.08 * step(0.05, 0.0, t))[..., None]
    return np.minimum(254, colour * easing(t))


GAPE = [(0.000, -0.022), (0.105, -0.100), (0.215, -0.180)]      # d, height above the axis


def paint_head(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d + LENGTH / 2, y - AXIS
    colour = body_colour(d, t)
    # Cheek, gill cover and throat shine silvery to yellowish below the eye.
    low = step(0.04, -0.09, y + 0.04 * (noise(d * 14, y * 14, 3) - 0.5)) * step(0.14, 0.26, d)
    colour = mix(colour, (255, 222, 208), 0.80 * low)
    colour = mix(colour, (255, 220, 150), 0.34 * low * step(0.52, 0.72, noise(d * 9, y * 9, 4)))
    colour = mix(colour, (214, 74, 42), 0.45 * step(0.13, 0.22, y))
    # Edge of the preopercle, then of the gill cover, each a crease with a light rim before it.
    pre = 0.455 + 0.9 * np.maximum(0, np.abs(y + 0.04) - 0.02) ** 2 * -1.6
    away = d - pre
    zone = step(0.13, 0.07, y) * step(-0.25, -0.20, y)
    colour = mix(colour, (204, 92, 66), 0.50 * step(0.016, 0.004, np.abs(away)) * zone)
    colour = mix(colour, (255, 238, 222), 0.45 * step(0.016, 0.004, np.abs(away + 0.022)) * zone)
    edge = np.interp(y, [-0.29, -0.246, -0.130, 0.030, 0.220, 0.286], [0.600, 0.640, 0.725, 0.730, 0.690, 0.660])
    zone = step(0.19, 0.12, y)
    colour = mix(colour, (255, 226, 206), 0.45 * step(0.052, 0.036, edge - d) * (d < edge) * zone)
    colour = mix(colour, (186, 70, 48), 0.60 * step(-0.010, 0.006, d - edge) * step(0.042, 0.022, d - edge) * zone)
    # Lips and the oblique mouth, with the broad upper jaw bone behind it.
    away, along = paintkit.polyline_distance(d, y, GAPE)
    colour = mix(colour, (232, 104, 74), 0.70 * step(0.050, 0.030, away) * step(0.27, 0.22, d))
    colour = mix(colour, (112, 34, 30), 0.92 * step(0.014, 0.006, away) * step(0.232, 0.215, d))
    bone, _ = paintkit.polyline_distance(d, y, [(0.15, -0.075), (0.262, -0.150), (0.285, -0.198), (0.236, -0.205)])
    colour = mix(colour, (208, 96, 70), 0.45 * step(0.013, 0.004, bone))
    # Nostrils before the eye, dark socket around it.
    for a, b in ((0.110, 0.070), (0.135, 0.105)):
        colour = mix(colour, (128, 40, 28), 0.75 * step(0.014, 0.007, np.hypot(d - a, y - b)))
    socket = np.hypot(d - EYE["d"], y + AXIS - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (190, 62, 34), 0.65 * step(1.32, 1.08, socket))
    return np.minimum(254, colour * easing(t))


def paint_eye(attrs):
    """A silvery yellow ring that turns orange outside, around a very large black pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    away = np.hypot(a, b)
    colour = ramp(away, [0.50, 0.62, 0.78, 0.92, 1.02], [(255, 240, 196), (252, 226, 160), (250, 178, 88), (236, 112, 50), (176, 54, 30)])
    colour = mix(colour, (206, 88, 40), 0.40 * step(0.45, 0.85, b))
    colour = mix(colour, (14, 14, 22), step(0.60, 0.53, np.hypot(a + 0.02, b)))
    colour = mix(colour, (44, 50, 78), 0.6 * step(0.34, 0.12, np.hypot(a - 0.12, b + 0.20)))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.085)[..., None], (236, 242, 248), colour)
    return colour, away <= 1.13


def paint_far(attrs):
    d, t, y = attrs[..., 2] + LENGTH / 2, attrs[..., 5], attrs[..., 1] - AXIS
    colour = body_colour(d, t)
    colour = mix(colour, (250, 214, 186), 0.72 * step(0.04, -0.09, y) * step(0.12, 0.22, d) * step(0.80, 0.68, d))
    colour = mix(colour, PALE, 0.16 * step(0.2, 0.35, t) * step(0.8, 0.65, t) * step(0.8, 1.2, d) * step(5.4, 4.0, d))
    colour = mix(colour, (176, 66, 48), 0.55 * step(0.05, 0.02, np.abs(y + 0.03 + 0.72 * d)) * step(0.26, 0.20, d))
    return np.minimum(254, colour * easing(t))


RAY = 0.084         # distance between two fin rays


def membrane(d, h, high, slant):
    """Yellow skin between orange rays, with a scalloped lilac edge; h and high are heights above the body."""
    place = ((d - slant * h) / RAY) % 1
    ray = np.abs(place - 0.5) * 2       # 1 on a ray
    limit = high - 0.016 * (1 - ray) ** 2
    share = np.clip(h / np.maximum(high, 1e-6), 0, 1.2)
    colour = ramp(share, [0.0, 0.25, 0.7, 1.0], [(255, 142, 78), (255, 182, 84), (255, 208, 100), (255, 216, 124)])
    colour = mix(colour, (255, 158, 108), 0.55 * step(0.66, 0.90, ray))
    colour = mix(colour, (232, 172, 210), step(0.046, 0.036, limit - h))
    colour = mix(colour, (190, 162, 250), step(0.030, 0.020, limit - h))
    return colour, h <= limit


def paint_hem(name, attrs):
    d, h = attrs[..., 0], attrs[..., 1]
    colour, cut = membrane(d, h, fin_height(name, d), 0.35)
    # the first membranes of the dorsal fin are redder
    if name == "dorsal":
        colour = mix(colour, (240, 112, 58), 0.45 * step(1.0, 0.75, d) * (h < fin_height(name, d) - 0.035))
    return colour, cut


def paint_caudal(attrs):
    d, y = attrs[..., 0], np.abs(attrs[..., 1])
    skin = np.interp(d, [5.60, 6.00], [0.052, 0.0])
    high = tail_height(d)
    colour, cut = membrane(d, np.maximum(0, y - skin), high - skin, 1.6)
    # Behind the flesh the rays fan out towards the point.
    fan = np.abs((y / np.maximum(high, 0.01) * 4.0) % 1 - 0.5) * 2
    tail = mix(np.full((*d.shape, 3), (255, 192, 92.0)), (255, 158, 108), 0.55 * step(0.6, 0.9, fan))
    tail = mix(tail, (190, 162, 250), step(0.026, 0.016, high - y))
    behind = step(5.88, 6.0, d)
    return mix(colour, tail, behind), np.where(behind > 0.5, y <= high, cut)


def paint_paired(name, attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    if name == "pectoral":
        half = np.sqrt(np.clip(1 - ((s - 0.55) / 0.46) ** 2, 0, 1)) * 0.98
        half = np.where(s < 0.40, np.maximum(half, 0.92), half)
        root, tip, line = (246, 146, 106), (255, 200, 164), (238, 124, 84)
    else:
        half = np.interp(s, [0, 0.45, 0.8, 1.0], [0.9, 1.0, 0.65, 0.15])
        root, tip, line = (250, 206, 186), (226, 204, 240), (240, 160, 138)
    colour = ramp(s, [0.0, 0.4, 1.0], [root, mix(np.array(root, float), tip, 0.6), tip])
    rays = np.abs((q * (3.0 if name == "pectoral" else 1.5) + 0.5) % 1 - 0.5) * 2
    return mix(colour, line, 0.50 * step(0.55, 0.85, rays) * step(1.0, 0.7, s)), np.abs(q) <= half


def paint(model, simple, corner):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    strip = Mesh()
    for _, _, _, points, flat, attrs in simple.quads(sides=(1,)):
        strip.add(points, [uv + corner for uv in flat], island="far", attrs=attrs)
    for island, painter, shown in (("head", paint_head, faces), ("trunk", paint_trunk, faces), ("rear", paint_trunk, faces), ("far", paint_far, strip.faces)):
        mask, attrs = paintkit.bake(shown, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    mx, my = LAYOUT["mouth"]
    colour[my:my + 6, mx:mx + 6], alpha[my:my + 6, mx:mx + 6] = (120, 38, 34), True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    painters = {"eye": paint_eye, "caudal": paint_caudal}
    painters |= {name: (lambda attrs, n=name: paint_paired(n, attrs)) for name in ("pectoral", "pelvic")}
    painters |= {f"{name}_{i}": (lambda attrs, n=name: paint_hem(n, attrs)) for name in HEMS for i in (1, 2)}
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        painted, cut = painter(attrs)
        colour[mask], alpha[mask] = painted[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body is a chain: `NODES` are its ends and joints, each bone lies between two of them.

NODES = np.array([0.0, *JOINTS, LENGTH])
LINKS = np.diff(NODES)


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def matrix(rotation):
    """Of a bone's keyframe: about Z, Y, X in that order, X and Y negated."""
    x, y, zed = np.radians(rotation) * (-1, -1, 1)
    return rot_z(zed) @ rot_y(y) @ rot_x(x)


def keyframe(turn):
    """The inverse of `matrix`."""
    return -np.degrees(np.arctan2(turn[2, 1], turn[2, 2])), np.degrees(np.arcsin(np.clip(turn[2, 0], -1, 1))), np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))


def between(a, b):
    """The smallest rotation that takes direction a to direction b."""
    axis, cosine = np.cross(a, b), float(np.dot(a, b))
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + cross + cross @ cross / (1 + cosine)


UPRIGHT = rot_x(np.pi / 2)      # turns a level fish so that its head points up and its belly forward


def upright(pitches, leans, depth):
    """Keyframes of a fish in its burrow. Given are, for each bone, how steeply it rises (90 straight up, 0 level and
    forward) and how far it leans to the animal's right, in degrees; what is in the ground stands straight. `depth` is
    how far the last joint above the burrow lies below the surface. The bones are turned from the burrow upwards
    without twisting, and the root is moved so that the burrow stays at x = 0, z = 0."""
    turns = [UPRIGHT] * len(BONES)
    for i in range(SAND - 1, -1, -1):
        p, a = np.radians(pitches[i]), np.radians(leans[i])
        way = np.array([np.sin(a), np.cos(a) * np.sin(p), -np.cos(a) * np.cos(p)])
        turns[i] = between(turns[i + 1] @ (0, 0, -1), way) @ turns[i + 1]
    rotations = {"body": keyframe(turns[0])}
    for i in range(1, len(BONES)):
        rotations[BONES[i]] = keyframe(turns[i - 1].T @ turns[i])
    # from the pivot of the body, the first joint, down to the joint in the ground
    down = sum(turns[i] @ (0, 0, LINKS[i]) for i in range(1, SAND))
    shift = np.array([0, -depth, 0]) - down - np.array([0, AXIS, z(JOINTS[0])])
    return rotations, (-shift[0], shift[1], shift[2])


def place(clip, pose):
    """Adds the keyframes of pose(phase), which returns rotations by bone and the position of the root."""
    for name in BONES:
        clip.rotate(name, lambda phase, n=name: pose(phase)[0][n])
    clip.track("root", "position", lambda phase: pose(phase)[1])
    return clip


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the animal's left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / LINKS, -0.95, 0.95)))


def follow(clip, curve, pitch=lambda i, phase: 0.0, height=lambda phase: 0.0):
    """Bends the chain of bones along a curve seen from above: `curve(share, phase)` is how far the middle line lies to
    the animal's right, in units, at a share of the length."""
    for i, name in enumerate(BONES):
        def turn(phase, i=i):
            way = headings(curve, phase)
            return pitch(i, phase), way[i] - (way[i - 1] if i else 0.0), 0.0
        clip.rotate(name, turn)
    clip.track("root", "position", lambda phase: (-curve(NODES[1] / LENGTH, phase), height(phase), 0.0))
    return clip


def wave(head, tail, length, cycles=1, bend=1.3):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def scull(clip, cycles, rest, swing, pelvic=3.0):
    """Beats the pectorals: `rest` is how far they stand off besides their built angle, `swing` how far they beat."""
    for word, side in (("left", 1), ("right", -1)):
        clip.rotate(f"pectoral_{word}", lambda phase, s=side: (0.3 * swing * animkit.sine(phase, cycles, 90), s * (rest + swing * animkit.sine(phase, cycles)), 0))
        clip.rotate(f"pelvic_{word}", lambda phase, s=side: (pelvic * animkit.sine(phase, 1, 60), 0, s * pelvic * animkit.sine(phase, 1)))
    return clip


def breathe(clip, cycles, wide):
    """The lower jaw sinks a little with each breath."""
    return clip.rotate("jaw", lambda phase: (wide * (0.5 - 0.5 * np.cos(2 * np.pi * cycles * phase)), 0, 0))


STANCE = np.array([69.0, 79.0, 86.0] + [90.0] * 7)      # the head looks a little forward, into the current


def burrow_pose(phase):
    """The front of the fish stands in the opening and sways slowly with the water."""
    height = np.array([1.0, 0.8, 0.45] + [0] * 7)
    order = np.arange(len(BONES))
    sway = np.array([4.0 * animkit.sine(phase, 1, 90 - 28 * i) + 1.2 * animkit.sine(phase, 2, 200 - 35 * i) for i in order]) * height
    lean = np.array([7.0 * animkit.sine(phase, 1, 10 - 35 * i) + 1.8 * animkit.sine(phase, 3, 60 - 35 * i) for i in order]) * height
    return upright(STANCE + sway, lean, depth=0.03)


def hidden_pose(phase):
    """Straight down in the burrow, the snout 0.2 below the ground."""
    return upright(np.full(len(BONES), 90.0), np.zeros(len(BONES)), depth=0.20 + NODES[SAND])


def side_height(turns):
    """How far a fish lying on its side reaches below the level of its first joint, bones turned by `turns`."""
    widths = np.interp(NODES, [0, 0.4, *(row[0] for row in TRUNK)], [0.08, 0.18, *(row[3] for row in TRUNK)])
    turn, point, low = rot_z(np.pi / 2), np.zeros(3), []
    for i, name in enumerate(BONES):
        turn = turn @ matrix(turns[name])
        end = turn @ (0, 0, -LINKS[0]) if i == 0 else point + turn @ (0, 0, LINKS[i])
        low += [point[1] - widths[max(i, 1)], end[1] - widths[i + 1 if i else 0]]
        if i:
            point = end
    return min(low)


def animations():
    clips = {}
    # Hovering, with slow waves that run down the ribbon.
    idle = follow(animkit.Clip(3.0, 32), wave(0.006, 0.026, 0.80), pitch=lambda i, phase: 0.5 * animkit.sine(phase, 1, 50 * i), height=lambda phase: 0.02 * animkit.sine(phase, 1, 30))
    clips["idle"] = breathe(scull(idle, 2, 14, 13), 2, 4)
    # Swimming, half a length a second.
    swim = follow(animkit.Clip(0.75, 24), wave(0.010, 0.050, 0.72))
    clips["swim"] = breathe(scull(swim, 1, 2, 6), 1, 2)
    # Fleeing: four beats a second, pectorals against the body. The long fins belong to the bones of the body and stay up.
    dart = follow(animkit.Clip(0.25, 20), wave(0.015, 0.066, 0.85))
    clips["dart"] = scull(dart, 1, -15, 1, pelvic=1.0)

    # Out of the water, on its side: it writhes in bursts.
    flop = animkit.Clip(1.6, 64)
    ripple = wave(0.032, 0.066, 0.85, cycles=4, bend=1.0)
    curve = lambda s, phase: (0.45 + 0.55 * np.sin(np.pi * phase) ** 2) * ripple(s, phase)
    lift = lambda i, phase: ((0, 1, -1, 1, 2, 1, -1, -2, -1, 0)[i] * 2.0 + 3.5 * animkit.sine(phase, 2, 55 * i)) * (i > 0)

    def turns(phase):
        way = headings(curve, phase)
        return {name: (lift(i, phase), way[i] - (way[i - 1] if i else 0.0), 0.0) for i, name in enumerate(BONES)}
    for name in BONES:
        flop.rotate(name, lambda phase, n=name: turns(phase)[n])
    flop.hold("root", "rotation", (0, 0, 90))
    # The root turns about its own pivot, which lies at the height of the axis.
    flop.track("root", "position", lambda phase: (0, 0.01 - side_height(turns(phase)) - AXIS, 0))
    clips["flop"] = breathe(scull(flop, 4, -12, 8), 2, 8)

    clips["burrow"] = breathe(scull(place(animkit.Clip(6.0, 96), burrow_pose), 4, 12, 11), 4, 4)
    clips["hide"] = place(animkit.Clip(1.0, 2), hidden_pose)
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model, simple, corner):
    strip = Mesh()
    for _, _, _, points, flat, _ in simple.quads(sides=(1,)):
        strip.add(points, [uv + corner for uv in flat], island="far")
    faces = model.faces() + strip.faces
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, skin, skin_corner = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, spots.min(axis=0), spots.max(axis=0))
        print("far", skin.bounds()[0] + skin_corner, skin.bounds()[1] + skin_corner)
    check_layout(fish, skin, skin_corner)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, skin, skin_corner)))
