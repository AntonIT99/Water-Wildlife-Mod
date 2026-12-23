"""Antarctic silverfish (Pleuragramma antarctica): model, texture and animations.

    python tools/species/antarctic_silverfish.py            writes the three asset files
    python tools/species/antarctic_silverfish.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the tip of the lower jaw to
the tips of the tail. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is the mean of two whole fish photographed flat from the side:
an even spindle, 19 % of its standard length deep, deepest a little behind the head, with a thin tail stalk. Their
tail fins are frayed, so the tail fin is given its natural length, 13 % of the whole. The long dorsal and anal fins
run over the joint between rear and tail; each is cut there and has a second bone, as in the arapaima.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "antarctic_silverfish"
WIDTH, HEIGHT = 256, 128
DENSITY = 115       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 190
LENGTH = 2.4
AXIS = 0.41         # height of the tip of the snout and of the middle of the tail stalk


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk without the fins: height of back and belly above the axis, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.012, -0.020, 0.016),
    (0.03, 0.026, -0.034, 0.030),
    (0.09, 0.054, -0.062, 0.049),
    (0.16, 0.082, -0.092, 0.066),
    (0.24, 0.112, -0.118, 0.079),
    (0.34, 0.146, -0.144, 0.090),
    (0.48, 0.173, -0.170, 0.102),
    (0.66, 0.190, -0.198, 0.110),
    (0.80, 0.194, -0.208, 0.111),
    (0.94, 0.192, -0.196, 0.107),
    (1.18, 0.176, -0.158, 0.093),
    (1.46, 0.146, -0.114, 0.070),
    (1.76, 0.100, -0.077, 0.043),
    (1.96, 0.064, -0.054, 0.026),
    (2.04, 0.058, -0.052, 0.020),
    (2.12, 0.066, -0.060, 0.015),
])
MOUTH_CORNER = 0.16
JOINTS = (0.90, 1.46, 2.02)     # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Slightly compressed, round above and below; the widest point lies a little
# below the middle, so the upper flank looks up into the light and keeps its shine.
BODY_SHAPE = [(0.40, 0.030), (0.70, 0.120), (0.89, 0.285), (1.00, 0.555), (0.92, 0.775), (0.54, 0.945)]
TAIL_SHAPE = [(0.42, 0.040), (0.72, 0.145), (0.90, 0.305), (1.00, 0.550), (0.92, 0.760), (0.56, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the head it is the lip
STEP = (0.0, 0.0, 0.007, 0.013, 0.015, 0.013, 0.007, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return AXIS + OUTLINE("top", d)


def bot(d):
    return AXIS + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it rises obliquely to the tip of the snout."""
    return AXIS + 0.004 - d * 0.056 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.84 * w, b + 0.44 * (m - b), z(d)), (0.46 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def snout(d):
    """Half ring of the upper jaw: it ends at the mouth, and its last three points are the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    return np.array([(0, t, z(d)), (0.46 * w, t - 0.06 * (t - m), z(d)), (0.76 * w, t - 0.24 * (t - m), z(d)), (0.92 * w, t - 0.58 * (t - m), z(d)), (w, m, z(d)),
                     (0.6 * w, m + 0.002, z(d)), (0.3 * w, m + 0.003, z(d)), (0, m + 0.003, z(d))])


GILL_SWEEP = [0.420, 0.425, 0.450, 0.490, 0.510, 0.490, 0.430, 0.370]  # the rear edge of the gill cover


def rings():
    corner = snout(MOUTH_CORNER)
    corner[4:] = chin_points(MOUTH_CORNER)
    gill = section(GILL_SWEEP, BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0.0)], axis=1)
    # the tail stalk ends in an upright edge between the rays, a little higher than the stalk itself
    end = section([2.090, 2.100, 2.115, 2.125, 2.125, 2.115, 2.100, 2.090], TAIL_SHAPE) * (0, 1, 1)
    return [
        snout(0.018),
        snout(0.085),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([0.325, 0.325, 0.330, 0.335, 0.335, 0.330, 0.300, 0.280], [(0.42, 0.025), (0.74, 0.090), (0.91, 0.200), (1.0, 0.600), (0.86, 0.790), (0.48, 0.945)]),
        gill,
        shoulder,
        section([0.66, 0.66, 0.665, 0.67, 0.67, 0.67, 0.66, 0.65], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.18, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(1.76, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 11
EYE = dict(d=0.242, y=AXIS + 0.029, radius=0.064)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (2, 63), "anal": (2, 96), "caudal": (124, 63), "pectoral": (174, 63), "pelvic": (174, 94), "spines": (210, 98),
          "eye": (224, 63), "jaw": (235, 98), "mouth": (174, 112), "gills": (182, 112), "crease": (190, 112)}
PATCH = 6           # side of the plain patches


def back_edge(d):
    """The back and the belly as the mesh has them, straight between its rings: there the fins stand."""
    at = (0.66, JOINTS[0], 1.18, JOINTS[1], 1.76, JOINTS[2])
    return np.interp(d, at, top(np.array(at)))


def belly_edge(d):
    at = (0.66, JOINTS[0], 1.18, JOINTS[1], 1.76, JOINTS[2])
    return np.interp(d, at, bot(np.array(at)))


# The two long fins: where each begins and ends on the body, how far it stands off, how far its rays lean back, and
# where it is cut into upright strips. A strip ends exactly at the joint, so the halves keep touching when it bends.
HEMS = {
    "dorsal": dict(edge=back_edge, way=1, rays=36, first=0.905, last=1.860, lean=0.62, cuts=(0.90, 1.02, 1.22, JOINTS[1], 1.70, 1.93),
                   height=[(0.90, 0.030), (0.935, 0.074), (0.99, 0.100), (1.08, 0.108), (1.25, 0.100), (1.50, 0.084), (1.75, 0.066), (1.86, 0.050), (1.93, 0.030)]),
    "anal": dict(edge=belly_edge, way=-1, rays=38, first=0.925, last=1.870, lean=0.62, cuts=(0.92, 1.04, 1.24, JOINTS[1], 1.70, 1.94),
                 height=[(0.92, 0.026), (0.96, 0.062), (1.02, 0.086), (1.12, 0.094), (1.28, 0.088), (1.50, 0.076), (1.75, 0.061), (1.87, 0.046), (1.94, 0.028)]),
}
HEM_ROOT = 0.035    # how deep the strips reach into the body


def hem_height(name, d):
    return np.interp(d, *zip(*HEMS[name]["height"]))


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The other fins in their own planes; for those on the midline that plane is (d, y)."""
    # First dorsal fin: seven weak spines, tiny.
    spines = []
    for d, length, angle in zip(np.linspace(0.575, 0.715, 7), [0.056, 0.068, 0.068, 0.060, 0.048, 0.035, 0.022], np.radians(np.linspace(26, 52, 7))):
        y = float(np.interp(d, [0.42, 0.66, JOINTS[0]], top(np.array([0.42, 0.66, JOINTS[0]]))))
        spines.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle))))

    # Tail fin: forked, its lobes short and blunt.
    half = [(2.284, 0.0), (2.298, 0.034), (2.330, 0.078), (2.368, 0.114), (2.396, 0.138), (2.400, 0.150), (2.380, 0.160)]
    contour = [(d, -h) for d, h in half[::-1]] + half[1:]
    tips = along_contour(contour, 13)
    caudal = [((2.075, AXIS + 0.002 + h), (tip[0], AXIS + 0.002 + tip[1])) for h, tip in zip(np.linspace(-0.058, 0.058, 13), tips)]

    # Paired fins: p runs along the fin, q across it, the leading edge at +q. The pectoral fin is a rounded fan.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.034, -0.034, 11), along_contour(
        [(0.235, 0.088), (0.288, 0.076), (0.312, 0.040), (0.312, -0.004), (0.290, -0.050), (0.246, -0.084), (0.190, -0.096)], 11))]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.018, -0.018, 5), [(0.125, 0.034), (0.166, 0.022), (0.168, 0.000), (0.136, -0.024), (0.092, -0.032)])]
    return {
        "spines": Fin(spines, [0, 2, 6], pad=0.010, embed=0.03),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10, 12], pad=0.012, embed=0.05),
        "pectoral": Fin(pectoral, [0, 3, 7, 10], pad=0.012, embed=0.025),
        "pelvic": Fin(pelvic, [0, 2, 4], pad=0.010, embed=0.025),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pelvic fins sit on the
# throat, before the pectoral fins, as in all relatives of the Antarctic cods.
PECTORAL_ORIGIN = np.array([0.097, AXIS - 0.055, z(0.525)])
PECTORAL_ALONG = unit([0.42, -0.20, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.044, float(bot(0.45)) + 0.014, z(0.45)])
PELVIC_ALONG = unit([0.26, -0.40, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, -0.60, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", middle(0.62))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER + 0.01)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.575)), z(0.575)))
    for name, bones in HEM_BONES.items():
        for bone, parent, d in bones:
            model.bone(bone, parent, (0, float(HEMS[name]["edge"](d)), z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, 0.2), island="mouth")
        elif i == GILL_RING:                    # the open crease behind the gill cover
            if max(STEP[k], STEP[k + 1]) > 0:
                name = "crease" if k < 2 else "gills"
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            heights = [(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]
            mesh.add(points, [uv + corner for uv in flat], inside=(0, float(np.mean(heights)), float(np.mean([p[2] for p in points]))), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        body.add([tip[j] * (side, 1, 1) for j in (0, 1, 2, 3)], [loft.flat[0][j] + corner + (0.8, 0) for j in (0, 1, 2, 3)], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([tip[j] * (side, 1, 1) for j in (0, 3, 4, 7)], [loft.flat[0][j] + corner + (0.8, 0) for j in (0, 3, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. On the
    # midline nothing opens, so back and belly need one face each.
    left = np.array([-1, 1, 1])
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.010 + 0.40 * ring[:, 0].max()
        front = (ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, reach)
        flat = loft.flat[index] + corner
        on = np.array([reach * DENSITY, 0])     # it shows the skin just behind the joint
        for k in range(1, POINTS - 2):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] + on, flat[k], flat[k + 1], flat[k + 1] + on], inside=centre, island="skin", mirrored=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            mesh.add([front[k], ring[k], ring[k] * left, front[k] * left], [flat[k] + on, flat[k], flat[k], flat[k] + on], outward=(0, way, 0), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own whose tip stands out a little in front of the upper jaw.
    def jaw_ring(d, scale=1.0, tongue=0.012):
        lip, *below = chin_points(d, scale)
        drop = 0.0015 if scale > 1 else 0.0  # its hind end lies a hair outside the head, so that no seam shows
        return [(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *((px, py - drop, pz) for px, py, pz in below)]
    chin = Loft([jaw_ring(0.0, tongue=0.0), jaw_ring(0.085, 1.03), jaw_ring(MOUTH_CORNER + 0.004, 1.02)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([chin.rings[a][1:, 1].mean() for a in (i, i + 1)])), np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (1, 2, 3, 4)], [chin.flat[0][j] + chin_corner + (0.8, 0) for j in (1, 2, 3, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 1, 4)], [chin.flat[0][j] + chin_corner + (0.8, 0) for j in (1, 1, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: a low eight-sided dome on the flat of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 1, 3), (CORNER_RING + 1, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.007) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.011) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    for name, hem in HEMS.items():
        px, py = LAYOUT[name]
        cuts, way, edge = hem["cuts"], hem["way"], hem["edge"]
        inner_y = [float(edge(d)) - way * HEM_ROOT for d in cuts]
        outer_y = [float(edge(d)) + way * (max(hem_height(name, d + s) for s in (-0.04, 0.0, 0.04)) + 0.010) for d in cuts]
        high = max(inner_y + outer_y)
        pixel = lambda d, y: (px + (d - cuts[0]) * DENSITY, py + (high - y) * DENSITY)
        for i in range(len(cuts) - 1):
            bone = [b for b, _, d in HEM_BONES[name] if d <= cuts[i] + 0.01][-1]
            # The part on the tail reaches a little into the one before it, which hides the seam when the fin is lowered.
            lap = 0.014 if cuts[i] == JOINTS[1] else 0.0
            before = [y[i] - lap * (y[i + 1] - y[i]) / (cuts[i + 1] - cuts[i]) for y in (inner_y, outer_y)]
            quad = [(cuts[i] - lap, before[0]), (cuts[i + 1], inner_y[i + 1]), (cuts[i + 1], outer_y[i + 1]), (cuts[i] - lap, before[1])]
            model.mesh(bone).add([(0.0, y, z(d)) for d, y in quad], [pixel(*pq) for pq in quad], outward=(-1, 0, 0), island=name, attrs=quad)
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("spines", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"] * 1.30, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, parts


FAR_TOLERANCE = 0.0085
HEM_BONES = {"dorsal": [("dorsal_fin_2", "rear", HEMS["dorsal"]["cuts"][0]), ("dorsal_fin_3", "tail", JOINTS[1])],
             "anal": [("anal_fin", "rear", HEMS["anal"]["cuts"][0]), ("anal_fin_2", "tail", JOINTS[1])]}


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half. So the back is painted as dark as it is to appear, and
# the flanks close to white with a cool tint of blue and violet, which keeps the silver from turning grey.

# Colours by the ring coordinate: 0 the middle of the back, 4 the widest point, 7 the middle of the belly.
SHADES = ([0.0, 0.7, 1.2, 1.55, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.7, 5.4, 6.2, 7.0],
          [(88, 80, 84), (96, 87, 91), (112, 102, 110), (146, 130, 160), (182, 158, 216), (188, 180, 222), (196, 202, 230), (204, 213, 242), (212, 221, 250), (220, 229, 255),
           (228, 235, 255), (234, 240, 255), (240, 245, 255), (242, 246, 255)])
SCALE = (5.0, 4.0)  # texels


def unclipped(colour, limit=254):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in (1, 2, 3, 4, 5))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Thin silvery scales in rows along the fish, each with a tone of its own.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, rows - row
    slant = cx + 0.22 * (cy - 0.5)      # the dashes lean, so that the rows look woven
    chance = paintkit.cell_random(column, row, 5)

    colour = ramp(k + 0.22 * (noise(d * 9, k * 1.5, 1) - 0.5), *SHADES)
    flank = step(1.6, 2.2, k) * step(6.4, 5.6, k)
    # the silver changes softly between a colder and a warmer tone
    sheen = noise(d * 3.4, k * 0.7, 9)
    colour = mix(colour, (188, 200, 244), 0.45 * step(0.50, 0.22, sheen) * flank)
    colour = mix(colour, (232, 232, 254), 0.40 * step(0.52, 0.80, sheen) * flank)
    # scales: a darker hind edge, and a bright dash on many of them
    rim = (cx > 1 - 1.01 / SCALE[0]) | (cy > 1 - 1.01 / SCALE[1]) & (cx > 0.55)
    colour *= (1 - 0.10 * rim * flank)[..., None]
    dash = (slant > 0.20) & (slant < 0.80) & (cy > 0.25) & (cy < 0.8)
    colour = mix(colour, (254, 255, 255), (0.32 + 0.60 * step(0.55, 0.95, chance)) * dash * flank * step(2.7, 3.1, k) * step(0.45, 0.60, d))

    # Two paler lines run along the flank, each with a fine dark seam below it.
    for line, wide, strength in ((2.45, 0.17, 0.78), (3.60, 0.13, 0.72)):
        away = k - line
        run = step(0.50, 0.70, d) * step(2.06, 1.95, d)
        colour = mix(colour, (246, 250, 255), strength * run * (np.abs(away) < wide))
        colour = mix(colour, (140, 144, 178), 0.42 * run * (away >= wide) * (away < wide + 0.17))
    # The back is peppered with fine dark dots, in clusters of texels.
    dots = paintkit.cell_random(xs // 2, ys // 2, 21)
    colour = mix(colour, (56, 48, 54), 0.38 * (dots > 0.86) * step(2.0, 1.4, k))
    colour = mix(colour, (136, 124, 130), 0.14 * (dots < 0.20) * step(1.8, 1.2, k))
    # A row of dark points along the foot of the anal fin.
    colour = mix(colour, (104, 100, 116), 0.5 * (t > 0.93) * (t < 0.965) * (xs % 6 < 1) * (d > JOINTS[0]) * (d < 1.95))
    # the wall of the belly is silver-white and ends behind the vent in a violet shade
    colour = mix(colour, (246, 249, 255), 0.45 * step(0.86, 0.70, d) * step(4.0, 5.0, k))
    colour = mix(colour, (196, 192, 226), 0.30 * step(0.80, 0.88, d) * step(1.02, 0.92, d) * step(4.2, 5.0, k))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.30, 0.50, 0.75, 0.90, 1.0], [0.95, 1.0, 1.02, 1.0, 0.97, 0.98, 1.0])[..., None]
    # the shadow under the edge of the gill cover, the pale crease behind it
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (120, 120, 142), 0.50 * step(0.12, 0.02, behind) * (ring > GILL_RING) * step(1.8, 2.4, k) * step(6.4, 5.6, k))
    # a dusky bar at the root of the tail fin
    root = step(1.985, 2.045, d)
    colour = mix(colour, (96, 90, 104), 0.80 * root * (0.75 + 0.25 * noise(d * 40, y * 40, 23)))
    return unclipped(np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, xs, ys), colour))


# Edge of the preopercle, from behind the eye down and forward below it.
PREOPERCLE = [(0.352, AXIS + 0.070), (0.372, AXIS + 0.010), (0.368, AXIS - 0.050), (0.332, AXIS - 0.092), (0.262, AXIS - 0.096)]


def paint_head(y, d, k, ring, t, xs, ys):
    """Dusky crown and snout, glassy grey before the eye, bright silver cheek and gill cover."""
    fleck = noise(xs / 3, ys / 3, 2)
    crown = ramp(k, [0.0, 1.0, 2.2], [(79, 81, 89), (90, 93, 102), (116, 119, 131)])
    crown *= (1 + 0.12 * (fleck - 0.5))[..., None]
    plate = ramp(k, [2.6, 3.6, 5.0, 7.0], [(220, 227, 248), (232, 240, 255), (237, 244, 255), (233, 240, 255)])
    border = np.interp(d, [0.0, 0.16, 0.24, 0.34, 0.51], [AXIS + 0.0, AXIS + 0.055, AXIS + 0.085, AXIS + 0.094, AXIS + 0.100])
    head = mix(plate, crown, step(-0.010, 0.012, y - border + 0.010 * (fleck - 0.5)))
    # the snout before the eye: greyish, dark towards its tip
    muzzle = step(0.225, 0.165, d + 0.35 * (AXIS - 0.02 - y) * (y < AXIS - 0.02))
    head = mix(head, ramp(d, [0.0, 0.05, 0.10, 0.20], [(60, 61, 67), (81, 83, 91), (132, 135, 148), (180, 185, 203)]) * np.interp(k, [1.2, 3.2], [0.62, 1.0])[..., None], 0.92 * muzzle)
    head = mix(head, (49, 51, 56), 0.80 * (np.hypot((d - 0.115) / 1.4, y - AXIS - 0.028) < 0.0085))  # nostril

    line, where = paintkit.polyline_distance(d, y, PREOPERCLE)
    edge_d = np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    side = (y < border - 0.012) & (k < 6.3) & (d > 0.2)
    behind = side & (d > edge_d)
    # relief: the cheek falls away to the edge of the preopercle, the gill cover rises behind it
    head *= (1 - 0.13 * side * ~behind * step(0.040, 0.006, line))[..., None]
    head = mix(head, (134, 137, 152), 0.70 * side * (line < 0.0055))
    head = mix(head, (250, 255, 255), 0.75 * behind * (line >= 0.0055) * (line < 0.017))
    # silver of the gill cover: broken into large bright facets
    facet = noise(d * 22, y * 26, 4)
    head = mix(head, (249, 255, 255), 0.70 * behind * (facet > 0.56))
    head = mix(head, (196, 202, 223), 0.55 * behind * (facet < 0.36))
    head = mix(head, (217, 222, 242), 0.45 * side * ~behind * step(0.45, 0.70, noise(d * 14, y * 14, 8)))
    # hind edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (250, 255, 255), 0.55 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 6.3))
    head = mix(head, (116, 119, 131), 0.60 * (ring > GILL_RING - 0.075) * (k > 2.2) * (k < 6.0))
    # rays of the gill membrane under the throat
    head *= (1 - 0.07 * (t > 0.86) * (d > 0.26) * ((t * 24) % 1 < 0.4))[..., None]
    head = mix(head, (55, 56, 61), 0.55 * (d < MOUTH_CORNER) * (y < mouth(d) + 0.0088) * (k < WIDEST + 0.1))  # lip
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (110, 113, 124), 0.62 * step(1.26, 1.10, socket))
    return head


def paint_jaw(attrs):
    """The lower jaw: dusky at its tip and along the lip, grey to silver behind."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(d, [0.0, 0.04, 0.09, 0.17], [(61, 62, 67), (85, 86, 93), (148, 151, 163), (217, 222, 239)])
    colour = mix(colour, (243, 249, 255), 0.35 * step(2.0, 3.2, k) * step(0.05, 0.12, d))
    return mix(colour, (64, 65, 71), 0.45 * (k < 1.35))


def paint_eye(attrs):
    """A large eye: silver-white iris, dusky above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.1, 0.5, 0.95], [(247, 248, 255), (247, 248, 255), (230, 232, 240), (169, 168, 177)])
    colour = mix(colour, (203, 205, 209), 0.55 * (np.abs(radius - 0.60) < 0.045))
    colour = np.where((radius < 0.47)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.95)[..., None], (106, 101, 112), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.085)[..., None], (248, 251, 255), colour)
    return colour, radius <= 1.06


def paint_hem(name, attrs):
    """Second dorsal and anal fin: a glassy membrane, painted pale, with fine rays that lean back. The margin is
    notched between the rays, which keeps the long fin from looking like a solid sail."""
    d, y = attrs[..., 0], attrs[..., 1]
    hem = HEMS[name]
    height = (y - hem["edge"](d)) * hem["way"]
    foot = d - np.maximum(height, 0) * hem["lean"]      # where the ray through this point starts
    pitch = (hem["last"] - hem["first"]) / (hem["rays"] - 1)
    ray = (foot - hem["first"]) / pitch
    off = np.abs(ray - np.round(ray)) * pitch * DENSITY
    limit = hem_height(name, d)
    h = height / limit
    root, pale = ((143, 144, 151), (198, 201, 211)) if name == "dorsal" else ((191, 193, 203), (207, 209, 219))
    line = (125, 126, 132) if name == "dorsal" else (169, 171, 179)
    colour = mix(np.broadcast_to(np.array(root, float), (*d.shape, 3)), pale, step(0.0, 0.7, h))
    on_ray = off < 0.62
    colour = mix(colour, line, 0.45 * on_ray)
    keep = (h <= np.where(on_ray, 1.0, 0.86)) & (foot >= hem["first"] - 0.012) & (foot <= hem["last"] + 0.010)
    return colour, keep | (height < 0) & (d < hem["last"])


def notched(m, thickness, depth):
    return (m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))) | (m.ray < thickness) & (m.along <= 1.0)


def paint_spines(m):
    colour = ramp(m.along, [0.0, 1.0], [(137, 138, 146), (193, 195, 205)])
    return mix(colour, (115, 116, 122), 0.50 * (m.ray < 0.0046)), notched(m, 0.0046, 0.30)


def paint_caudal(m):
    """Dusky at its root, glassy behind, with a fine dusky hem."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 1.0], [(94, 94, 100), (130, 131, 138), (189, 191, 200), (200, 202, 212)])
    colour = mix(colour, (136, 138, 145), 0.50 * (m.ray < 0.0050))
    colour = mix(colour, (111, 112, 118), 0.35 * step(0.90, 0.96, np.abs(m.position - 0.5) * 2))
    return colour, notched(m, 0.0045, 0.10)


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(135, 137, 143), (145, 147, 154), (156, 157, 165)])
    colour = mix(colour, (114, 115, 121), 0.40 * step(0.15, 0.55, m.along) * (m.ray < 0.0055))
    return colour, notched(m, 0.0045, 0.10)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(120, 121, 127), (131, 132, 139), (138, 140, 146)])
    return mix(colour, (102, 103, 108), 0.40 * (m.ray < 0.0045)), notched(m, 0.0045, 0.12)


FIN_PAINTERS = {"spines": paint_spines, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (86, 75, 84)), ("gills", (141, 129, 148)), ("crease", (78, 72, 82))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = [(mask, *paint_eye(attrs))]
    for name in HEMS:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted.append((mask, *paint_hem(name, attrs)))
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted.append((mask, *painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))))
    for mask, part_colour, part_alpha in painted:
        colour[mask], alpha[mask] = part_colour[mask], part_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, share):
    """Lowers the fins on the midline to a share of their height. The foot of a long fin follows the slope of the
    body, so each part is also turned a little, which keeps the foot on the body and the parts together."""
    clip.hold("dorsal_fin_1", "scale", (1, share, 1))
    for name, bones in HEM_BONES.items():
        edge, end = HEMS[name]["edge"], HEMS[name]["cuts"][-1]
        for (bone, _, front), back in zip(bones, (JOINTS[1], end)):
            slope = float((edge(back) - edge(front)) / (back - front))
            clip.hold(bone, "scale", (1, share, 1))
            clip.hold(bone, "rotation", (float(np.degrees(np.arctan(slope) - np.arctan(slope * share))), 0, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: its fat carries it, so it hangs almost still in mid-water. The pectoral fins scull slowly and a faint
    # wave runs through the tail.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.4, 55), ("tail", 2.8, 110), ("caudal_fin", 4.5, 165)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 14 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two gentle beats a second, the wave growing towards the tail.
    swim = animkit.Clip(0.5, 16)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.0, 55), ("tail", 8.5, 112), ("caudal_fin", 11.5, 168)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * sine(phase, 1, 90)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 6, 0))
    fold(swim, 0.85)
    clips["swim"] = swim

    # Fleeing: six beats a second, the fins on the midline laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 9.5, 55), ("tail", 14.5, 112), ("caudal_fin", 18.5, 168)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 14, 0))
    fold(dart, 0.45)
    clips["dart"] = dart

    # Out of the water: on its side. Two bursts in which head and tail curl up off the ground and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.115 - AXIS + 0.15 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
    fold(flop, 0.5)
    clips["flop"] = flop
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
    if args.layout:
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE, {name: fin.size(DENSITY) for name, fin in fin_parts.items()})
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.75, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
