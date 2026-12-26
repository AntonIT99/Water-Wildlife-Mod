"""Chilean clingfish (Sicyases sanguineus): model, texture and animations.

    python tools/species/chilean_clingfish.py            writes the three asset files
    python tools/species/chilean_clingfish.py --layout   writes a texture that shows the layout instead

An adult of 16 cm total length at real size: 16 units to the block, so 2.56 units from the front of the upper lip to
the edge of the tail fin. Lengths below are `d`, units behind that front; heights are `y` above the rock the fish holds
on to. Proportions are measured on photographs of living fish on rocks, from the side and from above: greatest width 35 %
of the total length at a quarter of it, height 20 %, eye at 14 %, dorsal fin from 56 to 74 %, tail fin 17 %.

The lobe in front of the face is the upper lip, thick and smooth, set off from the snout by a deep pale groove. The
mouth opens under it. The sucker under the chest is one part on the bone `pelvic_left`; there is no `pelvic_right`.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chilean_clingfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 120       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 170
LENGTH = 2.56


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.70, 0.515, 0.022, 0.450),
    (0.88, 0.520, 0.022, 0.415),
    (1.06, 0.495, 0.024, 0.335),
    (1.28, 0.432, 0.036, 0.240),
    (1.58, 0.350, 0.058, 0.152),
    (1.92, 0.275, 0.082, 0.084),
    (2.14, 0.252, 0.096, 0.052),
    (2.30, 0.250, 0.098, 0.040),
])
JOINTS = (1.28, 1.92, 2.14)         # body | rear | tail | caudal fin
AXIS = 0.174                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.150), (0.94, 0.400), (1.00, 0.680), (0.86, 0.915), (0.48, 0.995)]
TAIL_SHAPE = [(0.42, 0.045), (0.78, 0.190), (0.98, 0.420), (0.97, 0.660), (0.72, 0.870), (0.40, 0.970)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile of
# the lip on the plane of symmetry; rings 0 to 2 are the lip, ring 3 is the edge of the snout that stands over it.
HEAD = [
    [(0.100, 0.000, 0.318), (0.062, 0.000, 0.300), (0.026, 0.000, 0.258), (0.004, 0.000, 0.200), (0.000, 0.000, 0.140),
     (0.034, 0.000, 0.068), (0.100, 0.000, 0.110), (0.160, 0.000, 0.120)],
    [(0.112, 0.000, 0.326), (0.088, 0.098, 0.310), (0.060, 0.158, 0.266), (0.045, 0.190, 0.200), (0.044, 0.202, 0.136),
     (0.074, 0.192, 0.062), (0.130, 0.080, 0.110), (0.170, 0.000, 0.120)],
    [(0.140, 0.000, 0.338), (0.140, 0.120, 0.322), (0.142, 0.210, 0.278), (0.150, 0.264, 0.210), (0.164, 0.288, 0.138),
     (0.190, 0.276, 0.060), (0.200, 0.120, 0.110), (0.200, 0.000, 0.120)],
    [(0.134, 0.000, 0.368), (0.136, 0.124, 0.354), (0.142, 0.222, 0.306), (0.156, 0.284, 0.234), (0.180, 0.312, 0.152),
     (0.212, 0.296, 0.058), (0.300, 0.160, 0.026), (0.320, 0.000, 0.022)],
    # in front of the eye and behind it: point 2 is the rim over the eye
    [(0.285, 0.000, 0.424), (0.285, 0.115, 0.426), (0.280, 0.222, 0.404), (0.290, 0.326, 0.278), (0.305, 0.368, 0.166),
     (0.330, 0.340, 0.056), (0.380, 0.190, 0.024), (0.390, 0.000, 0.021)],
    [(0.460, 0.000, 0.474), (0.460, 0.125, 0.474), (0.455, 0.252, 0.438), (0.460, 0.372, 0.312), (0.470, 0.420, 0.172),
     (0.485, 0.390, 0.054), (0.500, 0.220, 0.022), (0.500, 0.000, 0.021)],
    # the cheek, then the edge of the gill cover
    [(0.660, 0.000, 0.508), (0.660, 0.140, 0.504), (0.655, 0.278, 0.456), (0.660, 0.404, 0.326), (0.670, 0.452, 0.176),
     (0.670, 0.420, 0.054), (0.670, 0.240, 0.022), (0.670, 0.000, 0.021)],
    [(0.800, 0.000, 0.520), (0.800, 0.145, 0.512), (0.800, 0.285, 0.455), (0.828, 0.402, 0.330), (0.868, 0.448, 0.182),
     (0.850, 0.414, 0.052), (0.820, 0.235, 0.022), (0.800, 0.000, 0.021)],
]
STEP = (0.0, 0.0, 0.0, 0.026, 0.042, 0.034, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.03, 0.05, 0.08, 0.095, 0.095, 0.08, 0.05, 0.03)
    return [
        *head,
        shoulder,
        section([1.05, 1.05, 1.05, 1.07, 1.09, 1.07, 1.04, 1.02], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(1.58, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 7, 10, 12, 13
EYE = dict(d=0.368, radius=0.056)
EYE_RIM = 1.30  # the socket reaches this far beyond the eye itself
EYE_SIDES = 8
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The sucker, seen from below: the front disc with its broad pads, and the smaller hind disc joined to it.
DISC = dict(d=0.760, long=0.350, wide=0.310, rise=0.042)
DISC_SIDES = 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "back": (2, 150), "disc": (338, 2), "pectoral": (432, 2), "caudal": (338, 92), "dorsal": (404, 92), "anal": (404, 134),
          "jaw": (338, 160), "eye": (480, 60), "mouth": (470, 134), "gills": (480, 134), "teeth": (490, 134)}
TEETH = (15, 5)  # size of the row of teeth of one side
OWN_SECTORS = 3  # so many sectors of the left side, from the middle of the back, have texels of their own: seen from above, a mirrored pattern looks like an ink blot
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit

# The lower jaw: a short trough under the lip. Points: middle of the floor, upper edge of its lip, side of the chin, middle of the chin.
JAW = [
    [(0.100, 0.000, 0.066), (0.058, 0.000, 0.080), (0.066, 0.000, 0.040), (0.105, 0.000, 0.016)],
    [(0.140, 0.000, 0.056), (0.098, 0.155, 0.074), (0.108, 0.150, 0.036), (0.150, 0.000, 0.012)],
    [(0.300, 0.000, 0.044), (0.262, 0.284, 0.064), (0.312, 0.236, 0.022), (0.350, 0.000, 0.010)],
]
JAW_PIVOT = np.array([0.0, 0.060, z(0.300)])


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


PECTORAL_RAYS = 15


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(1.530, 0.412), (1.620, 0.442), (1.740, 0.440), (1.870, 0.410), (1.985, 0.358), (2.040, 0.315), (2.040, 0.288)], 9)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(1.430, 1.900, 9), tips)]
    tips = along_contour([(1.690, 0.012), (1.800, 0.004), (1.920, 0.010), (2.000, 0.036), (2.015, 0.070)], 7)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(1.580, 1.900, 7), tips)]
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.060), (LENGTH - 0.045, 0.108), (LENGTH - 0.105, 0.138), (LENGTH - 0.180, 0.142), (LENGTH - 0.260, 0.122)], 6)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((2.160, AXIS + 0.066 * s), t) for s, t in zip(np.linspace(-1, 1, 11), tips)]

    # The pectoral lies in a plane of its own: p runs along the fin, q across it, the leading edge at +q.
    turn = np.radians(np.linspace(64, -32, PECTORAL_RAYS))
    reach = np.interp(np.linspace(0, 1, PECTORAL_RAYS), [0.0, 0.15, 0.35, 0.55, 0.80, 1.0], [0.215, 0.270, 0.300, 0.305, 0.275, 0.210])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.100, -0.100, PECTORAL_RAYS), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 8], embed=0.04, pad=0.016),
        "anal": Fin(anal[::-1], [0, 2, 6], embed=0.03, pad=0.010),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10], embed=0.05, pad=0.016),
        "pectoral": Fin(pectoral, [0, 3, 7, 11, 14], embed=0.05, pad=0.016),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs down behind the gill cover, the fan stands off the body and its lower rays spread over the rock.
PECTORAL_ORIGIN = np.array([0.392, 0.180, z(0.900)])
PECTORAL_ALONG = unit([0.30, 0.02, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.55, 0.83, 0.10]), PECTORAL_ALONG))


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def make_loft():
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    for i in range(3):  # room for the groove between lip and snout, which is nearly upright
        loft.flat[i][:, 0] -= 4.0
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.25, 0))
    body = model.bone("body", "root", (0, 0.25, z(0.85)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", (0, top(1.43), z(1.43)))
    model.bone("anal_fin", "rear", (0, bot(1.58), z(1.58)))
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)
    disc = model.bone("pelvic_left", "body", (0, DISC["rise"], z(DISC["d"])))

    loft = make_loft()
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    upper = np.concatenate([flat[:OWN_SECTORS + 1] for flat in loft.flat])
    back_corner = np.array(LAYOUT["back"]) - upper.min(axis=0)

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        k = min(a[3] for a in attrs)
        if side < 0 and k < OWN_SECTORS and not borrowed:
            mesh.add(points, [uv + back_corner for uv in flat], inside=inside, island="back", attrs=attrs)
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:    # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            if 2 <= k <= 5:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        elif i == 2:                        # the groove: the edge of the snout looks forward over the lip
            mesh.add(points, [uv + corner for uv in flat], outward=(side * 0.4, 0.3, -1), island="skin", attrs=attrs, mirrored=side < 0)
        else:
            height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
            skin(mesh, points, flat, attrs, side, (0.0, height, float(np.mean([p[2] for p in points])) + (0.12 if i < 2 else 0.0)))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, sectors in ((FIRST_REAR, rear, range(0, 7)), (FIRST_TAIL, tail, range(0, 5)), (FIRST_CAUDAL, caudal, range(1, 5))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.02 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.72, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat[0] = sleeve.flat[1] - (3.0, 0.0)    # the colours right beside the joint, or a dark saddle would show in a pale gap
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            outward = (side * 0.7, 0, -0.8) if k == 1 else (0, -1, 0)
            jaw.add(points, [uv + chin_corner for uv in flat], outward=outward, island="jaw", attrs=attrs, mirrored=side < 0)

    # The strong front teeth of the upper jaw, just behind the edge of the lip.
    x0, y0 = LAYOUT["teeth"]
    for side in (1, -1):
        feet = [np.array([0, 0.078, z(0.046)]), np.array([side * 0.105, 0.076, z(0.062)])]
        body.add([feet[0], feet[1], feet[1] - (0, 0.026, -0.004), feet[0] - (0, 0.026, -0.004)], [(x0, y0), (x0 + TEETH[0], y0), (x0 + TEETH[0], y0 + TEETH[1]), (x0, y0 + TEETH[1])],
                 outward=(0, 0, -1), island="teeth", mirrored=side < 0)

    # Eyes: an eight-sided dome in the slope under the brow, looking sideways and up.
    corners = [loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))]
    centre, normal, _, _ = frame_of(corners)
    normal = normal if normal[0] > 0 else -normal
    spot = np.mean([corners[0], corners[1]], axis=0) * 0.60 + np.mean([corners[2], corners[3]], axis=0) * 0.40
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(EYE_SIDES) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.80, a, 0.034) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The sucker.
    disc_corner = np.array(LAYOUT["disc"]) + 1 + np.array([DISC["long"], DISC["wide"]]) * 1.10 * DENSITY

    def disc_point(j, share, y):
        angle = 2 * np.pi * (j + 0.5) / DISC_SIDES
        a, b = share * np.sin(angle), share * np.cos(angle)     # across, along
        return np.array([DISC["wide"] * a, y, z(DISC["d"]) + DISC["long"] * b]), disc_corner + DENSITY * np.array([DISC["long"] * b, DISC["wide"] * a]), (a, b)
    for j in range(DISC_SIDES):
        corners = [disc_point(j, 0.94, 0.0), disc_point(j + 1, 0.94, 0.0), disc_point(j + 1, 1.08, DISC["rise"]), disc_point(j, 1.08, DISC["rise"])]
        disc.add([p for p, _, _ in corners], [uv for _, uv, _ in corners], inside=(0, 0.02, z(DISC["d"])), island="disc", attrs=[a for _, _, a in corners])
    for quad in ((0, 1, 2, 3), (0, 3, 4, 9), (9, 4, 5, 8), (8, 5, 6, 7)):
        corners = [disc_point(j, 0.94, 0.0) for j in quad]
        disc.add([p for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(0, -1, 0), island="disc", attrs=[a for _, _, a in corners])

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.6, 0.8, -0.2), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.10, a, 0.020)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw", "pelvic_left"), tolerance=0.015)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. Flanks get less light in
# the game than the broad back, so they are painted lighter than they are to appear.

BACK, FLANK, EDGE, BELLY = (126, 109, 74), (152, 132, 90), (178, 148, 110), (238, 210, 184)
DARK, BLACK, SAND, PALE = (70, 57, 41), (42, 35, 29), (182, 162, 114), (220, 204, 158)
RUST = (138, 84, 58)
LIP_TOP, LIP_FRONT, LIP_EDGE = (118, 98, 68), (158, 130, 92), (200, 146, 120)
GROOVE, GROOVE_DEEP = (214, 190, 164), (72, 48, 40)
FIN_DARK, FIN_RAY, FIN_PALE = (62, 56, 44), (138, 122, 78), (206, 188, 128)
MOUTH, GILLS = (176, 96, 92), (74, 46, 38)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def marble(a, b, size, seed, line=0.5):
    """Smooth, wandering value 0..1 for a marbled pattern with features about `size` wide."""
    wa, wb = a + size * 1.1 * (noise(a / size / 2.3, b / size / 2.3, seed + 5) - 0.5), b + size * 1.1 * (noise(a / size / 2.3, b / size / 2.3, seed + 6) - 0.5)
    return 0.68 * noise(wa / size, wb / size, seed) + 0.32 * noise(wa / size * 2.1, wb / size * 2.1, seed + 1)


def paint_skin(mask, attrs, eye, left=False):
    """The skin of the right side and of both flanks, or with `left` the upper left side, whose pattern goes on from the right
    across the middle of the back and passes into that of the flank at its lower edge."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(girths())), girths())
    arc = t * girth                                      # distance from the middle of the back along the skin
    own = step(2.9, 2.0, k) if left else 0.0

    def field(pattern):
        """A pattern at every place of the skin; it takes the length and the distance from the middle of the back, negative on the left."""
        return pattern(d, arc) * (1 - own) + pattern(d, -arc) * own if left else pattern(d, arc)
    wander = field(lambda a, b: noise(a * 5, b * 5, 11)) - 0.5

    under = step(0.60, 0.68, t + 0.08 * wander) * step(2.10, 1.60, d) + step(0.80, 0.92, t) * step(1.60, 2.10, d)
    colour = ramp(np.clip(t + 0.06 * wander, 0, 1), [0.0, 0.25, 0.50, 0.62], [BACK, BACK, FLANK, EDGE])
    colour = mix(colour, RUST, 0.40 * step(0.50, 0.72, field(lambda a, b: noise(a * 4.2 + 2, b * 4.2, 21))) * step(1.5, 1.2, d))

    # The marbling: dark islands and pale sandy veins, over broader lighter and darker clouds.
    cloud = field(lambda a, b: marble(a, b, 0.22, 31))
    veins = field(lambda a, b: marble(a, b, 0.036, 41))
    colour = mix(colour, DARK, 0.36 * step(0.50, 0.66, cloud))
    colour = mix(colour, SAND, 0.30 * step(0.46, 0.32, cloud))

    # Dark saddles over the hind body with pale bars between them, down to the barred tail. The marbling runs over both.
    ragged = field(lambda a, b: 0.11 * (noise(a * 8, b * 8, 51) - 0.5) + 0.07 * (noise(a * 21, b * 21, 52) - 0.5))
    at = d - 0.18 * arc + ragged
    for centre, half, down, strength in ((0.84, 0.045, 0.17, 0.60), (1.15, 0.070, 0.26, 0.88), (1.47, 0.055, 0.24, 0.80), (1.70, 0.045, 0.30, 0.80), (1.90, 0.042, 0.30, 0.85), (2.07, 0.036, 0.30, 0.85)):
        colour = mix(colour, BLACK, strength * step(half + 0.008, half - 0.008, np.abs(at - centre)) * step(down + 0.02, down - 0.02, arc + 2 * ragged))
    for centre, half, down, strength in ((1.29, 0.036, 0.24, 0.70), (1.59, 0.030, 0.30, 0.62), (1.80, 0.026, 0.30, 0.66), (1.985, 0.024, 0.30, 0.70), (2.14, 0.020, 0.30, 0.65)):
        colour = mix(colour, PALE, strength * step(half + 0.008, half - 0.008, np.abs(at - centre)) * step(down + 0.02, down - 0.02, arc + 2 * ragged))
    veined = np.interp(d, [1.05, 1.35], [1.0, 0.55])       # finer and weaker over the bars
    colour = mix(colour, DARK, 0.60 * veined * step(0.535, 0.565, veins))
    colour = mix(colour, SAND, 0.55 * veined * step(0.415, 0.385, veins))
    specks = field(lambda a, b: noise(a * 46, b * 46, 43))
    colour = mix(colour, PALE, 0.38 * step(0.80, 0.84, specks))

    # Pale bar between the eyes and fine, broken pale lines that run from the eye over the cheek.
    colour = mix(colour, PALE, 0.55 * step(0.020, 0.010, np.abs(d - 0.335 + 0.5 * ragged)) * step(0.17, 0.13, arc) * (specks > 0.30))
    eye_d, eye_arc = eye
    dd, da = d - eye_d, arc - eye_arc
    away, angle = np.hypot(dd, da), np.degrees(np.arctan2(da, dd))
    lines = np.zeros(mask.shape)
    for way, first, last in ((-28, 0.10, 0.26), (-6, 0.09, 0.34), (16, 0.10, 0.40), (38, 0.09, 0.36), (62, 0.10, 0.28), (90, 0.09, 0.22), (122, 0.09, 0.18)):
        bend = way + 44 * (noise(away * 9, 0 * away + way, 61) - 0.5)
        broken = noise(away * 22, 0 * away + 3 * way, 62) > 0.36
        lines = np.maximum(lines, (np.abs(angle - bend) * np.pi / 180 * away < 0.0055) * (away > first) * step(last, last - 0.10, away) * broken)
    colour = mix(colour, PALE, 0.48 * lines * (1 - under))
    colour = mix(colour, DARK, 0.40 * step(0.105, 0.080, away))     # the dark skin round the eye
    nostril = np.hypot(d - 0.225, arc - 0.215)
    colour = mix(colour, PALE, 0.62 * (nostril < 0.027))
    colour = mix(colour, BLACK, 0.95 * (nostril < 0.0135))

    # Under side: naked pale skin, pinkish, with a few faint clouds.
    belly = mix(np.broadcast_to(np.asarray(BELLY, float), colour.shape), (228, 184, 162), 0.55 * step(0.45, 0.65, noise(d * 6, arc * 6, 71)))
    colour = mix(colour, belly, under)

    # The upper lip: smooth and fleshy, of the colour of the head but plainer, rosy only along its lower edge.
    lip = step(2.02, 1.98, ring)
    flesh = ramp(k, [0.0, 2.0, 4.0, 4.6, 5.0], [LIP_TOP, LIP_TOP, LIP_FRONT, LIP_FRONT, LIP_EDGE])
    # Ring 0 is a profile, so here the pattern goes by the width and the height of the place.
    flesh = mix(flesh, DARK, 0.26 * step(0.52, 0.58, marble(x, y, 0.038, 81)) * step(4.8, 4.2, k))
    flesh = mix(flesh, SAND, 0.26 * step(0.42, 0.38, marble(x, y, 0.030, 83)) * step(4.8, 4.2, k))
    colour = mix(colour, flesh, lip)
    groove = (ring > 1.98) & (ring < 3.02)
    colour[groove] = mix(np.broadcast_to(np.asarray(GROOVE, float), colour.shape), GROOVE_DEEP, step(2.72, 2.50, ring))[groove]
    colour = mix(colour, DARK, 0.45 * step(1.70, 1.97, ring) * lip)     # shade where the lip dives under the snout

    # Form, the same on both sides; the edge of the gill cover, the shade behind it.
    colour = colour * (1 + (1 - under) * (np.interp(k, [0, 1, 2, 3, 4, 5, 7], [0.96, 0.98, 1.0, 1.14, 1.26, 1.34, 1.0]) - 1))[..., None]
    gill = np.interp(k, [2.0, 3.0, 5.0], [0.0, 1.0, 1.0])
    colour = mix(colour, PALE, 0.30 * gill * step(6.80, 6.92, ring) * (ring <= 7.001))
    return mix(colour, BLACK, 0.45 * gill * step(8.35, 8.0, ring) * (ring >= 7.999) * (1 - under))


def paint_jaw(attrs):
    k, d = attrs[..., 3], attrs[..., 2] + LENGTH / 2
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(232, 184, 164), (196, 144, 122), (206, 158, 134), BELLY])
    return colour * (0.95 + 0.10 * noise(d * 20, k * 3, 91))[..., None]


def paint_eye(attrs):
    """Amber iris with a dark, slightly lying pupil in a pale ring; round it the skin of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.asarray(FLANK, float), (*r.shape, 3)).copy()
    colour = mix(colour, DARK, 0.55 * (noise(a * 60, b * 60, 95) > 0.5))
    colour[r < 1.02] = (188, 168, 118)
    colour[r < 0.88] = (172, 114, 62)
    colour = mix(colour, (104, 66, 46), 0.65 * (r < 0.88) * step(0.1, 0.5, b / EYE["radius"]))
    pupil = np.hypot(a / 1.35, b) / EYE["radius"]
    colour[pupil < 0.52] = (218, 180, 100)
    colour[pupil < 0.42] = (18, 18, 22)
    colour[np.hypot(a + 0.014, b - 0.014) < 0.006] = (214, 220, 214)
    return colour


def paint_disc(a, b):
    """The double sucker: a fleshy fringed rim, a broad front pad with flat papillae, a hollow, and the smaller hind disc."""
    r = np.hypot(a, b)
    angle = np.arctan2(a, b)
    colour = ramp(r, [0.0, 0.55, 0.80, 0.94, 1.08], [(214, 150, 134), (224, 164, 146), (240, 196, 174), (246, 210, 188), (222, 176, 150)])
    rays = np.abs((angle * 40 / (2 * np.pi)) % 1 - 0.5)
    colour = mix(colour, (190, 128, 112), 0.45 * (rays < 0.13) * step(0.80, 0.84, r))       # the fringe of soft rays
    pads = ((r > 0.52) & (r < 0.80) & (b < 0.30)) | ((np.hypot(a / 0.62, (b - 0.48) / 0.36) < 1) & (np.hypot(a / 0.40, (b - 0.46) / 0.20) > 1))
    tiles = cell_random(np.floor(a * DISC["wide"] * 34), np.floor(b * DISC["long"] * 34), 97)
    colour = mix(colour, (250, 222, 202), 0.75 * pads * (0.5 + 0.5 * tiles))
    seam = np.abs(np.hypot(a / 0.68, (b - 0.50) / 0.42) - 1) < 0.07                          # where the two discs meet
    return mix(colour, (166, 100, 92), 0.60 * seam * (b < 0.60) * (r < 0.84))


def within(p, q, fin):
    """Whether a place lies between the first and the last ray and the line of the tips."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(name, m, p, q):
    """Dusky skin over lighter rays, with loose pale bars; the tail fin barred and edged like the stalk, its edge pale."""
    bars, slant, seed = dict(dorsal=(2.2, 1.6, 201), anal=(1.8, 1.0, 202), caudal=(3.0, 0.0, 203), pectoral=(3.2, 0.5, 204))[name]
    # Every ray carries its own marks, a little out of step with the next, so that the bars stay broken.
    own = np.floor(m.position * (m.count - 1) + 0.5)
    phase = m.along * bars + slant * m.position + 0.75 * (cell_random(own, 0 * own, seed) - 0.5)
    pale = (phase - np.floor(phase) < 0.30 + 0.35 * cell_random(own, np.floor(phase), seed + 1)) * (0.5 + 0.5 * cell_random(own, np.floor(phase), seed + 2))
    colour = mix(np.broadcast_to(np.asarray(FIN_DARK, float), (*p.shape, 3)), FIN_RAY, (0.62 if name == "pectoral" else 0.80) * pale)
    if name == "caudal":
        colour = mix(colour, PALE, 0.55 * step(0.16, 0.06, m.along))        # the last pale bar of the stalk
    ray = m.ray < 0.0065
    colour = mix(colour, FIN_PALE, (0.12 + 0.24 * pale) * ray)
    colour = mix(colour, FIN_PALE, 0.65 * step(0.90, 0.95, m.along))
    if name == "pectoral":
        colour = mix(colour, FLANK, 0.85 * step(0.24, 0.10, m.along))       # the fleshy base
        colour = mix(colour, DARK, 0.5 * step(0.24, 0.10, m.along) * (noise(p * 30, q * 30, 210) > 0.55))
    notch = dict(dorsal=0.08, anal=0.10, caudal=0.05, pectoral=0.12)[name]
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)


def paint(model, parts):
    faces = model.faces()
    loft = make_loft()
    ys = [loft.rings[4][2], loft.rings[5][2], loft.rings[4][3], loft.rings[5][3]]
    arcs = [Loft.share(loft.rings[i])[k] * girths()[i] for i, k in ((4, 2), (5, 2), (4, 3), (5, 3))]
    weights = np.array([0.3, 0.3, 0.2, 0.2])
    eye = float(np.dot(weights, [p[2] + LENGTH / 2 for p in ys])), float(np.dot(weights, arcs))

    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, a: paint_skin(mask, a, eye)), ("back", lambda mask, a: paint_skin(mask, a, eye, left=True)), ("jaw", lambda mask, a: paint_jaw(a)),
                          ("disc", lambda mask, a: paint_disc(a[..., 0], a[..., 1]))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", GILLS)):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    px, py = LAYOUT["teeth"]
    for row in range(TEETH[1]):
        for column in range(TEETH[0]):
            if column % 3 != 2 or row < 2:      # incisors, two texels wide, with gaps between their edges
                colour[py + row, px + column], alpha[py + row, px + column] = ((238, 226, 196) if column % 3 != 2 else (170, 140, 116)), True
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(p, q, fin.rays), p, q)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    breath = lambda phase, cycles, lag: max(0.0, animkit.sine(phase, cycles, lag)) ** 1.5

    # Sitting on the rock, held by the sucker: mouth and cheeks breathe, the pectorals ripple.
    idle = animkit.Clip(3.0, 36)
    idle.rotate("jaw", lambda phase: (5.0 * breath(phase, 2, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.022 * breath(phase, 2, 70), 1, 1))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (3 + 5 * animkit.sine(phase, 1, 30 * s)), s * 3 * animkit.sine(phase, 1, 90)))
    animkit.yaw_wave(idle, [("rear", 1.5, 0), ("tail", 3.0, 50), ("caudal_fin", 5.0, 100)])
    clips["idle"] = idle

    # The heavy head hardly swings; the thin tail does the work, two beats a second.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 10.0, 50), ("tail", 14.0, 105), ("caudal_fin", 15.0, 165)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 14 * animkit.sine(phase, 2)), s * (2 + 10 * animkit.sine(phase, 2, 90))))
    swim.track("root", "position", lambda phase: (0, 0.03 + 0.015 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal and anal fin laid down, pectorals pressed to the body.
    dart = animkit.Clip(0.1667, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 15.0, 50), ("tail", 18.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, 0))
        dart.hold(f"pectoral_{side}", "scale", (1, 0.75, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_2", "rotation", (-6, 0, 0))   # so that the lower fin still follows the falling back
    dart.hold("anal_fin", "scale", (1, 0.70, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: the tail beats in two bursts, then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.20 + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -18), ("tail", -22), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (8 + 14 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -44, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 10 - 24 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holding on to a rock above the water: slow breath, the tail curled to its left against the rock; once in the loop
    # it shifts a little on its sucker and the tail follows.
    climb = animkit.Clip(3.0, 48)
    shift = lambda phase, lag=0.0: np.interp((phase - lag) % 1.0, [0.0, 0.50, 0.58, 0.80, 0.92, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    climb.rotate("jaw", lambda phase: (5.0 * breath(phase, 1, 0), 0, 0))
    climb.track("body", "scale", lambda phase: (1 + 0.028 * breath(phase, 1, 60), 1, 1))
    climb.rotate("body", lambda phase: (0, 2.5 * shift(phase), 0))
    climb.track("root", "position", lambda phase: (0, 0, -0.025 * shift(phase)))
    for bone, held, moved, lag in (("rear", 11, -3, 0.02), ("tail", 17, -5, 0.05), ("caudal_fin", 15, -7, 0.08)):
        climb.rotate(bone, lambda phase, h=held, m=moved, l=lag: (0, h + m * shift(phase, l) + 0.8 * animkit.sine(phase, 1, 400 * l), 0))
    for side, sign in (("right", 1), ("left", -1)):
        climb.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 - 8 * shift(phase, 0.01)), 0))
    clips["climb"] = climb
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                points = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), points.min(axis=0).round(3), points.max(axis=0).round(3))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
