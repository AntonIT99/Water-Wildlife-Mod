"""Smooth-head blobfish (Psychrolutes marcidus): model, texture and animations, as it looks alive in the deep sea.

    python tools/species/blobfish.py            writes the three asset files
    python tools/species/blobfish.py --layout   writes a texture that shows the layout instead

An adult of 26 cm total length at real size: 16 units to the block, so 4.16 units from the upper lip to the edge of the
tail fin. Lengths below are `d`, units behind that lip; heights are `y` above the tips of the pelvic fins. The outline
and every fin are measured on the published drawing of an undamaged fish from the side: head 33 % of the total length,
greatest depth 26 %, tail stalk 6 to 7 %, dorsal fin from 31 to 78 %, anal fin from 50 to 76 %, tail fin 18 %. The course of the width is
that of a preserved fish from above. Out of water that one has sagged to 42 % of its length; the water that bears a
living one keeps it rounder, so the model has 33 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "blobfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 88        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 130
LENGTH = 4.16


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.90, 1.270, 0.235, 0.690),
    (1.27, 1.345, 0.235, 0.670),
    (1.54, 1.285, 0.240, 0.575),
    (1.72, 1.225, 0.262, 0.510),
    (2.04, 1.120, 0.350, 0.410),
    (2.45, 0.985, 0.425, 0.305),
    (2.82, 0.880, 0.495, 0.225),
    (3.22, 0.835, 0.548, 0.150),
    (3.45, 0.840, 0.550, 0.105),
])
JOINTS = (2.24, 3.02, 3.42)         # body | rear | tail | caudal fin
AXIS = 0.695                        # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Full and round, as soft as a filled bag.
BODY_SHAPE = [(0.36, 0.028), (0.69, 0.135), (0.91, 0.305), (1.00, 0.520), (0.92, 0.740), (0.71, 0.905), (0.38, 0.982)]
TAIL_SHAPE = [(0.40, 0.045), (0.73, 0.150), (0.93, 0.310), (1.00, 0.500), (0.93, 0.690), (0.73, 0.850), (0.40, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the snout on the plane of
# symmetry. On rings 0 to 3 the upper jaw has a crease (4), a thick rolled lip (5) and its lower edge (6), which falls
# all the way to the corner of the mouth: that is the grumpy look.
HEAD = [
    [(0.170, 0.000, 0.935), (0.108, 0.000, 0.880), (0.062, 0.000, 0.815), (0.036, 0.000, 0.750), (0.050, 0.000, 0.695),
     (0.000, 0.000, 0.650), (0.030, 0.000, 0.575), (0.100, 0.000, 0.590), (0.160, 0.000, 0.600)],
    [(0.235, 0.000, 0.985), (0.215, 0.115, 0.965), (0.170, 0.215, 0.900), (0.120, 0.275, 0.800), (0.118, 0.300, 0.690),
     (0.055, 0.320, 0.628), (0.085, 0.305, 0.548), (0.130, 0.150, 0.575), (0.180, 0.000, 0.590)],
    [(0.375, 0.000, 1.075), (0.360, 0.165, 1.055), (0.320, 0.315, 0.975), (0.275, 0.420, 0.820), (0.275, 0.455, 0.655),
     (0.220, 0.468, 0.562), (0.250, 0.440, 0.478), (0.280, 0.220, 0.530), (0.310, 0.000, 0.550)],
    [(0.530, 0.000, 1.150), (0.525, 0.200, 1.125), (0.500, 0.385, 1.030), (0.470, 0.515, 0.850), (0.460, 0.560, 0.625),
     (0.420, 0.555, 0.475), (0.440, 0.520, 0.395), (0.420, 0.260, 0.450), (0.420, 0.000, 0.470)],
    # behind the corner of the mouth: the last points are the throat
    [(0.720, 0.000, 1.215), (0.720, 0.250, 1.188), (0.700, 0.462, 1.085), (0.675, 0.595, 0.885), (0.655, 0.635, 0.650),
     (0.610, 0.605, 0.450), (0.550, 0.500, 0.325), (0.500, 0.280, 0.265), (0.470, 0.000, 0.255)],
    [(0.970, 0.000, 1.285), (0.970, 0.275, 1.258), (0.960, 0.505, 1.150), (0.945, 0.643, 0.930), (0.930, 0.690, 0.670),
     (0.890, 0.655, 0.445), (0.810, 0.525, 0.292), (0.740, 0.300, 0.243), (0.700, 0.000, 0.237)],
    # the edge of the gill cover, with its flap at the top
    [(1.250, 0.000, 1.342), (1.250, 0.270, 1.312), (1.290, 0.495, 1.195), (1.415, 0.625, 1.020), (1.290, 0.690, 0.710),
     (1.180, 0.662, 0.455), (1.050, 0.528, 0.283), (0.960, 0.302, 0.237), (0.920, 0.000, 0.232)],
]
STEP = (0.0, 0.0, 0.0, 0.055, 0.060, 0.052, 0.036, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.05, 0.08, 0.12, 0.14, 0.15, 0.14, 0.12, 0.08, 0.05)
    return [
        *head,
        shoulder,
        section([1.56, 1.56, 1.58, 1.66, 1.62, 1.54, 1.46, 1.40, 1.38], BODY_SHAPE),
        section([1.90, 1.90, 1.90, 1.92, 1.92, 1.88, 1.84, 1.81, 1.80], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.62, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 10, 12, 13
EYE = dict(d=0.435, y=0.915, radius=0.106)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (420, 2), "caudal": (424, 124), "dorsal_1": (2, 187), "dorsal_2": (104, 187),
          "anal": (214, 187), "pelvic": (346, 130), "jaw": (344, 20), "eye": (346, 2), "mouth": (384, 4), "gills": (396, 4)}
PATCH = 6       # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


PECTORAL_RAYS = 17


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long fin: the spines in front make a fleshy hump, a shallow dip follows, then the soft part. It is parted
    # between two rays, near the joint of the body, and both parts hold the ray at the cut.
    tips = along_contour([(1.300, 1.375), (1.370, 1.440), (1.500, 1.515), (1.640, 1.540), (1.780, 1.500), (1.930, 1.400), (2.060, 1.345),
                          (2.250, 1.350), (2.500, 1.360), (2.760, 1.345), (2.980, 1.290), (3.160, 1.190), (3.290, 1.060), (3.350, 0.955), (3.330, 0.885)], 27)
    bases = np.concatenate([np.linspace(1.270, 2.200, 13), np.linspace(2.200, 3.240, 15)[1:]])
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    tips = along_contour([(2.200, 0.280), (2.330, 0.215), (2.520, 0.185), (2.800, 0.180), (3.030, 0.210), (3.180, 0.290), (3.235, 0.390), (3.200, 0.480)], 13)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(2.080, 3.130, 13), tips)]

    # Tail fin: small, its edge rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.010, 0.11), (LENGTH - 0.045, 0.20), (LENGTH - 0.120, 0.255), (LENGTH - 0.240, 0.268), (LENGTH - 0.360, 0.250)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.44, AXIS + 0.140 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `add_pectoral` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [32, -52]))
    reach = np.interp(share, [0.0, 0.10, 0.25, 0.45, 0.65, 0.85, 1.0], [0.66, 0.78, 0.86, 0.84, 0.72, 0.52, 0.34])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.31, -0.31, PECTORAL_RAYS), turn, reach)]
    pelvic = [((0.0, q), tip) for q, tip in zip((0.036, 0.0, -0.036), ((0.37, 0.070), (0.43, 0.010), (0.33, -0.050)))]
    return {
        "dorsal_1": Fin(dorsal[:13], [0, 2, 4, 7, 10, 12], embed=0.07, pad=0.018),
        "dorsal_2": Fin(dorsal[12:], [0, 3, 6, 9, 12, 14], embed=0.06, pad=0.018),
        "anal": Fin(anal[::-1], [0, 2, 5, 9, 12], embed=0.06, pad=0.018),
        "caudal": Fin(caudal, [0, 2, 5, 7, 10, 12], embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 5, 9, 13, 16], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2], embed=0.05, pad=0.018),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs from the shoulder down and forwards to the throat, just behind the gill cover.
# From the highest ray to the lowest: where its foot is, and which way it points.
PECTORAL_SHARE = [0.0, 0.35, 0.7, 1.0]
PECTORAL_FOOT = np.array([(0.600, 0.800, z(1.375)), (0.605, 0.600, z(1.290)), (0.560, 0.420, z(1.190)), (0.450, 0.290, z(1.100))])
PECTORAL_WAY = np.array([(0.42, 0.24, 0.88), (0.56, 0.02, 0.83), (0.68, -0.16, 0.72), (0.70, -0.22, 0.62)])
PECTORAL_ORIGIN = np.array([0.585, 0.560, z(1.270)])
GROUND = 0.020
# The tiny pelvics hang under the throat.
PELVIC_ORIGIN = np.array([0.130, 0.250, z(1.080)])
PELVIC_ALONG = unit([0.20, -0.56, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, 0.70, 0.30]), PELVIC_ALONG))

# The lower jaw, a trough a little shorter than the upper jaw. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.160, 0.000, 0.520), (0.085, 0.000, 0.582), (0.022, 0.000, 0.505), (0.065, 0.000, 0.440), (0.105, 0.000, 0.392), (0.165, 0.000, 0.350)],
    [(0.200, 0.000, 0.490), (0.135, 0.270, 0.553), (0.076, 0.312, 0.472), (0.115, 0.288, 0.408), (0.170, 0.205, 0.350), (0.235, 0.000, 0.303)],
    [(0.310, 0.000, 0.430), (0.285, 0.405, 0.482), (0.240, 0.450, 0.398), (0.275, 0.415, 0.335), (0.330, 0.275, 0.282), (0.370, 0.000, 0.264)],
    [(0.560, 0.000, 0.330), (0.500, 0.495, 0.392), (0.475, 0.522, 0.335), (0.510, 0.480, 0.298), (0.560, 0.290, 0.262), (0.580, 0.000, 0.254)],
]
JAW_PIVOT = np.array([0.0, 0.400, z(0.560)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.72, 0))
    body = model.bone("body", "root", (0, 0.72, z(1.45)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.30), z(1.30)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.24), z(2.24)))
    model.bone("anal_fin", "rear", (0, bot(2.24), z(2.24)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    for k, move in enumerate(((-1.0, -17.5), (0.0, -11.0), (0.0, -7.0), (0.0, -3.0))):
        loft.flat[0][k] += move
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.1 if i < MOUTH_RINGS else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(0, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.05))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: an eight-sided dome high on the side of the head, looking sideways and a little up.
    corners = [loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))]
    centre, normal, _, _ = frame_of(corners)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.052) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.6, 0.6, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 0.90, a, 0.036)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0145)
    # The thick lower lip and the chin make the face, so they stay, as a wedge of a few faces.
    far = model.far["jaw"]
    for k, m in ((1, 3), (3, 5)):
        for i, j in ((0, 1), (1, 3)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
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


def add_pectoral(mesh, fin, left):
    """The pectoral stands off the body like a stubby wing, its long base curving forwards under the throat."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        share = ray / (PECTORAL_RAYS - 1)
        foot, way = (np.array([np.interp(share, PECTORAL_SHARE, table[:, i]) for i in range(3)]) for table in (PECTORAL_FOOT, PECTORAL_WAY))
        base, tip = fin.rays[ray]
        reach = np.linalg.norm(np.asarray(pq) - base) * (-1 if np.dot(np.asarray(pq) - base, tip - base) < 0 else 1)
        point = foot + unit(way) * reach
        return np.maximum(point, (-9, GROUND, -9))

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.8, 0.5, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get
# the least light in the game, so colours are painted lighter than they are to appear.

# From the middle of the back to the middle of the belly.
SKIN = [(164, 136, 134), (174, 144, 142), (194, 161, 158), (218, 181, 176), (226, 188, 182), (230, 196, 189), (230, 203, 195)]
SKIN_AT = [0.0, 0.14, 0.30, 0.46, 0.62, 0.80, 1.0]
DUSK = (128, 104, 106)      # brownish grey that clouds the back
DEEP = (92, 70, 76)         # creases and pores
ROSE = (222, 160, 158)      # where the flesh shines through
PALE = (252, 230, 222)      # thin, translucent skin
MEMBRANE, RAY, EDGE = (250, 212, 206), (194, 155, 156), (166, 131, 134)
LIP_COLOURS = [(160, 126, 127), (208, 169, 164), (232, 198, 190), (222, 182, 176), (152, 116, 119)]
MOUTH, GILLS = (112, 70, 76), (126, 88, 92)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the fish."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def cloud(a, b, size, seed):
    """Two octaves of noise 0..1 with patches about `size` wide, turned and bent so that they do not follow the net of the noise."""
    a, b = 0.80 * a - 0.60 * b, 0.60 * a + 0.80 * b
    a, b = a + 0.6 * size * (noise(a / size * 1.4, b / size * 1.4, seed + 2) - 0.5), b + 0.6 * size * (noise(a / size * 1.4, b / size * 1.4, seed + 3) - 0.5)
    return 0.65 * noise(a / size, b / size, seed) + 0.35 * noise(a / size * 2.3, b / size * 2.3, seed + 1)


# Pores of the head: place seen from the side, `d` and `y`.
PORES = [(0.185, 0.870), (0.250, 0.720), (0.375, 0.705), (0.520, 0.735), (0.660, 0.830), (0.700, 0.980), (0.640, 0.560), (0.780, 0.450)]
# Soft folds of the loose skin over cheek and gill cover.
FOLDS = [[(0.690, 0.600), (0.760, 0.520), (0.780, 0.430), (0.740, 0.340)], [(1.120, 0.930), (1.085, 0.780), (1.040, 0.620), (0.970, 0.480), (0.890, 0.370)]]


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    # On the front of the snout the way sideways counts, not the length.
    along = d + 0.9 * x * step(0.75, 0.25, d)
    bd, bs, bt, by = block(along), block(arc), block(t), block(y)

    wave = 0.16 * (cloud(bd, bs, 0.42, 1) - 0.5)
    colour = ramp(np.clip(bt + wave, 0, 1), SKIN_AT, SKIN)

    # Mottling in large, soft patches: dusky on the back, rosy and pale on the flanks.
    dusk = step(0.50, 0.66, cloud(bd, bs, 0.30, 10)) * step(0.62, 0.30, bt)
    colour = mix(colour, DUSK, 0.50 * dusk)
    colour = mix(colour, DUSK, 0.26 * step(0.56, 0.68, cloud(bd, bs, 0.17, 14)) * step(0.86, 0.60, bt))
    colour = mix(colour, ROSE, 0.42 * step(0.50, 0.66, cloud(bd, bs, 0.36, 20)) * step(0.20, 0.42, bt))
    colour = mix(colour, PALE, 0.42 * step(0.56, 0.68, cloud(bd, bs, 0.22, 30)) * step(0.10, 0.36, bt))
    # a sprinkle of fine dark dots, denser on the back
    grain = paintkit.cell_random(np.floor(along * DENSITY / 2), np.floor(arc * DENSITY / 2), 40)
    colour = mix(colour, DUSK, 0.26 * (grain > 0.975 + 0.025 * step(0.2, 0.6, bt)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 8.0],
                        [0.95, 0.96, 0.94, 0.95, 0.94, 1.12, 1.10, 1.16, 1.16, 1.20, 1.14, 1.10, 1.00])[..., None]

    # The dusky band along the foot of the dorsal fin, and the tail that takes over the colours of its fin.
    colour = mix(colour, DUSK, 0.45 * step(0.13, 0.04, block(arc)) * step(1.25, 1.45, d) * step(3.35, 3.2, d))
    colour = mix(colour, MEMBRANE, 0.8 * step(3.36, 3.50, block(d)))
    colour *= (1 - 0.16 * step(3.40, 3.46, d))[..., None]

    # Shadow behind the gill cover, and a fold or two of loose skin over the root of the tail.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.45, 0.02, behind) * (behind >= 0) * step(1.2, 2.4, k) * step(7.8, 6.8, k))[..., None]
    for at in (1.78, 2.06):
        fold = np.abs(d - at - 0.10 * np.sin(4 * t + at * 9)) + 0.006
        colour *= (1 - 0.09 * step(0.030, 0.012, fold) * step(0.25, 0.36, t) * step(0.84, 0.72, t))[..., None]

    # --- head ---
    here = ring <= GILL_RING
    side = step(1.5, 2.2, k) * here
    for path in FOLDS:
        colour *= (1 - 0.13 * side * line(d, y, path, 0.008, 0.040) * (ring > 3.0))[..., None]
        colour = mix(colour, PALE, 0.30 * side * line(d - 0.060, y, path, 0.008, 0.040) * (ring > 3.0))
    # the edge of the gill cover catches the light, with a soft crease in front of it
    edge = ring - GILL_RING
    colour = mix(colour, PALE, 0.55 * step(-0.20, -0.08, edge) * (edge <= 0) * step(1.6, 2.4, k) * step(7.8, 6.8, k))
    colour *= (1 - 0.13 * step(0.10, 0.0, np.abs(edge + 0.32)) * (edge <= 0) * step(1.6, 2.4, k) * step(7.4, 6.4, k))[..., None]
    # dusky skin round the eye
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, DUSK, 0.42 * step(1.75, 1.15, block(socket)) * (k > 1.4) * here)
    colour = mix(colour, DUSK, 0.30 * step(0.13, 0.05, block(paintkit.polyline_distance(d, y, [(0.50, 0.90), (0.68, 0.94)])[0])) * side)
    for centre, height in PORES:
        colour = mix(colour, DEEP, 0.62 * (np.hypot(d - centre, y - height) < 0.0125) * side)
    # nostril: a short tube with a pale rim
    nostril = np.hypot(d - 0.215, y - 0.795)
    colour = mix(colour, PALE, 0.35 * (nostril < 0.036) * side)
    colour = mix(colour, DEEP, 0.85 * (nostril < 0.018) * side)

    # The upper lip: a crease above a thick, pale roll.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS - 0.8, MOUTH_RINGS - 1.8, ring)
    roll = ramp(k, [4.0, 4.22, 4.8, 5.45, 6.0], LIP_COLOURS)
    roll = mix(roll, ROSE, 0.30 * step(0.48, 0.60, noise(along * 9, 0 * x, 33)))
    colour = mix(colour, roll, 0.95 * lip)
    # towards the corner of the mouth the lip turns up to the light; it is painted darker there, so that it fades out
    colour *= (1 - 0.24 * step(1.7, 2.6, ring) * step(3.9, 3.0, ring) * step(3.95, 4.05, k) * step(5.05, 4.95, k))[..., None]
    colour = mix(colour, DEEP, 0.30 * jaw * step(0.26, 0.08, np.abs(k - 4.0)) * step(MOUTH_RINGS, MOUTH_RINGS - 0.8, ring))
    # the corner of the mouth ends in a drooping fold
    droop = line(d, y, [(0.500, 0.420), (0.580, 0.370), (0.605, 0.315)], 0.012, 0.012) * (ring > MOUTH_RINGS - 1.2) * (k > 4.2) * here
    return mix(colour, DEEP, 0.38 * droop)


def paint_jaw(attrs):
    """A thick pouting lip with a soft crease under it, then the pale chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2 + 0.9 * x
    crease, dim, light, shade, edge = LIP_COLOURS
    chin = SKIN[5]
    colour = ramp(k, [1.0, 1.25, 1.9, 2.5, 2.92, 3.15, 3.6, 5.0], [edge, dim, light, shade, crease, shade, chin, SKIN[6]])
    colour = mix(colour, ROSE, 0.30 * step(0.48, 0.60, noise(d * 9, 0 * x, 34)) * step(2.9, 2.6, k))
    colour = mix(colour, ROSE, 0.30 * step(0.52, 0.64, cloud(d, y - x, 0.2, 35)) * step(3.1, 3.4, k))
    for at in (0.24, 0.50, 0.80):
        colour = mix(colour, DEEP, 0.55 * (np.hypot(d - at, (k - 3.55) * 0.09) < 0.014))
    return colour


def paint_eye(attrs):
    """A large dark eye: wide pupil, smoky iris with a thin pale ring, one highlight, set in a soft lid."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(136, 112, 112), (104, 82, 86), (74, 58, 64)])
    colour = np.where((radius < 0.80)[..., None], (170, 146, 142), colour)
    colour = np.where((radius < 0.72)[..., None], (20, 18, 26), colour)
    colour = mix(colour, (52, 56, 78), 0.6 * (radius < 0.66) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.96)[..., None], mix(np.asarray(DUSK, float), SKIN[3], 0.70), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (244, 240, 240), colour)
    return colour, radius <= 1.18


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(name, m, p, q):
    """Soft rays in a thick, dull membrane, dusky towards the edge. The front of the dorsal fin is buried in skin."""
    colour = mix(np.broadcast_to(np.asarray(SKIN[2], float), (*p.shape, 3)), MEMBRANE, step(0.0, 0.45, m.along))
    colour = mix(colour, DUSK, 0.24 * step(0.50, 0.64, cloud(p, q, 0.20, 50)))
    colour = mix(colour, PALE, 0.26 * step(0.56, 0.68, cloud(p, q, 0.17, 55)))
    # how far the rays show through the skin
    flesh = step(2.02, 1.74, p) if name == "dorsal_1" else np.zeros(p.shape)
    ray = np.interp(m.along, [0, 0.5, 1.0], [0.013, 0.010, 0.008])
    colour = mix(colour, RAY, (0.62 - 0.42 * flesh) * (m.ray < ray))
    colour = mix(colour, EDGE, (0.62 - 0.30 * flesh) * step(0.72, 0.98, m.along))
    if name in ("dorsal_1", "dorsal_2", "anal"):
        colour = mix(colour, DUSK, 0.22 * step(0.30, 0.0, m.along))
    if name == "pectoral":  # the thick lower rays are dark at their ends
        colour = mix(colour, EDGE, 0.45 * step(0.45, 0.75, m.position) * step(0.62, 0.86, m.along))
    notch = {"dorsal_1": 0.02, "dorsal_2": 0.06, "anal": 0.07, "caudal": 0.06, "pectoral": 0.09, "pelvic": 0.18}[name]
    alpha = m.inside & (m.along <= 1 - notch * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.7)
    if name in ("dorsal_1", "dorsal_2"):  # both parts of the fin hold the ray at the cut, so that no slit opens there
        cut = m.ray < 0.030
        cut &= q < 1.335
        alpha |= cut & (np.abs(m.position - (name == "dorsal_1")) < 0.04) | cut & ~m.inside & ((p > 2.1) if name == "dorsal_1" else (p < 2.6))
    return colour, alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", MOUTH), ("gills", GILLS)):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(name, paintkit.FinMap(p, q, fin.rays), p, q)
        if name == "pectoral":  # it lies flatter than the flank, where the light is stronger
            fin_colour = fin_colour * 0.88
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & (name.startswith("dorsal") | within(p, q, fin)))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # It hangs just above the bottom and waits: a breath, a slow scull of the pectorals, hardly a stir of the tail.
    idle = animkit.Clip(3.0, 36)
    breath = lambda phase, lag: max(0.0, animkit.sine(phase, 1, lag)) ** 1.5
    animkit.yaw_wave(idle, [("rear", 1.2, 0), ("tail", 1.8, 60), ("caudal_fin", 3.0, 120)])
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (2 + 4 * animkit.sine(phase, 1, 30)), s * (1 + 5 * animkit.sine(phase, 1, 120))))
    idle.rotate("jaw", lambda phase: (2.5 * breath(phase, 0), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.015 * breath(phase, 70), 1, 1))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 200), 0))
    clips["idle"] = idle

    # Lazy: one beat a second of the slim tail, which the heavy head hardly answers, and a row of both pectorals with it.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 7.0, 50), ("tail", 10.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (6 + 12 * animkit.sine(phase)), s * (1 + 9 * animkit.sine(phase, 1, 90))))
    clips["swim"] = swim

    # A weak burst: three beats a second, the pectorals pressed to the body. The dorsal fin is buried in skin and does not fold.
    dart = animkit.Clip(0.333, 14)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 12.0, 50), ("tail", 15.0, 105), ("caudal_fin", 17.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (-24, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: the heavy head stays down, the tail slaps twice, then it lies gasping.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.03 + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 4), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 22 - 20 * max(0.0, curl(phase)), 0))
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
