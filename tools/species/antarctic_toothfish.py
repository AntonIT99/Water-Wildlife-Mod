"""Antarctic toothfish (Dissostichus mawsoni): model, texture and animations.

    python tools/species/antarctic_toothfish.py            writes the three asset files
    python tools/species/antarctic_toothfish.py --layout   writes a texture that shows the layout instead

A fish of 120 cm total length at real size: 16 units to the block, so 19.2 units from the tip of the lower
jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` as measured
on a photograph of a whole fish from the side, and `RISE` lifts the finished model until the tips of the
pelvic fins stand at 0. Widths come from a photograph from above. Head 27 % of the total length, greatest
depth 20 %, greatest width 18 %, tail stalk 7 %; first dorsal fin from 28 to 39 %, second from 46 to 80 %,
anal fin from 51 to 81 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "antarctic_toothfish"
WIDTH, HEIGHT = 512, 512
DENSITY = 28        # texels per unit: a texel is about 2.2 mm of fish
EYE_DENSITY = 44
LENGTH = 19.2
RISE = 0.50


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.20, 3.800, 0.370, 1.640),
    (5.00, 3.930, 0.285, 1.735),
    (5.80, 3.995, 0.245, 1.760),
    (7.00, 4.050, 0.225, 1.700),
    (8.00, 4.080, 0.290, 1.570),
    (8.80, 4.075, 0.430, 1.430),
    (10.0, 4.000, 0.740, 1.225),
    (11.0, 3.865, 0.900, 1.050),
    (12.0, 3.680, 1.030, 0.890),
    (13.0, 3.450, 1.150, 0.755),
    (14.0, 3.205, 1.260, 0.640),
    (15.0, 2.955, 1.355, 0.520),
    (15.8, 2.770, 1.410, 0.420),
    (16.5, 2.700, 1.405, 0.330),
    (17.6, 2.800, 1.300, 0.200),
])
JOINTS = (8.40, 14.40, 16.50)       # body | rear | tail | caudal fin
AXIS = 2.030                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Nearly round in front.
BODY_SHAPE = [(0.37, 0.036), (0.71, 0.135), (0.93, 0.290), (1.00, 0.48), (0.95, 0.69), (0.75, 0.865), (0.40, 0.970)]
TAIL_SHAPE = [(0.40, 0.045), (0.73, 0.150), (0.92, 0.300), (1.00, 0.49), (0.94, 0.68), (0.74, 0.840), (0.41, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a
# rolled lip (5) and the lip's lower edge (6); the palate behind it is vaulted. Between points 2 and 3
# lies the sloping flat that carries the eye.
HEAD = [
    [(0.620, 0.000, 2.790), (0.480, 0.000, 2.730), (0.370, 0.000, 2.630), (0.300, 0.000, 2.510), (0.315, 0.000, 2.410),
     (0.200, 0.000, 2.310), (0.260, 0.000, 2.150), (0.420, 0.000, 2.180), (0.550, 0.000, 2.200)],
    [(0.740, 0.000, 2.850), (0.720, 0.270, 2.815), (0.670, 0.490, 2.700), (0.610, 0.630, 2.500), (0.575, 0.690, 2.310),
     (0.420, 0.750, 2.180), (0.470, 0.700, 1.990), (0.580, 0.350, 2.080), (0.660, 0.000, 2.110)],
    [(1.080, 0.000, 2.995), (1.080, 0.320, 2.960), (1.060, 0.620, 2.840), (1.020, 0.845, 2.440), (1.000, 0.950, 2.060),
     (0.900, 1.030, 1.900), (0.940, 0.965, 1.700), (1.000, 0.480, 1.860), (1.050, 0.000, 1.930)],
    [(1.360, 0.000, 3.100), (1.360, 0.360, 3.070), (1.350, 0.715, 2.950), (1.340, 1.010, 2.370), (1.420, 1.130, 1.800),
     (1.370, 1.190, 1.620), (1.420, 1.110, 1.390), (1.420, 0.550, 1.580), (1.420, 0.000, 1.660)],
    # behind the corner of the mouth, just behind the eye: the last points are the throat
    [(2.150, 0.000, 3.300), (2.150, 0.430, 3.265), (2.130, 0.860, 3.090), (2.090, 1.190, 2.400), (2.060, 1.340, 1.740),
     (1.970, 1.310, 1.290), (1.860, 1.130, 1.080), (1.780, 0.610, 1.045), (1.720, 0.000, 1.030)],
    # edge of the preopercle, then the crease behind it
    [(2.860, 0.000, 3.460), (2.860, 0.470, 3.420), (2.870, 0.960, 3.230), (2.960, 1.330, 2.620), (3.150, 1.550, 1.960),
     (3.130, 1.510, 1.300), (2.860, 1.220, 0.900), (2.580, 0.680, 0.845), (2.500, 0.000, 0.840)],
    [(2.960, 0.000, 3.485), (2.960, 0.475, 3.445), (2.970, 0.970, 3.255), (3.070, 1.320, 2.620), (3.260, 1.450, 1.960),
     (3.240, 1.410, 1.300), (2.960, 1.165, 0.860), (2.660, 0.670, 0.790), (2.580, 0.000, 0.780)],
    # the gill cover: its bulge, then its edge, whose flap points backwards
    [(3.750, 0.000, 3.695), (3.750, 0.500, 3.650), (3.780, 1.050, 3.430), (3.920, 1.450, 2.800), (4.150, 1.670, 2.150),
     (4.020, 1.600, 1.320), (3.620, 1.250, 0.720), (3.220, 0.670, 0.570), (3.080, 0.000, 0.580)],
    [(4.350, 0.000, 3.840), (4.350, 0.520, 3.785), (4.400, 1.110, 3.540), (4.840, 1.520, 2.960), (5.120, 1.690, 2.400),
     (4.880, 1.655, 1.480), (4.280, 1.300, 0.700), (3.920, 0.670, 0.435), (3.780, 0.000, 0.430)],
]
STEP = (0.0, 0.0, 0.015, 0.110, 0.150, 0.150, 0.120, 0.045, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.012 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.08
    end[:, 2] += (0.46, 0.56, 0.66, 0.74, 0.76, 0.74, 0.66, 0.56, 0.46)
    return [
        *head,
        shoulder,
        section([5.60, 5.60, 5.62, 5.80, 6.05, 5.86, 5.50, 5.20, 5.10], BODY_SHAPE),
        section([7.00, 7.00, 7.00, 7.05, 7.12, 7.08, 6.96, 6.90, 6.88], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(10.20, BODY_SHAPE),
        section(12.40, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(15.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 8, 12, 15, 17
EYE = dict(d=1.720, y=2.700, radius=0.290)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (2, 200), "caudal": (122, 200), "dorsal_1": (214, 200), "dorsal_2": (214, 246), "anal": (214, 314),
          "pelvic": (2, 312), "jaw": (122, 312), "eye": (440, 200), "maxilla": (440, 246), "mouth": (440, 294), "gills": (470, 294),
          "teeth": (440, 304)}
PATCH = 6  # side of the plain patch for the gill slit
MOUTH_DEPTH = 16  # texels from the lips to the throat


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 9
SOFT_RAYS = 26
ANAL_RAYS = 25
PECTORAL_RAYS = 21


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = [(5.98, 4.44), (6.38, 4.68), (6.76, 4.79), (7.08, 4.82), (7.34, 4.80), (7.56, 4.74), (7.74, 4.64), (7.87, 4.51), (7.95, 4.36)]
    dorsal_1 = [((b, float(top(b))), t) for b, t in zip(np.linspace(5.35, 7.55, SPINES), tips)]
    tips = along_contour([(9.62, 4.53), (10.05, 4.71), (10.60, 4.69), (11.30, 4.49), (12.20, 4.21), (13.20, 3.89), (14.20, 3.55), (15.10, 3.21), (15.80, 2.95), (16.02, 2.83)], SOFT_RAYS)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(8.75, 15.40, SOFT_RAYS), tips)]
    tips = along_contour([(10.20, 0.450), (10.75, 0.330), (11.50, 0.380), (12.30, 0.530), (13.20, 0.740), (14.20, 0.970), (15.20, 1.170), (15.92, 1.300), (16.05, 1.370)], ANAL_RAYS)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(9.75, 15.50, ANAL_RAYS), tips)]

    # Tail fin: broad, its edge cut off with a trace of a hollow, the corners narrowly rounded.
    half = along_contour([(LENGTH - 0.190, 0.0), (LENGTH - 0.150, 0.55), (LENGTH - 0.050, 1.10), (LENGTH, 1.38), (LENGTH - 0.070, 1.56), (LENGTH - 0.280, 1.64), (LENGTH - 0.640, 1.56)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((16.62, AXIS + 0.52 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `PAIRED` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [25, -27]))
    reach = np.interp(share, [0.0, 0.08, 0.20, 0.36, 0.55, 0.78, 1.0], [2.90, 3.36, 3.62, 3.70, 3.46, 2.86, 1.90])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.52, -0.52, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(1.86, 0.52), (2.16, 0.46), (2.30, 0.22), (2.22, -0.08), (1.94, -0.36), (1.54, -0.50), (1.20, -0.48)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.17, -0.17, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 5, 7, 8], embed=0.20, pad=0.04),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 9, 15, 21, 25], embed=0.34, pad=0.04),
        "anal": Fin(anal[::-1], [0, 4, 10, 16, 21, 24], embed=0.20, pad=0.04),
        "caudal": Fin(caudal, [0, 1, 4, 8, 12, 15, 16], embed=0.10, pad=0.04),
        "pectoral": Fin(pectoral, [0, 2, 6, 10, 15, 20], embed=0.30, pad=0.04),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.20, pad=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(along, across):
    """Two directions at right angles: along the middle ray, and across it as near to `across` as possible."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(across, along))


# The right paired fins: origin, direction of the middle ray and of the leading edge. The pelvics stand
# before the pectorals, on the throat.
PAIRED = {
    "pectoral": (np.array([1.500, 1.500, z(5.360)]), *frame([0.50, 0.02, 0.86], [-0.34, 0.92, 0.10])),
    "pelvic": (np.array([0.760, 0.520, z(4.780)]), *frame([0.26, -0.33, 0.90], [0.78, 0.58, 0.00])),
}

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.420, 0.000, 1.880), (0.170, 0.000, 2.215), (0.000, 0.000, 2.040), (0.050, 0.000, 1.860), (0.150, 0.000, 1.720), (0.300, 0.000, 1.610)],
    [(0.550, 0.000, 1.760), (0.400, 0.540, 2.085), (0.210, 0.660, 1.880), (0.280, 0.610, 1.680), (0.420, 0.430, 1.520), (0.540, 0.000, 1.450)],
    [(0.950, 0.000, 1.460), (0.920, 0.870, 1.760), (0.810, 1.000, 1.580), (0.860, 0.920, 1.400), (0.950, 0.620, 1.280), (1.000, 0.000, 1.240)],
    [(1.350, 0.000, 1.260), (1.360, 1.020, 1.460), (1.300, 1.130, 1.290), (1.340, 1.050, 1.150), (1.410, 0.690, 1.075), (1.450, 0.000, 1.050)],
    [(2.050, 0.000, 1.180), (1.980, 1.140, 1.230), (1.960, 1.200, 1.150), (1.990, 1.110, 1.062), (2.030, 0.680, 0.995), (2.080, 0.000, 0.965)],
]
JAW_PIVOT = np.array([0.0, 1.280, z(1.800)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.640, 2.290), (0.600, 2.150), 0.010), ((1.080, 2.080), (1.000, 1.790), 0.060), ((1.480, 1.840), (1.360, 1.470), 0.085), ((1.840, 1.520), (1.660, 1.230), 0.055)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 7), range(0, 7), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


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


def add_paired(mesh, name, fin, left):
    """Stands a paired fin on the fish."""
    origin, along, across = PAIRED[name]
    outward = np.cross(along, across)
    fin.add_to(mesh, origin, along, across, DENSITY, LAYOUT[name], name, outward if outward[0] > 0 else -outward, mirror=left, mirrored=left)


TEETH = (1.74, 0.16)        # length along the jaw and height of the row of teeth


def lift(model, height):
    """Raises the finished model: until here everything stands as it was measured."""
    up = lambda p: (p[0], p[1] + height, p[2])
    faces = {id(f): f for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()) for f in mesh.faces}
    for face in faces.values():  # the far skin shares some faces with the near one
        face.points = [up(p) for p in face.points]
    for bone in model.bones.values():
        bone.pivot = up(bone.pivot)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.10, 0))
    body = model.bone("body", "root", (0, 2.10, z(6.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(5.35), z(5.35)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(9.75), z(9.75)))
    for name in ("pectoral", "pelvic"):
        model.bone(f"{name}_left", "body", PAIRED[name][0] * (-1, 1, 1))
        model.bone(f"{name}_right", "body", PAIRED[name][0])

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    loft.flat[0][0] += (-4.0, -11.0)
    loft.flat[0][1] += (-1.0, -5.5)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def inside_mouth(points):
        """The lining of the mouth: pale at the lips, dark in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.1) / 1.8, 0, 1) * (MOUTH_DEPTH - 2), y + 1.5 + 3 * (i in (1, 2))) for i, p in enumerate(points)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.6 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, inside_mouth(points), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.12 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin.flat[0][4] += (0.0, 5.0)
    chin.flat[0][5] += (-3.0, 11.5)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth(points), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.45 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([1.040, 1.500, z(1.340)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.900, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([1.080, 1.230, z(1.740)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # Teeth: a row inside each lip, hidden while the mouth is shut.
    teeth_corner = np.array(LAYOUT["teeth"], float) + 1
    rows = ((body, [(0.340, 0.000, 2.190), (0.540, 0.600, 2.060), (0.960, 0.850, 1.780), (1.380, 0.990, 1.490)], (0.0, -0.85, 0.30)),
            (jaw, [(0.270, 0.000, 2.110), (0.480, 0.490, 1.990), (0.930, 0.820, 1.720), (1.340, 0.970, 1.430)], (0.0, 0.92, 0.22)))
    for mesh, foot, stand in rows:
        foot = np.array([(x, y, z(d)) for d, x, y in foot])
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
        for i in range(len(foot) - 1):
            corners = [(foot[i], way[i], 0.0), (foot[i + 1], way[i + 1], 0.0), (foot[i + 1] + TEETH[1] * unit(stand), way[i + 1], TEETH[1]), (foot[i] + TEETH[1] * unit(stand), way[i], TEETH[1])]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [teeth_corner + DENSITY * np.array([a, TEETH[1] - b]) for _, a, b in corners],
                         outward=(side, 0, -1), island="teeth", attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or mesh is jaw)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.16, 0, 0), p[1], p[2])
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(3)]
    plates += [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in (1, 2)]
    plates += [([upper[3], lower[3], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking sideways and somewhat up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.100) for a in angles]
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
    for name in ("pectoral", "pelvic"):
        for side in ("right", "left"):
            add_paired(model.mesh(f"{name}_{side}"), name, parts[name], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.10, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0105)
    # The jutting lower jaw makes the profile, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 2), (2, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    lift(model, RISE)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Warm grey-brown, paler to the belly; the bars, and the bars where they fade out low on the flank.
GIRTH_STOPS = [0.00, 0.10, 0.24, 0.40, 0.55, 0.70, 0.82, 0.92, 1.00]
GROUND = [(102, 90, 78), (116, 103, 88), (148, 132, 113), (166, 150, 130), (176, 162, 142), (184, 172, 154), (190, 180, 164), (194, 186, 172), (196, 189, 176)]
BAR = [(58, 48, 41), (62, 51, 43), (68, 55, 46), (74, 61, 51), (82, 68, 57), (100, 85, 73), (128, 114, 100), (160, 148, 134), (180, 171, 157)]
RUST = (134, 98, 68)
SILVER = (204, 198, 183)
DARK = (44, 37, 34)
LIP_PALE = (172, 157, 143)

# The cross-bars, from the shoulder to the tail stalk: middle at the back and low on the flank, half length, how
# strong. Broken along the middle of the flank, where the lower half stands a little further back.
BARS = [(6.25, 6.05, 0.86, 0.82), (8.55, 8.85, 0.56, 0.72), (11.05, 11.40, 0.78, 1.00), (13.55, 13.80, 0.62, 0.95), (15.80, 15.95, 0.80, 0.95)]


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.02):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def barred(d, t, arc):
    """Strength 0..1 of the dark cross-bars, with soft, ragged edges."""
    ragged = 0.62 * (noise(d * 1.7, arc * 1.5, 21) - 0.5) + 0.34 * (noise(d * 4.6, arc * 4.2, 22) - 0.5)
    result = np.zeros(d.shape)
    for back, flank, half, strength in BARS:
        middle = np.interp(t, [0.0, 0.40, 0.48, 1.0], [back, back + 0.2 * (flank - back), flank, flank])
        wide = half * np.interp(t, [0.0, 0.15, 0.40, 0.47, 0.60, 0.85], [1.18, 1.00, 0.86, 0.74, 0.96, 0.60])
        result = np.maximum(result, strength * step(1.22, 0.74, np.abs(d - middle) / wide + ragged))
    return result


def scales(d, arc, size):
    """Rows of small scales: a tone of its own for each, and a darker hind edge."""
    row = np.floor(arc / size)
    along = d / (size * 1.15) + 0.5 * (row % 2)
    own = paintkit.cell_random(np.floor(along), row, 41) - 0.5
    return own, step(0.70, 0.95, along - np.floor(along))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    on_head = ring <= GILL_RING

    bar = barred(d, t, arc) * step(0.97, 0.78, t)
    # Between the bars the ground is clouded, with silvery and rusty patches.
    colour = ramp(t + 0.10 * (noise(d * 1.2, arc * 1.2, 2) - 0.5), GIRTH_STOPS, GROUND)
    colour = mix(colour, SILVER, 0.52 * step(0.46, 0.72, noise(d * 1.5 + 9, arc * 1.9, 3)) * step(0.10, 0.30, t))
    colour = mix(colour, RUST, 0.26 * step(0.54, 0.74, noise(d * 1.9 + 4, arc * 2.1, 4)) * step(0.85, 0.65, t))
    dark = ramp(t, GIRTH_STOPS, BAR)
    dark = mix(dark, colour, 0.36 * step(0.56, 0.74, noise(d * 3.6, arc * 3.6, 9)))  # paler flecks inside a bar
    colour = mix(colour, dark, 0.90 * bar)
    # Loose dark flecks of all sizes, thickest on the back.
    fleck = noise(d * 4.3, arc * 5.2, 5) * 0.75 + noise(d * 9.0, arc * 9.0, 6) * 0.25
    colour = mix(colour, ramp(t, GIRTH_STOPS, BAR), 0.50 * step(0.60, 0.68, fleck - 0.10 * step(0.35, 0.85, t)) * step(0.93, 0.80, t))

    # Small scales, rather felt than seen.
    own, edge = scales(d, arc, 0.150)
    colour *= (1 + 0.10 * own * step(1.0, 0.8, t) - 0.07 * edge * step(0.95, 0.75, t))[..., None]

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0, 8.0],
                        [0.92, 0.96, 0.98, 1.01, 1.00, 1.05, 1.05, 1.09, 1.06, 1.09, 1.05, 1.07, 1.01, 0.96])[..., None]

    # Two lateral lines of pale dots: one high on the flank from the gill cover on, one along the middle of the tail.
    dots = np.sin(2 * np.pi * d / 0.22) > -0.6
    upper = np.interp(d, [5.0, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5, 15.4], [3.02, 3.28, 3.49, 3.55, 3.42, 3.16, 2.88, 2.52])
    lower = np.interp(d, [10.6, 12.5, 14.5, 16.8], [2.26, 2.25, 2.18, 2.06])
    trail = np.maximum((np.abs(y - upper) < 0.024) * (d > 5.2) * (d < 15.3), 0.85 * (np.abs(y - lower) < 0.022) * (d > 10.8) * (d < 16.7))
    colour = mix(colour, (196, 184, 166), 0.34 * trail * dots * (t < 0.7))

    # A dark line where the fins stand on the body; the tail takes over the colours of its fin.
    colour *= (1 - 0.25 * (arc < 0.07) * (((d > 5.3) & (d < 7.9)) | ((d > 8.7) & (d < 15.6))))[..., None]
    colour = mix(colour, (72, 62, 56), 0.90 * step(15.90, 16.80, d + 0.35 * (noise(d * 3.5, t * 9, 8) - 0.5)))
    # The fleshy base of the pectoral, and the shadow under the gill cover.
    base = step(1.0, 0.62, np.hypot((d - 5.62) / 0.70, (y - 1.50) / 0.72))
    colour = mix(colour, (96, 78, 66), 0.62 * base)
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.46 * step(0.30, 0.02, behind) * step(1.8, 2.6, k) * step(7.6, 6.8, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc)
    # the nape already wears the pattern of the back
    return mix(colour, head, on_head * (1 - step(3.10, 4.10, d) * step(2.95, 2.2, k)))


def paint_head(x, y, d, k, ring, t, arc):
    """Dark grey-brown above, clouded in silver-grey and rust on the cheek, the gill cover scaled, the lips pale."""
    crown = np.interp(d, [0.3, 0.6, 1.1, 2.15, 2.85, 3.75, 4.35, 5.1], [2.60, 2.78, 3.00, 3.30, 3.46, 3.70, 3.84, 3.93])
    floor = np.interp(d, [0.0, 0.5, 1.0, 2.0, 3.0, 3.75, 5.0], [1.90, 1.42, 1.27, 1.00, 0.65, 0.43, 0.28])
    fall = np.clip((crown - y) / (crown - floor), 0, 1)
    head = ramp(fall + 0.14 * (noise(d * 1.5, y * 1.5, 11) - 0.5), [0.0, 0.12, 0.30, 0.50, 0.70, 0.86, 1.0],
                [(84, 74, 65), (94, 83, 72), (122, 108, 94), (146, 131, 115), (158, 142, 124), (174, 162, 146), (186, 177, 163)])
    # Clouds of pale grey over dull brown, larger on the cheek and finer behind.
    head = mix(head, (192, 188, 175), 0.62 * step(0.44, 0.68, noise(d * 1.3 + 3, arc * 1.5, 12)) * step(0.16, 0.36, fall))
    head = mix(head, (110, 88, 70), 0.38 * step(0.50, 0.70, noise(d * 1.5 + 11, arc * 1.7, 14)) * step(0.86, 0.66, fall))
    fleck = noise(d * 4.6, arc * 5.0, 15) * 0.7 + noise(d * 9.5, arc * 9.5, 16) * 0.3
    head = mix(head, (76, 62, 53), 0.52 * step(0.59, 0.69, fleck) * step(0.92, 0.72, fall) * step(0.9, 1.3, d))
    own, edge = scales(d, arc, 0.150)
    cover = step(PREOPERCLE + 1, PREOPERCLE + 1.6, ring)
    head *= (1 + (0.05 + 0.05 * cover) * own - 0.05 * cover * edge)[..., None]

    # Relief. A light upper edge and a shadow under each fold of bone.
    side = step(1.9, 2.4, k)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.15 * line(d, y, [(1.30, 2.20), (1.75, 2.10), (2.40, 2.18), (2.80, 2.45)], 0.03, 0.14) * side)[..., None]
    behind_edge = ring - PREOPERCLE
    low = step(2.2, 3.0, k) * step(7.7, 6.9, k)
    head = mix(head, (198, 188, 172), 0.24 * low * step(-0.22, -0.08, behind_edge) * (behind_edge < 0.0))
    head *= (1 - 0.24 * low * (behind_edge >= 0) * (behind_edge < 1.12))[..., None]
    head = mix(head, (196, 186, 170), 0.60 * step(GILL_RING - 0.17, GILL_RING - 0.07, ring) * step(2.0, 2.6, k) * step(7.7, 7.0, k))
    head *= (1 - 0.16 * step(3.0, 3.4, k) * step(6.8, 6.2, k) * step(0.16, 0.05, np.abs(ring - (GILL_RING - 0.40))))[..., None]
    # the membrane that holds the throat
    head *= (1 - 0.08 * step(6.0, 6.5, k) * (ring > PREOPERCLE + 1) * (np.sin(2 * np.pi * (ring + 0.5 * k) * 1.6) > 0.35))[..., None]
    head = mix(head, (60, 50, 45), 0.62 * step(1.42, 1.14, socket) * (k > 1.8))
    # nostril
    head = mix(head, DARK, 0.80 * step(0.075, 0.045, np.hypot(d - 0.98, y - 2.62)) * (k > 1.0))

    # The upper lip: a dark crease above a thick, pale roll.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS, MOUTH_RINGS - 0.5, ring)
    head = mix(head, lip_colour(ramp(k, [4.0, 4.3, 4.8, 5.4, 6.0], [(76, 65, 57), (122, 108, 95), (152, 138, 124), (138, 124, 111), (82, 69, 62)]), d, x, step(4.2, 4.5, k) * step(5.95, 5.7, k)), 0.94 * lip)
    return mix(head, DARK, 0.50 * jaw * step(0.30, 0.08, np.abs(k - 4.0)) * step(MOUTH_RINGS, MOUTH_RINGS - 0.8, ring))


def lip_colour(colour, d, x, strength):
    """Dull smudges on the pale, fleshy lips."""
    at = d + 0.8 * x
    return mix(colour, (112, 94, 82), 0.50 * strength * step(0.50, 0.72, noise(at * 2.6, 0 * d, 33)))


def paint_jaw(attrs):
    """A thick pale lip with a sheen on its roll, a crease under it, a greyish chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(98, 83, 75), (132, 118, 105), (162, 148, 134), (150, 136, 122), (104, 89, 79), (142, 126, 111), (162, 148, 132), (178, 167, 152), (184, 175, 161)])
    colour = lip_colour(colour, d + 0.15, x, step(1.2, 1.5, k) * step(3.05, 2.7, k))
    marks = step(0.50, 0.66, noise(d * 2.4, t * 6, 6)) * step(3.0, 3.3, k) * step(5.0, 4.0, k)
    return mix(colour, (112, 94, 80), 0.42 * marks)


def paint_maxilla(attrs):
    """The plate: fleshy and pale like the lips, a dark edge above, broader and paler at its end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    v = np.clip((upper - y) / np.interp(d, [0.6, 1.1, 1.75], [0.14, 0.33, 0.38]), 0, 1)
    colour = ramp(v, [0.0, 0.14, 0.42, 0.8, 1.0], [(92, 76, 66), (140, 125, 111), LIP_PALE, (158, 143, 129), (98, 83, 74)])
    colour = lip_colour(colour, d + 0.6, 0 * d, 0.8 * step(0.08, 0.2, v))
    return mix(colour, (196, 186, 172), 0.45 * step(1.35, 1.65, d) * step(0.1, 0.25, v) * step(1.0, 0.85, v))


def paint_eye(attrs):
    """A blue-grey iris, darker at its rim and above, round a large pupil, with one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(142, 154, 164), (112, 126, 141), (76, 86, 102)])
    colour = mix(colour, (76, 82, 94), 0.40 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.58) * (radius > 0.72))
    colour = np.where((radius < 0.66)[..., None], (156, 162, 164), colour)
    colour = np.where((radius < 0.57)[..., None], (14, 16, 24), colour)
    colour = mix(colour, (36, 48, 74), 0.7 * (radius < 0.52) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.97)[..., None], (56, 48, 46), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (232, 236, 238), colour), radius <= 1.12


def paint_teeth(a, b):
    """Small pointed teeth, spaced, with a few longer ones between them, on a narrow gum."""
    cell = 0.143  # four texels
    share = a / cell - np.floor(a / cell)
    long = paintkit.cell_random(np.floor(a / cell), 0 * a, 92)
    limit = np.where(long > 0.55, 1.0, 0.60) * np.clip(1 - np.abs(share - 0.5) / 0.46, 0, 1)
    up = b / TEETH[1]
    return ramp(up, [0.0, 0.16, 0.3, 1.0], [(176, 140, 132), (190, 160, 150), (230, 226, 212), (246, 244, 236)]), up <= np.maximum(0.20, limit + 0.16)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m, p, q, fin):
    """Weak dark spines with free tips; the membrane between them grey with slanting smoky streaks."""
    colour = ramp(m.along, [0.0, 0.35, 0.7, 1.0], [(126, 113, 101), (168, 156, 143), (164, 152, 140), (140, 128, 118)])
    smoke = step(0.45, 0.70, noise(m.position * 13, m.along * 2.2, 61))
    colour = mix(colour, (88, 77, 71), 0.55 * smoke)
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.042, 0.022])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(92, 80, 72), (78, 68, 63), (176, 166, 152)]), colour)
    colour *= (1 - 0.20 * step(0.16, 0.0, m.along))[..., None]
    limit = np.interp(m.across, [0.0, 0.2, 0.55, 0.85, 1.0], [0.95, 0.88, 0.80, 0.78, 0.80])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, seed, base, edge, ray_colour, tips, thick=0.026, tip_strength=0.55, notch=0.05, smoke=0.40):
    """A soft-rayed fin: smoky membrane with fine rays, their ends paler."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [base, base, edge, edge])
    colour = mix(colour, np.array(edge) * 0.72, smoke * step(0.46, 0.72, noise(m.position * 9, m.along * 2.0, seed)))
    colour *= (1 - 0.18 * step(0.12, 0.0, m.along))[..., None]
    ray = (m.ray < thick) & m.inside
    colour = mix(colour, ray_colour, 0.60 * ray)
    colour = mix(colour, tips, tip_strength * step(0.84, 0.95, m.along) * np.where(ray, 1.0, 0.55))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """The big fan: brown and fleshy at its root, then smoky dark with dark rays between paler folds."""
    colour = ramp(m.along, [0.0, 0.14, 0.32, 0.65, 0.92, 1.0], [(84, 70, 61), (92, 78, 68), (98, 86, 79), (90, 82, 80), (80, 73, 74), (104, 96, 92)])
    colour = mix(colour, (124, 108, 98), 0.45 * step(0.45, 0.72, noise(m.position * 7, m.along * 1.8, 330)) * step(0.80, 0.35, m.along))
    fold = np.abs(m.across - 0.5) < 0.22
    colour = mix(colour, (128, 116, 108), 0.16 * fold * step(0.12, 0.25, m.along))
    ray = (m.ray < np.interp(m.along, [0.0, 0.4, 1.0], [0.018, 0.026, 0.034])) & m.inside
    colour = mix(colour, (46, 40, 41), 0.32 * ray * step(0.06, 0.20, m.along))
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.02, 0.035, 0.06])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


def paint_pelvic(m, p, q, fin):
    """Dark membrane between pale rays, and a pale edge all round."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(164, 149, 132), (146, 131, 116), (128, 114, 102), (128, 114, 102)])
    ray = (m.ray < 0.040) & m.inside
    colour = mix(colour, (206, 195, 176), 0.62 * ray)
    rim = np.maximum(step(0.86, 0.92, m.along), np.maximum(step(0.045, 0.02, m.position), step(0.955, 0.98, m.position)))
    colour = mix(colour, (220, 211, 194), 0.85 * rim)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, 281, (122, 109, 98), (108, 97, 90), (166, 153, 139), (192, 182, 167)),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, 284, (150, 136, 122), (126, 113, 103), (178, 166, 151), (206, 198, 184)),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, 287, (98, 86, 79), (76, 68, 66), (114, 103, 97), (140, 130, 123), thick=0.030, tip_strength=0.40, notch=0.03),
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["mouth"]
    depth = np.linspace(0, 1, MOUTH_DEPTH)
    colour[py:py + PATCH, px:px + MOUTH_DEPTH] = ramp(depth, [0.0, 0.25, 0.6, 1.0], [(206, 184, 170), (182, 154, 144), (104, 82, 80), (38, 32, 34)])
    alpha[py:py + PATCH, px:px + MOUTH_DEPTH] = True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (50, 42, 39), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", paint_eye), ("teeth", lambda attrs: paint_teeth(attrs[..., 0], attrs[..., 1]))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, solid = painter(attrs)
        colour[mask], alpha[mask] = part[mask], solid[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hanging almost still, borne by the fat in its flesh: the great fans scull slowly in turn, the tail trails.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.4, 50), ("tail", 2.0, 110), ("caudal_fin", 3.4, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * sine(phase, 1, l + 80), s * (-6 + 11 * sine(phase, 1, l)), s * 7 * sine(phase, 1, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 1, l), 0, s * 3 * sine(phase, 1, l + 60)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0.6 * sine(phase, 1, 60), 1.8 * sine(phase, 1, 120)))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, sine(phase)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.4 lengths a second: 0.8 heavy beats a second from the hind half, the fans half laid back.
    swim = animkit.Clip(1.25, 24)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.0, 45), ("tail", 8.5, 105), ("caudal_fin", 10.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 4 * sine(phase, 1, 40)), s * (3 + 3 * sine(phase, 1, 130))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, s * 4, s * 2 * sine(phase, 1, 60)))
    swim.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
    clips["swim"] = swim

    # Fleeing: three wide beats a second; the spines folded, the paired fins pressed to the body.
    dart = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 11.0, 45), ("tail", 15.0, 105), ("caudal_fin", 17.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.42, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 27, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 0.72, 1))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 1.81 - (2.10 + RISE) + 0.55 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -17), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -27, 0))
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.40, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 18 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
