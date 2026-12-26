"""Midas cichlid (Amphilophus citrinellus) of the lakes of Nicaragua and Costa Rica: model, two textures and animations.

    python tools/species/midas_cichlid.py            writes the four asset files
    python tools/species/midas_cichlid.py --layout   writes textures that show the layout instead

An adult of 24 cm total length at real size: 16 units to the block, so 3.84 units from the lips to the end of
the tail fin. Everything is authored in shares of that length and enlarged at the very end: `d` is the way
behind the tip of the snout, `h` or `y` the height above it. The outline is measured on four photographs from
the side, turned until snout and tail were level: the body is 39 % of the total length deep (48 % of the standard
length), the gill cover ends at 29 %, the dorsal fin stands from 27 to 77 %, the scales end at 81 %. No picture
shows the fish from above; its width follows those seen half from the front and the related oscar. The numbers
of fin rays are not taken from a source but from general knowledge of the species.

One model carries two textures. Most fish are olive-brown to blackish with dark bars, a blotch in the middle of the
flank and another on the root of the tail. About one in ten loses all dark pigment while growing up and is orange:
the gold form. The nape is only a little swollen, as outside the breeding time.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "midas_cichlid"
TEXTURES = {"wild": NAME, "gold": f"{NAME}_gold"}
WIDTH, HEIGHT = 512, 256
LENGTH = 3.84
DENSITY = 372       # texels per length of the fish: a texel is 0.65 mm of it, a scale of the flank 7 texels long
EYE_DENSITY = 540
SNOUT = 0.2 / LENGTH + 0.157    # height of the tip of the snout above the entity's origin; the belly is at 0.2 units
TEXEL = 1 / DENSITY


def z(d):
    return d - 0.5


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of head and trunk: height of back and belly, half width. The forehead is a little hollow above the eye and
# climbs steeply to a full nape.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.026, -0.027, 0.0240),
    (0.036, 0.050, -0.050, 0.0400),
    (0.072, 0.079, -0.069, 0.0520),
    (0.100, 0.095, -0.082, 0.0580),
    (0.128, 0.121, -0.095, 0.0630),
    (0.155, 0.157, -0.107, 0.0670),
    (0.190, 0.194, -0.121, 0.0705),
    (0.230, 0.217, -0.135, 0.0735),
    (0.285, 0.231, -0.148, 0.0765),
    (0.340, 0.236, -0.155, 0.0780),
    (0.400, 0.238, -0.157, 0.0775),
    (0.460, 0.235, -0.157, 0.0750),
    (0.530, 0.219, -0.153, 0.0695),
    (0.580, 0.197, -0.142, 0.0635),
    (0.630, 0.171, -0.127, 0.0560),
    (0.680, 0.138, -0.103, 0.0465),
    (0.735, 0.094, -0.069, 0.0350),
    (0.775, 0.069, -0.051, 0.0250),
    (0.815, 0.061, -0.047, 0.0160),
    (0.850, 0.064, -0.050, 0.0125),
])
MOUTH_CORNER = 0.072
MOUTH_DROP = 0.017                  # how much lower the corner of the mouth lies than its front
JOINTS = (0.530, 0.735, 0.815)      # body | rear | tail | caudal fin
AXIS = 0.007                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.40, 0.022), (0.75, 0.115), (0.945, 0.285), (1.00, 0.520), (0.870, 0.775), (0.50, 0.955)]
REAR_SHAPE = [(0.42, 0.030), (0.77, 0.135), (0.955, 0.295), (1.00, 0.515), (0.845, 0.770), (0.48, 0.950)]
# The slender tail makes do with five facets: there two pairs of points fall together.
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.95, 0.280), (1.00, 0.505), (0.70, 0.890), (0.70, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there, and on the upper jaw it is the lip
STEP = (0.0, 0.0, 0.0, 0.0070, 0.0085, 0.0080, 0.0050, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d) + SNOUT


def bot(d):
    return OUTLINE("bot", d) + SNOUT


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a mouth of middling size that slopes down to a corner well before the eye."""
    return SNOUT - 0.001 - np.asarray(d) * MOUTH_DROP / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0, bulge=0.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the
    mouth: the lip, its lower fold, the side of the chin, the middle of the chin."""
    w, m, b = half_width(d) * scale, float(mouth(d)), float(bot(d))
    return [(w + 0.4 * bulge, m, z(d)), (0.98 * w + bulge, b + 0.52 * (m - b), z(d)), (0.60 * w, b + 0.07 * (m - b), z(d)), (0, b, z(d))]


SWEEP = 0.012       # how far the lips draw back from their middle to their sides, seen from above


def rounded(ring, d):
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.036], [SWEEP, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), float(mouth(d)), float(top(d))
    middle = (0, m - 0.0006, z(d))
    return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w * 0.98, m, z(d)), *[middle] * 3], d)


CHEEK_AT = 0.190
GILLS = [0.270, 0.271, 0.276, 0.288, 0.294, 0.280, 0.232, 0.176]    # where the edge of the gill cover runs, from the nape to the throat


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.018), (0.78, 0.055), (0.95, 0.115), *[(1.0, 0.0)] * 3])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([0.194, 0.194, 0.192, CHEEK_AT, 0.189, 0.182, 0.160, 0.126],
                    [(0.40, 0.022), (0.75, 0.075), (0.94, 0.155), (1.0, 0.640), (0.880, 0.850), (0.50, 0.972)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, 0.116, 0.104, 0.088], [(0.42, 0.020), (0.78, 0.062), (0.95, 0.150), (1.0, 0.7), (0.880, 0.855), (0.50, 0.975)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    # a ring of its own for the full nape, which leaves the edge of the preopercle and nears that of the gill cover
    nape = section([0.230, 0.230, 0.232, 0.238, 0.241, 0.231, 0.196, 0.151], [(0.40, 0.022), (0.75, 0.090), (0.945, 0.210), (1.0, 0.575), (0.880, 0.815), (0.50, 0.967)])
    gill = section(GILLS, [(0.40, 0.022), (0.75, 0.105), (0.95, 0.265), (1.0, 0.515), (0.880, 0.780), (0.50, 0.962)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.0016, 0)], axis=1)
    # the flesh of the tail stalk runs out as a flat wedge into the sheet of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = SNOUT + AXIS + (end[:, 1] - SNOUT - AXIS) * 1.02
    end[:, 2] += (0.020, 0.028, 0.028, 0.034, 0.036, 0.028, 0.028, 0.020)
    return [
        snout(0.0035, [(0.46, 0.08), (0.80, 0.30), (0.97, 0.66)]),
        snout(0.036, [(0.44, 0.05), (0.80, 0.18), (0.96, 0.42)]),
        corner,
        eye,
        cheek,
        nape,
        gill,
        shoulder,
        section([0.365, 0.365, 0.365, 0.368, 0.372, 0.367, 0.352, 0.338], BODY_SHAPE),
        section(0.450, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(0.610, REAR_SHAPE),
        section(0.680, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(0.775, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 6, 10, 13, 15
EYE = dict(d=0.128, h=0.067, radius=0.0265)
SOCKET = 1.20    # the raised rim of the socket ends here, as a share of the radius
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (330, 2), "eye": (412, 2), "jaw": (412, 42), "mouth": (456, 2), "throat": (456, 10), "gills": (456, 18),
          "dorsal_1": (2, 176), "dorsal_2": (186, 171), "anal": (342, 184), "pectoral": (414, 98), "pelvic": (330, 118)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES, SOFT = 16, 11           # rays of the dorsal fin
SPLIT = 12                      # both parts show the membrane behind this spine, so no slit opens between them


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    """A long row of strong spines that passes without a notch into the soft rays, which are drawn out to a point over the tail fin."""
    spines = [0.028, 0.044, 0.056, 0.064, 0.069, 0.072, 0.074, 0.075, 0.076, 0.077, 0.078, 0.080, 0.082, 0.085, 0.089, 0.094]
    soft = [0.101, 0.111, 0.124, 0.142, 0.170, 0.234, 0.196, 0.168, 0.138, 0.106, 0.074]
    bases = np.concatenate([np.linspace(0.275, 0.602, SPINES), np.linspace(0.616, 0.770, SOFT)])
    return lean(bases, spines + soft, np.interp(np.arange(SPINES + SOFT), [0, 3, 8, 15, 21, 26], [20, 27, 34, 48, 70, 88]))


ANAL_SPINES = 7


def anal_rays():
    """Seven spines, each longer than the one before, and soft rays drawn out to a point like those of the dorsal fin."""
    lengths = [0.024, 0.038, 0.049, 0.058, 0.065, 0.071, 0.078, 0.088, 0.102, 0.122, 0.150, 0.198, 0.164, 0.134, 0.104, 0.074]
    bases = np.concatenate([np.linspace(0.522, 0.640, ANAL_SPINES), np.linspace(0.654, 0.764, 9)])
    return lean(bases, lengths, np.interp(np.arange(16), [0, 6, 11, 15], [28, 44, 62, 84]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    # A broad fan with an evenly rounded edge.
    spread = np.linspace(-1, 1, 21)
    share = [0, 0.30, 0.60, 0.80, 0.92, 1.0]
    far = np.interp(np.abs(spread), share, [1.000, 0.997, 0.987, 0.970, 0.952, 0.930])
    wide = np.sign(spread) * np.interp(np.abs(spread), share, [0, 0.040, 0.081, 0.107, 0.120, 0.124])
    caudal = [((0.817 + 0.008 * (1 - abs(t)), SNOUT + AXIS + 0.050 * t), (d, SNOUT + AXIS + y)) for t, d, y in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 9):  # a broad blunt fan, longest a little above its middle
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.074, 0.106, 0.142, 0.166, 0.174, 0.168, 0.150])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-44, -11, 12]))
        base = np.array([-0.006 * t * t, 0.015 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(0.138, 0.030), (0.196, 0.014), (0.152, -0.012), (0.126, -0.032), (0.098, -0.044), (0.070, -0.046)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.014, -0.014, 6), pelvic_tips)]
    more = dict(pad=0.007, embed=0.016)
    return {
        "dorsal_1": Fin(dorsal[:SPLIT + 2], [0, 3, 7, SPLIT + 1], pad=0.007, embed=0.020),
        "dorsal_2": Fin(dorsal[SPLIT:], [0, 4, 8, 9, 10, 12, SPINES + SOFT - SPLIT - 1], pad=0.007, embed=0.020),
        "anal": Fin(anal, [0, 3, 7, 10, 11, 13, 15], **more),
        "caudal": Fin(caudal, [0, 2, 7, 13, 18, 20], pad=0.006, embed=0.018),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], **more),
        "pelvic": Fin(pelvic, [0, 1, 2, 5], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.0690, SNOUT - 0.040, z(0.326)])
PECTORAL_ALONG = unit([0.30, -0.02, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.026, SNOUT - 0.144, z(0.340)])
PELVIC_ALONG = unit([0.20, -0.20, 0.95])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, -0.92, 0]), PELVIC_ALONG))

LIP_HEIGHT = ([0.0, 0.004, 0.036, 0.060, MOUTH_CORNER], [0.0215, 0.0225, 0.0235, 0.0190, 0.0110])     # of the upper lip, along the mouth


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT + 0.03, 0))
    body = model.bone("body", "root", (0, SNOUT + 0.02, z(0.41)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)) - 0.004, z(0.076)))
    model.bone("dorsal_fin_1", "body", (0, float(top(0.275)), z(0.275)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(JOINTS[0])), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, float(bot(0.522)), z(0.522)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0] + (1, 0)

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        """The last attribute is the height on the unrolled skin: that of the widest point, plus the way round the girth."""
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=[(*a, -uv[1] / DENSITY) for a, uv in zip(attrs, flat)], mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 0.5
        return 0.0, float(top(d) + min(bot(d), top(d) - 0.017)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            name = "throat" if i == CORNER_RING - 1 and k > WIDEST else "mouth"
            mesh.add(points, patch(name, 4), inside=(0, SNOUT + 0.08, z(0.030)), island=name)
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            if STEP[k] or STEP[k + 1]:
                mesh.add(points, patch("gills", 4), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    add_lips(body, loft, corner)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.74, 0.95, 1) + centre - (0, 0, 0.027)
        chosen = range(POINTS) if index < FIRST_CAUDAL else [0, 3, 4, 7]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                # it shows the skin that lies over it
                skin(mesh, [p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])],
                     [loft.flat[index][a] - (9, 0), loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - (9, 0)],
                     [(*ring[j], j, index, loft.girth[index][j]) for j in (a, a, b, b)], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((0, 3), (3, 4), (4, 7)):
        caudal.add([ring[a], ring[a] * (-1, 1, 1), ring[b] * (-1, 1, 1), ring[b]], [flat[3] + corner - (2, 0)] * 4,
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open. Its lip bulges as the upper one does.
    def jaw_ring(d, scale=1.0, bulge=0.0, tongue=0.0060):
        lip, *below = chin_points(d, scale, bulge)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0004, z(d)), *below], d)
    front = jaw_ring(0.0, 1.0, 0.002, tongue=0.0006)
    front[3, 2] += 0.007        # the chin recedes below the lip
    front[4, 2] += 0.009
    chin = Loft([front, jaw_ring(0.036, 1.0, 0.0050), jaw_ring(MOUTH_CORNER + 0.007, 1.012) - (0, 0.0008, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - float(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.030, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", mirrored=True)

    far_eye = add_eyes(body, loft)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    # From afar the blunt snout is closed by one face; its lowest point is where add_far puts the tip of the jaw.
    tip, hinge, flip = loft.rings[0], loft.rings[CORNER_RING], np.array([-1, 1, 1])
    chin_tip = np.array([0, tip[WIDEST, 1] + 0.4 * (hinge[-1, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]])
    lip_at = loft.flat[0][WIDEST] + corner + (1, -2)
    model.far["body"].add([tip[0], tip[WIDEST], chin_tip, tip[WIDEST] * flip], [lip_at] * 4, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_lips(body, loft, corner):
    """The thick upper lip: a roll that runs from the middle of the snout to the corner of the mouth and closes
    the snout in front. It shows the texels of the skin it lies on, so the lip is painted only once."""
    def on_skin(ring, height):
        """Place on the side of the upper jaw at a height above the mouth."""
        side = ring[:WIDEST + 1][::-1]
        high = side[0, 1] + height
        return np.array([np.interp(high, side[:, 1], side[:, 0]), min(high, side[-1, 1]), np.interp(high, side[:, 1], side[:, 2])])

    row, stations = -float(mouth(MOUTH_CORNER)) * DENSITY, []
    for ring, d, out, ahead in ((loft.rings[0], 0.004, 0.0055, 0.0040), (loft.rings[1], 0.036, 0.0082, 0.0014), (loft.rings[2], MOUTH_CORNER, 0.0012, 0.0)):
        high = float(np.interp(d, *LIP_HEIGHT))
        upper, bulge, edge = on_skin(ring, high), on_skin(ring, 0.55 * high), on_skin(ring, 0.0)
        stations.append([(upper, high), (bulge + (out, 0, -ahead), 0.55 * high), (edge + (0.7 * out, -0.0002, -0.7 * ahead), 0.0)])
    tip, high = loft.rings[0], float(LIP_HEIGHT[1][0])
    centre = [(tip[0], tip[0, 1] - tip[WIDEST, 1]), (np.array([0, tip[WIDEST, 1] + 0.55 * high, z(0.0)]), 0.55 * high), (np.array([0, tip[WIDEST, 1], z(0.0008)]), 0.0)]
    first = loft.flat[0][WIDEST, 0] + 0.6     # the tip itself is not wide enough to show all rows of the lip

    def place(point, height):
        return np.array([max(point[2] * DENSITY, first), row - height * DENSITY]) + corner

    line = [centre, *stations]
    for a, b in zip(line, line[1:]):
        for k in (0, 1):
            quad = [a[k], b[k], b[k + 1], a[k + 1]]
            for side in (1, -1):
                body.add([p * (side, 1, 1) for p, _ in quad], [place(p, h) for p, h in quad], outward=(side * 0.5, 0.2, -0.3), island="skin", mirrored=True)


def enlarge(model):
    """From shares of the length to the size in the game. Only once everything is painted, as the painters think in shares."""
    meshes = [bone.mesh for bone in model.bones.values()] + list(model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():    # near and far skin share some
        face.points = [tuple(c * LENGTH for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * LENGTH for c in bone.pivot)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 2, 3), (CORNER_RING + 2, 4), (CORNER_RING, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, SNOUT + EYE["h"], z(EYE["d"])])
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

    foot, dome = circle(SOCKET, -0.0035), circle(0.80, 0.0090)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.005, np.arange(4) * 90 + 45)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so all colours are painted brighter
# than they look on a living fish; in that light they come out as they should.

# From the back to the belly, by the share of the girth.
SKIN_AT = [0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.80, 0.90, 1.00]
SKIN = {
    "wild": [(82, 78, 62), (96, 91, 70), (128, 120, 90), (152, 141, 108), (164, 151, 119), (174, 160, 128), (186, 173, 140), (184, 174, 146), (166, 158, 134)],
    "gold": [(232, 98, 30), (240, 108, 34), (254, 122, 42), (255, 132, 48), (255, 142, 54), (255, 150, 64), (255, 162, 84), (255, 172, 104), (250, 176, 114)],
}
BASE = {"wild": (74, 66, 54), "gold": (226, 88, 28)}        # the root of each scale
RIM = {"wild": (206, 192, 152), "gold": (255, 186, 104)}    # its free edge
DARK = (42, 38, 34)                                         # bars and blotches of the wild form

# The rows of scales run level along the flank and close ranks towards the tail.
ROW_ZERO = ([0.25, 0.45, 0.60, 0.72, 0.83], [0.040, 0.036, 0.024, 0.012, 0.007])
ROW_WIDTH = ([0.25, 0.45, 0.60, 0.72, 0.83], [0.0205, 0.0205, 0.0180, 0.0145, 0.0130])
SCALE_LENGTH = ([0.0, 0.30, 0.55, 0.72, 0.83], [0.0195, 0.0195, 0.0185, 0.0165, 0.0150])
_AT = np.linspace(0, 1, 1001)
_COLUMNS = np.concatenate([[0], np.cumsum(0.001 / np.interp(_AT[1:], *SCALE_LENGTH))])
BULGE = 0.95     # how far the middle of a scale's free edge reaches beyond its corners, in scale lengths


def scales(d, h):
    """Scales lie like tiles in alternating rows, each covering the root of the next one behind. Returns the
    row and column of the scale on top at each place, how far the place lies behind the edge of the scale in
    front, and how far before the free edge of its own, both as shares of a scale's length."""
    rows = (np.interp(d, *ROW_ZERO) - h) / np.interp(d, *ROW_WIDTH)
    along = np.interp(d, _AT, _COLUMNS)
    shape = np.shape(d)
    root, ahead, row, column = np.full(shape, 9.0), np.full(shape, 9.0), np.zeros(shape), np.zeros(shape)
    for near in (-1, 0, 1):
        r = np.round(rows) + near
        off = rows - r
        behind = along + 0.5 * (r % 2) + BULGE * off ** 2     # behind the round edges of this row
        seen = np.abs(off) < 0.5 + 0.25 / BULGE     # there the edge of the next row takes over
        share = behind - np.floor(behind)
        closer = seen & (share < root)
        row, column = np.where(closer, r, row), np.where(closer, np.floor(behind), column)
        root = np.where(closer, share, root)
        ahead = np.where(seen, np.minimum(ahead, 1 - share), ahead)
    return row, column, root, ahead


def by_scale(pattern, d, h):
    """A pattern whose edges run along the scales, as each scale takes one colour or the other almost as a whole."""
    row, column, _, _ = scales(d, h)
    middle = np.interp(column + 0.5 - 0.5 * (row % 2) - 0.10, _COLUMNS, _AT), np.interp(d, *ROW_ZERO) - row * np.interp(d, *ROW_WIDTH)
    return 0.50 * pattern(*middle) + 0.50 * pattern(d, h)


# The bars of the wild form: place at mid-flank, half width, strength. The third runs through the blotch of the flank.
BARS = [(0.318, 0.021, 0.66), (0.398, 0.022, 0.82), (0.480, 0.024, 0.95), (0.560, 0.021, 0.95), (0.633, 0.019, 0.95), (0.700, 0.015, 0.95), (0.758, 0.011, 0.85)]
# Black blotches: place, height, reach along and up, strength. The one of the flank and that on the root of the tail
# are the marks of the species; on the hind bars there are often smaller ones between them.
BLOTCHES = [(0.480, 0.040, 0.029, 0.037, 1.0), (0.560, 0.036, 0.015, 0.018, 0.55), (0.633, 0.028, 0.016, 0.022, 0.75), (0.700, 0.020, 0.013, 0.018, 0.70), (0.812, 0.013, 0.020, 0.032, 1.0)]


def bars(d, h, t):
    """How strongly the dark bars show, 0..1: full on the back, fading out over the belly."""
    def pattern(d, h):
        d = d + 0.014 * (noise(d * 22, h * 22, 24) - 0.5)
        lean = 0.10 * (h - 0.04)        # the bars slant a little forward from the back to the belly
        dark = np.zeros(np.shape(d))
        for at, half, strength in BARS:
            half = half * (1 + 1.1 * np.clip(h - 0.08, 0, 0.12))
            dark = np.maximum(dark, strength * step(1.30, 0.70, np.abs(d - at - lean) / half))
        return dark
    return by_scale(pattern, d, h) * np.interp(t, [0.0, 0.10, 0.45, 0.70, 0.84, 0.92], [0.60, 0.85, 1.0, 0.88, 0.48, 0.05])


def blotches(d, h):
    def pattern(d, h):
        d, h = d + 0.012 * (noise(d * 40, h * 40, 25) - 0.5), h + 0.012 * (noise(d * 40, h * 40, 29) - 0.5)
        dark = np.zeros(np.shape(d))
        for at, high, along, up, strength in BLOTCHES:
            dark = np.maximum(dark, strength * step(1.18, 0.80, np.hypot((d - at) / along, (h - high) / up)))
        return dark
    return by_scale(pattern, d, h)


# The lateral line: a front part high on the flank, and a second one along the middle of the tail.
LATERAL = [(0.290, 0.112), (0.360, 0.128), (0.440, 0.128), (0.520, 0.112), (0.590, 0.082)]


def lateral_spots(d, h):
    """Dark spots strung along the lateral line and behind it along the middle of the tail."""
    row, column, _, _ = scales(d, h)
    away, _ = paintkit.polyline_distance(d, h, LATERAL)
    back = np.where((d > 0.56) & (d < 0.80), np.abs(h - np.interp(d, *ROW_ZERO)), 1.0)
    return step(0.012, 0.006, np.minimum(away, back)) * (paintkit.cell_random(column, row, 71) < 0.62)


def scaled(form, colour, d, h, t, shown):
    """Large scales as a calm net: a darker root behind the edge of the scale in front, a pale free edge."""
    row, column, root, ahead = scales(d, h)
    chance = paintkit.cell_random(column, row + 40, 5)
    colour = colour * (1 + 0.09 * (chance - 0.5) * shown)[..., None]
    deep = step(0.50, 0.10, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.80, 0.92], [0.20, 0.32, 0.36, 0.34, 0.24, 0.06])
    pale = step(0.50, 0.15, ahead) * step(0.12, 0.30, root) * np.interp(t, [0.03, 0.12, 0.30, 0.60, 0.85], [0.08, 0.18, 0.32, 0.34, 0.14])
    colour = mix(colour, BASE[form], shown * deep * (0.80 + 0.4 * chance) * (0.70 if form == "gold" else 1.0))
    return mix(colour, RIM[form], shown * pale)


def coat(form, d, h, t):
    """Colour of trunk and nape without the relief."""
    gold = form == "gold"
    colour = ramp(t, SKIN_AT, SKIN[form])
    cloud = noise(d * 13, h * 13, 42)
    if gold:    # deeper orange and yellow in soft clouds
        colour = mix(colour, (250, 104, 34), 0.38 * step(0.50, 0.85, cloud) * step(0.95, 0.75, t))
        colour = mix(colour, (255, 178, 74), 0.36 * step(0.45, 0.15, cloud) * step(0.12, 0.35, t))
    else:       # an olive shine on the shoulder, violet-grey further back
        colour = mix(colour, (164, 152, 92), 0.42 * step(0.42, 0.28, d) * step(0.12, 0.35, t) * step(0.98, 0.80, t))
        colour = mix(colour, (142, 130, 124), 0.40 * step(0.40, 0.62, d) * step(0.20, 0.40, t))
        colour = mix(colour, (118, 108, 86), 0.30 * step(0.50, 0.85, cloud))
    colour = scaled(form, colour, d, h, t, step(0.97, 0.88, t) * step(0.012, 0.03, t))
    if gold:
        return colour
    colour = mix(colour, DARK, 0.76 * bars(d, h, t))
    colour = mix(colour, DARK, 0.34 * lateral_spots(d, h))
    return mix(colour, (26, 24, 24), 0.92 * blotches(d, h))


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t, h = (attrs[..., i] for i in range(7))
    d, y, h = d + 0.5, y - SNOUT, h - SNOUT
    gold = form == "gold"
    colour = coat(form, d, h, t)
    if gold:    # a few black flecks left over from the young fish
        for at, high, along, up in ((0.300, 0.236, 0.022, 0.012), (0.704, 0.094, 0.011, 0.009), (0.795, 0.046, 0.010, 0.010)):
            colour = mix(colour, (74, 46, 34), 0.85 * step(1.1, 0.7, np.hypot((d - at) / along, (h - high) / up) + 0.9 * (noise(d * 90, h * 90, 61) - 0.5)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.80, 0.90, 1.0], [0.90, 0.96, 1.01, 1.02, 1.01, 0.99, 0.95, 0.95, 0.98])[..., None]
    colour *= (1 + 0.05 * (noise(d * 14, t * 6, 1) - 0.5))[..., None]
    colour = mix(colour, CAUDAL[form][0], 0.45 * step(0.825, 0.846, d))      # the last scales take on the tone of the fin
    colour *= (1 - 0.16 * step(0.03, 0.0, t) * (d > 0.275) * (d < 0.772))[..., None]     # the foot of the dorsal fin
    # shadow behind the gill cover, the fleshy root of the pectoral fin
    root = step(1.1, 0.7, np.hypot((d - 0.328) / 0.014, (y + 0.040) / 0.028))
    colour = mix(colour, (190, 170, 138) if not gold else (255, 150, 76), 0.60 * root)
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, y, k, ring, t, h), colour)


PREOPERCLE = [(0.186, 0.076), (0.196, 0.034), (0.197, -0.020), (0.189, -0.062), (0.166, -0.088), (0.124, -0.094)]
HEAD_AT = [0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00]
HEAD = {
    "wild": [(88, 84, 68), (98, 94, 74), (118, 113, 88), (146, 138, 106), (164, 154, 118), (180, 168, 130), (186, 170, 136), (180, 162, 138)],
    "gold": [(236, 92, 32), (242, 98, 34), (254, 118, 44), (255, 136, 56), (255, 144, 64), (255, 152, 78), (255, 160, 90), (252, 172, 108)],
}
LIP = {"wild": np.array((132, 122, 100)), "gold": np.array((255, 122, 78))}
CHIN = {"wild": np.array((164, 150, 122)), "gold": np.array((255, 146, 84))}
FOLD = {"wild": (58, 50, 42), "gold": (176, 62, 26)}
GAP = {"wild": (38, 28, 26), "gold": (112, 34, 22)}


def paint_head(form, d, y, k, ring, t, h):
    gold = form == "gold"
    # The texture before the corner of the mouth is straightened; this is the height on the unrolled skin without that.
    high = h + np.where(d < MOUTH_CORNER, mouth(d) - float(mouth(MOUTH_CORNER)), 0)
    head = ramp(t, HEAD_AT, HEAD[form])
    mottle = noise(d * 60, h * 56, 2)
    head *= (1 + (0.12 if not gold else 0.07) * (mottle - 0.5))[..., None]
    if not gold:
        head = mix(head, (100, 96, 78), 0.45 * step(0.10, 0.04, d) * step(0.70, 0.30, t))       # the dusky snout
    head = mix(head, CHIN[form] + 10, 0.85 * step(0.62, 0.82, t) * step(0.150, 0.080, d))     # the throat takes over the tone of the chin
    sides = step(0.93, 0.84, t)     # on the level throat a height says nothing about the place

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    line, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    behind = (d > np.interp(y, [-0.094, -0.088, -0.062, -0.020, 0.034, 0.076], [0.124, 0.166, 0.189, 0.197, 0.196, 0.186])) & (y < 0.092)
    cheek = ~behind & (d > 0.085) & (y < 0.040)
    glow = step(0.060, 0.012, np.hypot(d - 0.142, (y + 0.022) * 1.1))
    head = mix(head, (208, 194, 142) if not gold else (255, 164, 82), sides * cheek * 0.50 * glow)
    head *= (1 - sides * cheek * 0.16 * step(0.014, 0.002, line))[..., None]
    shine = behind * sides * step(0.004, 0.012, line) * step(0.062, 0.014, np.hypot(d - 0.240, (y - 0.010) * 0.75))
    head = mix(head, (182, 168, 112) if not gold else (255, 152, 74), 0.50 * shine * (0.5 + 0.7 * noise(d * 50, y * 50, 28)))
    # Rows of small scales on the cheek and larger ones on the gill cover, only hinted at.
    tile = 0.5 + 0.5 * np.sin(2 * np.pi * d / 0.0135) * np.sin(2 * np.pi * y / 0.0135)
    head *= (1 - 0.06 * sides * tile * (cheek | behind) * step(0.10, 0.125, d))[..., None]

    # The nape is scaled like the flank.
    nape = step(0.175, 0.215, d) * step(0.096, 0.116, h + 0.10 * (d - 0.22))
    head = mix(head, coat(form, d, h, t), nape)
    if not gold:
        # Dusky marks: two bands across the forehead between the eyes, one from the eye down the cheek, one on the upper corner of the gill cover.
        wobble = noise(d * 70, high * 70, 51) - 0.5
        for points, width, strength in (([(0.112, 0.092), (0.104, 0.122), (0.100, 0.170)], 0.0080, 0.34), ([(0.140, 0.100), (0.150, 0.150), (0.156, 0.230)], 0.0095, 0.34),
                                        ([(0.124, 0.040), (0.120, 0.006), (0.128, -0.036)], 0.0110, 0.16), ([(0.254, 0.086), (0.268, 0.058), (0.272, 0.030)], 0.0160, 0.42)):
            away, _ = paintkit.polyline_distance(d, high, points)
            head = mix(head, DARK, strength * sides * step(1.4, 0.4, away / width + 0.7 * wobble))

    head = mix(head, FOLD[form], 0.50 * sides * (line < 0.0022) * step(0.086, 0.050, y))
    head = mix(head, RIM[form], 0.30 * sides * behind * (line > 0.0030) * (line < 0.0074) * step(0.070, 0.04, y))
    # The edge of the gill cover is dark, with the light catching it just before.
    rim = (k > 2.5) * (k < 6.4) * sides
    head = mix(head, (212, 198, 156) if not gold else (255, 182, 104), 0.38 * rim * (ring > GILL_RING - 0.17) * (ring < GILL_RING - 0.06))
    head = mix(head, FOLD[form], 0.48 * rim * (ring > GILL_RING - 0.055))
    head *= np.interp(t, [0.0, 0.07, 0.20, 0.40, 0.68, 0.84, 1.0], [0.92, 0.98, 1.02, 1.02, 1.0, 0.96, 0.97])[..., None]

    # Thick lips, a fold behind them, a nostril on each side. Before the corner of the mouth
    # the height above the mouth is counted on the straightened texture.
    above = h - (float(mouth(MOUTH_CORNER)) - SNOUT)
    height = np.interp(d, *LIP_HEIGHT)
    front = (above > -0.002) & (d < MOUTH_CORNER + 0.006)
    end = MOUTH_CORNER + 0.006 - 0.8 * np.maximum(0, above - 0.005)
    lip = front & (above < height) & (d < end)
    fold = (above > -0.002) & ~lip & (above < height + 0.0040) & (d < end + 0.0045)
    head = mix(head, LIP[form], 0.92 * lip)
    head = mix(head, LIP[form] + np.array([30, 28, 26]), 0.55 * lip * (above > 0.40 * height) * (above < 0.78 * height))
    head = mix(head, LIP[form] * 0.70, 0.45 * lip * (above < 0.22 * height))
    head = mix(head, FOLD[form], 0.62 * fold)
    head = mix(head, GAP[form], 0.85 * step(MOUTH_CORNER + 0.007, MOUTH_CORNER + 0.001, d) * (above > -0.004) * (above < 0.0014))
    # Both lips end together in a rounded lobe just behind the lower jaw.
    lobe = np.hypot((d - MOUTH_CORNER - 0.002) / 0.0150, (y + MOUTH_DROP + 0.009) / 0.0115)
    here = (d > MOUTH_CORNER - 0.0005) & (y < 0.007 - MOUTH_DROP)
    head = mix(head, LIP[form] * 0.90, 0.90 * here * (lobe < 1))
    head = mix(head, FOLD[form], 0.55 * here * (lobe >= 1) * (lobe < 1.30))
    return mix(head, FOLD[form], 0.85 * (np.hypot(d - 0.070, high - 0.052) < 0.0036))


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + 0.5
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [CHIN[form] + 4, CHIN[form] - 4, CHIN[form] + 4, CHIN[form] + 14])
    colour *= (1 + 0.10 * (noise(d * 50, k * 5, 6) - 0.5))[..., None]
    lip = k < 2.04
    colour = mix(colour, LIP[form] * 0.92, 0.88 * lip)
    colour = mix(colour, LIP[form] * 1.14, 0.50 * lip * (k > 1.35) * (k < 1.75))
    colour = mix(colour, FOLD[form], 0.50 * (k > 2.04) * (k < 2.30) * step(0.004, 0.012, d))      # fold under the lower lip
    return mix(colour, GAP[form], 0.55 * (k < 1.12))


def paint_eye(form, attrs):
    """A large dark pupil: in a thin golden ring and a dusky olive iris, or in an orange iris on the gold form."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    gold = form == "gold"
    colour = ramp(b, [-0.9, 0.0, 0.9], [(156, 134, 78), (120, 100, 58), (70, 60, 42)] if not gold else [(255, 150, 48), (244, 120, 34), (190, 78, 26)])
    colour = np.where((radius < 0.70)[..., None], ramp(b, [-0.6, 0.6], [(206, 170, 90), (168, 134, 68)] if not gold else [(255, 208, 112), (255, 176, 74)]), colour)
    colour = np.where((radius < 0.56)[..., None], (14, 14, 20), colour)
    rim = ramp(b, [-1.2, -0.4, 0.5, 1.2], [(164, 152, 114), (142, 132, 100), (106, 100, 78), (104, 98, 78)] if not gold else [(255, 146, 70), (250, 124, 50), (236, 100, 36), (242, 104, 38)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    colour = np.where(((radius > 0.94) & (radius <= 1.05))[..., None], (48, 42, 34) if not gold else (142, 58, 26), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.22)) < 0.09)[..., None], (248, 248, 244), colour)


THIN = 0.0016   # half a ray, a little more than half a texel
SPINE = 0.0019
# Tone of the tail fin at its root, in its middle and at its edge, and of its rays.
CAUDAL = {"wild": ((112, 100, 80), (120, 104, 86), (96, 84, 74), (166, 146, 112)), "gold": ((255, 138, 54), (255, 150, 60), (252, 112, 42), (236, 92, 34))}


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    # where they stand closer than the texels can tell apart, they are left out
    return mix(colour, ray_colour, strength * (lines | twig) * step(1.6 * TEXEL, 3.2 * TEXEL, m.gap))


def ray_lengths(rays):
    return np.linalg.norm(np.subtract([tip for _, tip in rays], [base for base, _ in rays]), axis=1)


def from_edge(m, rays):
    """Distance of a place from the edge of a fin, along its rays."""
    return (1 - m.along) * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays))


def rows_of_spots(m, rays, size, start):
    """Spots between the soft rays, side by side in slanting rows: 0..1."""
    out = (m.along * np.interp(m.cell + m.across, np.arange(len(rays)), ray_lengths(rays)) - start) / size
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * (out + 0.10 * (m.cell % 2)))
    return step(0.45, 0.72, wave) * (out > -0.3) * (0.35 + 0.65 * (np.abs(m.across - 0.5) < 0.36))


def flecks(p, q, seed):
    """Leftover black of a gold fish: a few uneven flecks."""
    return step(0.80, 0.88, noise(p * 46, q * 46, seed))


def spiny_fin(form, m, p, q, rays, spines, notches):
    """Dorsal and anal fin are made and coloured alike: strong spines with a saw-toothed membrane, then branched rays.
    Wild: dusky, the soft part darker with rows of black-brown spots. Gold: orange-yellow, clear between the spines, with a red-orange hem."""
    gold = form == "gold"
    place = m.cell + m.across
    soft = m.cell >= spines - 1
    late = step(spines - 4, spines + 3, place)[..., None]
    if gold:
        front = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(250, 116, 42), (255, 146, 58), (255, 178, 96), (255, 196, 126)])
        back = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(252, 116, 42), (255, 142, 52), (255, 152, 58), (250, 112, 42)])
    else:
        front = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(92, 84, 66), (120, 107, 86), (128, 113, 92), (104, 92, 78)])
        back = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(92, 82, 66), (116, 100, 82), (106, 91, 77), (74, 66, 60)])
    colour = front * (1 - late) + back * late
    # the membrane is thinnest behind the middle of each spine
    window = step(0.26, 0.46, m.across + 0.10 * m.along) * step(1.02, 0.84, m.across) * step(0.04, 0.16, m.along) * step(0.85, 0.55, m.along)
    colour = mix(colour, (164, 146, 116) if not gold else (255, 200, 126), 0.45 * window * ~soft)
    if not gold:
        colour = mix(colour, (56, 48, 44), 0.44 * rows_of_spots(m, rays, 0.021, 0.022) * step(spines - 5, spines + 1, place))
    colour *= (1 + 0.08 * (noise(m.position * 50, m.along * 5, 7) - 0.5) - 0.12 * step(0.16, 0.0, m.along))[..., None]
    colour = np.where(soft[..., None], rays_of(m, colour, (150, 130, 102) if not gold else (238, 104, 36), THIN, 0.45, first=spines), colour)
    colour = np.where(((m.ray < SPINE) & ~soft)[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(120, 108, 86), (166, 150, 122), (176, 160, 134)] if not gold else [(244, 110, 40), (248, 132, 52), (255, 170, 92)]), colour)
    # behind each spine the membrane falls away from its tip
    limit = np.where(soft, 1 - 0.030 * np.sin(np.pi * m.across), 1 - np.interp(m.cell, [0, 4, spines - 2], notches) * np.clip(m.across, 0, 1) ** 0.8)
    border = from_edge(m, rays) - (1 - limit) * 0.075
    hem = (border < 0.0070) * (m.cell >= 0)
    colour = mix(colour, (58, 50, 46) if not gold else (240, 88, 34), (0.55 if not gold else 0.60) * hem * step(0, 3, place))
    if gold:
        colour = mix(colour, (70, 44, 34), 0.80 * soft * flecks(p, q, 83) * step(0.045, 0.020, from_edge(m, rays)))
    return colour, limit


def paint_dorsal(form, m, p, q, first, last):
    """The whole fin, of which each part shows the membranes from `first` to `last`."""
    colour, limit = spiny_fin(form, m, p, q, dorsal_rays(), SPINES, [0.34, 0.24, 0.13])
    shown = (m.cell >= first) & (m.cell <= last)
    return colour, shown & ((m.along <= limit) | (m.ray < np.where(m.cell >= SPINES - 1, THIN, SPINE)) & (m.along <= 1.02))


def paint_anal(form, m, p, q):
    colour, limit = spiny_fin(form, m, p, q, anal_rays(), ANAL_SPINES, [0.34, 0.20, 0.13])
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along <= 1.02) & (m.along >= 0)


def paint_pelvic(form, m):
    """Dusky with a pale front edge, or orange."""
    gold = form == "gold"
    colour = ramp(m.along, [0.0, 0.4, 0.85, 1.0], [(126, 114, 90), (94, 84, 70), (72, 64, 57), (62, 55, 52)] if not gold else [(255, 150, 64), (255, 156, 68), (255, 136, 54), (246, 106, 42)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (152, 136, 110) if not gold else (240, 110, 40), THIN, 0.45, first=1)
    colour = mix(colour, (138, 126, 106) if not gold else (255, 198, 122), 0.80 * (m.inside & (m.cell == 0) & (m.across < 0.45)))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_caudal(form, m, p, q, rays):
    gold = form == "gold"
    root, middle, edge, ray = CAUDAL[form]
    colour = ramp(m.along, [0.0, 0.18, 0.60, 1.0], [root, mix(np.array(root, float), middle, 0.6), middle, edge])
    if not gold:
        colour = mix(colour, (60, 52, 46), 0.32 * rows_of_spots(m, rays, 0.024, 0.040) * step(0.94, 0.75, m.along))
        colour = mix(colour, (48, 42, 38), 0.45 * step(0.08, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.42, branch=0.45)
    rim = from_edge(m, rays) < 0.0065
    colour = mix(colour, (56, 48, 44) if not gold else (240, 86, 34), 0.50 * rim)
    if gold:
        colour = mix(colour, (70, 44, 34), 0.80 * flecks(p, q, 90) * step(0.60, 0.80, m.along))
    limit = 1 - 0.02 * np.sin(np.pi * m.across)
    return colour, m.inside & (m.along <= limit) | (m.ray < THIN) & (m.along > 0) & (m.along < 1)


def paint_pectoral(form, m):
    """Clear in life: only a tinge over the flank behind it, olive-yellow or orange, with darker rays."""
    gold = form == "gold"
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(172, 152, 108), (166, 146, 104), (160, 141, 102), (148, 132, 100)] if not gold else [(255, 138, 56), (255, 154, 66), (255, 164, 76), (255, 154, 70)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 6, 19) - 0.5))[..., None]
    colour = rays_of(m, colour, (104, 90, 66) if not gold else (238, 118, 44), THIN, 0.55, branch=0.45)
    colour = mix(colour, (112, 98, 72) if not gold else (240, 118, 44), 0.5 * ((m.cell == 0) & (m.across < 0.35)))
    return colour, m.inside & (m.along <= 1 - 0.05 * (1 - np.abs(2 * m.across - 1)))


PLAIN = {"wild": {"mouth": (124, 84, 76), "throat": (150, 134, 108), "gills": (74, 60, 48)},
         "gold": {"mouth": (170, 84, 66), "throat": (250, 140, 76), "gills": (170, 62, 28)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(form, skin, attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
        if name == "throat":    # only the edge towards the outside is skin
            colour[y:y + PATCH, x:x + PATCH - 2] = PLAIN[form]["mouth"]
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    tongues = paintkit.cell_random(ys // 3, 0, 31)
    last = int(np.nonzero(skin)[1].max())
    alpha &= ~((xs > last - 4) & (xs <= last + 3) & (ys > 40) & (ys < 150) & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.35 + 0.58 * tongues))
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m, p, q: paint_dorsal(form, m, p, q, 0, SPLIT), "dorsal_2": lambda m, p, q: paint_dorsal(form, m, p, q, SPLIT, len(whole)),
                "anal": lambda m, p, q: paint_anal(form, m, p, q), "caudal": lambda m, p, q: paint_caudal(form, m, p, q, parts["caudal"].rays),
                "pelvic": lambda m, p, q: paint_pelvic(form, m), "pectoral": lambda m, p, q: paint_pectoral(form, m)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin = paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else parts[name].rays)
        fin_colour, fin_alpha = painter(fin, attrs[..., 0], attrs[..., 1])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Distances are shares of the length here as well.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = JOINTS[0] - 0.275
    clip.hold("dorsal_fin_1", "position", (0, -front * LENGTH, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear * LENGTH, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Hovering over its piece of rock: the broad pectoral fins scull in turn, the soft ends of the dorsal and
    # anal fin and the tail fin ripple against each other.
    idle = animkit.Clip(2.8, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.8, 50), ("tail", 1.8, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-22 + 16 * sine(phase, 2, l)), s * 10 * sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.3 * sine(phase, 2, 40), 1.3 * sine(phase, 2, 110)))
    idle.rotate("anal_fin", lambda phase: (0, -1.7 * sine(phase, 2, 70), 2.0 * sine(phase, 2, 140)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.004 * LENGTH * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.6 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 lengths a second: two tail beats a second. The deep front half stays stiff, the
    # tail does the work, and the pectoral fins row along.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 4.5, 50), ("tail", 9.0, 100), ("caudal_fin", 13.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 13 * sine(phase, 2, l)), s * 8 * sine(phase, 2, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 4))
    fold_dorsal(swim, 0.012, 0.008)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.0, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    fold_dorsal(dart, 0.050, 0.044)
    dart.hold("anal_fin", "position", (0, 0.026 * LENGTH, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (0.085 - SNOUT - 0.03 + 0.05 * max(0.0, -curl(phase))) * LENGTH, 0))
    for bone, degrees in (("body", 8), ("rear", -13), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, 16, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 5 + 3 * max(0.0, curl(phase)), 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
    check_layout(fish)
    enlarge(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
