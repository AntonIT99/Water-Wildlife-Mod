"""Devils Hole pupfish (Cyprinodon diabolis): model, both textures and animations.

    python tools/species/devils_hole_pupfish.py            writes the four asset files
    python tools/species/devils_hole_pupfish.py --layout   writes textures that show the layout instead

A fish of 2.5 cm total length at real size: 16 units to the block, so 0.4 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it.

The smallest of the pupfishes keeps the looks of a young one: large head, large eye, slim body, a long anal
fin, a rounded tail fin and no pelvic fins at all. No photo shows it exactly from the side, so the outline
joins what those of swimming males show with the description of the species: dorsal fin behind the middle, 12
rays in it, 17 in the pectoral and 28 in the tail fin, a deep and short tail stalk.

One model carries two textures. The male is slate brown with metallic blue flanks, a violet sheen on the gill
cover and black edges to all fins; the female is yellowish brown above and pale below, with a green gill
cover, yellow edges to pectoral and tail fin and a black one to the dorsal fin. Neither has bold bars.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "devils_hole_pupfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 256, 128
LENGTH = 0.4
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 2.35          # texels per percent
EYE_DENSITY = 3.6
SNOUT = 19.6            # height of the lower lip, which puts the tip of the anal fin at y = 0
MIDDLE = SNOUT + 1.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.2, -1.2, 3.1),
    (1.0, 3.7, -2.7, 4.0),
    (3.0, 6.0, -4.7, 5.4),
    (6.0, 8.2, -6.4, 6.7),
    (10.0, 10.2, -8.0, 7.7),
    (15.0, 11.8, -9.3, 8.4),
    (21.0, 12.9, -10.3, 8.8),
    (28.0, 13.7, -11.1, 8.8),
    (34.0, 13.9, -11.3, 8.5),
    (41.0, 13.6, -11.0, 7.7),
    (48.0, 12.8, -10.1, 6.8),
    (55.0, 11.5, -8.6, 5.7),
    (61.0, 10.0, -7.2, 4.8),
    (66.0, 8.8, -6.2, 4.1),
    (71.0, 8.0, -5.6, 3.4),
    (76.0, 7.7, -5.5, 2.4),
    (80.5, 7.8, -5.6, 0.0),
])
MOUTH_CORNER = 3.0
JOINTS = (43.5, 61.0, 77.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear
AXIS = SNOUT + 1.1                # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Five facets a side, each looking its own way.
BODY_SHAPE = [(0.42, 0.024), (0.77, 0.135), (1.00, 0.500), (0.71, 0.890)]
REAR_SHAPE = [(0.42, 0.024), (0.77, 0.140), (1.00, 0.500), (0.71, 0.890)]
TAIL_SHAPE = [(0.80, 0.130), (0.80, 0.130), (1.00, 0.520), (0.76, 0.890)]    # four facets are enough at the tail
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.75, 0.85, 0.0, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the top of the snout and falls steeply."""
    return SNOUT + 1.2 - np.asarray(d) * 2.6 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=0.6):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


UPPER_LIP = 1.0     # the upper lip begins this far behind the lower one
CHEEK_AT = 16.0
EYE = dict(d=10.3, y=SNOUT + 2.7, radius=4.2)
EYE_RIM = 1.08      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.52, 0.05), (0.90, 0.34))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    corner = section(MOUTH_CORNER, [(0.50, 0.02), (0.88, 0.11), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([CHEEK_AT] * 4 + [15.0, 14.0], [(0.50, 0.020), (0.90, 0.125), (1.0, 0.66), (0.70, 0.90)])
    # The ring through the eye bends the forehead only. Below point 1 it lies on straight lines, so that one face
    # reaches from the mouth to the cheek and the eye can sit on it.
    eye = section(EYE["d"], [(0.50, 0.015), (0.88, 0.12), (1.0, 0.66), (0.70, 0.89)])
    for k in range(2, POINTS):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([23.6, 24.2, 26.4, 28.0, 26.0, 23.0], [(0.45, 0.026), (0.83, 0.150), (1.03, 0.550), (0.72, 0.900)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(80.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.6, -0.5, -0.5, 0.0, -0.8, -1.6)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(35.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(53.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(70.5, TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL = 1, 2, 3, 4, 7, 9

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (192, 1), "eye": (196, 60), "jaw": (232, 60), "mouth": (232, 82), "gills": (240, 82),
          "dorsal": (2, 88), "anal": (68, 88), "pectoral": (128, 88)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (48.5, 64.0)
ANAL_BASE = (55.0, 67.0)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count, share=1.0):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin, or to
    a `share` of the way there."""
    return [((d, float(edge(d))), (d + share * (tip[0] - d), edge(d) + share * (SNOUT + tip[1] - edge(d))))
            for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


# The sexes differ little in the size of their fins, unlike other pupfishes.
SHARE = {"male": 1.0, "female": 0.90}


def dorsal_rays(form):
    """Twelve rays behind the middle of the body, a rounded fan that leans back."""
    return standing(DORSAL_BASE, top, [(51.6, 19.0), (55.2, 21.8), (60.4, 22.8), (66.0, 21.8), (70.6, 18.8), (72.8, 14.8), (72.0, 10.6)], 12, SHARE[form])


def anal_rays(form):
    """Long: folded back it nearly reaches the tail fin."""
    return standing(ANAL_BASE, bot, [(57.4, -14.0), (60.8, -17.8), (66.0, -19.4), (71.6, -18.8), (75.6, -16.0), (77.2, -12.0), (76.2, -8.2)], 10, SHARE[form])


def caudal_rays(form=None):
    """A fan with a convex rear edge."""
    ts = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(ts), [0.0, 0.3, 0.55, 0.78, 0.92, 1.0], [100.0, 99.5, 98.0, 95.4, 92.6, 89.6])
    high = np.interp(np.abs(ts), [0.0, 0.3, 0.55, 0.78, 0.92, 1.0], [0.0, 3.6, 6.7, 9.2, 10.2, 10.3]) * np.sign(ts)
    return [((77.8, AXIS + 5.9 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays(form=None):
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(12.2, 4.4), (14.8, 2.8), (15.6, 0.2), (14.6, -2.8), (11.8, -5.0), (8.6, -5.8)], 9)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(2.1, -2.1, 9), tips)]


RAYS = {"dorsal": dorsal_rays, "anal": anal_rays, "caudal": caudal_rays, "pectoral": pectoral_rays}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y).
    They are those of the male, whose fins are a little larger and cover the female's."""
    return {
        "dorsal": Fin(dorsal_rays("male"), [0, 3, 6, 11], pad=0.45, embed=1.8),
        "anal": Fin(anal_rays("male"), [0, 3, 6, 9], pad=0.45, embed=1.6),
        "caudal": Fin(caudal_rays(), [0, 4, 10, 14], pad=0.4, embed=2.4),
        "pectoral": Fin(pectoral_rays(), [0, 3, 8], pad=0.45, embed=1.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([8.0, SNOUT - 4.4, z(29.6)])
PECTORAL_ALONG = unit([0.44, -0.30, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(top(d) + bot(d)) / 2, float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        if i in (CORNER_RING, EYE_RING) and k >= 2:     # the flat side of the head and the throat: one face from the mouth to the cheek
            if i == EYE_RING:
                continue
            corners = [(CORNER_RING, k), (CHEEK_RING, k), (CHEEK_RING, k + 1), (CORNER_RING, k + 1)]
            points, flat = [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners]
            attrs = [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners]
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, WIDEST), (0, WIDEST, POINTS - 1)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[3], tip[3] * flip, hinge[3] * flip, hinge[3]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[3], hinge[3] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # The tail fin needs none: its sheet turns inside the flesh of the tail stalk.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring, flat = loft.rings[index], loft.flat[index] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        # hardly narrower than the skin, or it would look forwards and catch the light as a bright strip
        inner = (ring - centre) * (0.87, 0.93, 1) + centre - (0, 0, 3.2)
        for k in range(POINTS - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (4, 0), flat[k], flat[k + 1], flat[k + 1] - (4, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own that ends in front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.35       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 1.0, float(z(2.2))), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * flip, back[0] * flip, back[0]], patch("mouth"), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + chin_corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)

    eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        # lit from their upper side: hanging down as they do, the other one would always be dark
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, without=("jaw",), tolerance=0.018)
    close_far_snout(model, loft, corner)
    return to_size(model), parts


def close_far_snout(model, loft, corner):
    """From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw."""
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv = loft.flat[0][WIDEST] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [lip_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, WIDEST), (CORNER_RING, WIDEST))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], float(z(EYE["d"]))])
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

    foot, dome = circle(EYE_RIM, -0.35), circle(0.80, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so everything is painted much brighter than
# it shall look, the silver close to white.

# From the back to the belly: the scales themselves, and the net of their edges.
SKIN = {
    "female": (([0.00, 0.12, 0.25, 0.38, 0.55, 0.72, 0.86, 1.00],
                [(130, 110, 64), (144, 122, 72), (200, 176, 110), (238, 216, 146), (250, 238, 190), (255, 248, 218), (255, 250, 228), (255, 250, 232)]),
               ([0.00, 0.12, 0.25, 0.38, 0.55, 0.72, 0.86, 1.00],
                [(94, 78, 44), (104, 86, 50), (146, 124, 74), (188, 164, 104), (214, 196, 146), (238, 226, 194), (250, 242, 218), (252, 246, 228)])),
    "male": (([0.00, 0.12, 0.25, 0.38, 0.55, 0.72, 0.86, 1.00],
              [(74, 66, 76), (76, 74, 100), (74, 112, 196), (62, 128, 246), (70, 118, 226), (86, 106, 182), (104, 104, 154), (112, 108, 146)]),
             ([0.00, 0.12, 0.25, 0.38, 0.55, 0.72, 0.86, 1.00],
              [(48, 42, 52), (48, 46, 68), (40, 60, 126), (30, 66, 162), (38, 64, 150), (54, 66, 128), (76, 76, 120), (92, 88, 122)])),
}
SCALE, ROW = 6, 4       # length of a scale and distance of the rows of scales, in texels
BLACK, YELLOW = (16, 16, 26), (255, 216, 52)


def scales():
    """The scale each texel belongs to: the texels to its rear edge, the numbers of column and row, and how far
    away its middle lies along the texture and across it. Every other row is shifted by half a scale, and the
    rounded rear edges of neighbouring rows meet, which draws the net of diamonds."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        shift = 0.5 * (j % 2)
        reach = 1 - 0.5 * np.abs(row - j) ** 1.35
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([(i + shift + reach - xs / SCALE) * SCALE, i, j, (i + shift + 0.5) * SCALE - xs, j * ROW + 1 - ys])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a narrow soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def paint_skin(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    rim, i, j, dx, dy = scales()
    chance = paintkit.cell_random(i, j, 5)
    plate, net = ramp(t, *SKIN[form][0]), ramp(t, *SKIN[form][1])
    plate = plate * (1 + 0.10 * (chance - 0.5))[..., None]
    colour = (male_colours if form == "male" else female_colours)(plate, net, rim <= 1.0, d, h, t, chance, dx, dy)

    # Form, painted softly and alike on both sides: shade behind the gill cover and under the dorsal fin.
    colour *= (1 - 0.24 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.5) * (k < 4.4))[..., None]
    colour *= (1 - 0.14 * (t < 0.04) * (d > DORSAL_BASE[0]) * (d < DORSAL_BASE[1]))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.10 * step(9.85, 10.0, ring) * (k > 2.0))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, d, h, k, ring, t), colour)


def female_colours(plate, net, edge, d, h, t, chance, dx, dy):
    """Plain: yellowish brown above, a pale yellow silver on the flank."""
    shine = step(0.24, 0.32, t) * step(0.72, 0.52, t) * step(76, 60, d) * (chance > 0.5)
    colour = mix(plate, (246, 250, 236), 0.42 * shine)
    colour = mix(colour, net, 0.42 * edge)
    # a hint of a darker line where the brown of the back ends, broken up scale by scale
    colour = mix(colour, (150, 124, 70), 0.24 * step(0.10, 0.03, np.abs(t - 0.36)) * (0.4 + 0.6 * chance) * step(30, 40, d))
    return mix(colour, (255, 226, 122), 0.40 * step(66, 78, d) * step(0.16, 0.34, t))       # the tail stalk turns yellow


def male_colours(plate, net, edge, d, h, t, chance, dx, dy):
    """Slate brown, and metallic blue on the upper flank, where whole scales flash."""
    towards = step(82, 58, d)
    colour = mix(plate, (78, 88, 146), 0.45 * (1 - towards) * step(0.16, 0.30, t))      # duller towards the tail
    gleam = step(0.20, 0.30, t) * step(0.62, 0.42, t) * step(74, 54, d)
    colour = mix(colour, (72, 176, 255), 0.62 * gleam * (0.30 + 0.70 * (chance > 0.40)))
    colour = mix(colour, net, 0.48 * edge)
    heart = step(1.0, 0.3, np.hypot(dx / 2.6, dy / 2.6))
    colour = mix(colour, (140, 214, 255), 0.45 * heart * gleam * (chance > 0.55))
    # golden glints on single scales of the back
    return mix(colour, (204, 164, 92), 0.50 * step(1.0, 0.5, np.hypot(dx / 1.7, dy / 1.7)) * step(0.25, 0.19, t) * (t > 0.02) * (chance > 0.70) * (d < 66))


CROWN = {"female": [(132, 112, 66), (146, 124, 76), (190, 168, 110), (232, 214, 156), (250, 238, 200), (255, 248, 226), (255, 250, 232)],
         "male": [(78, 70, 74), (82, 78, 92), (84, 92, 138), (78, 100, 178), (88, 104, 182), (104, 108, 166), (114, 110, 152)]}


def paint_head(form, d, h, k, ring, t):
    """Smooth to the eye, and a large gill cover with a sheen of its own: violet on the male, green on the female."""
    male = form == "male"
    head = ramp(t, [0.0, 0.14, 0.26, 0.38, 0.55, 0.78, 1.0], CROWN[form])
    head = head * (1 + 0.10 * (noise(d * 0.7, t * 13, 3) - 0.5))[..., None]
    sides = step(0.93, 0.80, t)     # on the level throat a height says nothing about the place
    head = mix(head, (76, 74, 96) if male else (190, 162, 100), 0.55 * step(6.5, 3.0, d))      # the snout

    # Cheek, then the gill cover behind the edge of the preopercle.
    heights, lengths = [-8.0, -6.4, -4.0, -1.0, 2.0, 5.0], [14.6, 16.8, 18.4, 19.0, 19.0, 18.6]
    crease, _ = polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h > -9.0)
    plate = step(1.3, 0.3, np.hypot((d - 23.4) / 5.6, (h + 0.8) / 8.6)) * behind * sides * step(6.4, 3.4, h)
    head = mix(head, (134, 98, 226) if male else (156, 216, 134), 0.72 * plate)
    head = mix(head, (172, 146, 244) if male else (206, 244, 176), 0.40 * sides * behind * step(6.4, 3.4, h) * spot(d, h, (23.0, 1.6), (2.4, 3.6), 0, 0.7))
    head = mix(head, (44, 40, 92) if male else (150, 126, 74), 0.60 * sides * step(0.65, 0.25, crease))
    head = mix(head, (92, 140, 246) if male else (240, 246, 226), 0.60 * sides * spot(d, h, (13.6, -4.0), (2.8, 1.4), -28, 0.4))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (30, 28, 62) if male else (124, 100, 56), 0.75 * (ring > GILL_RING - 0.075) * (k > 1.4) * (k < 4.2))

    # a nostril, and the lips around the small slanting mouth
    head = mix(head, (30, 28, 40) if male else (92, 72, 36), 0.8 * (np.hypot((d - 5.2) / 0.50, (h - 5.0) / 0.40) < 1))
    above = h - (mouth(d) - SNOUT)
    head = mix(head, (108, 108, 134) if male else (232, 208, 150), 0.80 * (d < 3.2) * (above > 0) * (above < 1.2))
    return mix(head, (24, 24, 40) if male else (104, 80, 44), 0.85 * (d < 3.4) * (np.abs(above) < 0.28))


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    tones = [(108, 108, 134), (108, 108, 134), (108, 112, 158), (114, 112, 152)] if form == "male" else [(234, 210, 154), (234, 210, 154), (250, 236, 196), (255, 248, 226)]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], tones)
    return mix(colour, (24, 24, 40) if form == "male" else (104, 80, 44), 0.6 * (k < 0.18) * (d > 0.4))


def paint_eye(form, attrs):
    """Large round pupil and a blue iris, vivid on the male and only tinted on the female."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    if form == "male":
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(108, 178, 250), (74, 148, 244), (50, 110, 210), (38, 72, 150)])
    else:
        iris = ramp(height, [-0.8, 0.0, 0.45, 0.85], [(226, 236, 236), (180, 208, 222), (128, 160, 180), (112, 118, 104)])
    colour = mix(iris, (30, 36, 72) if form == "male" else (120, 112, 84), 0.60 * step(0.86, 0.96, radius))     # the shaded rim of the socket
    colour = np.where((radius < 0.55)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.70), np.abs(b - 0.75)) < 0.30)[..., None], (246, 250, 252), colour)


# Clear fins cannot be shown by a cut-out texture: they take a tone between water and flesh.
FIN = {"female": dict(base=(236, 214, 150), clear=(250, 240, 196), ray=(196, 176, 122), front=(170, 146, 90)),
       "male": dict(base=(82, 88, 134), clear=(100, 118, 174), ray=(56, 58, 96), front=(34, 34, 56))}


def membrane(form, m, seed):
    fin = FIN[form]
    colour = ramp(m.along, [0.0, 0.30, 1.0], [fin["base"], fin["clear"], fin["clear"]])
    colour = colour * (1 + 0.06 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, fin["ray"], 0.55 * (near < 0.26) * (m.gap > 1.0) * (m.along > 0.05))


def margin(colour, m, tone, width, strength=0.92):
    """A band along the edge of the fin, `width` texels wide whatever the length of the rays."""
    return mix(colour, tone, strength * step(1 - (width + 0.8) / m.reach, 1 - width / m.reach, m.along))


def paint_dorsal(form, m, p, q):
    colour = margin(membrane(form, m, 7), m, BLACK, 3.0 if form == "male" else 1.8)
    return mix(colour, FIN[form]["front"], 0.7 * (m.cell == 0) * (m.across * m.gap < 0.6))


def paint_anal(form, m, p, q):
    colour = membrane(form, m, 11)
    if form == "male":
        colour = margin(colour, m, BLACK, 3.0)
    return mix(colour, FIN[form]["front"], 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


def paint_caudal(form, m, p, q):
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(form, m, 13)
    colour = margin(colour, m, BLACK if form == "male" else YELLOW, 4.0 if form == "male" else 4.5, 0.92 if form == "male" else 0.80)
    return mix(colour, FIN[form]["front"], 0.55 * step(0.92, 0.99, outer) * (m.along < 0.85))


def paint_pectoral(form, m, p, q):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(form, m, 17) * 0.86
    colour = margin(colour, m, BLACK if form == "male" else (236, 188, 34), 3.0 if form == "male" else 4.0, 0.85)
    return mix(colour, FIN[form]["front"], 0.5 * (m.cell == 0) * (m.across * m.gap < 0.5) * (m.along < 0.85))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}
PLAIN = {"female": {"mouth": (120, 84, 62), "gills": (122, 98, 72)}, "male": {"mouth": (52, 46, 66), "gills": (40, 38, 76)}}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        rays = np.asarray(RAYS[name](form), float)
        place = paintkit.FinMap(p, q, rays)
        place.reach = np.interp(place.position, np.linspace(0, 1, len(rays)), np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1)) * DENSITY     # length of the rays, in texels
        shown = place.inside & (place.along <= 1)
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > 1    # no texel stands out alone
        colour[mask], alpha[mask] = painter(form, place, p, q)[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull without a pause, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.0, 80)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.4, 45), ("tail", 4.0, 95), ("caudal_fin", 6.5, 145)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 22 * sine(phase, 8, l)), s * 12 * sine(phase, 8, l + 80)))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.008 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (2.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.8 lengths a second: three beats a second, of the rear half above all, the pectorals busy.
    swim = animkit.Clip(0.6667, 40)
    animkit.yaw_wave(swim, [("body", 2.2, 0), ("rear", 5.4, 50), ("tail", 8.0, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 15 * sine(phase, 3, l)), s * 9 * sine(phase, 3, l + 80)))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, pectoral fins pressed on.
    dart = animkit.Clip(0.3333, 24)
    animkit.yaw_wave(dart, [("body", 4.2, 0), ("rear", 10.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
    dart.hold("dorsal_fin_2", "rotation", (-16, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.8 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (8, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 9.8 + 6.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(form, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
