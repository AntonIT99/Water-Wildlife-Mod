"""Medaka or Japanese rice fish (Oryzias latipes), the wild form: model, texture and animations.

    python tools/species/medaka.py            writes the three asset files
    python tools/species/medaka.py --layout   writes a texture that shows the layout instead

A fish of 3.5 cm total length at real size: 16 units to the block, so 0.56 units from the snout to the end
of the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the
distance behind the tip of the lower lip, `h` the height above it. Outline and fins are measured from four
wild fish photographed exactly from the side, the breadth from living ones seen from above.

A little fish of the surface: the back is nearly straight and the head flat above, the small mouth opens
upwards, the belly is deep in front. The anal fin stands on half of the lower edge, the tiny dorsal fin far
back above its end, and the tail fin is cut straight. Behind the silver body cavity the flesh is clear, which
shows as a sharp change of colour above the vent.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "medaka"
WIDTH, HEIGHT = 384, 160
LENGTH = 0.56
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.5
SNOUT = 17.9            # height of the lower lip, which puts the tip of the anal fin at y = 0
MIDDLE = SNOUT - 2.0    # height about which the whole fish turns


def z(d):
    return np.asarray(d) - 50.0


# Outline of head and trunk, heights from the tip of the lower lip: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.2, -0.3, 2.10),
    (0.8, 1.6, -1.0, 3.10),
    (2.8, 2.2, -2.5, 4.40),
    (5.0, 2.9, -3.8, 5.20),
    (8.0, 3.6, -5.3, 5.80),
    (13.4, 4.5, -7.6, 6.30),
    (18.0, 5.2, -9.1, 6.55),
    (22.0, 5.6, -10.0, 6.55),
    (31.0, 6.0, -11.1, 6.35),
    (38.0, 6.1, -10.9, 5.80),
    (46.0, 6.0, -10.0, 4.95),
    (57.0, 5.6, -7.7, 3.80),
    (63.0, 4.9, -6.3, 3.10),
    (70.0, 3.8, -4.6, 2.40),
    (79.0, 3.3, -4.0, 1.60),
    (83.5, 3.4, -4.1, 0.0),
])
MOUTH_CORNER = 2.8
JOINTS = (46.0, 70.0, 79.0)       # body | rear | tail | caudal fin; both long-based fins stand on the rear alone
AXIS = SNOUT - 0.35               # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking its own way.
BODY_SHAPE = [(0.48, 0.020), (0.80, 0.112), (0.95, 0.310), (1.00, 0.640), (0.68, 0.905)]
REAR_SHAPE = [(0.46, 0.024), (0.77, 0.120), (0.95, 0.310), (0.99, 0.620), (0.60, 0.900)]
TAIL_SHAPE = [(0.82, 0.140), (0.82, 0.140), (1.00, 0.530), (1.00, 0.530), (0.76, 0.910)]    # four facets are enough at the tail
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.35, 0.60, 0.60, 0.45, 0.0)     # how far the gill cover stands out from the shoulder


def top(d):
    return SNOUT + OUTLINE("top", d)


def bot(d):
    return SNOUT + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It opens at the very top of the snout and falls steeply."""
    return SNOUT + 0.9 - np.asarray(d) * 1.8 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, z(d)), (0.72 * w, b + 0.26 * (m - b), z(d)), (0, b, z(d))]


def rounded(ring, d, sweep=1.3):
    """Sweeps the sides of the foremost rings back, so that the broad snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [sweep, 0.0]) * ring[:, 0] / half_width(d)
    return ring


UPPER_LIP = 0.5     # the upper lip begins this far behind the lower one
CHEEK_AT = 13.4
EYE = dict(d=8.0, y=SNOUT - 0.35, radius=3.0)
EYE_RIM = 1.05      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2


def rings():
    w, m, t = half_width(UPPER_LIP), mouth(UPPER_LIP), top(UPPER_LIP)
    tip = rounded([(0, t, z(UPPER_LIP)), *((fx * w, t - fy * (t - m), z(UPPER_LIP)) for fx, fy in ((0.55, 0.05), (0.88, 0.28), (0.98, 0.62))),
                   (w, m, z(UPPER_LIP)), (0.5 * w, m, z(UPPER_LIP)), (0, m, z(UPPER_LIP))], UPPER_LIP)
    # The top of the head is broad and level from the lips to the gill covers.
    corner = section(MOUTH_CORNER, [(0.62, 0.010), (0.94, 0.09), (0.96, 0.42), (1.0, 0.0), (0.7, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    corner[3] = (corner[2] + corner[4]) / 2
    cheek = section([CHEEK_AT] * 5 + [12.8, 11.6], [(0.60, 0.012), (0.92, 0.070), (0.96, 0.42), (1.0, 0.71), (0.71, 0.925)])
    cheek[3] = (cheek[2] + cheek[4]) / 2
    # The ring through the eye bends forehead and throat only: between the points 2 and 4 the side of the
    # head stays flat, so that the eye can sit on it.
    eye = section(EYE["d"], [(0.60, 0.010), (0.92, 0.10), (0.96, 0.4), (1.0, 0.70), (0.72, 0.90)])
    for k in (2, 3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
    gill = section([16.6, 16.9, 17.8, 19.0, 19.4, 18.4, 16.2], [(0.52, 0.018), (0.84, 0.112), (0.97, 0.330), (1.03, 0.660), (0.72, 0.912)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.15, 0)], axis=1)
    end = section(83.5, TAIL_SHAPE)      # the flesh of the tail stalk ends in a sharp edge on the fin
    end[:, 2] += (-1.6, -0.5, -0.5, 0.2, 0.2, -0.7, -1.6)
    return [
        tip,
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section(31.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, SHOULDER, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 5, 7, 9, 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "caudal": (262, 2), "eye": (336, 2), "jaw": (336, 38), "mouth": (336, 62), "gills": (346, 62),
          "dorsal": (2, 98), "anal": (50, 98), "pelvic": (146, 98), "pectoral": (180, 98)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_BASE = (63.2, 68.8)
ANAL_BASE = (48.4, 70.4)


def spread(points, count):
    """`count` places at even distances along a line through the points."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, points[:, 0]), np.interp(at, way, points[:, 1])], axis=1)


def standing(base, edge, tips, count):
    """Rays from evenly spaced places on the outline of the body to places along the edge of the fin."""
    return [((d, float(edge(d))), (tip[0], SNOUT + tip[1])) for d, tip in zip(np.linspace(*base, count), spread(tips, count))]


def dorsal_rays():
    """Six rays far back, the longest in the middle."""
    return standing(DORSAL_BASE, top, [(68.0, 12.4), (70.4, 14.0), (72.6, 13.0), (73.8, 10.6), (74.0, 8.2), (73.2, 6.2)], 6)


def anal_rays():
    """Long and low: deepest near its front, from there straight up to the last ray."""
    return standing(ANAL_BASE, bot, [(52.0, -14.6), (54.6, -16.9), (57.6, -17.5), (61.5, -16.2), (67.0, -13.2), (72.0, -10.2), (75.0, -8.0), (75.4, -6.6)], 15)


def caudal_rays():
    """A fan cut straight behind."""
    ts = np.linspace(-1, 1, 13)
    far = np.interp(np.abs(ts), [0.0, 0.8, 1.0], [100.0, 99.5, 97.4])
    high = np.interp(np.abs(ts), [0.0, 0.8, 1.0], [0.0, 7.9, 9.0]) * np.sign(ts)
    return [((80.6, AXIS + 3.5 * t), (f, AXIS + h)) for t, f, h in zip(ts, far, high)]


def pectoral_rays():
    """In the fin's own plane: p runs along the fin, q across it, the leading edge at +q."""
    tips = spread([(13.0, 2.4), (14.2, 1.0), (13.4, -1.4), (10.6, -3.2), (7.6, -3.8)], 6)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.4, -1.4, 6), tips)]


def pelvic_rays():
    tips = spread([(7.2, 1.5), (7.8, 0.4), (6.8, -1.0), (4.8, -1.6)], 4)
    return [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.8, -0.8, 4), tips)]


def rays():
    return {"dorsal": dorsal_rays(), "anal": anal_rays(), "caudal": caudal_rays(), "pectoral": pectoral_rays(), "pelvic": pelvic_rays()}


def fins():
    """The sheets of the fins, in their own planes: for the fins on the midline that plane is (d, y)."""
    more = dict(pad=0.4, embed=1.5)
    shapes = rays()
    return {
        "dorsal": Fin(shapes["dorsal"], [0, 2, 5], pad=0.3, embed=1.5),
        "anal": Fin(shapes["anal"], [0, 3, 8, 14], pad=0.2, embed=1.4),
        "caudal": Fin(shapes["caudal"], [0, 3, 6, 9, 12], pad=0.3, embed=1.6),
        "pectoral": Fin(shapes["pectoral"], [0, 5], **more),
        "pelvic": Fin(shapes["pelvic"], [0, 3], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals sit high.
PECTORAL_ORIGIN = np.array([6.1, SNOUT - 0.7, z(21.6)])
PECTORAL_ALONG = unit([0.44, 0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8, SNOUT - 10.4, z(37.6)])
PELVIC_ALONG = unit([0.20, -0.50, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, -0.88, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), float(z(d)))
    model.bone("root", None, (0, MIDDLE, 0))
    body = model.bone("body", "root", (0, MIDDLE, float(z(32))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_BASE[0])), float(z(DORSAL_BASE[0]))))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_BASE[0])), float(z(ANAL_BASE[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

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
        if i < CHEEK_RING and k in (2, 3):   # the flat side of the head: one face from point 2 to point 4
            if k == 3:
                continue
            corners = [(i, 2), (i + 1, 2), (i + 1, 4), (i, 4)]
            points, flat = [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners]
            attrs = [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners]
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by two larger faces
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                  # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    flip = np.array([-1, 1, 1])
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 4), (0, 4, 6)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.5 * (j >= WIDEST)) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[4], tip[4] * flip, hinge[4] * flip, hinge[4]], patch("mouth"), outward=(0, -1, 0), island="mouth")
    body.add([hinge[4], hinge[4] * flip, hinge[5] * flip, hinge[5]], patch("mouth"), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # Below the silver flank it runs nearly parallel to the skin, or it would catch the light and shine as a pale line.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        chosen = range(POINTS) if index == FIRST_REAR else [0, 1, 3, 5, 6]     # every corner of the skin there, or slits would open between
        ring, flat = loft.rings[index][list(chosen)], loft.flat[index][list(chosen)] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.90 if index == FIRST_REAR else 0.72, 0.94 if index == FIRST_REAR else 0.90, 1) + centre - (0, 0, 2.4)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (5, 0), flat[k], flat[k + 1], flat[k + 1] - (5, 0)], inside=centre, island="skin", mirrored=True)

    # Lower jaw: a tiny wedge of its own that ends in front of the upper lip.
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.04, 0)) for p in np.array(chin_points(d, scale))], d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.25       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.012)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, SNOUT - 0.8, float(z(2.2))), island="jaw", attrs=attrs, mirrored=side < 0)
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
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # lit from their upper side: the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    close_far_snout(model, loft, corner)
    return to_size(model)


def to_size(model):
    """From percent of the length to the units of the game."""
    meshes = (*(bone.mesh for bone in model.bones.values()), *model.far.values())
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(float(c * UNIT) for c in bone.pivot)
    return model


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
    # The middle of lips and chin comes as far forward as the forehead does, or the snout would end in a beak.
    for face in model.far["body"].faces:
        face.points = [(px, py, tip[0, 2]) if abs(px) < 1e-6 and abs(pz - tip[WIDEST, 2]) < 1e-6 else (px, py, pz) for px, py, pz in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 4), (CORNER_RING, 4))])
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

    foot, dome = circle(EYE_RIM, -0.45), circle(0.80, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.24, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the flanks are painted much brighter
# than they shall look, the silver close to white and a little warm.

# From the back to the belly: the scales, and the net of their edges. In front the silver wall of the body
# cavity shines through, behind it the flesh is clear and yellowish down to the anal fin.
STOPS = [0.00, 0.10, 0.20, 0.32, 0.42, 0.52, 0.66, 0.84, 1.00]
FRONT = [(88, 78, 46), (99, 88, 52), (146, 129, 76), (186, 166, 104), (206, 200, 174), (236, 238, 236), (250, 250, 246), (250, 250, 246), (252, 251, 246)]
BEHIND = [(88, 78, 46), (99, 88, 52), (150, 132, 76), (198, 177, 110), (232, 214, 152), (250, 236, 186), (254, 242, 200), (252, 240, 200), (226, 214, 178)]
NET = [(48, 40, 24), (54, 46, 28), (70, 57, 32), (98, 80, 46), (150, 134, 92), (196, 190, 172), (222, 222, 214), (244, 244, 238), (246, 246, 240)]
CAVITY_END = 46.6
SCALE, ROW = 8, 5       # length of a scale and distance of the rows of scales, in texels


def scales():
    """The scale each texel belongs to: the texels to its rear edge and the numbers of column and row. Every other
    row is shifted by half a scale, and the rounded rear edges of neighbouring rows meet, which draws the net."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, best = (ys - 1) / ROW, None
    for offset in (0, 1):
        j = np.floor(row) + offset
        shift = 0.5 * (j % 2)
        reach = 1 - 0.5 * np.abs(row - j) ** 1.35
        i = np.ceil(xs / SCALE - shift - reach + 1e-6)
        found = np.stack([(i + shift + reach - xs / SCALE) * SCALE, i, j])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    return best


def spot(d, h, at, size, turn=0.0, soft=0.12):
    """1 inside an ellipse with its middle at `at`, 0 outside, with a soft edge."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = d - at[0], h - at[1]
    far = np.hypot((x * c + y * s) / size[0], (y * c - x * s) / size[1])
    return step(1 + soft, 1 - soft, far)


def flank_line(d):
    """Height of the dark line along the middle of the flank."""
    return np.interp(d, [24, 46, 80], [-0.6, -1.5, -0.4])


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + 50, y - SNOUT
    rim, i, j = scales()
    chance = paintkit.cell_random(i, j, 5)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    pepper = paintkit.cell_random(xs, ys, 71)
    clear = step(CAVITY_END - 0.7, CAVITY_END + 0.7, d + 0.10 * (h + 4))
    front, behind = ramp(t, STOPS, FRONT), ramp(t, STOPS, BEHIND)
    # a bluish shine with some rose over the cavity, scale by scale
    shine = step(0.40, 0.54, t) * step(0.94, 0.80, t) * step(17, 21, d)
    front = mix(front, (220, 238, 254), 0.55 * shine * step(0.35, 0.8, noise(d * 0.22, h * 0.45, 13)))
    front = mix(front, (252, 234, 232), 0.45 * shine * step(0.55, 0.9, noise(d * 0.20, h * 0.40, 29)))
    front = mix(front, (156, 160, 170), 0.32 * step(0.36, 0.46, t) * step(0.66, 0.52, t) * step(24, 32, d))     # the dusky upper wall
    plate = mix(front, behind, clear)
    plate = plate * (1 + 0.07 * (chance - 0.5))[..., None]
    edges = ramp(t, STOPS, NET)
    weak = np.interp(t, [0.0, 0.34, 0.48, 0.70, 1.0], [0.62, 0.62, 0.26, 0.10, 0.0])
    colour = mix(plate, edges, (rim <= 1.0) * weak)
    # dust of tiny dark dots on the clear flesh
    colour = mix(colour, (150, 126, 78), 0.24 * clear * (pepper > 0.80) * step(0.40, 0.52, t) * step(83, 80, d))
    # the dark line along the middle of the back
    colour = mix(colour, (48, 40, 24), 0.70 * step(0.045, 0.02, t))
    # the thin dark line along the flank, with glints of blue on the scales just above it
    beside = h - flank_line(d)
    colour = mix(colour, (214, 236, 255), 0.75 * (beside > 0.35) * (beside < 1.25) * (rim > 1) * (rim < 5) * (chance > 0.42) * step(36, 46, d) * step(80, 74, d))
    colour = mix(colour, (76, 68, 62), 0.74 * (np.abs(beside) < 0.36) * step(26, 46, d) * step(81.5, 79, d))
    # another where the anal fin stands
    edge = h - OUTLINE("bot", d)
    colour = mix(colour, (92, 78, 50), 0.62 * (edge > 1.0) * (edge < 1.42) * (k > 4) * step(47, 49, d) * step(74, 70, d))
    # the dark bow at the root of the tail fin, pale yellow behind it
    bow = d + 0.10 * np.abs(h + 0.35) ** 1.6
    colour = mix(colour, (250, 236, 176), 0.8 * step(81.6, 82.0, bow))
    colour = mix(colour, (76, 66, 46), 0.72 * step(80.3, 80.7, bow) * step(81.9, 81.5, bow) * (np.abs(h + 0.35) < 2.9))
    # Form, painted softly and alike on both sides: shade behind the gill cover, then the silver band of the shoulder.
    colour = mix(colour, (232, 244, 255), 0.7 * spot(d, h, (22.2, -4.4), (1.8, 4.2), 8, 0.5))
    colour *= (1 - 0.18 * step(20.4, 19.4, d) * (k > 1.8) * (k < 5.6))[..., None]
    # the end of the tail stalk turns backwards and catches more light than the flank before it
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.15, ring))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, h, k, ring, t), colour)


CROWN = [(80, 72, 45), (90, 81, 50), (126, 112, 70), (186, 173, 130), (224, 224, 218), (246, 248, 248), (252, 251, 248)]


def paint_head(d, h, k, ring, t):
    """An olive crown, a snout the colour of straw, a silver cheek and a gill cover like mother-of-pearl."""
    head = ramp(t, [0.0, 0.14, 0.26, 0.36, 0.48, 0.70, 1.0], CROWN)
    head = head * (1 + 0.07 * (noise(d * 0.8, t * 14, 3) - 0.5))[..., None]
    sides = step(0.95, 0.82, t)     # on the level throat a height says nothing about the place
    head = mix(head, (168, 148, 92), 0.60 * step(5.2, 2.4, d) * step(0.75, 0.5, t))

    # The gill cover: a round shining disc below the olive, dusky at its upper edge.
    disc = np.hypot((d - 15.2) / 3.0, (h + 2.9) / 4.1)
    pearl = ramp(h + 0.35 * (d - 15.2), [-6.5, -4.4, -2.6, -0.4], [(206, 230, 255), (226, 238, 255), (236, 222, 246), (222, 236, 222)])
    head = mix(head, pearl, 0.9 * sides * step(1.10, 0.75, disc))
    head = mix(head, (196, 246, 220), 0.55 * sides * spot(d, h, (16.6, -4.4), (0.9, 1.8), -15, 0.5))
    head = mix(head, (118, 104, 82), 0.45 * sides * (np.abs(disc - 1.10) < 0.13) * step(-5.5, -1.5, h))
    # the crease of the cheek behind the eye
    crease, _ = polyline_distance(d, h, [(10.2, -5.8), (11.6, -4.0), (12.0, -1.6), (11.7, 0.6)])
    head = mix(head, (140, 126, 100), 0.45 * sides * step(0.48, 0.18, crease))
    # the free edge of the gill cover: pale skin before a dark line
    head = mix(head, (250, 240, 220), 0.5 * (ring > GILL_RING - 0.26) * (k > 2.6) * (k < 5.6))
    head = mix(head, (120, 104, 82), 0.70 * (ring > GILL_RING - 0.11) * (k > 1.8) * (k < 5.0))

    # the dark line of the back begins behind the head; a nostril, and the lips around the slanting mouth
    head = mix(head, (58, 49, 30), 0.55 * step(0.05, 0.02, t) * step(12, 16, d))
    head = mix(head, (72, 60, 36), 0.8 * (np.hypot((d - 4.0) / 0.42, (h - 1.3) / 0.34) < 1))
    above = h - (mouth(d) - SNOUT)
    return mix(head, (84, 68, 44), 0.80 * (d < 3.1) * (np.abs(above) < 0.24))


def paint_jaw(attrs):
    """The projecting lower lip is straw-coloured like the snout, the chin silvery."""
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 0.5, 1.0, 2.0], [(190, 170, 108), (200, 182, 124), (224, 214, 180), (240, 236, 220)])
    return mix(colour, (84, 68, 44), 0.6 * (k < 0.16) * (d > 0.4))


def paint_eye(attrs):
    """Large round pupil with a bright rim in a silvery blue iris, which is dark blue-green above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    iris = ramp(height, [-0.8, -0.1, 0.45, 0.85], [(232, 242, 250), (206, 226, 240), (164, 188, 190), (92, 108, 100)])
    iris = mix(iris, (252, 246, 214), 0.85 * (radius < 0.60))
    socket = ramp(height, [-0.9, -0.2, 0.5], [(176, 178, 172), (122, 118, 98), (78, 70, 44)])
    colour = np.where((radius < 0.90)[..., None], iris, socket)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.50), np.abs(b - 0.60)) < 0.24)[..., None], (246, 250, 252), colour)


# The fins are nearly clear, which a cut-out texture cannot show: they take a pale tone, with yellow rays.
FIN = dict(clear=(240, 240, 220), ray=(206, 180, 84), tip=(172, 172, 160))
YELLOW = (246, 206, 70)


def membrane(m, seed, yellow=0.5):
    """Clear skin; the rays are yellow near the body and turn grey towards the edge of the fin."""
    colour = mix(np.broadcast_to(np.array(FIN["clear"], float), (*m.along.shape, 3)), YELLOW, yellow * step(0.55, 0.0, m.along))
    colour = colour * (1 + 0.05 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    near = np.minimum(m.across, 1 - m.across) * m.gap
    ray = ramp(m.along, [0.0, 0.5, 0.9], [FIN["ray"], FIN["ray"], FIN["tip"]])
    return mix(colour, ray, 0.62 * (near < 0.24) * (m.gap > 0.6) * (m.along > 0.03))


def paint_dorsal(m, p, q):
    return mix(membrane(m, 7, 0.55), (190, 156, 60), 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_anal(m, p, q):
    return mix(membrane(m, 11, 0.35), (214, 182, 80), 0.6 * (m.cell == 0) * (m.across * m.gap < 0.45))


def paint_caudal(m, p, q):
    """Yellow along both edges, clear in between, with dark beginnings of the rays behind the pale root."""
    outer = np.abs(m.position * 2 - 1)
    colour = membrane(m, 13, 0.30)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    colour = mix(colour, (250, 234, 168), 0.7 * step(84.6, 83.8, p))
    colour = mix(colour, (96, 84, 56), 0.62 * (near < 0.26) * step(84.2, 84.8, p) * step(89.5, 86.0, p) * (outer < 0.72))
    return mix(colour, YELLOW, 0.88 * step(0.66, 0.82, outer) * step(98.5, 91.0, p))


def paint_paired(m, seed):
    """They face upwards and get more light than the flank, so they are painted darker."""
    colour = membrane(m, seed, 0.25) * 0.84
    return mix(colour, (168, 142, 74), 0.6 * (m.cell == 0) * (m.across * m.gap < 0.5))


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal,
                "pectoral": lambda m, p, q: paint_paired(m, 17), "pelvic": lambda m, p, q: paint_paired(m, 19)}
PLAIN = {"mouth": (124, 92, 72), "gills": (138, 116, 96)}


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in PLAIN.items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        place = paintkit.FinMap(p, q, rays()[name])
        shown = place.inside & (place.along <= 1)
        company = sum(np.roll(shown, move, (0, 1)).astype(int) for move in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        shown &= company > 1    # no texel stands out alone
        colour[mask], alpha[mask] = painter(place, p, q)[mask], shown[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering below the surface: the pectoral fins scull, the tail trembles, the small mouth breathes.
    idle = animkit.Clip(2.5, 100)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 5.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 165)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 19 * sine(phase, 8, l)), s * 11 * sine(phase, 8, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, sine(phase, 3)), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (-2 + 2 * sine(phase, 1), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.007 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second, two beats a second: the head stays steady.
    swim = animkit.Clip(1.0, 48)
    animkit.yaw_wave(swim, [("body", 1.6, 0), ("rear", 5.0, 50), ("tail", 8.0, 105), ("caudal_fin", 11.5, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (1 + 13 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (6 + 3 * sine(phase, 2, l), 0, s * 3))
    swim.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 20)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 10.0, 50), ("tail", 14.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 6, 0))
    dart.hold("dorsal_fin_2", "rotation", (-20, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.6 * UNIT, 0))
    dart.hold("anal_fin", "rotation", (5, 0, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.8, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-MIDDLE + 7.2 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -18), ("caudal_fin", -17)):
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    simple, full = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the far bones hold {simple} faces in place of {full}")
    assert 2 * simple < full, "the version seen from afar needs fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
