"""Boeseman's rainbowfish (Melanotaenia boesemani): model, both textures and animations.

    python tools/species/boesemans_rainbowfish.py            writes the model, the animations and both textures
    python tools/species/boesemans_rainbowfish.py --layout   writes textures that show the layout instead

An adult of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the tips of
the tail. Everything below is written in percent of that length and scaled at the very end: `d` is the distance
behind the tip of the snout, `y` the height above the entity's origin, and the snout lies at SNOUT. Proportions
are measured from photographs of living fish from the side: grown males are 35 to 40 % deep, females about 30 %.

So the fish is built twice from the lips to the tail stalk: `body_male`, `rear_male` and the fins on them replace
the usual ones on a male. Jaw, tail stalk and tail fin are shared, which is why both outlines agree in front of
the eye and behind the second joint, and why both skins lie in the same place on their textures.

The male is steel blue in front and orange behind, with a zone of greenish yellow and dark bars between; the
female is silvery olive with thin yellow lines between the rows of scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, polyline_distance, ramp, step

NAME = "boesemans_rainbowfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 1.44
UNIT = LENGTH / 100     # one percent of the fish
DENSITY = 3.0           # texels per percent
EYE_DENSITY = 4.0
SNOUT = 33.1            # height of the snout, which puts the male's belly 0.2 units above the origin


def z(d):
    return d - 50.0


JOINTS = (47.0, 76.0, 83.5)       # body | rear | tail | caudal fin; the first lies early, as the long fins stand on the rear
AXIS = SNOUT - 0.2                # height of the middle of the tail
# Outlines of head and trunk, heights from the snout: back, belly, half width.
FRONT = [(0.0, 0.8, -1.1, 1.4), (1.5, 1.8, -2.3, 2.1), (3.0, 2.6, -3.6, 2.6), (5.5, 3.8, -5.4, 3.3)]
STALK = [(76.0, 7.5, -7.6, 2.0), (83.5, 4.9, -5.3, 1.25), (88.0, 5.1, -5.5, 0.0)]
OUTLINES = {
    "female": Profile(("top", "bot", "w"), [
        *FRONT,
        (9.0, 5.2, -7.2, 3.95),
        (12.0, 6.5, -8.9, 4.4),
        (17.0, 8.8, -11.3, 4.95),
        (21.0, 10.5, -12.9, 5.25),
        (26.0, 12.2, -14.3, 5.45),
        (31.0, 13.4, -15.0, 5.5),
        (37.0, 14.3, -15.2, 5.4),
        (43.0, 14.6, -14.9, 5.1),
        (49.0, 14.4, -14.2, 4.7),
        (55.0, 13.5, -13.0, 4.15),
        (62.0, 11.8, -11.2, 3.4),
        (69.0, 9.7, -9.4, 2.65),
        *STALK,
    ]),
    "male": Profile(("top", "bot", "w"), [
        *FRONT,
        (9.0, 5.3, -7.8, 4.0),
        (12.0, 6.8, -10.0, 4.5),
        (17.0, 9.9, -13.8, 5.1),
        (21.0, 12.3, -16.2, 5.45),
        (26.0, 14.9, -18.2, 5.7),
        (31.0, 16.8, -19.1, 5.75),
        (37.0, 18.2, -19.3, 5.6),
        (43.0, 18.8, -19.0, 5.3),
        (49.0, 18.6, -18.1, 4.9),
        (55.0, 17.4, -16.5, 4.3),
        (62.0, 14.7, -13.8, 3.5),
        (69.0, 11.2, -10.8, 2.7),
        *STALK,
    ]),
}
MOUTH_CORNER = 3.0
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side, each looking a clearly
# different way. The widest point lies low: what hangs below it gets no light from above and looks grey.
BODY_SHAPE = [(0.38, 0.030), (0.74, 0.150), (0.94, 0.370), (1.00, 0.63), (0.70, 0.890)]
REAR_SHAPE = [(0.40, 0.035), (0.76, 0.160), (0.95, 0.370), (1.00, 0.61), (0.68, 0.880)]
TAIL_SHAPE = [(0.55, 0.060), (0.86, 0.200), (0.98, 0.380), (1.00, 0.58), (0.76, 0.850)]
POINTS = 7      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
CHEEK_AT = 17.0
CORNER_RING, CHEEK_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 7, 9, 10
EYE = dict(d=9.6, y=SNOUT + 0.6, radius=2.75)
EYE_RIM = 1.10      # the dome's foot reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (290, 2), "eye": (366, 2), "jaw": (366, 34), "mouth": (390, 34),
          "first": (2, 160), "dorsal": (70, 160), "anal": (196, 160), "pectoral": (346, 160), "pelvic": (406, 160)}
PATCH = 6  # side of the plain patch for the inside of the mouth
FIRST_START, FIRST_END = 39.5, 48.5
DORSAL_START, DORSAL_END = 52.5, 80.0
ANAL_START, ANAL_END = 43.0, 79.0


def mouth(d):
    """Height of the line where the jaws meet: small, at the very front, turned up."""
    return SNOUT - np.asarray(d) * 2.0 / MOUTH_CORNER


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rounded(ring, half_width, d, sweep=1.0):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.5], [sweep, 0.0]) * ring[:, 0] / half_width
    return ring


class Shape:
    """Body and fins of one sex."""

    def __init__(self, sex):
        self.sex, self.outline = sex, OUTLINES[sex]
        self.loft = Loft(self.rings(), DENSITY, anchor=WIDEST)
        # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
        for flat, ring in zip(self.loft.flat[:CORNER_RING], self.loft.rings):
            flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
        self.fins = self.fin_sheets()
        # Planes of the right paired fins: origin, direction of the fin, direction across it.
        along = unit([0.34, -0.05, 0.92])
        pectoral = (np.array([4.95, SNOUT - 1.9, z(22.8)]), along, unit(np.cross(np.cross(along, [0.35, 1, 0]), along)))
        along = unit([0.18, -0.30, 0.92])
        pelvic = (np.array([1.9, float(self.bot(31.0)) + 1.0, z(31.0)]), along, unit(np.cross(np.cross(along, [0.40, -0.90, 0]), along)))
        self.planes = {"pectoral": pectoral, "pelvic": pelvic}

    def top(self, d):
        return SNOUT + self.outline("top", d)

    def bot(self, d):
        return SNOUT + self.outline("bot", d)

    def half_width(self, d):
        return self.outline("w", d)

    def section(self, ds, shape):
        """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
        ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
        return np.array([(fx * self.half_width(d), self.top(d) - fy * (self.top(d) - self.bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])

    def chin_points(self, d, scale=1.0):
        """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
        w, m, b = self.half_width(d) * scale, mouth(d), self.bot(d)
        return [(w, m, z(d)), (0.72 * w, b + 0.28 * (m - b), z(d)), (0, b, z(d))]

    def snout(self, d, sides):
        """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
        w, m, t = self.half_width(d), mouth(d), self.top(d)
        return rounded([(0, t, z(d)), *((fx * w, t - fy * (t - m), z(d)) for fx, fy in sides), (w, m, z(d)), (0.5 * w, m, z(d)), (0, m, z(d))], w, d)

    def rings(self):
        section = self.section
        corner = section(MOUTH_CORNER, [(0.44, 0.02), (0.82, 0.12), (0.95, 0.28), (1.0, 0.0), (0.7, 0.0)])
        corner[WIDEST:] = self.chin_points(MOUTH_CORNER)
        cheek = section([CHEEK_AT] * 5 + [16, 15], [(0.44, 0.030), (0.84, 0.165), (0.92, 0.38), (1.0, 0.60), (0.70, 0.89)])
        # The ring through the eye bends forehead and throat only; between the points 2 and 4 the side of
        # the head stays flat, so that the eye can sit on it.
        eye = section(EYE["d"], [(0.50, 0.020), (0.86, 0.12), (0.95, 0.4), (1.0, 0.66), (0.70, 0.89)])
        for k in (2, 3, 4):
            eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE["d"] - MOUTH_CORNER) / (CHEEK_AT - MOUTH_CORNER)
        end = section(88.0, TAIL_SHAPE)     # the flesh of the tail stalk ends in a sharp edge on the fin
        end[:, 2] += (0.0, -0.8, -1.4, -1.6, -1.6, -1.0, 0.0)
        tip = self.snout(0.0, [(0.45, 0.08), (0.80, 0.30), (0.95, 0.62)])
        tip[:4, 2] += (0.5, 0.35, 0.2, 0.1)     # the lips are the foremost part of the fish
        return [
            tip,
            self.snout(1.5, [(0.44, 0.05), (0.80, 0.24), (0.95, 0.55)]),
            corner,
            eye,
            cheek,
            section([25, 25, 25, 25, 25, 24, 23], BODY_SHAPE),
            section(35.0, BODY_SHAPE),
            # slants forward below, so that the belly under the front of the anal fin bends with that fin
            section([49, 49, 48.5, 47.5, 46, 44.5, 43], BODY_SHAPE),
            section([62, 62, 62, 61.5, 61, 60, 59], REAR_SHAPE),
            section(JOINTS[1], TAIL_SHAPE),
            section(JOINTS[2], TAIL_SHAPE),
            end,
        ]

    def lean(self, start, end, lengths, angles, down=False):
        """Rays that start on the outline of the body and lean back by the given angles from upright."""
        count, rays = len(lengths), []
        for d, length, angle in zip(np.linspace(start, end, count), lengths, np.radians(np.linspace(*angles, count))):
            y = float(self.bot(d) if down else self.top(d))
            rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
        return rays

    def fin_sheets(self):
        """The fins in their own planes. For the fins on the midline that plane is (d, y). The male's are
        higher and drawn out behind, the female's lower and rounded."""
        male = self.sex == "male"
        at = lambda stops, values, count: np.interp(np.linspace(0, 1, count), stops, values)
        first = self.lean(FIRST_START, FIRST_END, at([0, 0.25, 0.6, 1], [5.6, 7.0, 6.2, 3.6] if male else [4.4, 5.2, 4.6, 2.8], 5), (47, 60))
        dorsal = self.lean(DORSAL_START, DORSAL_END, at([0, 0.12, 0.3, 0.75, 1], [5.4, 7.0, 7.2, 6.8, 7.8] if male else [4.4, 5.6, 5.6, 4.6, 3.6], 11), (42, 68))
        anal = self.lean(ANAL_START, ANAL_END, at([0, 0.12, 0.3, 0.75, 1], [4.0, 6.4, 7.6, 7.4, 7.8] if male else [3.2, 4.9, 5.4, 4.8, 3.6], 17), (50, 64), down=True)
        # Weakly forked, with two equal, slightly rounded lobes.
        caudal = []
        for t in np.linspace(-1, 1, 15):
            s = abs(t)
            far = np.interp(s, [0, 0.25, 0.5, 0.75, 0.9, 1.0], [94.4, 95.0, 96.9, 99.2, 100.0, 98.4])
            high = np.interp(s, [0, 0.25, 0.5, 0.75, 0.9, 1.0], [0, 3.4, 7.0, 10.6, 12.8, 14.2]) * np.sign(t)
            caudal.append(((84.0, AXIS + 4.3 * t), (far, AXIS + high)))
        # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
        pectoral = [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 4), [(15.0, 2.4), (14.6, 0.0), (12.0, -2.2), (8.4, -3.4)])]
        pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.1, -1.1, 4), [(11.0, 1.9), (10.2, 0.2), (8.4, -1.3), (6.0, -2.2)])]
        more = dict(pad=0.5, embed=1.4)
        return {
            "first": Fin(first, [0, 2, 4], pad=0.5, embed=1.8),
            "dorsal": Fin(dorsal, [0, 2, 6, 10], pad=0.5, embed=2.0),
            "anal": Fin(anal, [0, 2, 7, 12, 16], pad=0.5, embed=2.0),
            "caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.5, embed=1.4),
            "pectoral": Fin(pectoral, [0, 3], **more),
            "pelvic": Fin(pelvic, [0, 3], **more),
        }


FLIP = np.array([-1, 1, 1])
OWN = ("body", "rear", "dorsal_fin_1", "dorsal_fin_2", "anal_fin", "pelvic_left", "pelvic_right")   # what a male has of his own


def patch(count=4):
    x, y = LAYOUT["mouth"]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]


def add_trunk(shape, corner, meshes):
    """The skin with the sleeves of its joints, the mouth and the eyes. Bones without a mesh in `meshes` are left out.
    Returns the corners of the plain eye that is seen from afar."""
    loft, body = shape.loft, meshes["body"]

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + 50
        return 0.0, float(shape.top(d) + min(shape.bot(d), shape.top(d) - 1.5)) / 2, z(d)

    for i, k, side, points, flat, attrs in loft.quads():
        if i < CORNER_RING and k >= WIDEST:
            continue                        # the open mouth, closed below by three larger faces
        mesh = meshes.get("body" if i < FIRST_REAR else "rear" if i < FIRST_TAIL else "tail" if i < FIRST_CAUDAL else "caudal_fin")
        if mesh is not None:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    tip, lip, hinge = loft.rings[0], loft.rings[1], loft.rings[CORNER_RING]
    # Front of the snout: the upper lip.
    for side in (1, -1):
        for js in ((0, 1, 2, 3), (0, 3, WIDEST, POINTS - 1)):
            flat = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in js]
            body.add([tip[j] * (side, 1, 1) for j in js], flat, outward=(0, 0, -1), island="skin", mirrored=True)
    # Palate and back of the mouth.
    body.add([tip[WIDEST], tip[WIDEST] * FLIP, lip[WIDEST] * FLIP, lip[WIDEST]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([lip[WIDEST], lip[WIDEST] * FLIP, hinge[WIDEST] * FLIP, hinge[WIDEST]], patch(), outward=(0, -1, 0), island="mouth")
    body.add([hinge[WIDEST], hinge[WIDEST] * FLIP, hinge[WIDEST + 1] * FLIP, hinge[WIDEST + 1]], patch(), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, name in ((FIRST_REAR, "rear"), (FIRST_TAIL, "tail"), (FIRST_CAUDAL, "caudal_fin")):
        if name not in meshes:
            continue
        chosen = list(range(POINTS)) if index == FIRST_REAR else [0, 2, WIDEST, POINTS - 1] if index == FIRST_TAIL else [0, WIDEST, POINTS - 1]
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * ((0.84, 0.95, 1) if index == FIRST_REAR else (0.76, 0.90, 1)) + centre - (0, 0, 2.2)
        for k in range(len(chosen) - 1):
            for side in (1, -1):    # it shows the skin that lies over it
                meshes[name].add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                                 [flat[k] - (2.2 * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (2.2 * DENSITY, 0)], inside=centre, island="skin", mirrored=True)
    return add_eyes(body, loft)


def add_fins(shape, meshes):
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        if bone in meshes:
            shape.fins[name].add_to(meshes[bone], corner=LAYOUT[name], island=name, **midline)
    for name, (origin, along, across) in shape.planes.items():
        for side in ("right", "left"):
            if f"{name}_{side}" in meshes:
                # lit from their upper side: hanging down as they do, the other one would always be dark
                shape.fins[name].add_to(meshes[f"{name}_{side}"], origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                                        mirror=side == "left", mirrored=side == "left")


def add_jaw(shape, jaw):
    """Lower jaw: a tiny wedge of its own, so that the mouth can move."""
    def jaw_ring(d, scale=1.0):
        return rounded([p - np.array((0, 0.05, 0)) for p in np.array(shape.chin_points(d, scale))], shape.half_width(d), d)
    foremost = jaw_ring(0.0)
    foremost[0, 1] += 0.2       # closes below the upper lip
    chin = Loft([foremost, jaw_ring(MOUTH_CORNER + 0.2, 1.03)], DENSITY, anchor=0)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[0, 1] - mouth(MOUTH_CORNER)) * DENSITY
    corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for _, _, side, points, flat, attrs in chin.quads():
        jaw.add(points, [uv + corner for uv in flat], inside=(0, SNOUT - 1.7, z(2.4)), island="jaw", attrs=attrs, mirrored=side < 0)
    front, back = chin.rings
    jaw.add([front[0], front[0] * FLIP, back[0] * FLIP, back[0]], patch(), outward=(0, 1, 0), island="mouth")
    for side in (1, -1):
        points = [np.array((0, front[0][1], front[2][2])), *(front * (side, 1, 1))]
        jaw.add(points, [chin.flat[0][j] + corner + (1, 0) for j in (0, 0, 1, 2)], outward=(0, 0, -1), island="jaw", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    her, his = Shape("female"), Shape("male")
    middle = lambda d: (0.0, float((her.top(d) + her.bot(d)) / 2), z(d))
    model.bone("root", None, (0, SNOUT, 0))
    model.bone("body", "root", (0, SNOUT, z(34)))
    model.bone("rear", "body", middle(JOINTS[0]))
    model.bone("tail", "rear", middle(JOINTS[1]))
    model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, float(her.top(FIRST_START)), z(FIRST_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(her.top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(her.bot(ANAL_START)), z(ANAL_START)))
    for name, (origin, _, _) in her.planes.items():
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    # One corner for both, so that the tail stalk they share finds its place on either texture.
    corner = model.skin_corner = np.array(LAYOUT["skin"]) - np.minimum(her.loft.bounds()[0], his.loft.bounds()[0])
    meshes = {name: bone.mesh for name, bone in model.bones.items()}
    eye = add_trunk(her, corner, meshes)
    add_fins(her, meshes)
    add_jaw(her, meshes["jaw"])
    model.male.update({name: Mesh() for name in OWN})
    add_trunk(his, corner, model.male)
    add_fins(his, model.male)

    loft = her.loft
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=eye, keep=("caudal",), without=("jaw",), tolerance=0.0112)
    # From afar the blunt snout is closed by four faces. Its lower half ends where add_far puts the tip of the jaw.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    cheek, chin_tip = (np.array([hinge[k, 0] / hinge[WIDEST, 0] * tip[WIDEST, 0], tip[WIDEST, 1] + 0.4 * (hinge[k, 1] - hinge[WIDEST, 1]), tip[WIDEST, 2]]) for k in (WIDEST + 1, POINTS - 1))
    between = tip[WIDEST] * (0, 1, 1)
    lip_uv, throat_uv = loft.flat[0][WIDEST] + corner + (1, -1), loft.flat[CORNER_RING][-1] + corner + (1, -1)
    for side in (1, -1):
        for points, uvs in (([tip[0], tip[2], tip[WIDEST], between], [loft.flat[0][0] + corner + (1, 0), loft.flat[0][2] + corner + (1, 0), lip_uv, lip_uv]),
                            ([between, tip[WIDEST], cheek, chin_tip], [throat_uv] * 4)):
            model.far["body"].add([p * (side, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return to_size(model), {"female": her, "male": his}


def to_size(model):
    """From percent of the length to the units of the game."""
    faces = {id(face): face for mesh in (*(bone.mesh for bone in model.bones.values()), *model.far.values(), *model.male.values()) for face in mesh.faces}
    for face in faces.values():
        face.points = [tuple(c * UNIT for c in point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = tuple(c * UNIT for c in bone.pivot)
    return model


def faces_of(model, sex):
    """What is drawn of a male or a female from near."""
    return [face for name, bone in model.bones.items() for face in (model.male[name] if sex == "male" and name in model.male else bone.mesh).faces]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns the
    corners of the plain eye that is seen from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, WIDEST), (CORNER_RING, WIDEST))])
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

    # The eye is higher than the flat of the head: its foot goes deep enough to meet the throat below.
    foot, dome = circle(EYE_RIM, -0.7), circle(0.78, 0.55)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [point[:2] for point in circle(1.06, 0.45, np.array([45, 135, 225, 315]))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west, so the colours are painted light and
# clear. The scales are tall and narrow, each with a dark rear edge, which gives the flank its net.

ROW_AXIS = ([14, 25, 40, 60, 76, 88], [0.6, 0.0, -0.4, -0.4, -0.2, -0.2])      # height of the middle row of scales
ROW = {"female": ([16, 36, 55, 70, 83], [2.70, 3.00, 2.70, 2.25, 2.00]),        # distance of the rows
       "male": ([16, 36, 55, 70, 83], [2.90, 3.50, 3.10, 2.35, 2.00])}
COLUMN = 6                                                                      # texels from scale to scale

# Colours from the back (0) round to the belly (1) at several distances behind the snout.
GIRTH = [0.0, 0.10, 0.22, 0.38, 0.55, 0.72, 0.88, 1.0]
ZONES = {
    "male": [
        (20, [(48, 78, 128), (58, 98, 160), (92, 142, 222), (132, 180, 255), (162, 194, 255), (188, 200, 255), (214, 214, 255), (228, 226, 248)]),
        (40, [(52, 80, 134), (64, 104, 176), (100, 146, 236), (138, 176, 255), (162, 182, 255), (190, 192, 255), (218, 212, 255), (232, 224, 246)]),
        (48, [(74, 98, 122), (92, 126, 160), (128, 168, 212), (156, 196, 236), (178, 204, 240), (200, 210, 240), (220, 218, 232), (232, 224, 222)]),
        (53, [(132, 120, 62), (164, 154, 72), (214, 208, 96), (230, 228, 124), (224, 230, 160), (222, 226, 186), (234, 226, 190), (240, 226, 190)]),
        (59, [(184, 100, 32), (224, 124, 32), (255, 154, 38), (255, 176, 46), (255, 188, 62), (255, 196, 92), (255, 204, 116), (252, 200, 122)]),
        (72, [(196, 90, 26), (234, 110, 26), (255, 136, 28), (255, 150, 32), (255, 158, 36), (255, 166, 46), (255, 170, 62), (250, 162, 66)]),
        (86, [(206, 90, 28), (236, 104, 28), (255, 128, 32), (255, 140, 34), (255, 144, 36), (255, 148, 40), (248, 142, 44), (236, 130, 44)]),
    ],
    "female": [
        (20, [(102, 104, 76), (118, 124, 92), (156, 172, 144), (200, 216, 206), (216, 234, 246), (230, 238, 255), (246, 246, 255), (252, 250, 242)]),
        (40, [(102, 102, 66), (122, 126, 82), (164, 178, 130), (210, 230, 180), (220, 240, 220), (230, 240, 255), (248, 244, 252), (255, 250, 236)]),
        (58, [(108, 102, 60), (130, 126, 72), (178, 182, 112), (228, 228, 140), (244, 238, 164), (252, 240, 184), (255, 242, 200), (255, 244, 208)]),
        (86, [(116, 104, 56), (142, 128, 66), (196, 182, 98), (238, 214, 112), (250, 222, 124), (255, 226, 138), (255, 228, 150), (252, 224, 154)]),
    ],
}
BARS = [(38.6, 0.8, 0.30), (43.0, 0.95, 0.50), (47.6, 1.35, 0.78), (52.8, 0.80, 0.42)]     # the male's: middle, half width, strength


def ground(form, d, t):
    zones = ZONES[form]
    share = np.interp(d, [at for at, _ in zones], np.arange(len(zones)))
    shades = np.stack([ramp(t, GIRTH, colours) for _, colours in zones])
    below = np.clip(np.floor(share).astype(int), 0, len(zones) - 2)
    ys, xs = np.indices(d.shape)
    return mix(shades[below, ys, xs], shades[below + 1, ys, xs], share - below)


def paint_trunk(form, d, height, t):
    """Rows of tall scales, each a gleam on the ground colour with a dark rear edge. `height` runs on round the
    back and belly, so that the rows stay equally broad."""
    male = form == "male"
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    pitch = np.interp(d, *ROW[form])
    row = (height - np.interp(d, *ROW_AXIS)) / pitch + 0.5
    number = np.floor(row)
    v = (row - number) * 2 - 1          # -1 at the lower, 1 at the upper edge of a row
    left = (1 - v) / 2 * pitch * DENSITY
    # The rear edge of a scale is round: above and below its middle it lies one texel further forward.
    column = (xs + (COLUMN // 2) * (number.astype(int) % 2) + (np.abs(v) > 0.62)) % COLUMN
    # The male's border between blue and orange reaches further back on the lower flank, and scale by scale.
    seen = d + (np.interp(t, [0.0, 0.3, 0.6, 0.9, 1.0], [1.0, 1.5, -1.6, -3.4, -2.0]) + 0.5 * np.where(number % 2, 1, -1) if male else 0)
    colour = ground(form, seen, t)
    behind = step(48, 58, seen)
    rows = step(19.5, 25.0, d) * step(0.05, 0.14, t) * step(0.98, 0.86, t)      # the net fades on shoulder, back and belly
    if male:
        for at, half, strength in BARS:
            bar = step(half + 0.45, half - 0.35, np.abs(d - at - 1.2 * (0.5 - t) - 0.35 * np.where(number % 2, 1, -1)))
            colour = mix(colour, (62, 62, 104), strength * bar * step(0.06, 0.20, t) * step(0.96, 0.78, t))
        gleam = mix(np.broadcast_to((214, 240, 255), colour.shape), (255, 206, 74), behind)
        edge = mix(np.broadcast_to((58, 74, 128), colour.shape), (206, 78, 16), behind)
        shine, net = 0.38, 0.46
    else:
        gleam = mix(np.broadcast_to((236, 250, 246), colour.shape), (255, 252, 206), behind)
        edge = mix(np.broadcast_to((140, 142, 112), colour.shape), (178, 142, 66), behind)
        shine, net = 0.42, 0.34
    lit = step(1.10, 0.55, (np.abs((column - 3.0) / 2.6) ** 3 + np.abs(v) ** 3) ** (1 / 3))
    colour = mix(colour, gleam, shine * lit * rows)
    colour = mix(colour, edge, net * rows * (column == 0))
    if male:
        return mix(colour, edge, 0.20 * rows * (left <= 1.0))
    # Her thin yellow-orange lines run along the rows of scales.
    return mix(colour, (236, 176, 72), (0.40 + 0.22 * behind) * rows * step(0.84, 0.72, t) * step(0.10, 0.20, t) * (left <= 1.0))


HEAD = {"male": [(56, 76, 112), (62, 88, 134), (92, 128, 184), (140, 172, 220), (182, 200, 236), (208, 214, 238), (222, 222, 236)],
        "female": [(98, 98, 74), (110, 110, 82), (142, 146, 118), (198, 204, 188), (228, 232, 226), (244, 244, 238), (250, 248, 238)]}
GILL_EDGE = ([-14.8, -12.0, -7.4, -2.6, 1.8, 5.4, 9.0, 11.6], [16.4, 19.2, 21.4, 22.2, 21.6, 19.6, 15.6, 13.4])


def paint_head(form, d, y, t):
    """Smooth, without scales: a dusky crown, silver and a little gold on cheek and gill cover."""
    male = form == "male"
    colour = ramp(t, [0.0, 0.10, 0.22, 0.38, 0.55, 0.75, 1.0], HEAD[form])
    colour = mix(colour, (92, 106, 144) if male else (128, 126, 104), 0.55 * step(4.5, 1.0, d) * step(0.85, 0.5, t))   # dusky snout
    sides = step(0.95, 0.85, t)
    # the edge of the preopercle, and silver on the plate behind it
    plate, _ = polyline_distance(d, y, [(14.6, 1.8), (14.9, -2.8), (13.8, -6.2), (10.4, -7.8)])
    colour = mix(colour, (112, 124, 164) if male else (164, 162, 140), 0.55 * sides * step(0.62, 0.25, plate))
    gloss = step(1.1, 0.6, np.hypot((d - 17.8) / 2.9, (y + 3.8) / 4.0))
    colour = mix(colour, (236, 242, 255) if male else (244, 250, 250), 0.72 * gloss)
    gold = step(1.1, 0.3, np.hypot((d - 17.4) / 2.6, (y + 0.2) / 1.8))
    colour = mix(colour, (236, 228, 160) if male else (248, 236, 176), 0.50 * gold)
    lilac = step(1.1, 0.3, np.hypot((d - 11.4) / 3.2, (y + 4.8) / 1.8))
    colour = mix(colour, (226, 222, 250) if male else (244, 242, 246), 0.55 * lilac * sides)
    # the free edge of the gill cover: pale skin, before the shadow of the crease
    edge = np.interp(y, *GILL_EDGE)
    reach = step(5.6, 4.4, y) * step(-15.0, -12.6, y)
    colour = mix(colour, (242, 246, 255) if male else (255, 252, 240), 0.42 * reach * (d > edge - 0.9) * (d <= edge))
    # lips and nostril
    cleft = mouth(d) - SNOUT
    colour = mix(colour, (52, 56, 76) if male else (74, 66, 54), 0.75 * ((np.abs(y - cleft) < 0.24) & (d < 3.3)))
    return mix(colour, (44, 50, 72) if male else (62, 58, 46), 0.65 * ((np.abs(d - 4.4) < 0.34) & (np.abs(y - 2.1) < 0.30)))


def paint_skin(form, attrs, height):
    y, d, t = attrs[..., 1] - SNOUT, attrs[..., 2] + 50, attrs[..., 5]
    edge = np.interp(y, *GILL_EDGE)
    trunk = paint_trunk(form, d, height, t)
    trunk = mix(trunk, (70, 84, 130) if form == "male" else (122, 124, 104), 0.55 * step(1.3, 0.3, d - edge) * step(-15.0, -12.2, y) * step(5.6, 4.0, y))
    colour = np.where((d <= edge)[..., None], paint_head(form, d, y, t), trunk)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.2, 0.5, 0.8, 1.0], [0.92, 0.97, 1.0, 1.0, 0.99, 0.96])[..., None]
    # behind the last joint the skin tapers and turns to the light: without this a pale square would stand there
    colour *= (1 - 0.08 * step(83.4, 83.9, d))[..., None]
    on_fin = (d > FIRST_START) & (d < DORSAL_END) & (t < 0.02) | (d > ANAL_START) & (d < ANAL_END) & (t > 0.98)
    return colour * (1 - 0.14 * on_fin)[..., None]


def paint_jaw(form, attrs):
    d, k = attrs[..., 2] + 50, attrs[..., 3]
    colour = ramp(k, [0.0, 1.0, 2.0], [(160, 174, 208), (200, 208, 234), (218, 220, 236)] if form == "male" else [(196, 194, 166), (234, 232, 212), (250, 248, 234)])
    colour = mix(colour, (104, 114, 150) if form == "male" else (132, 122, 98), 0.4 * step(2.0, 0.4, d))
    return mix(colour, (52, 56, 76) if form == "male" else (74, 66, 54), 0.6 * (k < 0.14))


def paint_eye(form, attrs):
    """A large black pupil in a thin golden ring; the iris silver below, dusky above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height = np.hypot(a, b) / EYE["radius"], b / EYE["radius"]
    colour = ramp(height, [-0.9, -0.2, 0.4, 0.9], [(240, 238, 220), (232, 224, 178), (196, 192, 150), (118, 126, 132)] if form == "male" else [(248, 246, 232), (236, 230, 198), (202, 196, 152), (138, 132, 98)])
    colour = np.where((radius < 0.60)[..., None], (255, 226, 110), colour)
    colour = np.where((radius < 0.47)[..., None], (14, 12, 16), colour)
    rim = ramp(height, [-1.0, 0.0, 0.8], [(140, 146, 164), (96, 104, 128), (62, 72, 100)] if form == "male" else [(156, 150, 126), (116, 110, 86), (84, 78, 58)])
    colour = np.where((radius > 0.96)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.55), np.abs(b - 0.60)) < 0.27)[..., None], (250, 250, 244), colour)


THIN = 0.20     # half the breadth of a painted ray


def cut(m):
    """Outline of a fin, slightly scalloped between the rays."""
    return m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_long(form, m, name):
    """Both dorsal fins and the anal fin. The male's are orange with a dusky band inside a pale edge, the first one
    still blue like the back in front of it; the female's are clear, which here means as pale as the water allows."""
    if form == "female":
        colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(214, 202, 128), (240, 226, 146), (248, 236, 166), (252, 246, 206)])
        return mix(colour, (190, 170, 94), 0.50 * (m.ray < THIN)), cut(m)
    tones, ray, band = {
        "first": ([(110, 116, 140), (176, 150, 116), (228, 150, 70)], (76, 78, 108), (78, 66, 86)),
        "dorsal": ([(226, 116, 30), (255, 146, 36), (255, 134, 34)], (186, 70, 22), (150, 58, 34)),
        "anal": ([(255, 170, 48), (255, 176, 46), (255, 158, 44)], (206, 100, 28), (226, 120, 50)),
    }[name]
    colour = ramp(m.along, [0.0, 0.35, 0.8], tones)
    colour = mix(colour, ray, 0.50 * (m.ray < THIN))
    colour = mix(colour, band, 0.70 * step(0.68, 0.78, m.along))
    pale = (206, 232, 250) if name == "anal" else (244, 246, 250)
    # the edge is one to two texels broad whatever the length of the rays
    return mix(colour, pale, 0.92 * (m.along > 0.86)), cut(m)


def paint_caudal(form, m):
    outer = np.abs(m.position * 2 - 1)
    if form == "female":
        colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(230, 212, 130), (240, 226, 144), (246, 236, 170), (240, 234, 186)])
        return mix(colour, (190, 172, 100), 0.45 * (m.ray < THIN)), cut(m)
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(250, 136, 34), (255, 126, 34), (250, 112, 42), (238, 122, 72)])
    colour = mix(colour, (190, 62, 24), 0.45 * (m.ray < THIN))
    return mix(colour, (206, 74, 36), 0.45 * step(0.86, 0.97, outer)), cut(m)


def paint_paired(form, m, name):
    """Small, clear fins: a sheet hardly darker than its rays, in nearly the tone of the flank behind it.
    Gaps between the rays would fall apart into single texels here."""
    tones = [(118, 140, 190), (142, 164, 212), (168, 188, 226)] if form == "male" else [(190, 190, 154), (204, 206, 174), (214, 214, 184)]
    if name == "pelvic":
        tones = [(196, 190, 200), (220, 206, 190), (236, 226, 214)] if form == "male" else [(214, 208, 168), (226, 218, 172), (236, 228, 184)]
    colour = ramp(m.along, [0.0, 0.4, 1.0], tones)
    near = np.minimum(m.across, 1 - m.across) * m.gap
    return mix(colour, colour * 0.88, near >= 0.34), cut(m)


def paint(form, model, shape):
    faces = faces_of(model, form)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    # The widest point of each ring sits on the texture at its true height: that gives the height of every texel.
    height = -(np.mgrid[0:HEIGHT, 0:WIDTH][0] + 0.5 - model.skin_corner[1]) / DENSITY - SNOUT
    colour[mask], alpha[mask] = paint_skin(form, attrs, height)[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(form, attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 104, 88), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name in ("first", "dorsal", "anal", "caudal", "pectoral", "pelvic"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], shape.fins[name].rays)
        fin_colour, fin_alpha = paint_caudal(form, place) if name == "caudal" else (paint_paired if name in shape.planes else paint_long)(form, place, name)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering: the pectoral fins scull in turn, the tail hardly stirs.
    idle = animkit.Clip(2.0, 72)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 45), ("tail", 3.2, 95), ("caudal_fin", 5.5, 145)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 17 * sine(phase, 6, l)), s * 10 * sine(phase, 6, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 * sine(phase, 2, l), 0, s * 4 * sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, sine(phase, 2)), 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * sine(phase, 1), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.2 lengths a second: two beats a second, a wave in the rear half.
    swim = animkit.Clip(1.0, 48)
    animkit.yaw_wave(swim, [("body", 1.4, 0), ("rear", 4.2, 50), ("tail", 7.5, 100), ("caudal_fin", 11.0, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 10 * sine(phase, 2, l)), s * 6 * sine(phase, 2, l + 80)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8 + 3 * sine(phase, 2, 90 * s), 0, s * 3))
    swim.hold("dorsal_fin_1", "rotation", (-6, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second from all of the tail, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.3333, 16)
    animkit.yaw_wave(dart, [("body", 4.0, 0), ("rear", 9.0, 50), ("tail", 14.0, 100), ("caudal_fin", 17.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 8, 0))
    dart.hold("dorsal_fin_1", "rotation", (-16, 0, 0))
    # The long fins sink a little into the body: turned about its front, so long a fin would vanish in the stalk.
    dart.hold("dorsal_fin_2", "position", (0, -1.8 * UNIT, 0))
    dart.hold("anal_fin", "position", (0, 1.8 * UNIT, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Quick bursts in which head and tail curl up off the ground
    # and slap back, then a short pause with a twitch.
    flop = animkit.Clip(0.9, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, (-SNOUT + 6.6 + 5.0 * max(0.0, -curl(phase))) * UNIT, 0))
    for bone, degrees in (("body", 9), ("rear", -14), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, shapes = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {len(faces_of(fish, 'male'))}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        shown = faces_of(fish, sex)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(shown) if args.layout else paint(sex, fish, shapes[sex])))
        if args.layout:
            for part in sorted({face.island for face in shown}):
                every = np.concatenate([face.uvs for face in shown if face.island == part])
                print(sex, part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        check_layout(shown)
