"""Builds jellyfish: a bell that pulses, a skirt of lobes hinged to its edge, and arms and tentacles that trail behind.

A bell is a solid of revolution. Its texture lies on the picture as seen from above and unrolled: the distance from the
middle of its disc is the way down over the bell, so a painter works with that way (`t`, 0 at the top and 1 at the margin)
and the azimuth (`a`, in radians), and no pattern is stretched or cut by a seam.

Azimuth 0 is -Z, the way a fish looks, and grows towards +X. What repeats around the bell is modelled at azimuth 0 and
turned to its place by the rest rotation of its bone, so that one rotation about X swings it inwards (positive) or
outwards wherever it is.

y = 0 is the lowest point of the bell at rest. Arms and tentacles hang below it.
"""
import math

import numpy as np
from PIL import Image

import animkit
import meshkit
from meshkit import Mesh

LOBES = 8


def turned(point, azimuth):
    """A point of the frame at azimuth 0, brought to another azimuth."""
    x, y, z = point
    return np.array([x * math.cos(azimuth) - z * math.sin(azimuth), y, x * math.sin(azimuth) + z * math.cos(azimuth)])


class Jelly:
    def __init__(self, name, diameter, profile, picture, disc, lobes_from, sectors=16, corners=0.0):
        """`diameter` in units, 0.16 to the cm. `profile` lists (radius, height) from the top of the bell to its margin, as
        shares of the diameter; the first radius is 0. `picture` is the size of the texture and `disc` the middle and
        radius of the bell on it. From the ring `lobes_from` on, the bell consists of eight lobes with a hinge.
        With 24 `sectors` the edges of bell and lobes meet at the hinge, with 16 they do not and leave slits.
        `corners` makes the bell four-sided, with edges at 45 degrees: 0 is round, 1 a square."""
        self.model = meshkit.Model(name, *picture)
        self.name, self.diameter = name, diameter
        self.rings = np.asarray(profile, float) * diameter
        self.way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.rings, axis=0).T))])
        self.way /= self.way[-1]
        self.disc, self.hinge, self.sectors, self.corners = disc, lobes_from, sectors, corners
        self.rest = {}    # bone: turn about Y at rest, in degrees
        self.chains = {}  # name: (azimuth, bones, parent, length)
        self.model.bone("root", None, (0, 0, 0))
        self.model.bone("bell", "root", (0, 0, 0))
        self._bell()

    # ---- shape

    def radius(self, ring, azimuth):
        if not self.corners:
            return self.rings[ring, 0]
        power = 2 + 6 * self.corners
        square = (abs(math.cos(azimuth)) ** power + abs(math.sin(azimuth)) ** power) ** (-1 / power)
        return self.rings[ring, 0] * square / (1 + 0.5 * (2 ** (0.5 - 1 / power) - 1))

    def point(self, ring, azimuth):
        r = self.radius(ring, azimuth)
        return np.array([r * math.sin(azimuth), self.rings[ring, 1], -r * math.cos(azimuth)])

    def axis(self, azimuth):
        """The hinge of the lobe there: halfway between its middle and its ends, which lie nearer to the axis of the bell."""
        inner = (1 + math.cos(math.pi / LOBES)) / 2
        return self.point(self.hinge, azimuth) * (inner, 1, inner)

    def texel(self, t, azimuth):
        x, y, radius = self.disc
        return x + radius * t * math.sin(azimuth), y - radius * t * math.cos(azimuth)

    def _patch(self, mesh, ring, below, start, end, frame=None):
        """One face of the bell, as it lies or in the frame of a lobe."""
        corners = [(ring, start), (ring, end), (below, end), (below, start)]
        points = [self.point(*corner) for corner in corners]
        middle = np.array([0.0, min(self.rings[[ring, below], 1]) - 0.2 * self.diameter, 0.0])
        if frame is not None:
            points, middle = [frame(p) for p in points], frame(middle)
        mesh.add(points, [self.texel(self.way[r], a) for r, a in corners], inside=middle, island="bell")

    def _bell(self):
        near, far = self.model.mesh("bell"), Mesh()
        step = 2 * math.pi / self.sectors
        for ring in range(self.hinge):
            for i in range(self.sectors):
                self._patch(near, ring, ring + 1, (i - 0.5) * step, (i + 0.5) * step)
        rings = sorted({0, (self.hinge + 1) // 2, self.hinge})
        for ring, below in zip(rings, rings[1:]):
            for i in range(LOBES):
                self._patch(far, ring, below, (i - 0.5) * math.tau / LOBES, (i + 0.5) * math.tau / LOBES)
        self.model.far["bell"] = far
        last = len(self.rings) - 1
        if self.hinge == last:
            return
        each = self.sectors // LOBES
        for k in range(LOBES):
            azimuth = k * math.tau / LOBES
            pivot = self.axis(azimuth)
            frame = lambda p, a=azimuth, at=pivot: at + turned(p - at, -a)
            mesh = self.model.bone(f"lobe_{k}", "bell", pivot)
            self.rest[f"lobe_{k}"] = math.degrees(azimuth)
            for ring in range(self.hinge, last):
                for i in range(each):
                    self._patch(mesh, ring, ring + 1, azimuth + (i / each - 0.5) * math.tau / LOBES, azimuth + ((i + 1) / each - 0.5) * math.tau / LOBES, frame)
            simple = self.model.far[f"lobe_{k}"] = Mesh()
            self._patch(simple, self.hinge, last, azimuth - 0.5 * math.tau / LOBES, azimuth + 0.5 * math.tau / LOBES, frame)

    def close_hinges(self, share=0.014):
        """Lets every lobe reach a little way up behind the body of the bell, so that no slit opens between them when it swings: the hinge
        is straight, the margin round. `share` of the diameter."""
        middle, height = np.array(self.disc[:2]), self.rings[self.hinge, 1]
        length = np.hypot(*np.diff(self.rings, axis=0).T).sum()
        up, inwards = share * self.diameter / length * self.disc[2], 1 - 1.2 * share
        for k in range(LOBES):
            # In the frame of the lobe, which is drawn as if it were the foremost one, the middle of the bell lies here.
            pivot = self.axis(k * math.tau / LOBES)
            centre = pivot + turned(-pivot, -k * math.tau / LOBES)
            for mesh in (self.model.mesh(f"lobe_{k}"), self.model.far[f"lobe_{k}"]):
                for face in mesh.faces:
                    for i, (x, y, z) in enumerate(face.points):
                        if abs(y - height) < 1e-6:
                            face.points[i] = (centre[0] + (x - centre[0]) * inwards, y + share * self.diameter, centre[2] + (z - centre[2]) * inwards)
                            uv = np.array(face.uvs[i]) - middle
                            face.uvs[i] = tuple(middle + uv * (1 - up / np.hypot(*uv)))

    def plate(self, name, height, radius, box, parent="bell", dome=0.0, sides=8):
        """Something round inside the bell, such as stomach and gonads: a flat disc, or a low dome if it is `dome` high. `box` is
        where a picture of it from above lies on the texture: x, y and width. All sizes are shares of the diameter."""
        mesh, d = self.model.bone(name, parent, (0, height * self.diameter, 0)), self.diameter
        x, y, width = box
        uv = lambda px, pz: (x + width / 2 * (1 + px), y + width / 2 * (1 + pz))
        base = np.array([0.0, height * d, 0.0])
        if not dome:
            corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            mesh.add([base + (px * radius * d, 0, pz * radius * d) for px, pz in corners], [uv(*c) for c in corners], outward=(0, 1, 0), island=name)
            return
        rings = [(1.0, 0.0), (0.72, 0.66), (0.0, 1.0)]
        for (outer, low), (inner, high) in zip(rings, rings[1:]):
            for i in range(sides):
                a, b = i * math.tau / sides, (i + 1) * math.tau / sides
                corners = [(outer, a, low), (outer, b, low), (inner, b, high), (inner, a, high)]
                flat = [(r * math.sin(c), -r * math.cos(c)) for r, c, _ in corners]
                mesh.add([base + (px * radius * d, h * dome * d, pz * radius * d) for (px, pz), (_, _, h) in zip(flat, corners)],
                         [uv(*c) for c in flat], inside=base - (0, 0.1 * d, 0), island=name)

    def chain(self, name, azimuth, radius, top, joints, strips, lobe=None, far=2):
        """Something that hangs: an oral arm, or a group of tentacles that move together. It consists of the bones `name`_0,
        `name`_1 …, each hanging on the one before. `azimuth` in degrees; `radius` and `top` tell where it is fixed and
        `joints` how far below that each bone begins, with the end as the last number: all shares of the diameter. With
        `lobe` it hangs on that lobe of the bell and goes where that goes, else on the body, which does not pulse.

        A strip is a flat ribbon, a dict: `box` = x, y, width, height on the texture, top end at y; `widths` at every joint, or one
        for all; `side` and `out` move it sideways and away from the middle; `turn` in degrees about its own length (0 faces
        outwards, 90 shows its edge from there); `spread` moves its lower end outwards, `drift` sideways; `end` lets it stop at a
        share of the length. From afar only every `far`th strip is drawn, as a single face that does not bend."""
        d, a = self.diameter, math.radians(azimuth)
        fixed = np.array([math.sin(a) * radius * d, top * d, -math.cos(a) * radius * d])
        joints = np.asarray(joints, float) * d
        parent = "root" if lobe is None else f"lobe_{lobe}"
        # In the frame of a lobe everything is drawn at azimuth 0 beside the lobe's own pivot.
        if lobe is not None:
            hinge, beta = self.axis(lobe * math.tau / LOBES), math.radians(self.rest[parent])
            fixed = hinge + turned(fixed - hinge, -beta)
            a -= beta
        bones = [f"{name}_{i}" for i in range(len(joints) - 1)]
        for i, bone in enumerate(bones):
            mesh = self.model.bone(bone, bones[i - 1] if i else parent, fixed - (0, joints[i], 0))
            simple = self.model.far[bone] = Mesh()
            for number, strip in enumerate(strips):
                quad = self._ribbon(strip, joints, i)
                if quad is None:
                    continue
                points, uvs = quad
                points = [fixed + p for p in points]
                mesh.add(points, uvs, island=name)
                if i == 0 and number % far == 0:
                    points, uvs = self._ribbon({**strip, "widths": float(np.mean(strip["widths"]))}, joints[[0, -1]], 0)
                    simple.add([fixed + p for p in points], uvs, island=name)
        if abs(a) > 1e-9:
            self.rest[bones[0]] = math.degrees(a)
        self.chains[name] = (azimuth, bones, parent, joints[-1])
        return bones

    def _ribbon(self, strip, joints, i):
        d, total = self.diameter, joints[-1]
        end = strip.get("end", 1.0) * total
        top, bottom = joints[i], min(joints[i + 1], end)
        if bottom <= top:
            return None
        widths = strip["widths"]
        widths = [widths] * len(joints) if np.isscalar(widths) else widths
        turn = math.radians(strip.get("turn", 0.0))
        across = np.array([math.cos(turn), 0.0, math.sin(turn)])
        x, y, wide, high = strip["box"]
        points, uvs = [], []
        for down, sides in ((top, (-1, 1)), (bottom, (1, -1))):
            share = down / end
            middle = np.array([strip.get("side", 0.0) + strip.get("drift", 0.0) * share, 0.0, -strip.get("out", 0.0) - strip.get("spread", 0.0) * share]) * d
            half = np.interp(down, joints, widths) * d / 2
            for side in sides:
                points.append(middle + side * half * across - (0, down, 0))
                uvs.append((x + wide * (0.5 + side / 2), y + high * share))
        return points, uvs

    # ---- texture

    def disc_map(self):
        """For every texel: whether the bell shows it, how far down the bell it lies (0 to 1) and its azimuth. A little more than
        the bell itself, so that no face samples past its edge."""
        x, y, radius = self.disc
        rows, columns = np.mgrid[0:self.model.height, 0:self.model.width] + 0.5
        t = np.hypot(columns - x, rows - y) / radius
        return t <= 1 + 2 / radius, np.minimum(t, 1.0), np.arctan2(columns - x, y - rows)

    def box_map(self, box):
        """Rows and columns of a box on the texture, and for each of its texels the place across and down it, 0 to 1."""
        x, y, width, height = box if len(box) == 4 else (*box, box[2])
        down, across = np.mgrid[0:height, 0:width]
        return (slice(y, y + height), slice(x, x + width)), (across + 0.5) / width, (down + 0.5) / height

    def canvas(self):
        """An empty picture: colour and opacity, both 0 to 255."""
        return np.zeros((self.model.height, self.model.width, 3)), np.zeros((self.model.height, self.model.width))

    # ---- movement

    def animations(self, period, squeeze=0.17, inwards=45, flare=8, sway=7, trail=10, shown=1.2, still=False):
        """All movements. `period` is the time of one pulse in seconds while swimming; at rest it takes longer. `squeeze` is how much
        narrower the bell gets, `inwards` and `flare` how far the lobes swing in and out, in degrees, `sway` and `trail` how
        far arms and tentacles bend. `shown` is how far they hang below the bell on the page of the field guide, as a
        share of the diameter. `still` is for what does not pulse."""
        clips = {}
        for key, seconds, strength in (("idle", 1.5 * period, 0.7), ("swim", period, 1.0), ("dart", 0.7 * period, 1.1), ("book", period, 1.0)):
            clip = clips[key] = animkit.Clip(round(4 * seconds, 3), 64)
            pulse = lambda phase, late=0.0, power=strength: 0.0 if still else power * contraction((4 * phase - late) % 1.0)
            clip.track("bell", "scale", lambda p: (1 - squeeze * pulse(p), 1 + 0.6 * squeeze * pulse(p), 1 - squeeze * pulse(p)))
            swing = lambda p: (inwards + flare) * pulse(p, 0.05) - flare * (0.0 if still else strength)
            for bone in self.model.bones:
                if bone.startswith("lobe_"):
                    clip.rotate(bone, lambda p: (swing(p), 0, 0))
            for number, (azimuth, bones, parent, length) in enumerate(self.chains.values()):
                for i, bone in enumerate(bones):
                    late = 40 * i + 67 * number

                    def bend(p, i=i, late=late, hanging=parent != "root"):
                        # A lobe swings, but what hangs on it keeps hanging down.
                        steady = -swing(p) if hanging and i == 0 else 0.0
                        return (steady + (trail if i else 0.4 * trail) * (0.5 * pulse(p, 0.12 * i + 0.1) - 0.2) + 0.6 * sway * animkit.sine(p, 1, late), 0, sway * animkit.sine(p, 1, late + 90))
                    clip.rotate(bone, bend)
                if key == "book" and length > shown * self.diameter:
                    clip.hold(bones[0], "scale", (1, shown * self.diameter / length, 1))
        # On land it is a heap: the bell sags, and all that hung lies around it.
        flop = clips["flop"] = animkit.Clip(4.0, 32)
        flop.track("bell", "scale", lambda p: (1.12 + 0.01 * animkit.sine(p), 0.5 + 0.02 * animkit.sine(p, 1, 180), 1.12 + 0.01 * animkit.sine(p)))
        for bone in self.model.bones:
            if bone.startswith("lobe_"):
                flop.hold(bone, "rotation", (-12, 0, 0))
        for number, (azimuth, bones, parent, length) in enumerate(self.chains.values()):
            height = self.model.bones[bones[0]].pivot[1] / self.diameter
            flop.hold(bones[0], "rotation", (-84 + (12 if parent != "root" else 0), 25 * math.sin(2.4 * number), 0))
            flop.hold(bones[0], "position", (0, (0.03 - 0.5 * height if parent != "root" else 0.03 - height) * self.diameter, 0))
            flop.hold(bones[0], "scale", (1, min(1.0, 0.9 * self.diameter / length), 1))
            for i, bone in enumerate(bones[1:]):
                flop.hold(bone, "rotation", (0, 0, 28 * math.sin(1.7 * number + 2.1 * i)))
        return clips

    # ---- files

    def write(self, colour, alpha, clips):
        file = self.model.json(bounds=(3, 3, 0))
        for bone in file["minecraft:geometry"][0]["bones"]:
            if self.rest.get(bone["name"]):
                bone["rotation"] = [0, round(self.rest[bone["name"]], 3), 0]
        meshkit.write_json(meshkit.ASSETS / f"geo/entity/{self.name}.geo.json", file)
        animkit.write(meshkit.ASSETS / f"animations/entity/{self.name}.animation.json", self.name, clips)
        picture = np.dstack([colour, alpha])
        # The game leaves out what is fainter than a tenth. Its colour is kept clean all the same.
        picture[alpha < 26] = 0
        path = meshkit.ASSETS / f"textures/entity/{self.name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(np.rint(picture), 0, 255).astype(np.uint8), "RGBA").save(path)
        print(f"{len(self.model.faces())} faces, {self.model.far_faces()} from afar, {len(self.model.bones)} bones")


def contraction(phase):
    """How far the bell is drawn together: quickly, then slowly open again, and a short rest."""
    if phase < 0.28:
        return 0.5 - 0.5 * math.cos(math.pi * phase / 0.28)
    if phase < 0.85:
        return 0.5 + 0.5 * math.cos(math.pi * (phase - 0.28) / 0.57)
    return 0.0
