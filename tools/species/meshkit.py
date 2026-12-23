"""Builds GeckoLib models with free-form meshes in code, in the format Blockbench's Meshy plugin exports.

Everything is authored in the space the game draws: 16 units to the block, Y up, head towards -Z, the
animal's left at -X. The file mirrors X, for meshes and pivots alike; `Model.json` does that. Outward
faces are counter-clockwise, because the game shades each face by the normal of its winding.

Texture coordinates are pixels counted from the top left corner of the picture.
"""
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "common/src/main/resources/assets/waterwildlife"


def newell(points):
    """The normal of a polygon, not normalised; its length is twice the area."""
    p = np.asarray(points, float)
    q = np.roll(p, -1, axis=0)
    return np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                     np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                     np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])


class Face:
    def __init__(self, points, uvs, island=None, attrs=None, mirrored=False):
        self.points = [tuple(float(c) for c in p) for p in points]
        self.uvs = [tuple(float(c) for c in uv) for uv in uvs]
        self.island = island      # name of the part of the texture this face shows
        self.attrs = attrs        # per corner: values a painter wants to know at each texel
        self.mirrored = mirrored  # a second user of texels another face already owns


class Mesh:
    """The faces that move with one bone."""

    def __init__(self):
        self.faces = []

    def add(self, points, uvs, outward=None, inside=None, **more):
        """Adds a triangle or quad. `outward` is a direction the face must look in, `inside` a point
        it must look away from; with either, the winding is corrected. Faces without area are dropped."""
        points, uvs = self._distinct(points, uvs, more)
        if len(points) < 3:
            return None
        normal = newell(points)
        if np.linalg.norm(normal) < 1e-9:
            return None
        if inside is not None:
            outward = np.mean(points, axis=0) - np.asarray(inside, float)
        if outward is not None and np.dot(normal, outward) < 0:
            points, uvs = points[::-1], uvs[::-1]
            if more.get("attrs") is not None:
                more["attrs"] = more["attrs"][::-1]
        face = Face(points, uvs, **more)
        self.faces.append(face)
        return face

    @staticmethod
    def _distinct(points, uvs, more):
        keep = [i for i in range(len(points))
                if np.linalg.norm(np.subtract(points[i], points[i - 1])) > 1e-7]
        if len(keep) < len(points) and more.get("attrs") is not None:
            more["attrs"] = [more["attrs"][i] for i in keep]
        return [points[i] for i in keep], [uvs[i] for i in keep]

    def json(self, width, height):
        positions, uvs, polys = {}, {}, []
        for face in self.faces:
            poly = []
            for (x, y, z), (u, v) in zip(face.points, face.uvs):
                position = (round(-x, 4) + 0.0, round(y, 4), round(z, 4))
                uv = (round(u / width, 6), round(1 - v / height, 6))
                poly.append([positions.setdefault(position, len(positions)), 0, uvs.setdefault(uv, len(uvs))])
            while len(poly) < 4:
                poly.append(poly[0])
            if not 3 <= len(poly) <= 4:
                raise ValueError(f"a face with {len(poly)} corners; GeckoLib reads 3 or 4 and rejects the whole model")
            polys.append(poly)
        return {"normalized_uvs": True, "positions": [list(p) for p in positions], "normals": [[0, 1, 0]],
                "uvs": [list(uv) for uv in uvs], "polys": polys}


class Bone:
    def __init__(self, name, parent, pivot):
        self.name, self.parent, self.pivot, self.mesh = name, parent, tuple(pivot), Mesh()


def sparse(lines, first, last, limit):
    """Which lines of points, from `first` to `last`, are enough to keep every point within `limit` of the
    shape. Takes away one at a time, always the one that is missed least."""
    lines, kept = np.asarray(lines, float), list(range(first, last + 1))

    def missed(i):
        start, end = lines[kept[i - 1]], lines[kept[i + 1]]
        way = end - start
        between = lines[kept[i - 1] + 1:kept[i + 1]]
        share = np.clip(np.sum((between - start) * way, axis=2) / np.maximum(np.sum(way * way, axis=1), 1e-12), 0, 1)
        return np.linalg.norm(between - start - share[..., None] * way, axis=2).max()

    while len(kept) > 2:
        error, i = min((missed(i), i) for i in range(1, len(kept) - 1))
        if error > limit:
            break
        del kept[i]
    return kept


class Model:
    def __init__(self, name, width, height):
        self.name, self.width, self.height, self.bones, self.far, self.male = name, width, height, {}, {}, {}

    def bone(self, name, parent, pivot):
        self.bones[name] = Bone(name, parent, pivot)
        return self.bones[name].mesh

    def mesh(self, name):
        return self.bones[name].mesh

    def faces(self):
        """Those seen from near, which are the ones to paint."""
        return [face for bone in self.bones.values() for face in bone.mesh.faces]

    def far_faces(self):
        """How many faces are drawn from afar, the fins included that look the same from everywhere."""
        return sum(len(self.far.get(name, bone.mesh).faces) for name, bone in self.bones.items())

    def add_far(self, loft, corner, stretches, mouth, lip, eye, keep=(), without=(), tolerance=0.012):
        """Gives the fish a second, much simpler skin, which the game draws once the fish is small on the
        screen. It shows the same texture and moves with the same bones.

        `stretches` names the first and last ring of each bone's skin, the head's bone first; `corner` is
        where the skin lies on the texture. Before the ring `mouth` a ring ends in the palate below the
        point `lip`; from afar a closed lower jaw takes its place. `eye` holds four points of the right eye
        and their places on the texture. Faces of the islands in `keep` are taken over; bones in `without`
        vanish from afar. No point is further off than `tolerance` times the length of the fish."""
        rings = np.stack(loft.rings)
        limit = tolerance * np.ptp(rings[..., 2])
        for i in range(mouth):  # the jaw: as the throat behind the mouth, but thinner towards its tip
            share = 0.4 + 0.6 * (rings[i, lip, 2] - rings[0, lip, 2]) / (rings[mouth, lip, 2] - rings[0, lip, 2])
            throat = rings[mouth, lip + 1:] - rings[mouth, lip]
            rings[i, lip + 1:, 0] = rings[i, lip, 0] * rings[mouth, lip + 1:, 0] / rings[mouth, lip, 0]
            rings[i, lip + 1:, 1] = rings[i, lip, 1] + share * throat[:, 1]
            rings[i, lip + 1:, 2] = rings[i, lip, 2]
        around = rings.transpose(1, 0, 2)
        points = sorted({*sparse(around, 0, lip, limit), *sparse(around, lip, len(around) - 1, limit)})
        for name, (first, last) in stretches.items():
            mesh = self.far[name] = Mesh()
            mesh.faces += [face for face in self.mesh(name).faces if face.island in keep]
            cuts = sorted({first, last} | ({mouth} if first < mouth < last else set()))
            kept = sorted({i for a, b in zip(cuts, cuts[1:]) for i in sparse(rings[:, points], a, b, limit)})
            for a, b in zip(kept, kept[1:]):
                middle = (0, np.mean([(rings[i, :, 1].min() + rings[i, :, 1].max()) / 2 for i in (a, b)]), rings[[a, b], :, 2].mean())
                for k, m in zip(points, points[1:]):
                    corners = [(a, k), (b, k), (b, m), (a, m)]
                    # The jaw borrows the skin just behind the mouth.
                    painted = [(mouth + (i == b), j) for i, j in corners] if a < mouth and k >= lip else corners
                    uvs = [loft.flat[i][j] + corner for i, j in painted]
                    for side in (1, -1):
                        mesh.add([rings[i, j] * (side, 1, 1) for i, j in corners], uvs, inside=middle, island="skin", mirrored=True)
        head = self.far[next(iter(stretches))]
        for side in (1, -1):
            head.add([point * (side, 1, 1) for point, _ in eye], [uv for _, uv in eye], outward=(side, 0, 0), island="eye", mirrored=True)
        for name in without:
            self.far[name] = Mesh()

    def json(self, bounds=(1, 1, 0.1)):
        bones = []
        for bone in self.bones.values():
            entry = {"name": bone.name}
            if bone.parent:
                entry["parent"] = bone.parent
            x, y, z = bone.pivot
            entry["pivot"] = [round(-x, 4) + 0.0, round(y, 4), round(z, 4)]
            if bone.mesh.faces:
                entry["poly_mesh"] = bone.mesh.json(self.width, self.height)
            bones.append(entry)
            if bone.name in self.far:
                # A bone with a child of this name is drawn as that child from afar.
                far = {"name": f"{bone.name}_far", "parent": bone.name, "pivot": entry["pivot"]}
                if self.far[bone.name].faces:
                    far["poly_mesh"] = self.far[bone.name].json(self.width, self.height)
                bones.append(far)
            if bone.name in self.male:
                # On a male, from near and afar, this child is drawn instead: `male[name]` is its Mesh, empty for what a male lacks.
                own = {"name": f"{bone.name}_male", "parent": bone.name, "pivot": entry["pivot"]}
                if self.male[bone.name].faces:
                    own["poly_mesh"] = self.male[bone.name].json(self.width, self.height)
                bones.append(own)
        return {"format_version": "1.12.0", "minecraft:geometry": [{
            "description": {"identifier": f"geometry.{self.name}", "texture_width": self.width, "texture_height": self.height,
                            "visible_bounds_width": bounds[0], "visible_bounds_height": bounds[1], "visible_bounds_offset": [0, bounds[2], 0]},
            "bones": bones}]}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


class Profile:
    """Outline of a body along its length: any number of named values, linear between stations."""

    def __init__(self, names, stations):
        table = np.asarray(stations, float)
        self.at = table[:, 0]
        self.columns = {name: table[:, i + 1] for i, name in enumerate(names)}

    def __call__(self, name, d):
        return np.interp(d, self.at, self.columns[name])


class Loft:
    """A skin over rings of points, with texture coordinates unrolled around the girth.

    A ring is the right half of a cross-section, from the middle of the back to the middle of the
    belly; the left half mirrors it and shows the same texels. Unrolling keeps texels square on the
    back and belly, where a picture projected from the side would smear: across the ring the texture
    advances by the distance between the points, and one point of every ring (`anchor`) sits where a
    side view would put it. Along the body it advances with Z.
    """

    def __init__(self, rings, density, anchor=2):
        self.rings = [np.asarray(ring, float) for ring in rings]
        self.density, self.anchor = density, anchor
        self.flat = [self.unroll(ring) for ring in self.rings]
        self.girth = [self.share(ring) for ring in self.rings]

    @staticmethod
    def share(ring):
        """How far round the half ring each point lies: 0 on the back, 1 on the belly."""
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])
        return arc / arc[-1]

    def unroll(self, ring):
        steps = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
        arc = np.concatenate([[0.0], np.cumsum(steps)])
        v = -ring[self.anchor, 1] + arc - arc[self.anchor]
        return np.stack([ring[:, 2] * self.density, v * self.density], axis=1)

    def bounds(self):
        every = np.concatenate(self.flat)
        return every.min(axis=0), every.max(axis=0)

    def quads(self, segments=None, sectors=None, sides=(1, -1)):
        """Yields (segment, sector, side, points, flat texture coordinates, attributes) of each quad.
        The attributes of a corner are x, y, z, the sector coordinate, the ring coordinate and the
        share of the girth from the back (0) to the belly (1)."""
        segments = range(len(self.rings) - 1) if segments is None else segments
        sectors = range(len(self.rings[0]) - 1) if sectors is None else sectors
        for i in segments:
            for k in sectors:
                corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                for side in sides:
                    points = [self.rings[a][b] * (side, 1, 1) for a, b in corners]
                    flat = [self.flat[a][b] for a, b in corners]
                    attrs = [(*self.rings[a][b], b, a, self.girth[a][b]) for a, b in corners]
                    yield i, k, side, points, flat, attrs


def frame_of(points):
    """Centre, unit normal and two unit vectors in the plane of a face."""
    p = np.asarray(points, float)
    normal = newell(p)
    normal /= np.linalg.norm(normal)
    along = p[1] - p[0]
    along -= normal * np.dot(along, normal)
    along /= np.linalg.norm(along)
    return p.mean(axis=0), normal, along, np.cross(normal, along)


class Fin:
    """A flat fin, described in its own plane by its rays: (base, tip) pairs of (p, q) points.

    The geometry is a strip of quads between the rays listed in `columns`, a little larger than the
    fin, so that the outline is free to be cut out of it by the alpha of the texture. `embed` pushes
    the base into the body, which hides the joint.
    """

    def __init__(self, rays, columns, pad=0.025, embed=0.05):
        self.rays = np.asarray(rays, float)  # n, 2 (base, tip), 2 (p, q)
        self.columns = list(columns)
        base, tip = self.rays[:, 0], self.rays[:, 1]
        along = tip - base
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        inner, outer = base - embed * along, tip + pad * along
        # room at both ends for the thickness of the first and last ray
        inner[0] -= pad * self._unit(base[1] - base[0])
        outer[0] -= pad * self._unit(tip[1] - tip[0])
        inner[-1] += pad * self._unit(base[-1] - base[-2])
        outer[-1] += pad * self._unit(tip[-1] - tip[-2])
        # push the outer edge out until every tip between two columns lies inside it
        for _ in range(8):
            for a, b in zip(self.columns, self.columns[1:]):
                edge = outer[b] - outer[a]
                side = np.sign(self._cross(edge, inner[a] - outer[a])) or 1.0
                for i in range(a + 1, b):
                    over = -side * self._cross(edge, tip[i] - outer[a]) / np.linalg.norm(edge) + pad
                    if over > 0:
                        outer[a] += over * along[a]
                        outer[b] += over * along[b]
        self.inner, self.outer = inner, outer
        every = np.concatenate([inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    @staticmethod
    def _unit(v):
        return v / np.linalg.norm(v)

    @staticmethod
    def _cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def size(self, density):
        return np.ceil((self.high - self.low) * density).astype(int) + 1

    def pixel(self, pq, density, corner):
        """Where a point of the fin lies on the texture when the fin's box starts at `corner`."""
        pq = np.asarray(pq, float)
        return np.stack([corner[0] + (pq[..., 0] - self.low[0]) * density,
                         corner[1] + (self.high[1] - pq[..., 1]) * density], axis=-1)

    def quads(self):
        for a, b in zip(self.columns, self.columns[1:]):
            yield [self.inner[a], self.inner[b], self.outer[b], self.outer[a]]

    def add_to(self, mesh, origin, p_axis, q_axis, density, corner, island, outward, mirror=False, mirrored=False):
        """Places the fin in space: a point (p, q) lies at origin + p * p_axis + q * q_axis."""
        origin, p_axis, q_axis, outward = (np.asarray(v, float) for v in (origin, p_axis, q_axis, outward))
        flip = np.array([-1.0, 1.0, 1.0]) if mirror else np.ones(3)
        for quad in self.quads():
            points = [(origin + p * p_axis + q * q_axis) * flip for p, q in quad]
            mesh.add(points, [self.pixel(pq, density, corner) for pq in quad], outward=outward * flip,
                     island=island, attrs=[tuple(pq) for pq in quad], mirrored=mirrored)
