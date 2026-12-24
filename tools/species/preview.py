"""Draws an exported model as the game would: the geometry, texture and animation files themselves,
flat shading per face, nearest texel, alpha cut out, faces visible from both sides. A texture that is partly
translucent, as those of jellyfish are, is blended instead, the farthest face first.

    python tools/species/preview.py european_perch --out DIR            still views and animation strips
    python tools/species/preview.py european_perch --view 0 20 --anim swim --time 0.1 --out FILE.png

A view is yaw and pitch of the camera in degrees: 0 0 looks at the animal's left side with the head
to the left, 90 0 at its face, 0 90 down on its back.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from raster import fan, triangle

ASSETS = Path(__file__).resolve().parents[2] / "common/src/main/resources/assets/waterwildlife"
LIGHTS = [np.array(v) / np.linalg.norm(v) for v in ([0.2, 1.0, -0.7], [-0.2, 1.0, 0.7])]  # Minecraft's entity lights
BACKGROUND = (58, 84, 104)


class Bone:
    def __init__(self, entry):
        self.name, self.parent = entry["name"], entry.get("parent")
        x, y, z = entry.get("pivot", [0, 0, 0])
        self.pivot = np.array([-x, y, z], float)
        self.rest = np.array(entry.get("rotation", [0, 0, 0]), float)
        self.polys = []  # (points n x 3, uvs n x 2 from the top left, 0..1)
        mesh = entry.get("poly_mesh")
        if mesh:
            positions = np.asarray(mesh["positions"], float).reshape(-1, 3) * (-1, 1, 1)
            uvs = np.asarray(mesh["uvs"], float).reshape(-1, 2)
            for poly in mesh["polys"]:
                corners = [poly[min(i, len(poly) - 1)] for i in range(4)]
                self.polys.append((np.array([positions[c[0]] for c in corners]),
                                   np.array([[uvs[c[2]][0], 1 - uvs[c[2]][1]] for c in corners])))


class Model:
    def __init__(self, name, assets=ASSETS, far=False, male=False, young=False):
        geometry = json.loads((assets / f"geo/entity/{name}.geo.json").read_text("utf-8"))["minecraft:geometry"][0]
        self.bones = {entry["name"]: Bone(entry) for entry in geometry["bones"]}
        # Each bone with a simpler version is drawn from near or from afar, as in the game.
        for simple in [bone for bone in self.bones if bone.endswith("_far")]:
            self.bones[simple.removesuffix("_far") if far else simple].polys = []
        # Males that are built differently have bones of their own, which replace a bone and its simpler version.
        for own in [bone for bone in self.bones if bone.endswith("_male")]:
            other = own.removesuffix("_male")
            for bone in (other, f"{other}_far") if male else (own,):
                if bone in self.bones:
                    self.bones[bone].polys = []
        sex = "_male" if male and (assets / f"textures/entity/{name}_male.png").exists() else ""
        look = "_young" if young else sex
        self.texture = np.asarray(Image.open(assets / f"textures/entity/{name}{look}.png").convert("RGBA"))
        size = geometry["description"]
        assert (size["texture_width"], size["texture_height"]) == self.texture.shape[1::-1], "texture size differs from the model's"
        path = assets / f"animations/entity/{name}.animation.json"
        self.animations = json.loads(path.read_text("utf-8"))["animations"] if path.exists() else {}
        self.name = name

    def faces(self):
        return sum(len(bone.polys) for bone in self.bones.values())

    @staticmethod
    def channel(keys, time, default):
        if keys is None:
            return np.array(default, float)
        if isinstance(keys, list):
            return np.array(keys, float)
        times = sorted(keys, key=float)
        stamps = np.array([float(t) for t in times])
        values = np.array([keys[t] for t in times], float)
        return np.array([np.interp(time, stamps, values[:, i]) for i in range(3)])

    def pose(self, animation=None, time=0.0):
        """Matrix of every bone, as GeckoLib composes it: rotations in the order Z, Y, X about the
        pivot, animated X and Y rotations negated."""
        tracks = {}
        if animation:
            clip = self.animations[f"animation.{self.name}.{animation}"]
            time = time % clip["animation_length"]
            tracks = clip.get("bones", {})
        matrices = {}

        def solve(name):
            if name in matrices:
                return matrices[name]
            bone, track = self.bones[name], tracks.get(name, {})
            rx, ry, rz = np.radians(self.channel(track.get("rotation"), time, [0, 0, 0])) * (-1, -1, 1) + np.radians(bone.rest) * (-1, -1, 1)
            px, py, pz = self.channel(track.get("position"), time, [0, 0, 0])
            scale = self.channel(track.get("scale"), time, [1, 1, 1])
            cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
            rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            local = np.eye(4)
            local[:3, :3] = rot_z @ rot_y @ rot_x @ np.diag(scale)
            local[:3, 3] = bone.pivot + (-px, py, pz) - local[:3, :3] @ bone.pivot
            matrices[name] = solve(bone.parent) @ local if bone.parent else local
            return matrices[name]

        for name in self.bones:
            solve(name)
        return matrices


def camera(yaw, pitch):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    forward = np.array([np.cos(pitch) * np.cos(yaw), -np.sin(pitch), np.cos(pitch) * np.sin(yaw)])
    right = np.array([-np.sin(yaw), 0.0, np.cos(yaw)])
    return right, np.cross(right, forward), forward


def glows(bone):
    """Whether it gives light of its own, in the game and here."""
    return bone.endswith(("_glow", "_glow_far"))


def render(model, yaw=0, pitch=0, animation=None, time=0.0, scale=220, size=(1000, 520), centre=(0, 0.75, 0), light="game", background=BACKGROUND, heading=0):
    """`heading` turns the animal under the game's two lights: at 0 its flanks face east and west and get the least light, at 90 the most."""
    width, height = size
    right, up, forward = camera(yaw, pitch)
    image = np.empty((height, width, 3), np.uint8)
    image[:] = background
    depth = np.full((height, width), np.inf)
    texture = model.texture
    th, tw = texture.shape[:2]
    centre = np.asarray(centre, float)
    turn = np.radians(heading)
    lights = [np.array([l[0] * np.cos(turn) + l[2] * np.sin(turn), l[1], l[2] * np.cos(turn) - l[0] * np.sin(turn)]) for l in LIGHTS]
    faces = []
    for name, matrix in model.pose(animation, time).items():
        lit = 1.0 if light != "dark" or glows(name) else 0.12
        faces += [(points @ matrix[:3, :3].T + matrix[:3, 3], uvs, lit) for points, uvs in model.bones[name].polys]
    translucent = bool(((texture[..., 3] > 25) & (texture[..., 3] < 250)).any())
    if translucent:
        faces.sort(key=lambda face: -float((face[0].mean(axis=0) - centre) @ forward))
    for world, uvs, lit in faces:
        p, q = world, np.roll(world, -1, axis=0)
        normal = np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])), np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                           np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])
        length = np.linalg.norm(normal)
        normal = normal / length if length > 0 else np.array([0.0, 1.0, 0.0])
        shade = 1.0 if light == "flat" else min(1.0, 0.4 + 0.6 * sum(max(0.0, float(np.dot(normal, l))) for l in lights))
        relative = world - centre
        screen = np.stack([width / 2 + relative @ right * scale, height / 2 - relative @ up * scale], axis=1)
        far = relative @ forward
        for corners in fan(4):
            corners = list(corners)
            hit = triangle(screen[corners], width, height)
            if hit is None:
                continue
            ys, xs, weights = hit
            z = weights @ far[corners]
            uv = weights @ uvs[corners]
            texel = texture[np.clip((uv[:, 1] * th).astype(int), 0, th - 1), np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1)]
            keep = (texel[:, 3] > 25) & (z < depth[ys, xs])
            ys, xs = ys[keep], xs[keep]
            depth[ys, xs] = z[keep]
            seen = np.clip(texel[keep, :3] * shade * lit, 0, 255)
            if translucent:
                opaque = texel[keep, 3:] / 255
                seen = seen * opaque + image[ys, xs] * (1 - opaque)
            image[ys, xs] = seen
    return Image.fromarray(image)


def bounds(model):
    points = np.concatenate([points @ matrix[:3, :3].T + matrix[:3, 3] for name, matrix in model.pose(None, 0.0).items() for points, _ in model.bones[name].polys])
    return points.min(axis=0), points.max(axis=0)


def framed(model):
    """`render` for this animal: the scales and distances below are meant for one 4 units long, and fit any other through this."""
    low, high = bounds(model)
    fit = min(4.0 / (high[2] - low[2]), 1.95 / (high[1] - low[1]))
    middle = (low + high) / 2

    def draw(*view, scale, at=None, **more):
        return render(model, *view, scale=scale * fit, centre=middle if at is None else at(low, high), **more)
    return draw


def sheet(images, columns):
    rows = [images[i:i + columns] for i in range(0, len(images), columns)]
    width = max(sum(im.width for im in row) for row in rows)
    picture = Image.new("RGB", (width, sum(max(im.height for im in row) for row in rows)), BACKGROUND)
    y = 0
    for row in rows:
        x = 0
        for im in row:
            picture.paste(im, (x, y))
            x += im.width
        y += max(im.height for im in row)
    return picture


def stills(model, out):
    draw = framed(model)
    draw(0, 0, scale=290, size=(1240, 560)).save(out / "side.png")
    draw(0, 0, scale=290, size=(1240, 560), heading=90).save(out / "side_lit.png")
    draw(180, 0, scale=290, size=(1240, 560)).save(out / "side_right.png")
    sheet([draw(0, 90, scale=250, size=(1060, 300), light=mode) for mode in ("game", "flat")]
          + [draw(0, -90, scale=250, size=(1060, 300), light="flat")], 1).save(out / "top_below.png")
    sheet([draw(90, 0, scale=380, size=(520, 560)), draw(-90, 0, scale=380, size=(520, 560)),
           draw(90, 35, scale=380, size=(520, 560))], 3).save(out / "front_back.png")
    sheet([draw(40, 20, scale=260, size=(1000, 520)), draw(140, 25, scale=260, size=(1000, 520)),
           draw(35, -30, scale=260, size=(1000, 520), light="flat"), draw(200, 50, scale=260, size=(1000, 520))], 2).save(out / "angles.png")
    draw(20, 5, scale=700, size=(1100, 620), at=lambda low, high: (0, (low[1] + high[1]) / 2, low[2] + 0.14 * (high[2] - low[2]))).save(out / "head.png")
    # as a player sees it: about 250 pixels long, from the side and turned, flanks in the worst and the best light
    sheet([draw(yaw, 8 if yaw else 0, scale=62, size=(300, 150), heading=h) for h in (0, 90) for yaw in (0, 25, -25, 155)], 4).resize((2400, 600), Image.NEAREST).save(out / "game_size.png")
    sheet([draw(25, 8, scale=250, size=(1100, 520)), draw(-25, 8, scale=250, size=(1100, 520), heading=90)], 1).save(out / "turned.png")
    # the size at which a fish is usually seen: one texel of the model is smaller than a screen pixel
    sheet([draw(0, 0, scale=s, size=(int(4.6 * s), int(2.2 * s))) for s in (60, 30, 15)], 3).save(out / "small.png")


def strips(model, out):
    draw = framed(model)
    for key, clip in model.animations.items():
        name, length = key.rsplit(".", 1)[1], clip["animation_length"]
        times = [length * i / 8 for i in range(8)]
        at = (lambda low, high: (0, (low[1] + high[1]) / 3, (low[2] + high[2]) / 2)) if name == "flop" else None
        frames = [draw(0, 90, name, t, scale=100, size=(440, 170), at=at) for t in times]
        frames += [draw(30, 20, name, t, scale=100, size=(440, 230), at=at) for t in times]
        sheet(frames, 4).save(out / f"anim_{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--out", required=True)
    parser.add_argument("--view", type=float, nargs=2, metavar=("YAW", "PITCH"))
    parser.add_argument("--anim")
    parser.add_argument("--time", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=260)
    parser.add_argument("--far", action="store_true", help="draw the simple version that is seen from afar")
    parser.add_argument("--male", action="store_true", help="draw the male, if males have bones or a texture of their own")
    parser.add_argument("--young", action="store_true", help="draw a young one, if they have a texture of their own")
    parser.add_argument("--light", choices=["game", "flat", "dark"], default="game", help="with --view; in the dark only bones named *_glow keep their light")
    parser.add_argument("--only", choices=["stills", "strips"])
    args = parser.parse_args()
    fish = Model(args.name, far=args.far, male=args.male, young=args.young)
    target = Path(args.out)
    if args.view:
        render(fish, *args.view, animation=args.anim, time=args.time, scale=args.scale, light=args.light).save(target)
    else:
        target.mkdir(parents=True, exist_ok=True)
        if args.only != "strips":
            stills(fish, target)
        if args.only != "stills":
            strips(fish, target)
        print(f"{fish.faces()} faces, texture {fish.texture.shape[1]}x{fish.texture.shape[0]}")
