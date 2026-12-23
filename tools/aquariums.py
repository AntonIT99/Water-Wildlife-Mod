"""Everything of the aquariums that is not code: textures, block and item models, and the data of both versions.

    python tools/aquariums.py

The blocks themselves are drawn by AquariumMesh, because their shape depends on their neighbours. The models here are for the items.
"""

import random

from PIL import Image

from items import ASSETS, FORGE, MOD, NEOFORGE, save, unlock

FRAMES = {"dark_aquarium": ("minecraft:iron_nugget", (46, 50, 56)), "wooden_aquarium": ("minecraft:stick", (134, 98, 58))}
HATCH = "aquarium_hatch"
CORALS = ("tube", "brain", "bubble", "fire", "horn")


# ---- textures


def shade(colour, factor):
    return (*(max(0, min(255, round(part * factor))) for part in colour), 255)


def paint(name, pixel, folder="block"):
    image = Image.new("RGBA", (16, 16))
    for y in range(16):
        for x in range(16):
            image.putpixel((x, y), pixel(x, y))
    path = ASSETS / f"textures/{folder}/{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def metal(colour):
    """Brushed and matt. A bar shows only one row or column of the picture's edge, so its light is there."""
    noise = random.Random(7)
    grain = [[noise.uniform(-0.07, 0.07) for _ in range(16)] for _ in range(16)]
    return lambda x, y: shade(colour, 1.0 + grain[y][x] + (0.22 if y == 0 or x == 0 else -0.12 if y == 15 or x == 15 else 0))


def wood(colour):
    """The grain runs along every edge, whichever way the bar lies."""
    noise = random.Random(11)
    knots = [noise.uniform(-0.1, 0.1) for _ in range(16)]

    def pixel(x, y):
        along = x if y in (0, 15) else y
        return shade(colour, 1.0 + knots[along] + (0.14 if y == 0 or x == 0 else -0.1 if y == 15 or x == 15 else 0) + (-0.16 if along in (5, 12) else 0))

    return pixel


def glass(x, y):
    """Nearly nothing but a faint slanting gleam, so that a large front stays clear."""
    slant = (x + y) % 16
    return (235, 246, 250, 34 if slant in (4, 5) else 22 if slant == 7 else 8)


def icon_glass(x, y):
    """The clear glass is lost in an icon, which would look like a cage."""
    return (226, 244, 250, 150) if (x + y) % 16 in (4, 5, 7) else (150, 200, 220, 95)


def round_glass(x, y):
    """A ring with four bolts, clear in the middle."""
    dx, dy = x - 7.5, y - 7.5
    far = (dx * dx + dy * dy) ** 0.5
    if far > 7.7:
        return 0, 0, 0, 0
    if far > 5.5:
        bolt = abs(abs(dx) - abs(dy)) < 1.1
        return shade((132, 139, 146), 1.35 if bolt else 1.12 - 0.05 * (dx + dy) / 2)
    return 0, 0, 0, 0


def hatch_icon(x, y):
    edge = round_glass(x, y)
    return edge if edge[3] else (186, 222, 232, 110 if (x + y) in (12, 13) else 70) if (x - 7.5) ** 2 + (y - 7.5) ** 2 < 32 else edge


def textures():
    paint("dark_aquarium_frame", metal(FRAMES["dark_aquarium"][1]))
    paint("wooden_aquarium_frame", wood(FRAMES["wooden_aquarium"][1]))
    paint("aquarium_glass", glass)
    paint("aquarium_icon_glass", icon_glass)
    paint("aquarium_light", lambda x, y: (255, 250, 228, 255))
    paint(HATCH, round_glass)
    paint(HATCH, hatch_icon, "item")


# ---- models


def box(start, end, texture):
    faces = ("down", "up", "north", "south", "west", "east")
    return {"from": start, "to": end, "faces": {face: {"texture": texture} for face in faces}}


def item_model(size):
    """A tank with glass between twelve bars, as wide as the block it is for."""
    low, high = 8 - size / 2, 8 + size / 2
    bar = 1
    elements = []
    ends = [(low, low + bar), (high - bar, high)]
    heights = [(0, bar), (size - bar, size)]
    for x0, x1 in ends:
        for z0, z1 in ends:
            elements.append(box([x0, 0, z0], [x1, size, z1], "#frame"))
    for y0, y1 in heights:
        for near, far in ends:
            elements.append(box([low + bar, y0, near], [high - bar, y1, far], "#frame"))
            elements.append(box([near, y0, low + bar], [far, y1, high - bar], "#frame"))
    middle = bar / 2
    inner, outer = [low + bar, bar, low + middle], [high - bar, size - bar, high - middle]
    sides = {side: {"texture": "#glass"} for side in ("north", "south")}
    elements.append({"from": inner, "to": outer, "faces": sides})
    sides = {side: {"texture": "#glass"} for side in ("west", "east")}
    elements.append({"from": [low + middle, bar, low + bar], "to": [high - middle, size - bar, high - bar], "faces": sides})
    elements.append({"from": [low + bar, middle, low + bar], "to": [high - bar, middle, high - bar], "faces": {side: {"texture": "#glass"} for side in ("up", "down")}})
    return elements


def models():
    for frame in FRAMES:
        texture = f"{MOD}:block/{frame}_frame"
        for name, size in ((frame, 16), (f"small_{frame}", 8)):
            save(ASSETS / f"blockstates/{name}.json", {"variants": {"": {"model": f"{MOD}:block/{name}"}}})
            save(ASSETS / f"models/block/{name}.json", {"textures": {"particle": texture}})
            model = {"parent": "minecraft:block/block", "render_type": "minecraft:translucent", "textures": {"particle": texture, "frame": texture, "glass": f"{MOD}:block/aquarium_icon_glass"}}
            if size == 8:
                # Larger in the hand than its block would be, but still smaller than the whole one.
                model["display"] = {"gui": {"rotation": [30, 225, 0], "translation": [0, 3, 0], "scale": [0.95, 0.95, 0.95]}}
            save(ASSETS / f"models/item/{name}.json", {**model, "elements": item_model(size)})
    save(ASSETS / f"models/item/{HATCH}.json", {"parent": "minecraft:item/generated", "textures": {"layer0": f"{MOD}:item/{HATCH}"}})


# ---- data


def crafted(version, name, amount, recipe):
    result = {"id" if version.singular else "item": f"{MOD}:{name}", "count": amount}
    version.write(MOD, "recipe", name, {"category": "misc", **recipe, "result": result})


def data(version):
    for frame, (corner, _) in FRAMES.items():
        # Nuggets hold the wooden ones together too.
        pattern = ["CGC", "G G", "CGC"] if corner == "minecraft:iron_nugget" else ["CGC", "GNG", "CGC"]
        key = {"C": {"item": corner}, "G": {"item": "minecraft:glass"}} | ({} if "N" not in "".join(pattern) else {"N": {"item": "minecraft:iron_nugget"}})
        crafted(version, frame, 4, {"type": "minecraft:crafting_shaped", "pattern": pattern, "key": key})
        unlock(version, frame, "minecraft:glass", group="decorations")
        crafted(version, f"small_{frame}", 2, {"type": "minecraft:crafting_shapeless", "ingredients": [{"item": f"{MOD}:{frame}"}]})
        unlock(version, f"small_{frame}", f"{MOD}:{frame}", group="decorations")
        for name in (frame, f"small_{frame}"):
            version.write(MOD, "loot_table", f"blocks/{name}", {"type": "minecraft:block", "pools": [
                {"rolls": 1, "entries": [{"type": "minecraft:item", "name": f"{MOD}:{name}"}], "conditions": [{"condition": "minecraft:survives_explosion"}]}]})
    crafted(version, HATCH, 1, {"type": "minecraft:crafting_shaped", "pattern": [" I ", "IGI", " I "], "key": {"I": {"item": "minecraft:iron_ingot"}, "G": {"item": "minecraft:glass"}}})
    unlock(version, HATCH, *(f"{MOD}:{frame}" for frame in FRAMES), group="decorations")

    def tag(name, values):
        folder = "tags/block" if version.singular else "tags/blocks"
        version.write(MOD, folder, f"aquarium/{name}", {"replace": False, "values": values})

    def vanilla(*names):
        return [f"minecraft:{name}" for name in names]

    tag("ground", ["#minecraft:sand", *vanilla("gravel", "clay", "mud", "dirt", "coarse_dirt")])
    dead = [f"dead_{coral}_coral{part}" for coral in CORALS for part in ("", "_fan", "_block")]
    tag("decoration", [
        *vanilla("seagrass", "kelp", "small_dripleaf", "hanging_roots", "mangrove_roots", "sea_pickle", "moss_block"),
        "#minecraft:coral_plants", "#minecraft:corals", "#minecraft:coral_blocks", *vanilla(*dead),
        "#minecraft:base_stone_overworld",
        *vanilla("cobblestone", "mossy_cobblestone", "prismarine", "dark_prismarine", "sandstone", "red_sandstone", "dripstone_block", "pointed_dripstone", "amethyst_cluster"),
    ])


if __name__ == "__main__":
    textures()
    models()
    for module in (NEOFORGE, FORGE):
        data(module)
