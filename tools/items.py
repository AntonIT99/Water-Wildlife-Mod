"""Everything that follows from the list of species: icons, item models and the data of both versions.

    python tools/items.py            all files
    python tools/items.py --names    also prints which texts are missing

A species is what has a geometry file. Run it after a model or texture has changed, or a species was added.
Recipes, tags and loot tables differ in folder and format between the versions, so each module gets its own.
"""

import argparse
import gzip
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "species"))

import preview  # noqa: E402

MOD = "waterwildlife"
ASSETS = ROOT / "common/src/main/resources/assets" / MOD
SIZE = 32
KEY = (255, 0, 255)
LARGE = 512
RAW, COOKED = f"{MOD}:raw_fish_fillet", f"{MOD}:cooked_fish_fillet"


class Version:
    def __init__(self, module, singular, common_tags):
        self.data = ROOT / module / "src/main/resources/data"
        self.singular = singular
        self.common_tags = common_tags

    def folder(self, name):
        """The later version names its folders in the singular."""
        return name if self.singular else {"recipe": "recipes", "loot_table": "loot_tables", "advancement": "advancements", "structure": "structures", "tags/item": "tags/items"}.get(name, name)

    def write(self, namespace, folder, name, content):
        save(self.data / namespace / self.folder(folder) / f"{name}.json", content)


NEOFORGE = Version("neoforge-1.21.1", True, {"c": {"foods/raw_fish": [RAW], "foods/cooked_fish": [COOKED]}})
FORGE = Version("forge-1.20.1", False, {"forge": {"raw_fishes": [RAW], "cooked_fishes": [COOKED]}})


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


# ---- pictures


def shrink(image, size):
    """Averages colour over the covered part of each pixel only, so that edges stay clean."""
    cell = image.width // size
    pixels = np.asarray(image).astype(float).reshape(size, cell, size, cell, 4)
    weight = pixels[..., 3] / 255
    colour = (pixels[..., :3] * weight[..., None]).sum((1, 3)) / np.maximum(weight.sum((1, 3)), 1e-6)[..., None]
    colour = np.clip((colour - 110) * 1.15 + 118, 0, 255)
    return Image.fromarray(np.dstack([colour, (weight.mean((1, 3)) > 0.4) * 255]).astype(np.uint8), "RGBA")


def fish(name, size, angle):
    """The model from the side, turned by an angle and fitted into a square."""
    model = preview.Model(name)
    low, high = preview.bounds(model)
    image = preview.render(model, 0, 0, scale=0.98 * LARGE / (high[2] - low[2]), size=(2 * LARGE, 2 * LARGE), centre=(low + high) / 2, background=KEY, heading=90)
    pixels = np.asarray(image)
    image = Image.fromarray(np.dstack([pixels, (~np.all(pixels == KEY, axis=2)) * 255]).astype(np.uint8), "RGBA")
    image = image.rotate(angle, resample=Image.NEAREST)
    left, top, right, bottom = image.getbbox()
    half = max(right - left, bottom - top) // 2 + 1
    x, y = (left + right) // 2, (top + bottom) // 2
    return shrink(image.crop((x - half, y - half, x + half, y + half)).resize((size * 16, size * 16), Image.NEAREST), size)


def in_bucket(name):
    """The head of a fish that looks out of vanilla's water bucket, over which the item model lays it."""
    icon = Image.new("RGBA", (SIZE, SIZE))
    whole = fish(name, 26, -55)
    if whole.crop((0, 0, 13, 13)).getbbox() is None:
        whole = whole.transpose(Image.FLIP_LEFT_RIGHT)
    left, top, _, _ = whole.getbbox()
    head = whole.crop((left, top, left + 18, top + 11))
    icon.alpha_composite(head, (8, 1))
    return icon


def fillet(flesh, seam, edge):
    """A slab of flesh, thick at one end, with the seams between the muscles."""
    n = SIZE * 16
    y, x = np.mgrid[0:n, 0:n] / n - 0.5
    along, across = (y - x) * 0.7071, (x + y) * 0.7071
    t = np.clip((along + 0.56) / 1.12, 0, 1)
    half = 0.23 * np.sqrt(np.clip(1 - (2 * t - 1) ** 4, 0, 1)) * (0.62 + 0.5 * t)
    inside = np.abs(across) < half
    depth = 1 - np.abs(across) / np.maximum(half, 1e-6)
    waves = np.abs(((along + 0.45 * np.abs(across)) * 9.5) % 1 - 0.5)
    colour = np.array(flesh, float) * (0.86 + 0.18 * np.clip(depth, 0, 1))[..., None]
    colour = np.where((waves < 0.13)[..., None], np.array(seam, float), colour)
    colour = np.where((np.abs(across) < 0.018)[..., None], np.array(seam, float) * 0.95, colour)
    colour = np.where((depth < 0.24)[..., None], np.array(edge, float), colour)
    pixels = np.dstack([np.clip(colour, 0, 255), inside * 255]).astype(np.uint8)
    return shrink(Image.fromarray(pixels, "RGBA"), SIZE)


def pictures(species):
    folder = ASSETS / "textures/item"
    folder.mkdir(parents=True, exist_ok=True)
    for name in species:
        fish(name, SIZE, -35).save(folder / f"{name}.png")
        in_bucket(name).save(folder / f"{name}_bucket.png")
    fillet((232, 190, 178), (246, 220, 210), (196, 140, 128)).save(folder / "raw_fish_fillet.png")
    fillet((226, 188, 132), (246, 226, 184), (158, 104, 54)).save(folder / "cooked_fish_fillet.png")


def models(species):
    def model(name, *layers):
        save(ASSETS / f"models/item/{name}.json", {"parent": "minecraft:item/generated", "textures": {f"layer{i}": layer for i, layer in enumerate(layers)}})

    for name in species:
        model(name, f"{MOD}:item/{name}")
        model(f"{name}_bucket", "minecraft:item/water_bucket", f"{MOD}:item/{name}_bucket")
    model("raw_fish_fillet", f"{MOD}:item/raw_fish_fillet")
    model("cooked_fish_fillet", f"{MOD}:item/cooked_fish_fillet")


# ---- data


def data(version, species):
    fishes = [f"{MOD}:{name}" for name in species]

    for name in species:
        version.write(MOD, "loot_table", f"entities/{name}", {"type": "minecraft:entity", "pools": [{"rolls": 1, "entries": [{"type": "minecraft:item", "name": f"{MOD}:{name}"}]}]})

    def tag(namespace, name, values):
        version.write(namespace, "tags/item", name, {"replace": False, "values": values})

    tag(MOD, "fish", fishes)
    tag("minecraft", "fishes", [f"#{MOD}:fish", RAW, COOKED])
    for namespace, tags in version.common_tags.items():
        for name, values in tags.items():
            tag(namespace, name, values)
    if version is NEOFORGE:
        tag("c", "buckets/entity_water", [f"{name}_bucket" for name in fishes])

    version.write(MOD, "recipe", "raw_fish_fillet", {"type": f"{MOD}:fillet", "category": "misc"})
    unlock(version, "raw_fish_fillet", f"#{MOD}:fish")
    for kind, ticks, suffix in (("smelting", 200, ""), ("smoking", 100, "_from_smoking"), ("campfire_cooking", 600, "_from_campfire_cooking")):
        recipe = {"type": f"minecraft:{kind}", "category": "food", "ingredient": {"item": RAW}, "result": {"id": COOKED} if version.singular else COOKED, "experience": 0.35, "cookingtime": ticks}
        version.write(MOD, "recipe", f"cooked_fish_fillet{suffix}", recipe)
        unlock(version, f"cooked_fish_fillet{suffix}", RAW)

    loader = "neoforge" if version is NEOFORGE else "forge"
    version.write(loader, "loot_modifiers", "global_loot_modifiers", {"replace": False, "entries": [f"{MOD}:fishing"]})
    version.write(MOD, "loot_modifiers", "fishing", {"type": f"{MOD}:fishing", "conditions": [{"condition": f"{loader}:loot_table_id", "loot_table_id": "minecraft:gameplay/fishing"}]})
    structure(version.data / MOD / version.folder("structure") / "wildlifegametests.basin.nbt", (21, 8, 21), 3955 if version.singular else 3465)


def unlock(version, recipe, item):
    """Puts a recipe into the recipe book once the player holds the item."""
    if version.singular:
        predicate = {"items": item}
    else:
        predicate = {"tag": item[1:]} if item.startswith("#") else {"items": [item]}
    version.write(MOD, "advancement", f"recipes/food/{recipe}", {
        "parent": "minecraft:recipes/root",
        "criteria": {
            "has_ingredient": {"trigger": "minecraft:inventory_changed", "conditions": {"items": [predicate]}},
            "has_the_recipe": {"trigger": "minecraft:recipe_unlocked", "conditions": {"recipe": f"{MOD}:{recipe}"}},
        },
        "requirements": [["has_the_recipe", "has_ingredient"]],
        "rewards": {"recipes": [f"{MOD}:{recipe}"]},
    })


def structure(path, size, data_version):
    """An empty structure: the game tests need a space of their own and fill it themselves."""

    def named(kind, name):
        return struct.pack(">bH", kind, len(name)) + name.encode()

    empty = struct.pack(">bi", 0, 0)
    content = named(10, "") + named(3, "DataVersion") + struct.pack(">i", data_version)
    content += named(9, "size") + struct.pack(">bi3i", 3, 3, *size)
    content += b"".join(named(9, name) + empty for name in ("entities", "blocks", "palette")) + b"\0"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(content, mtime=0))


def missing_names(species):
    keys = [f"item.{MOD}.{name}{suffix}" for name in species for suffix in ("", "_bucket")]
    for file in sorted((ASSETS / "lang").glob("*.json")):
        texts = json.loads(file.read_text(encoding="utf-8"))
        for key in keys:
            if key not in texts:
                print(f"{file.name}: {key} is missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", action="store_true")
    arguments = parser.parse_args()
    species = sorted(file.name.removesuffix(".geo.json") for file in (ASSETS / "geo/entity").glob("*.geo.json"))
    pictures(species)
    models(species)
    for version in (NEOFORGE, FORGE):
        data(version, species)
    if arguments.names:
        missing_names(species)


if __name__ == "__main__":
    main()
