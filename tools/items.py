"""Everything that follows from the list of species: icons, item models and the data of both versions.

    python tools/items.py            all files
    python tools/items.py --names    also prints which texts are missing
    python tools/items.py --all      draws every icon again, also those whose model and texture are as last time

A species is what has a geometry file. Run it after a model or texture has changed, or a species was added.
Recipes, tags, loot tables and advancements differ in folder and format between the versions, so each module gets its own.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "species"))

import preview  # noqa: E402
import world_map  # noqa: E402

MOD = "waterwildlife"
ASSETS = ROOT / "common/src/main/resources/assets" / MOD
SIZE = 32
KEY = (255, 0, 255)
# Only this computer's memory of what is up to date: drawing all takes more than a minute.
DRAWN = ROOT / "build/drawn-items.json"
LARGE = 512
MALE = "_male"
YOUNG = "_young"
# These lie on one side, and only a look from above shows them.
FLATFISH = ["atlantic_halibut", "common_sole", "european_flounder", "european_plaice", "olive_flounder", "pacific_halibut", "turbot", "wide_eyed_flounder"]
# So do these, whose length in the game is the width of the disc.
RAYS = ["bat_ray", "bluespotted_ribbontail_ray", "common_eagle_ray", "common_stingray", "giant_freshwater_stingray", "marbled_electric_ray", "ocellate_river_stingray", "southern_stingray", "spotted_eagle_ray", "giant_manta_ray", "thornback_ray", "undulate_ray", "spiny_butterfly_ray", "bluespotted_maskray", "white_blotched_river_stingray"]
# From the side nobody would see the hammer of one or the flat head of another: seen by so many degrees from above.
FROM_ABOVE = {"tropical_two_wing_flyingfish": 45, "flying_gurnard": 45, "noble_crayfish": 60, "alpine_newt": 40, "great_crested_newt": 40, "chinese_giant_salamander": 40, "hellbender": 40, "olm": 40, "red_starfish": 90, "antarctic_sea_star": 90, "blue_sea_dragon": 90, "european_squid": 45, "giant_squid": 45, "humboldt_squid": 45, "colossal_squid": 45, "common_cuttlefish": 45, "giant_cuttlefish": 45, "great_hammerhead": 50, "spotted_wobbegong": 60, "angelshark": 75,
    "european_lobster": 60, "european_spiny_lobster": 60, "crown_of_thorns_starfish": 90, "purple_sea_urchin": 40, "red_sea_urchin": 40, "antarctic_sea_urchin": 40, "atlantic_horseshoe_crab": 60,
    "giant_isopod": 55, "great_scallop": 60, "tubular_sea_cucumber": 30, "common_hermit_crab": 20, "rough_skinned_newt": 40, "yellow_bellied_sea_snake": 35, "yellow_lipped_sea_krait": 60, "blue_starfish": 90, "long_spined_sea_urchin": 40, "bigfin_reef_squid": 45, "painted_spiny_lobster": 60, "giant_river_prawn": 60,
    "scalloped_hammerhead": 50}
# Those whose wings nobody would see from the side.
FROM_THE_FRONT = ["sea_angel"]
# How much of a pixel has to be covered. Less for those that nobody would know without their thin rays or lure.
COVERED = 0.4
THIN = {"humpback_anglerfish": 0.2, "tripodfish": 0.12, "yellow_bellied_sea_snake": 0.3, "yellow_lipped_sea_krait": 0.3}
RAW, COOKED = f"{MOD}:raw_fish_fillet", f"{MOD}:cooked_fish_fillet"
# These are cut into arms, and neither vanilla nor other mods should take them for fish.
OCTOPUSES = ["common_octopus", "giant_pacific_octopus", "greater_blue_ringed_octopus", "musky_octopus", "atlantic_white_spotted_octopus"]
# Skin, its light and its edge, for the drawn picture of an octopus.
OCTOPUS_COLOURS = {"common_octopus": ((158, 104, 64), (206, 160, 108), (76, 48, 36)), "giant_pacific_octopus": ((164, 62, 40), (216, 122, 88), (84, 28, 24)), "greater_blue_ringed_octopus": ((204, 164, 84), (44, 132, 220), (92, 64, 32)),
    "musky_octopus": ((160, 132, 100), (204, 180, 144), (62, 44, 34)), "atlantic_white_spotted_octopus": ((176, 58, 36), (238, 214, 196), (100, 28, 20))}
# Nor these, which show their back and their claws and are cut into nothing.
CRABS = ["blue_crab", "dungeness_crab", "edible_crab", "japanese_spider_crab", "red_king_crab", "shore_crab", "snow_crab", "spiny_spider_crab", "velvet_crab", "warty_crab", "flower_crab", "chinese_mitten_crab", "southern_king_crab"]
# These are protected: nothing is left of a dead one, so its picture only serves the guide.
TURTLES = ["hawksbill_turtle", "loggerhead_turtle", "green_sea_turtle", "european_pond_turtle", "leatherback_turtle", "chinese_softshell_turtle", "african_softshell_turtle", "alligator_snapping_turtle", "pig_nosed_turtle", "arrau_turtle", "central_american_river_turtle"]
NEWTS = ["alpine_newt", "chinese_giant_salamander", "hellbender", "olm", "great_crested_newt", "rough_skinned_newt"]
# Spared like the turtles.
SEA_SNAKES = ["yellow_bellied_sea_snake", "yellow_lipped_sea_krait", "lake_taal_snake"]
# Fish that kill whoever eats them, so nobody should take them for food.
POISONOUS = ["silver_cheeked_toadfish"]
# Protected too, and drawn upright.
SEAHORSES = ["long_snouted_seahorse", "knysna_seahorse"]
# No fish either, and cut into nothing.
CUTTLEFISHES = ["common_cuttlefish", "giant_cuttlefish"]
SQUIDS = ["european_squid", "giant_squid", "humboldt_squid", "colossal_squid", "bigfin_reef_squid"]
# Two that carry their shell upright, and two that row with fins.
SHELLED = ["chambered_nautilus", "greater_argonaut"]
CIRRATES = ["vampire_squid", "dumbo_octopus"]
SEA_SLUGS = ["blue_sea_dragon"]
# The end of a tail like a whip is cut off, or the animal itself would be tiny: the share of the picture that stays.
WHIP_TAILS = {"common_eagle_ray": 0.58}
LONG_TAILED_CRUSTACEANS = ["european_lobster", "european_spiny_lobster", "mediterranean_slipper_lobster", "noble_crayfish", "norway_lobster", "common_prawn", "antarctic_krill",
    "banded_coral_shrimp", "brown_shrimp", "giant_tiger_prawn", "harlequin_shrimp", "peacock_mantis_shrimp", "skunk_cleaner_shrimp", "spiny_squat_lobster", "spot_tail_mantis_shrimp", "painted_spiny_lobster", "giant_river_prawn", "cherry_shrimp", "juan_fernandez_lobster"]
CREEPERS = ["antarctic_sea_star", "antarctic_sea_urchin", "crown_of_thorns_starfish", "giant_antarctic_sea_spider", "purple_sea_urchin", "red_sea_urchin", "red_starfish", "tubular_sea_cucumber", "blue_starfish", "long_spined_sea_urchin", "helianthus_sun_star"]
CRAWLERS = ["atlantic_horseshoe_crab", "common_hermit_crab", "giant_isopod", "great_red_hermit_crab"]
SCALLOPS = ["great_scallop"]
SNAILS = ["common_whelk", "geographic_cone_snail", "queen_conch", "tritons_trumpet", "chilean_abalone"]
# Tonnes of protected animal. Nobody gets anything for killing one, as FishBiology.isSpared says.
GIANTS = ["amazon_river_dolphin", "basking_shark", "beluga_whale", "blue_whale", "bottlenose_dolphin", "commersons_dolphin", "ganges_river_dolphin", "harbour_porpoise", "humpback_whale", "indian_ocean_humpback_dolphin", "megamouth_shark", "narwhal", "orca", "sperm_whale", "west_indian_manatee", "whale_shark"]
# These give no meat, are drawn upright and are translucent. The last three are none, but drift like them.
JELLYFISHES = ["australian_box_jellyfish", "barrel_jellyfish", "compass_jellyfish", "fried_egg_jellyfish", "irukandji_jellyfish", "lions_mane_jellyfish", "mauve_stinger", "moon_jellyfish", "portuguese_man_o_war", "melon_comb_jelly", "pyrosome", "sea_angel", "spotted_jelly", "nomuras_jellyfish"]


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


def shrink(image, size, covered=COVERED):
    """Averages colour over the covered part of each pixel only, so that edges stay clean."""
    cell = image.width // size
    pixels = np.asarray(image).astype(float).reshape(size, cell, size, cell, 4)
    weight = pixels[..., 3] / 255
    colour = (pixels[..., :3] * weight[..., None]).sum((1, 3)) / np.maximum(weight.sum((1, 3)), 1e-6)[..., None]
    colour = np.clip((colour - 110) * 1.15 + 118, 0, 255)
    return Image.fromarray(np.dstack([colour, (weight.mean((1, 3)) > covered) * 255]).astype(np.uint8), "RGBA")


@cache
def rare_colours():
    """The colours of each species that has some, by the spawn eggs that the code registers for them."""
    code = (ROOT / "common/src/main/java/com/wolffsmod/waterwildlife/registry/WildlifeItems.java").read_text(encoding="utf-8")
    colours = {}
    for name, colour in re.findall(r'variantEgg\(\s*"(\w+)_spawn_egg",\s*"(\w+)"', code):
        colours.setdefault(name, []).append(f"_{colour}")
    return colours


def looks(name):
    """The endings of a species' textures: males and young of some have one of their own, and so has every rare colour."""
    by_length = [look for look in (MALE, YOUNG) if (ASSETS / f"textures/entity/{name}{look}.png").exists()]
    # The game takes the last that fits, and a rare colour hides that of a male or a young one.
    return ["", *by_length, *rare_colours().get(name, [])]


def wind(model):
    """Lays a snake in bends. Stretched out, it would be a line without any marks."""
    joints = [f"{part}{number}" for part in ("trunk", "rear", "tail") for number in ("", "_2", "_3", "_4")] + ["caudal_fin"]
    headings = [105 * math.cos(3 * math.pi * place / len(joints)) for place in range(len(joints) + 1)]
    for joint, before, after in zip(["body", *joints], [0, *headings], headings):
        model.bones[joint].rest = model.bones[joint].rest + np.array([0, after - before, 0])


def fish(name, size, angle, look=""):
    """The model from the side, a flatfish from above or a crab from the front and above, turned by an angle and fitted into a square."""
    model = preview.Model(name, male=look == MALE)
    model.texture = np.array(Image.open(ASSETS / f"textures/entity/{name}{look}.png").convert("RGBA"))
    # Clear skin would take on the colour of the background, and shows nothing at this size.
    model.texture[model.texture[..., 3] < 250] = 0
    if name in SEA_SNAKES:
        wind(model)
    low, high = preview.bounds(model)
    crab = name in CRABS
    longest = max(high[0] - low[0], high[2] - low[2]) if crab or name in SEA_SNAKES else max(high[1] - low[1], high[2] - low[2]) if name in SEAHORSES else high[2] - low[2]
    image = preview.render(model, 90 if crab else 0, 90 if name in FLATFISH + RAYS else 40 if crab else 50 if name in TURTLES else FROM_ABOVE.get(name, 0), scale=0.98 * LARGE / longest, size=(2 * LARGE, 2 * LARGE), centre=(low + high) / 2, background=KEY, heading=0 if crab else 90)
    pixels = np.asarray(image)
    image = Image.fromarray(np.dstack([pixels, (~np.all(pixels == KEY, axis=2)) * 255]).astype(np.uint8), "RGBA")
    image = image.rotate(angle, resample=Image.NEAREST)
    left, top, right, bottom = image.getbbox()
    half = max(right - left, bottom - top) // 2 + 1
    x, y = (left + right) // 2, (top + bottom) // 2
    if name in WHIP_TAILS:
        corner_x, corner_y, half = x - half, y - half, round(half * WHIP_TAILS[name])
        x, y = corner_x + half, corner_y + half
    return shrink(image.crop((x - half, y - half, x + half, y + half)).resize((size * 16, size * 16), Image.NEAREST), size, THIN.get(name, COVERED))


def in_bucket(name, look=""):
    """The head of a fish that looks out of vanilla's water bucket, over which the item model lays it."""
    icon = Image.new("RGBA", (SIZE, SIZE))
    whole = fish(name, 26, -55, look)
    if whole.crop((0, 0, 13, 13)).getbbox() is None:
        whole = whole.transpose(Image.FLIP_LEFT_RIGHT)
    left, top, _, _ = whole.getbbox()
    head = whole.crop((left, top, left + 18, top + 11))
    icon.alpha_composite(head, (8, 1))
    return icon


def jellyfish(name, size, below):
    """A jellyfish upright and a little from above, so that the marks of its bell show, or all of one without a bell, with as much of what hangs from it as
    `below` tells, as a share of the width of the bell."""
    pitch = 25
    model = preview.Model(name)
    bell = [matrix[:3, :3] @ point + matrix[:3, 3] for bone, matrix in model.pose(None, 0).items() if bone == "bell" or bone.startswith("lobe_") or "bell" not in model.bones for points, _ in model.bones[bone].polys for point in points]
    low, high = np.min(bell, axis=0), np.max(bell, axis=0)
    width = max(high[0] - low[0], high[2] - low[2])
    upwards = np.array([point[1] * np.cos(np.radians(pitch)) + abs(point[0]) * np.sin(np.radians(pitch)) * side for point in bell for side in (-1, 1)])
    bottom, top = min(upwards.min(), low[1] - below * width), upwards.max()
    centre = np.array([0, (bottom + top) / 2 / np.cos(np.radians(pitch)), (low[2] + high[2]) / 2])
    scale = 0.96 * LARGE / max(width, top - bottom)
    black, white = (np.asarray(preview.render(model, 90 if name in FROM_THE_FRONT else 0, pitch, scale=scale, size=(LARGE, LARGE), centre=centre, background=(shade,) * 3, heading=0 if name in FROM_THE_FRONT else 90)).astype(float) for shade in (0, 255))
    # What lies behind shows how much it covers. In a slot nobody would see jelly as clear as in the sea.
    cover = 1 - (white - black).mean(axis=2, keepdims=True) / 255
    colour = black / np.maximum(cover, 0.02)
    seen = cover[..., 0] > 0.02
    cells = lambda values: values.reshape(size, LARGE // size, size, LARGE // size, -1).mean((1, 3))
    share = cells(seen[..., None].astype(float))
    colour = cells(colour * seen[..., None]) / np.maximum(share, 1e-6)
    cover = cells(cover * seen[..., None]) / np.maximum(share, 1e-6)
    alpha = np.where(share > 0.25, 255 * (0.45 + 0.55 * cover), 0)
    return Image.fromarray(np.dstack([np.clip(colour * 1.08, 0, 255), alpha]).astype(np.uint8), "RGBA")


def jellyfish_in_bucket(name):
    """Its top above the rim of the bucket."""
    icon = Image.new("RGBA", (SIZE, SIZE))
    whole = jellyfish(name, 16, 0.05)
    _, top, _, bottom = whole.getbbox()
    icon.alpha_composite(whole.crop((0, top, 16, min(bottom, top + 10))), (8, 11 - min(bottom - top, 10)))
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


def arm(skin, sucker, edge):
    """An arm of an octopus, cut off at the thick end and curled at the thin one, with its suckers on the inside."""
    n = SIZE * 16
    y, x = np.mgrid[0:n, 0:n] / n
    pixels = np.zeros((n, n, 4), np.uint8)
    # A straight piece from the lower left that runs into a spiral.
    turn = np.linspace(0, 1, 400)
    angle = np.pi * (0.75 - 2.0 * turn)
    radius = 0.27 * (1 - 0.62 * turn)
    bend = np.stack([0.60 + radius * np.cos(angle), 0.38 - radius * np.sin(angle)], 1)
    start = bend[0]
    straight = np.linspace((0.16, 0.86), start, 200)[:-1]
    way = np.concatenate([straight, bend])
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    share = length / length[-1]
    half = 0.115 * (1 - share) ** 0.75 + 0.022

    def discs(reach, colour):
        """Only looks at the pixels near each one: over the whole picture this takes ten seconds."""
        for (across, down), r in zip(way, reach):
            near = tuple(slice(max(0, int((at - r) * n) - 1), int((at + r) * n) + 2) for at in (down, across))
            pixels[near][np.hypot(x[near] - across, y[near] - down) < r] = (*colour, 255)

    discs(half, edge)
    ahead = np.gradient(way, axis=0)
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    inside = np.stack([-ahead[:, 1], ahead[:, 0]], 1)
    discs(half * 0.72, skin)
    for at in np.arange(0.05, 0.86, 0.105):
        i = int(np.searchsorted(share, at))
        centre = way[i] + inside[i] * half[i] * 0.42
        pixels[np.hypot(x - centre[0], y - centre[1]) < half[i] * 0.4] = (*sucker, 255)
    return shrink(Image.fromarray(pixels, "RGBA"), SIZE)


def octopus(name):
    """An octopus from the front. Its model has too many thin arms to stay recognisable in so few pixels, so this one is drawn."""
    n = SIZE * 16
    y, x = np.mgrid[0:n, 0:n] / n
    skin, pale, dark = (np.array(colour, float) for colour in OCTOPUS_COLOURS[name])
    colour = np.zeros((n, n, 3))
    inside = np.zeros((n, n), bool)

    def paint(shape, core, light):
        """A rounded part with a dark edge, lit from the upper left."""
        colour[shape] = dark
        shade = np.clip(light, 0, 1)[..., None]
        colour[core] = (skin * (1 - shade) + pale * shade)[core]
        inside[shape] = True

    def limb(points, thick, thin):
        """An arm through the given points, thinner towards its tip."""
        points = np.array(points, float)
        at = np.linspace(0, len(points) - 1, 160)
        # Catmull-Rom, so that the arm bends smoothly.
        i = np.minimum(at.astype(int), len(points) - 2)
        t = (at - i)[:, None]
        a, b, c, d = points[np.maximum(i - 1, 0)], points[i], points[i + 1], points[np.minimum(i + 2, len(points) - 1)]
        way = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        shape, core = np.zeros((n, n), bool), np.zeros((n, n), bool)
        light = np.zeros((n, n))
        for place, half in zip(way, np.linspace(thick, thin, len(way))):
            distance = np.hypot(x - place[0], y - place[1])
            shape |= distance < half
            core |= distance < half - 0.022
            light = np.where(distance < half, np.maximum(light, 0.25 + 0.55 * ((place[0] - x) + (place[1] - y)) / half), light)
        paint(shape, core, light)

    for side in (-1, 1):
        for points, thick in (
            (((0.08, 0.58), (0.24, 0.62), (0.37, 0.52), (0.43, 0.61), (0.37, 0.67)), 0.062),
            (((0.09, 0.64), (0.22, 0.78), (0.37, 0.76), (0.42, 0.86), (0.34, 0.90)), 0.064),
            (((0.05, 0.66), (0.08, 0.84), (0.17, 0.92), (0.23, 0.87)), 0.066),
        ):
            limb([(0.5 + side * across, down) for across, down in points], thick, 0.028)
    mantle = ((x - 0.5) / 0.215) ** 2 + ((y - 0.27) / 0.245) ** 2
    head = ((x - 0.5) / 0.18) ** 2 + ((y - 0.56) / 0.16) ** 2
    light = 0.45 + 1.5 * ((0.5 - x) + (0.27 - y))
    paint((mantle < 1) | (head < 1), (mantle < 0.8) | (head < 0.74), light)
    for across, down, size in ((0.42, 0.17, 0.03), (0.55, 0.13, 0.026), (0.60, 0.27, 0.032), (0.48, 0.30, 0.026), (0.40, 0.34, 0.024)):
        colour[np.hypot(x - across, y - down) < size] = pale
    for across in (0.375, 0.625):
        eye = np.hypot(x - across, y - 0.53)
        colour[eye < 0.075] = dark
        colour[eye < 0.066] = (226, 190, 104)
        colour[(np.abs(x - across) < 0.047) & (np.abs(y - 0.53) < 0.024)] = (20, 16, 16)
        inside[eye < 0.075] = True
    return shrink(Image.fromarray(np.dstack([colour, inside * 255]).astype(np.uint8), "RGBA"), SIZE)


def octopus_in_bucket(name):
    """Mantle and eyes above the rim of the bucket."""
    icon = Image.new("RGBA", (SIZE, SIZE))
    whole = octopus(name).crop((8, 0, 24, 22)).resize((9, 12), Image.NEAREST)
    icon.alpha_composite(whole.crop((0, 0, 9, 11)), (12, 1))
    return icon


GUIDE = """
................
..kkkkkkkkkkk...
.kbBBBBBBBBBBk..
.kbBttttttttBk..
.kbBtwwwwwwtBk..
.kbBtwwwwwwtBk..
.kbBtwffwfwtBk..
.kbBtfefffwtBk..
.kbBtffffwwtBk..
.kbBtwffwfwtBk..
.kbBtwwwwwwtBk..
.kbBttttttttBk..
.kbBBBBBBBBBBk..
.kbppppppppppk..
..kkkkkkkkkkk...
................
"""
GUIDE_COLOURS = {"k": (34, 38, 40), "b": (24, 74, 82), "B": (38, 104, 112), "t": (206, 172, 98), "w": (142, 196, 204), "f": (196, 118, 52), "e": (24, 24, 24), "p": (232, 222, 196)}


def guide_icon():
    """A book with a fish on its cover."""
    icon = Image.new("RGBA", (16, 16))
    for y, row in enumerate(GUIDE.split()):
        for x, letter in enumerate(row):
            if letter != ".":
                icon.putpixel((x, y), (*GUIDE_COLOURS[letter], 255))
    return icon


def guide_pages():
    """The open guide: two pages of old paper between covers. GuideScreen knows its size and margins."""
    width, height, page = 304, 212, 146
    grain = np.random.default_rng(1758)
    canvas = np.zeros((256, 512, 4), np.uint8)

    def fill(x, y, right, bottom, colour):
        canvas[y:bottom, x:right] = (*colour, 255)

    fill(1, 0, width - 1, height, (20, 40, 44))
    fill(0, 1, width, height - 1, (20, 40, 44))
    fill(1, 1, width - 1, height - 1, (38, 104, 112))
    fill(1, height - 3, width - 1, height - 1, (24, 74, 82))
    # The edges of the pages below, seen from above.
    for i, shade in enumerate((168, 196, 182, 208)):
        fill(3 + i, 3 + i, width - 3 - i, height - 4 - i // 2, (shade, shade - 12, shade - 44))
    for left in (width // 2 - page + 1, width // 2):
        y, x = np.mgrid[0 : height - 13, 0 : page - 1]
        paper = np.array((238, 226, 198), float) + grain.normal(0, 1.6, (*x.shape, 1))
        blots = np.kron(grain.normal(0, 1.8, (x.shape[0] // 8 + 1, x.shape[1] // 8 + 1)), np.ones((8, 8)))[: x.shape[0], : x.shape[1]]
        # The paper bends down into the fold and darkens towards its edges.
        fold = x if left == width // 2 else page - 2 - x
        rim = np.minimum(np.minimum(y, x.shape[0] - 1 - y), page - 2 - fold)
        shade = 62 * np.exp(-fold / 5) + 14 * np.exp(-rim / 5)
        canvas[7 : height - 6, left : left + page - 1, :3] = np.clip(paper + blots[..., None] - shade[..., None] * np.array((0.9, 1.0, 1.15)), 0, 255)
        canvas[7 : height - 6, left : left + page - 1, 3] = 255
    return Image.fromarray(canvas, "RGBA")


def animal_pictures(name):
    """A species as an item and in the bucket."""
    folder = ASSETS / "textures/item"
    if name in OCTOPUSES:
        octopus(name).save(folder / f"{name}.png")
        octopus_in_bucket(name).save(folder / f"{name}_bucket.png")
        return
    if name in CRABS:
        for look in looks(name):
            fish(name, SIZE, 0, look).save(folder / f"{name}{look}.png")
            icon = Image.new("RGBA", (SIZE, SIZE))
            # It looks over the rim.
            whole = fish(name, 22, 0, look)
            whole = whole.crop(whole.getbbox())
            icon.alpha_composite(whole, ((SIZE - whole.width) // 2, 12 - whole.height))
            icon.save(folder / f"{name}_bucket{look}.png")
        return
    if name in JELLYFISHES:
        jellyfish(name, SIZE, 0.75).save(folder / f"{name}.png")
        jellyfish_in_bucket(name).save(folder / f"{name}_bucket.png")
        return
    if name in SEAHORSES:
        for look in looks(name):
            fish(name, SIZE, 0, look).save(folder / f"{name}{look}.png")
            icon = Image.new("RGBA", (SIZE, SIZE))
            # Its head looks over the rim.
            whole = fish(name, 26, 0, look)
            whole = whole.crop(whole.getbbox())
            icon.alpha_composite(whole.crop((0, 0, whole.width, 12)), ((SIZE - whole.width) // 2, 0))
            icon.save(folder / f"{name}_bucket{look}.png")
        return
    for look in looks(name):
        fish(name, SIZE, 0 if name in SHELLED else -35, look).save(folder / f"{name}{look}.png")
        in_bucket(name, look).save(folder / f"{name}_bucket{look}.png")


def fingerprints(species):
    """Of what each species' pictures are made from, this code included, and of the pictures themselves."""

    def of(files):
        found = hashlib.sha256()
        for file in files:
            found.update(file.name.encode() + file.read_bytes())
        return found.hexdigest()

    code = of([Path(__file__), *(ROOT / f"tools/species/{name}.py" for name in ("preview", "raster"))])
    result = {}
    for name in species:
        files = [ASSETS / f"geo/entity/{name}.geo.json"]
        files += [ASSETS / f"textures/{folder}/{name}{kind}{look}.png" for look in looks(name) for folder, kind in (("entity", ""), ("item", ""), ("item", "_bucket"))]
        result[name] = code + of(files) if all(file.exists() for file in files) else None
    return result


def pictures(species, every=False):
    folder = ASSETS / "textures/item"
    folder.mkdir(parents=True, exist_ok=True)
    drawn = json.loads(DRAWN.read_text(encoding="utf-8")) if DRAWN.exists() and not every else {}
    before = fingerprints(species)
    changed = [name for name in species if before[name] is None or drawn.get(name) != before[name]]
    # Drawing the models takes seconds each. A few processes at once leave the computer room for a running game.
    with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        list(pool.map(animal_pictures, changed))
    DRAWN.parent.mkdir(exist_ok=True)
    DRAWN.write_text(json.dumps(fingerprints(species)), encoding="utf-8")
    guide_icon().save(folder / "field_guide.png")
    (ASSETS / "textures/gui").mkdir(exist_ok=True)
    guide_pages().save(ASSETS / "textures/gui/field_guide.png")
    world_map.sheet().save(ASSETS / "textures/gui/world_map.png")
    fillet((232, 190, 178), (246, 220, 210), (196, 140, 128)).save(folder / "raw_fish_fillet.png")
    fillet((226, 188, 132), (246, 226, 184), (158, 104, 54)).save(folder / "cooked_fish_fillet.png")
    arm((186, 130, 126), (240, 220, 210), (128, 78, 84)).save(folder / "raw_octopus_arm.png")
    arm((190, 84, 62), (244, 214, 176), (118, 44, 40)).save(folder / "cooked_octopus_arm.png")


def models(species):
    def model(name, *layers, others=()):
        """The mod tells of a fish whether it is a male or young, by its length, and which rare colour it has."""
        overrides = {"overrides": [{"predicate": {f"{MOD}:{look[1:]}": 1}, "model": f"{MOD}:item/{name}{look}"} for look in others]} if others else {}
        save(ASSETS / f"models/item/{name}.json", {"parent": "minecraft:item/generated", "textures": {f"layer{i}": layer for i, layer in enumerate(layers)}, **overrides})

    for name in species:
        for look in looks(name):
            others = looks(name)[1:] if not look else ()
            model(f"{name}{look}", f"{MOD}:item/{name}{look}", others=others)
            model(f"{name}_bucket{look}", "minecraft:item/water_bucket", f"{MOD}:item/{name}_bucket{look}", others=others)
            if look not in ("", MALE, YOUNG):
                save(ASSETS / f"models/item/{name}_spawn_egg{look}.json", {"parent": "minecraft:item/template_spawn_egg"})
    model("field_guide", f"{MOD}:item/field_guide")
    for name in ("raw_fish_fillet", "cooked_fish_fillet", "raw_octopus_arm", "cooked_octopus_arm"):
        model(name, f"{MOD}:item/{name}")


# ---- data


def data(version, species):
    fishes = [f"{MOD}:{name}" for name in species if name not in OCTOPUSES + CRABS + TURTLES + JELLYFISHES + GIANTS + SEAHORSES + CUTTLEFISHES + SQUIDS + SHELLED + CIRRATES + SEA_SLUGS + LONG_TAILED_CRUSTACEANS + NEWTS + CREEPERS + CRAWLERS + SCALLOPS + SNAILS + SEA_SNAKES + POISONOUS]

    for name in species:
        version.write(MOD, "loot_table", f"entities/{name}", {"type": "minecraft:entity", "pools": [] if name in TURTLES + GIANTS + SEAHORSES + NEWTS + SEA_SNAKES else [{"rolls": 1, "entries": [{"type": "minecraft:item", "name": f"{MOD}:{name}"}]}]})

    def tag(namespace, name, values):
        version.write(namespace, "tags/item", name, {"replace": False, "values": values})

    tag(MOD, "fish", fishes)
    tag(MOD, "octopuses", [f"{MOD}:{name}" for name in OCTOPUSES])
    tag(MOD, "crabs", [f"{MOD}:{name}" for name in CRABS])
    tag(MOD, "jellyfishes", [f"{MOD}:{name}" for name in JELLYFISHES])
    tag("minecraft", "fishes", [f"#{MOD}:fish", RAW, COOKED])
    for namespace, tags in version.common_tags.items():
        for name, values in tags.items():
            tag(namespace, name, values)
    if version is NEOFORGE:
        tag("c", "buckets/entity_water", [f"{MOD}:{name}_bucket" for name in species])

    tag("minecraft", "bookshelf_books", [f"{MOD}:field_guide"])

    ingredients = [{"item": "minecraft:book"}, {"item": "minecraft:ink_sac"}]
    version.write(MOD, "recipe", "field_guide", {"type": "minecraft:crafting_shapeless", "category": "misc", "ingredients": ingredients, "result": {"id" if version.singular else "item": f"{MOD}:field_guide"}})
    # Whoever goes fishing should learn of it, not only who has both ingredients.
    unlock(version, "field_guide", "minecraft:ink_sac", "minecraft:book", "minecraft:fishing_rod", f"#{MOD}:fish", group="tools")
    advancements(version, species)

    for animals, kind, raw, cooked in (("fish", "fillet", "raw_fish_fillet", "cooked_fish_fillet"), ("octopuses", "octopus_arm", "raw_octopus_arm", "cooked_octopus_arm")):
        version.write(MOD, "recipe", raw, {"type": f"{MOD}:{kind}", "category": "misc"})
        unlock(version, raw, f"#{MOD}:{animals}")
        cook(version, f"{MOD}:{raw}", cooked)

    loader = "neoforge" if version is NEOFORGE else "forge"
    version.write(loader, "loot_modifiers", "global_loot_modifiers", {"replace": False, "entries": [f"{MOD}:fishing"]})
    version.write(MOD, "loot_modifiers", "fishing", {"type": f"{MOD}:fishing", "conditions": [{"condition": f"{loader}:loot_table_id", "loot_table_id": "minecraft:gameplay/fishing"}]})
    structure(version.data / MOD / version.folder("structure") / "wildlifegametests.basin.nbt", (21, 8, 21), 3955 if version.singular else 3465)


def cook(version, raw, cooked):
    for kind, ticks, suffix in (("smelting", 200, ""), ("smoking", 100, "_from_smoking"), ("campfire_cooking", 600, "_from_campfire_cooking")):
        result = f"{MOD}:{cooked}"
        recipe = {"type": f"minecraft:{kind}", "category": "food", "ingredient": {"item": raw}, "result": {"id": result} if version.singular else result, "experience": 0.35, "cookingtime": ticks}
        version.write(MOD, "recipe", f"{cooked}{suffix}", recipe)
        unlock(version, f"{cooked}{suffix}", raw)


def unlock(version, recipe, *items, group="food"):
    """Puts a recipe into the recipe book once the player holds one of the items."""

    def predicate(item):
        if version.singular:
            return {"items": item}
        return {"tag": item[1:]} if item.startswith("#") else {"items": [item]}

    held = {"has_ingredient" + (f"_{i}" if i else ""): item for i, item in enumerate(items)}
    criteria = {name: {"trigger": "minecraft:inventory_changed", "conditions": {"items": [predicate(item)]}} for name, item in held.items()}
    version.write(MOD, "advancement", f"recipes/{group}/{recipe}", {
        "parent": "minecraft:recipes/root",
        "criteria": criteria | {"has_the_recipe": {"trigger": "minecraft:recipe_unlocked", "conditions": {"recipe": f"{MOD}:{recipe}"}}},
        "requirements": [["has_the_recipe", *held]],
        "rewards": {"recipes": [f"{MOD}:{recipe}"]},
    })


def advancements(version, species):
    """The tab of the field guide. The code of the mod awards every criterion, by the names used here."""

    def advancement(name, parent, icon, frame, *criteria, **more):
        text = f"advancements.{MOD}.{name}"
        display = {"icon": {"id" if version.singular else "item": icon}, "title": {"translate": f"{text}.title"}, "description": {"translate": f"{text}.description"}, "frame": frame, **more}
        origin = {"parent": f"{MOD}:{parent}"} if parent else {}
        version.write(MOD, "advancement", name, {**origin, "display": display, "criteria": {criterion: {"trigger": "minecraft:impossible"} for criterion in criteria}})

    advancement("first_sight", None, f"{MOD}:field_guide", "task", "watched", background="minecraft:textures/block/dark_prismarine.png")
    advancement("at_the_bait", "first_sight", "minecraft:fishing_rod", "task", "caught")
    advancement("a_big_one", "at_the_bait", f"{MOD}:northern_pike", "goal", "caught")
    advancement("from_source_to_sea", "first_sight", "minecraft:spyglass", "task", "river", "still", "swamp", "coast")
    advancement("complete_guide", "from_source_to_sea", "minecraft:writable_book", "challenge", *species)
    advancement("the_strike", "first_sight", f"{MOD}:common_roach", "goal", "seen")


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
    keys = [f"item.{MOD}.{name}{suffix}" for name in species for suffix in ("", "_bucket")] + [f"guide.{MOD}.{name}" for name in species]
    keys += [f"item.{MOD}.{name}_spawn_egg{look}" for name in species for look in looks(name) if look not in ("", MALE, YOUNG)]
    for file in sorted((ASSETS / "lang").glob("*.json")):
        texts = json.loads(file.read_text(encoding="utf-8"))
        for key in keys:
            if key not in texts:
                print(f"{file.name}: {key} is missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", action="store_true")
    parser.add_argument("--all", action="store_true")
    arguments = parser.parse_args()
    # A dead whale is no species and nothing to carry about.
    species = sorted(file.name.removesuffix(".geo.json") for file in (ASSETS / "geo/entity").glob("*.geo.json") if not file.name.startswith("whale_fall."))
    pictures(species, arguments.all)
    models(species)
    for version in (NEOFORGE, FORGE):
        data(version, species)
    if arguments.names:
        missing_names(species)


if __name__ == "__main__":
    main()
