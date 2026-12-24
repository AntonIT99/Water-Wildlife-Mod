"""Everything of the diving gear that is not code: textures, item models and recipes of both versions.

    python tools/diving.py

The worn gear itself is DivingGearModel. The boxes painted here must be the ones it is made of.
"""

import math
import random

from PIL import Image, ImageDraw

from aquariums import crafted
from items import ASSETS, FORGE, MOD, NEOFORGE, save, unlock

STEEL, STEEL_LIGHT, STEEL_DARK = (214, 178, 44), (242, 214, 96), (150, 116, 24)
RUBBER, RUBBER_LIGHT, RUBBER_DARK = (44, 48, 54), (74, 80, 88), (24, 26, 30)
BLUE, BLUE_LIGHT, BLUE_DARK = (30, 104, 158), (68, 152, 204), (18, 66, 106)
CHROME, CHROME_LIGHT, CHROME_DARK = (168, 176, 184), (222, 228, 234), (104, 112, 120)
GLASS = (176, 222, 238, 70)
GLEAM = (240, 250, 255, 130)
RED = (206, 58, 44)


# ---- worn


def faces(u, v, w, h, d):
    """Where vanilla looks for the six sides of a box."""
    return {"top": (u + d, v, w, d), "bottom": (u + d + w, v, w, d), "right": (u, v + d, d, h), "front": (u + d, v + d, w, h), "left": (u + d + w, v + d, d, h), "back": (u + 2 * d + w, v + d, w, h)}


LIGHT = {"top": 1.12, "bottom": 0.8, "right": 0.94, "front": 1.0, "left": 0.94, "back": 1.0}


def worn():
    image = Image.new("RGBA", (64, 64))
    noise = random.Random(3)

    def box(u, v, w, h, d, pixel):
        for side, (left, top, width, height) in faces(u, v, w, h, d).items():
            for y in range(height):
                for x in range(width):
                    colour = pixel(side, x, y, width, height)
                    if colour is None:
                        continue
                    factor = LIGHT[side] * (1.0 + noise.uniform(-0.035, 0.035))
                    image.putpixel((left + x, top + y), (*(max(0, min(255, round(part * factor))) for part in colour[:3]), colour[3] if len(colour) > 3 else 255))

    def harness(side, x, y, w, h):
        if side == "front":
            if x in (1, 6) and y < 9 or y == 8 and 1 <= x <= 6:
                return RUBBER_LIGHT if y == 8 and x in (3, 4) else RUBBER
            return CHROME if y == 3 and x in (1, 6) else None
        if side == "top":
            return RUBBER if x in (1, 6) else None
        if side == "back":
            return (RUBBER_LIGHT if x in (1, 6) else RUBBER) if 1 <= x <= 6 and 1 <= y <= 9 else None
        return RUBBER if side in ("left", "right") and y == 8 else None

    def bottle(side, x, y, w, h):
        if side in ("top", "bottom"):
            return STEEL_LIGHT if side == "top" else RUBBER_DARK
        if y >= 7:
            return RUBBER_DARK if y == 8 else RUBBER
        if y == 3:
            return RUBBER
        # Light falls on the middle of a round bottle.
        return STEEL_LIGHT if x == w // 2 - 1 else STEEL_DARK if x == w - 1 else STEEL

    box(0, 0, 8, 12, 4, harness)
    box(24, 0, 5, 9, 3, bottle)
    box(40, 0, 3, 9, 5, bottle)
    box(24, 12, 3, 1, 3, lambda side, x, y, w, h: STEEL_LIGHT if side == "top" else STEEL)
    box(36, 14, 3, 1, 1, lambda side, x, y, w, h: RUBBER if side in ("left", "right") else CHROME_LIGHT if x == 1 else CHROME)
    hose = lambda side, x, y, w, h: RUBBER_LIGHT if side == "top" else RUBBER
    box(0, 16, 1, 1, 7, hose)
    box(16, 16, 1, 3, 1, hose)
    box(26, 16, 1, 1, 5, hose)
    box(26, 22, 4, 1, 1, hose)
    box(20, 16, 2, 2, 1, lambda side, x, y, w, h: (CHROME if (x + y) % 2 else CHROME_LIGHT) if side == "front" else RUBBER)
    box(0, 24, 8, 8, 8, lambda side, x, y, w, h: (RUBBER_LIGHT if y == 3 else RUBBER) if side in ("left", "right", "back") and (y in (3, 4) if side != "back" else y in (2, 3, 4)) else None)

    def glasses(side, x, y, w, h):
        if side != "front":
            return RUBBER if side != "back" else None
        if x in (0, w - 1) or y in (0, h - 1):
            return RUBBER_LIGHT if y == 0 else RUBBER
        return GLEAM if (x, y) in ((1, 1), (2, 1), (4, 1)) else GLASS

    box(32, 24, 7, 4, 1, glasses)
    box(48, 24, 2, 2, 1, lambda side, x, y, w, h: RUBBER_LIGHT if side == "front" and y == 0 else RUBBER)
    box(32, 32, 4, 3, 4, lambda side, x, y, w, h: RUBBER_LIGHT if y == 0 and side not in ("top", "bottom") else None if side == "top" else RUBBER)

    def blade(side, x, y, w, h):
        if side not in ("top", "bottom"):
            return BLUE_DARK
        # Ribs along both edges and one groove in the middle.
        return RUBBER if x in (0, w - 1) else BLUE_DARK if x == w // 2 else BLUE_LIGHT if x == 1 else BLUE

    box(0, 40, 5, 1, 8, blade)
    box(28, 40, 6, 1, 4, blade)
    path = ASSETS / "textures/entity/diving_gear.png"
    image.save(path)


# ---- icons

PALETTE = {
    "Y": STEEL, "y": STEEL_LIGHT, "Z": STEEL_DARK, "R": RUBBER, "r": RUBBER_LIGHT, "K": RUBBER_DARK, "B": BLUE, "b": BLUE_LIGHT, "D": BLUE_DARK,
    "C": CHROME, "c": CHROME_LIGHT, "d": CHROME_DARK, "G": (150, 206, 226, 190), "g": (226, 246, 252, 220), "W": (134, 98, 58), "w": (166, 126, 80), "P": (192, 108, 78), "p": (226, 146, 112),
}

ICONS = {
    "diving_tank": """
................
......KCCK......
.....RCccCRR....
......dCCd..R...
.....KyYYZK..R..
....KyyYYYZK.R..
....KyyYYYZK.R..
....KyYYYYZK.R..
....KRRRRRRKKR..
....KyyYYYZKCcK.
....KyyYYYZKcCK.
....KyYYYYZKKK..
....KyYYYZZK....
....KRrRRRRK....
....KRrRRRKK....
.....KKKKKK.....""",
    "diving_mask": """
................
................
...KKKKKKKKK....
..KrrrrrrrrRKK..
.KRKKKKKKKKKRrK.
.KrKggGGggGKRRrK
.KrKgGGGgGGKRKRK
.KrKGGGGGGGKRKRK
.KRKGGKKKGGKRKRK
.KRKGKKrRKGKRKRK
..KRKKrRRRKRKRRK
...KKKRRRRKKRRK.
.....KRRRRK.KK..
......KKKK......
................
................""",
    "diving_fins": """
................
..KKKK..........
.KRrrRK...KKKK..
.KRKKRK..KRrrRK.
.KRRRRK..KRKKRK.
.KKRRKK..KRRRRK.
.KbBDBK..KKRRKK.
.KbBDBK..KbBDBK.
.KbBDBBK.KbBDBK.
KbBBDBBK.KbBDBK.
KbBBDBBK.KbBDBBK
KbBBDBBKKbBBDBBK
KbBBDBBKKbBBDBBK
.KKBDBKKKbBBDBBK
...KKK..KbBBDBBK
.........KKKKKK.""",
    "hand_pump": """
................
....KKKKKKKK....
...KwwwwwWWWK...
....KKKcdKKK....
......KcdK......
......KcdK......
......KcdK......
.....KKKKKK.....
.....KpPPPK.....
.....KpPPPKRR...
.....KpPPPK..R..
.....KpPPPK..R..
.....KpPPPK..R..
.....KpPPPK.RcK.
...KKrRRRRKKKKK.
...KKKKKKKKK....""",
}


def icon(name):
    rows = ICONS[name].strip().split("\n")
    assert len(rows) == 16 and all(len(row) == 16 for row in rows), [(y, len(row)) for y, row in enumerate(rows) if len(row) != 16]
    image = Image.new("RGBA", (16, 16))
    for y, row in enumerate(rows):
        for x, letter in enumerate(row):
            if letter != ".":
                colour = PALETTE[letter]
                image.putpixel((x, y), colour if len(colour) == 4 else (*colour, 255))
    return image


# ---- the gauge

SIZE, POSITIONS, PER_ROW = 18, 25, 5
"""The needle turns through this many degrees, from empty at the lower left to full at the lower right."""
SWEEP = 270


def gauge():
    sheet = Image.new("RGBA", (128, 128))
    middle = (SIZE - 1) / 2
    for position in range(POSITIONS):
        dial = Image.new("RGBA", (SIZE, SIZE))
        full = position / (POSITIONS - 1)
        for y in range(SIZE):
            for x in range(SIZE):
                distance = math.hypot(x - middle, y - middle)
                if distance > 8.9:
                    continue
                # Clockwise from empty.
                share = ((math.degrees(math.atan2(y - middle, x - middle)) - 135) % 360) / SWEEP
                if distance > 7.7:
                    colour = RUBBER_DARK
                elif distance > 6.7:
                    colour = CHROME_LIGHT if y < middle else CHROME
                elif distance > 4.9 and share <= 0.25:
                    colour = RED
                elif distance > 5.6 and share <= 1.0:
                    colour = (120, 128, 136)
                else:
                    colour = (238, 240, 236) if full > 0.25 else (252, 206, 196)
                dial.putpixel((x, y), (*colour, 255))
        angle = math.radians(135 + SWEEP * full)
        for step in range(24):
            reach = step / 23 * 5.4
            dial.putpixel((round(middle + reach * math.cos(angle)), round(middle + reach * math.sin(angle))), (*(RUBBER_DARK if full > 0.25 else (150, 24, 16)), 255))
        ImageDraw.Draw(dial).rectangle((8, 8, 9, 9), fill=(*RUBBER_DARK, 255))
        sheet.paste(dial, (position % PER_ROW * SIZE, position // PER_ROW * SIZE))
    sheet.save(ASSETS / "textures/gui/diving_gauge.png")


# ---- recipes

RECIPES = {
    "diving_tank": ([" C ", "ILI", " I "], ("copper_ingot", "leather")),
    "diving_mask": (["PLP"], ("glass_pane", "leather")),
    "diving_fins": (["L L", "K K"], ("dried_kelp", "leather")),
    "hand_pump": (["S", "I", "C"], ("copper_ingot",)),
}
KEYS = {"C": "copper_ingot", "I": "iron_ingot", "L": "leather", "P": "glass_pane", "K": "dried_kelp", "S": "stick"}


def data(version):
    for name, (pattern, known) in RECIPES.items():
        letters = {letter: {"item": f"minecraft:{item}"} for letter, item in KEYS.items() if letter in "".join(pattern)}
        crafted(version, name, 1, {"type": "minecraft:crafting_shaped", "pattern": pattern, "key": letters})
        # Whoever has a part of the gear should learn of the rest.
        unlock(version, name, *(f"minecraft:{item}" for item in known), *(f"{MOD}:{other}" for other in RECIPES if other != name), group="tools")


if __name__ == "__main__":
    worn()
    for item in ICONS:
        icon(item).save(ASSETS / f"textures/item/{item}.png")
        model = {"parent": "minecraft:item/generated", "textures": {"layer0": f"{MOD}:item/{item}"}}
        if item == "diving_mask":
            # Vanilla floats every item that is no armour above the head that wears it. The worn mask is drawn already.
            model["display"] = {"head": {"scale": [0, 0, 0]}}
        save(ASSETS / f"models/item/{item}.json", model)
    gauge()
    for release in (NEOFORGE, FORGE):
        data(release)
