"""The little world map of the field guide: a plain one, and for each realm what is coloured on top of it.

Coasts are drawn by hand from a few dozen points each, for one pixel is about three degrees wide. So the Red
Sea is wider here than it is.
"""

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 122, 42
WEST, NORTH, SOUTH = -168.0, 78.0, -72.0
FINE = 8
FRAME, SEA, LAND = (140, 118, 87), (214, 212, 192), (188, 168, 130)
COLOURED_LAND, COLOURED_SEA = (62, 116, 72), (70, 134, 152)

# Longitude and latitude, in turn. East of 180 degrees the numbers go on.
LANDS = {
    "EUROPE": [
        [-9, 37, -9, 43, -2, 43.5, -1, 46, -5, 48.5, 2, 51, 4, 53, 8, 54, 8, 57, 10.5, 57.5, 11, 54, 19, 54.5, 21, 57, 24, 59, 30, 60, 22, 60.5, 21.5, 63, 25, 65.5, 22, 65.8, 17.5, 62, 18.5, 60, 16, 56.5, 13, 55.5, 11, 59, 7, 58, 5, 61, 13, 66, 19, 70, 28, 71, 40, 67.5, 33, 66.5, 38, 64, 44, 66, 45, 68, 60, 69, 60, 55, 52, 51, 48, 46, 47, 42, 41, 42, 37, 45, 39, 47, 34, 45.5, 31, 46.5, 28, 43, 28, 41, 23, 40.5, 24, 38, 22, 36.5, 19.5, 41, 13.5, 45.5, 13, 43.5, 18.5, 40, 16, 38, 12.5, 41.5, 9, 44.3, 3, 43, 0, 39.5, -2, 36.7, -5.5, 36],
        [-5.5, 50, 1.5, 51, 0.5, 53, -2, 56, -2, 57.5, -5, 58.7, -5.5, 56, -3, 54, -4.5, 52.5],
        [-10, 52, -6, 52.3, -6, 55, -10, 54.3],
        [-24, 65.5, -18, 63.4, -13.5, 65, -16, 66.5],
        [12.5, 38, 15.5, 38, 15, 36.7], [8.3, 39, 9.7, 39, 9.4, 43, 8.6, 42], [11, 79, 22, 80, 18, 76.7], [52, 71, 60, 76, 68, 77, 57, 71],
    ],
    "NORTH_AMERICA": [
        [-168, 66, -156, 71, -140, 69.5, -127, 70, -115, 68, -95, 68, -94, 72, -86, 69, -82, 67, -87, 64.5, -94, 60, -92, 57, -82, 55, -80, 51.5, -78.5, 55, -77, 60, -77, 62.5, -70, 61, -65, 59, -60, 55, -56, 52, -66, 50, -65, 48, -61, 46, -66, 44, -70, 43.5, -70, 41.5, -74, 40, -76, 36, -81, 31.5, -80, 26, -81.5, 26, -83, 30, -90, 29.5, -97, 28, -97.5, 22, -95, 18.5, -91, 18.5, -90, 21, -87, 21, -88.5, 16, -83.5, 15, -83.5, 10.5, -79.5, 9.5, -77.5, 8.5, -80, 7.5, -85, 10, -88, 13, -94, 16, -105, 20, -109, 26, -114, 31, -110, 23, -115, 29, -117.5, 33, -122, 37, -124, 42, -124, 48, -131, 55, -140, 60, -150, 60, -158, 56, -162, 55, -157, 59, -165, 62, -161, 64.5],
        [-73, 78, -60, 76, -52, 70, -53, 66, -43, 60, -40, 65, -22, 70, -18, 80, -60, 80],
        [-85, 73, -72, 71, -62, 66, -66, 62.5, -78, 65, -73, 68, -88, 70], [-118, 73, -105, 73, -105, 69, -117, 70], [-90, 80, -78, 76, -80, 80], [-125, 74, -118, 76, -120, 72, -125, 72],
        [-59, 48, -53, 47, -56, 51.5], [-85, 22, -75, 20, -80, 23.3], [-74, 18.2, -68.5, 18.5, -72, 20],
    ],
    "SOUTH_AMERICA": [
        [-77.5, 8.5, -72, 12, -62, 10.7, -52, 5, -50, 0, -44, -2.5, -35, -5.5, -35, -9, -39, -13, -39, -18, -41, -22, -48, -26, -53, -33, -57, -35, -57, -38, -62, -39, -65, -43, -68, -50, -66, -55, -72, -54, -75, -47, -73, -38, -70.5, -20, -76, -14, -81, -5, -80, 1, -77.5, 5],
    ],
    "AFRICA": [
        [-6, 35.8, 10, 37.2, 11, 34, 20, 31, 31, 31.4, 33.5, 28, 36.5, 20, 42.5, 11.5, 51, 11.8, 47, 4, 40, -4, 40.5, -15, 35, -20, 35, -24, 32, -28, 27, -33.8, 18.5, -34.3, 15, -26, 12, -17, 13.5, -11, 9, -1, 9.5, 4, 4, 6.3, -8, 4.4, -13, 9, -17, 14.5, -17, 21, -10, 30],
        [44, -16, 49.5, -12, 50, -16, 47, -25, 44, -24],
    ],
    "ASIA": [
        [60, 69, 68, 68.5, 72, 73, 80, 73, 104, 77.5, 113, 74, 130, 71, 140, 72.5, 160, 70, 180, 69, 190, 66, 180, 62.5, 170, 60, 163, 59, 162, 56, 157, 51, 156, 57, 163, 62, 155, 59, 142, 59, 135, 54.5, 141, 52, 140, 48, 131, 43, 127.5, 40, 129, 36, 126.5, 34.5, 125, 39.5, 121, 40.5, 118, 39, 122, 37, 119.5, 35, 122, 31, 119, 25.5, 110, 21, 106, 19, 109, 13, 105, 9, 100.5, 13.5, 99.5, 9.5, 103.5, 1.5, 98.5, 8, 98, 16, 94, 17, 91, 22.5, 87, 21.5, 80, 15, 80, 11, 77.5, 8, 73, 18, 72.5, 21, 67, 25, 57, 27, 50, 30, 52, 25, 56, 26, 60, 22.5, 55, 17, 46, 12.7, 41.5, 20, 36.5, 28, 36, 36.5, 27, 37, 27, 40.5, 35, 42, 41, 41.5, 47, 42, 49, 38, 54, 37, 53, 45, 48, 46, 52, 51, 60, 55],
        [130, 32, 135, 34, 140, 35, 142, 39, 141, 41.5, 137, 37, 131, 34.5], [140, 42, 145.5, 43.5, 142, 45.5], [142, 46, 144, 50, 142.5, 54], [80, 6.5, 82, 7, 80, 9.7],
        [95, 5.5, 104, -2, 106, -6, 102, -4.5], [105, -6.5, 114.5, -8.5, 114, -7, 106, -5.7], [109, 1.5, 113, 3.3, 117, 7, 119, 5, 116, -4, 110.5, -3],
        [119, 0, 125, 1.5, 121, -1, 123, -5, 120, -5.5], [120, 18.5, 122, 18.5, 122, 14, 124, 12.5, 120, 14], [122, 7, 125, 9.7, 126.5, 7, 125, 5.8], [120, 23, 121.5, 25, 121, 22],
    ],
    "OCEANIA": [
        [114, -22, 122, -18, 129, -15, 131, -11.5, 136.5, -12, 135.5, -15, 140, -17.5, 142.5, -10.7, 146, -19, 153, -25, 153, -31, 150, -37.5, 144, -38.5, 138, -34, 131, -31.5, 124, -33.5, 115, -34.5],
        [131, -1, 141, -2.7, 147, -6, 150, -10.5, 143, -8.5, 138, -8, 133, -4], [145, -41, 148.3, -41, 147, -43.6],
        [172.7, -34.5, 178.5, -37.7, 175, -41.5, 174.5, -39], [172.7, -40.6, 174, -42, 170.5, -46, 167, -46],
    ],
    "ANTARCTICA": [
        [-168, -78, -150, -77, -135, -74, -75, -73, -68, -68, -58, -63.5, -62, -70, -60, -77, -35, -78, -20, -73, 0, -70, 30, -69, 55, -66, 80, -68, 95, -66, 135, -66, 150, -69, 170, -72,
            165, -78, 192, -78, 192, -90, -168, -90],
    ],
}

# A part of these outlines belongs to another realm than the rest: which one, of which outlines, and where. Later ones go
# first. Rivers and mountains are the borders, and they hold for land only, so they may run through the sea.
PARTS = [
    ("SIBERIA", "ASIA", [44, 82, 44, 41, 50, 37, 61, 37, 61, 30, 70, 36, 78, 35, 90, 36, 96, 41, 97, 48, 110, 50, 120, 53, 128, 55.5, 142, 56, 152, 50, 158, 45, 192, 45, 192, 82]),
    ("SOUTH_ASIA", "ASIA", [61, 20, 61, 30, 70, 36, 78, 35, 88, 28.5, 97, 28.5, 101, 22, 105, 21.5, 112, 17, 119, 20.5, 130, 20.5, 130, -12, 90, -12]),
    ("EUROPE", "ASIA", [25, 43.5, 48.5, 43.5, 49, 38, 54, 37, 61, 37, 61, 25, 57, 26.5, 50, 29.5, 44, 33, 38, 37, 36, 36, 25, 35]),
    ("AFRICA", "ASIA", [33, 36.5, 38, 37, 44, 33, 50, 29.5, 57, 26.5, 62, 23, 56, 14, 43, 10, 33, 27]),
    ("WESTERN_NORTH_AMERICA", "NORTH_AMERICA",
        [-170, 73, -141, 72, -136, 67, -128, 60, -120, 54, -114, 49, -110, 43, -106, 39, -108, 32, -107, 26, -104, 21, -106, 18, -125, 18, -170, 45]),
    ("SOUTH_AMERICA", "NORTH_AMERICA", [-102, 18.5, -96, 19.5, -92, 22, -86, 24.3, -79, 24.3, -60, 20, -60, 5, -102, 5]),
    ("EAST_AFRICA", "AFRICA", [29, 1.5, 36, 1.5, 37, -9, 36, -17, 33.5, -17, 33.5, -10, 29, -9]),
]
# The realm of the rest. No fish of ours lives on the ice.
RESTS = {"EUROPE": "EUROPE", "NORTH_AMERICA": "EASTERN_NORTH_AMERICA", "SOUTH_AMERICA": "SOUTH_AMERICA", "AFRICA": "AFRICA", "ASIA": "EAST_ASIA", "OCEANIA": "OCEANIA", "ANTARCTICA": None}

# Waters may reach over land, which is cut out of them.
OCEANS = {
    "EASTERN_ATLANTIC": [[-30, 72, 32, 72, 32, 60, 42, 47, 42, 41, 36, 40.8, 36, 31, 9, 30, 20, -34.5, 16, -58, -15, -58, -15, -5, -30, 10]],
    "WESTERN_ATLANTIC": [[-60, 66, -30, 66, -30, 10, -15, -5, -15, -58, -69, -58, -69, -40, -60, -10, -62, 9, -79.5, 9, -84, 11, -98, 17, -98, 31, -70, 48]],
    "INDO_PACIFIC": [[20, -34.5, 32.5, 30, 35, 30, 50, 31, 100, 23, 122, 41, 142, 54, 156, 51, 192, 50, 192, -58, 20, -58], [-168, 50, -160, 45, -135, 25, -125, 0, -125, -58, -168, -58]],
    "EASTERN_PACIFIC": [[-168, 52, -165, 62, -150, 62, -120, 52, -110, 32, -95, 17, -84, 10.5, -79.5, 8.8, -70, 5, -70, -58, -125, -58, -125, 0, -135, 25, -160, 45]],
}
# These are cut out of the oceans.
MARGINS = {
    "MEDITERRANEAN": [[-5.5, 36.8, -5.5, 35, 10, 30, 36, 30, 37, 37, 30, 41, 42, 41, 42, 47, 28, 47, 22, 41, 12, 46, 3, 44.5, -2, 38]],
    "RED_SEA": [[32, 30.5, 48, 31, 58, 27.5, 61, 25.5, 61, 20, 56, 12, 43, 10, 36, 17]],
    "NORTHWEST_PACIFIC": [[116, 41, 120, 24, 125, 26, 131, 30, 141, 32, 160, 40, 192, 48, 192, 65, 160, 63, 135, 60, 135, 45]],
    "SOUTHERN_AUSTRALIA": [[110, -28, 153, -28, 170, -32, 182, -32, 182, -49, 165, -52, 140, -46, 112, -40]],
    "ARCTIC": [[-168, 66, -168, 85, 192, 85, 192, 66, 60, 60, 33, 63, 31, 70, 15, 70.5, -10, 69, -24, 66.5, -38, 64, -43, 59, -62, 57, -78, 50.5, -97, 57, -97, 66]],
    "SOUTHERN_OCEAN": [[-168, -58, -70, -58.5, -55, -55, -20, -50, 80, -48, 140, -56, 192, -60, 192, -90, -168, -90]],
}


def realms():
    """The names of the enum, in its order."""
    code = (Path(__file__).parents[1] / "common/src/main/java/com/wolffsmod/waterwildlife/ecology/Realm.java").read_text(encoding="utf-8")
    return re.findall(r"^    ([A-Z_]+)(?:\(.*\))?[,;]$", code, re.M)


def cover(shapes):
    """How much of each pixel the shapes cover."""
    image = Image.new("L", (WIDTH * FINE, HEIGHT * FINE))
    draw = ImageDraw.Draw(image)
    for shape in shapes:
        points = zip(shape[::2], shape[1::2])
        draw.polygon([((lon - WEST) / 360 * WIDTH * FINE, (NORTH - lat) / (NORTH - SOUTH) * HEIGHT * FINE) for lon, lat in points], fill=1)
    return np.asarray(image).reshape(HEIGHT, FINE, WIDTH, FINE).mean((1, 3))


def layers():
    """The plain map, then one picture for each realm in the order of the enum Realm."""
    share = np.array([cover(shapes) for shapes in LANDS.values()])
    land = share.sum(0) > 0.45
    outline = np.array(list(LANDS))[share.argmax(0)]
    owner = np.vectorize(RESTS.get, otypes=[object])(outline)
    for realm, continent, shape in PARTS:
        owner[(outline == continent) & (cover([shape]) > 0.5)] = realm
    plain = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    plain[...] = (*SEA, 255)
    plain[land] = (*LAND, 255)
    yield framed(plain)

    margins = np.array([cover(shapes) for shapes in MARGINS.values()])
    oceans = np.array([cover(shapes) for shapes in OCEANS.values()]) * (1 - margins.sum(0).clip(0, 1))
    waters = np.concatenate((margins, oceans))
    water = np.array([*MARGINS, *OCEANS], object)[waters.argmax(0)]
    water[waters.max(0) == 0] = None
    for realm in realms():
        if realm in water:
            yield coloured(~land & (water == realm), COLOURED_SEA)
        else:
            yield coloured(land & (owner == realm), COLOURED_LAND)


def coloured(where, colour):
    picture = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    picture[where] = (*colour, 255)
    picture[[0, -1]] = picture[:, [0, -1]] = 0
    return picture


def framed(picture):
    picture[[0, -1]] = picture[:, [0, -1]] = (*FRAME, 255)
    return picture


def sheet():
    """Two beside each other. RangeMap in the mod knows this order."""
    canvas = np.zeros((512, 256, 4), np.uint8)
    for number, layer in enumerate(layers()):
        x, y = number % 2 * WIDTH, number // 2 * HEIGHT
        canvas[y : y + HEIGHT, x : x + WIDTH] = layer
    return Image.fromarray(canvas, "RGBA")
