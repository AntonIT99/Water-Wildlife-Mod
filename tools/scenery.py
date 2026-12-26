"""Builds an underwater scene for each region and photographs it: the backgrounds of the field guide's viewer.

    ./gradlew installShaderPacks
    python tools/scenery.py <folder for the photos> --prepare --textures "<folder>/LBPR Reload! v.6.3 for mc1.21.3.zip"
    ./gradlew :neoforge-1.21.1:runClientBridge -PbridgePort=<port of this checkout> -PwithShaders
    python tools/scenery.py <folder for the photos> [--only arctic,cave]
    python tools/scenery.py <folder with the photos> --pack

--prepare sets up shader and textures for the driven client, before it starts. Then the photos are taken, as large as the
largest screen, which the game fills meanwhile. --pack makes the small pictures for the mod of them, and the large ones in tools/photos
for the browser version of the field guide. The shader is Photon, whose licence allows to publish pictures
taken with it. The textures are LBPR Reload by 1LotS (CC BY-NC-SA 4.0), named in README.md. Others, such as Faithful, have stricter terms.
"""
import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PICTURES = ROOT / 'common/src/main/resources/assets/waterwildlife/textures/gui/scenery'
SIZE = 640, 360
PHOTOS = ROOT / 'tools/photos'
PHOTO_SIZE = 3840, 2160
BLUR = 2.0

SHADER = 'photon_v1.4.zip'
# Clearer water than usual, or a blurred picture would be all blue.
SHADER_OPTIONS = {'WATER_ABSORPTION_R_UNDERWATER': '0.07', 'WATER_ABSORPTION_G_UNDERWATER': '0.04', 'WATER_ABSORPTION_B_UNDERWATER': '0.03', 'WATER_SCATTERING_UNDERWATER': '0.02',
                  'VIGNETTE_INTENSITY': '0.00', 'AUTO_EXPOSURE': 'AUTO_EXPOSURE_HISTOGRAM', 'AUTO_EXPOSURE_MAX': '2.0'}
# How bright a picture is on average, and what colour its water has besides the blue of the shader.
BRIGHTNESS = {'deep_sea': 42, 'cave': 70}
TINTS = {'europe': (150, 175, 120), 'siberia': (165, 190, 200), 'east_asia': (150, 180, 110), 'south_asia': (175, 165, 95), 'southeast_asia': (190, 130, 70), 'eastern_north_america': (170, 155, 85), 'western_north_america': (170, 205, 200),
         'central_america': (150, 205, 205), 'south_america': (185, 145, 75), 'africa': (190, 175, 115), 'east_africa': (150, 195, 215), 'oceania': (195, 175, 125), 'eastern_atlantic': (125, 175, 165), 'eastern_pacific': (140, 180, 130),
         'northwest_pacific': (120, 165, 175), 'southern_australia': (145, 190, 185), 'southern_south_america': (115, 165, 145), 'cave': (190, 175, 150)}

FLOOR = -52
BOTTOM = -60
SIDE, FAR, NEAR = 50, 84, -10
EYES = 1.62
CORALS = 'tube', 'brain', 'bubble', 'fire', 'horn'


class Scene:
    """Collects the commands that build one scene in front of a diver at 0, 0 who looks towards positive z."""

    def __init__(self, name, biome, ground, hills=2.0, depth=15, time='noon', wall=None):
        self.name, self.biome, self.depth, self.time, self.hills = name, biome, depth, time, hills
        self.random = random.Random(name)
        self.surface = FLOOR + depth
        self.phases = [self.random.uniform(0, 6.3) for _ in range(6)]
        self.commands = []
        box = f'{-SIDE - 1} {BOTTOM - 1} {NEAR - 1} {SIDE + 1} {{}} {FAR + 1}'
        self.add(f'fill {box.format(self.surface + 14)} air', f'fill {box.format(self.surface)} {wall or ground[0]}',
                 f'fill {-SIDE} {BOTTOM} {NEAR} {SIDE} {self.surface} {FAR} water', f'fillbiome {box.format(self.surface + 14)} {biome}')
        self.heights = {}
        for x in range(-SIDE, SIDE + 1):
            for z in range(NEAR, FAR + 1):
                self.heights[x, z] = self.height(x, z)
                self.add(f'fill {x} {BOTTOM} {z} {x} {self.heights[x, z]} {z} {self.patch(ground, x, z)}')

    def add(self, *commands):
        self.commands += commands

    def wave(self, x, z, length, phase):
        return math.sin(x / length + self.phases[phase]) * math.cos(z / length * 0.9 + self.phases[phase + 1])

    def height(self, x, z):
        # Rises to both sides, so that the middle stays free for the animal.
        side = max(0.0, abs(x) - 7 - 0.22 * max(z, 0)) * 0.14 * self.hills
        return round(FLOOR + self.hills * (0.7 * self.wave(x, z, 9.0, 0) + 0.4 * self.wave(x, z, 4.0, 2)) + min(side, 0.5 * self.depth))

    def patch(self, blocks, x, z):
        if len(blocks) == 1:
            return blocks[0]
        at = 0.5 + 0.35 * self.wave(x, z, 6.0, 4) + self.random.uniform(-0.25, 0.25)
        return blocks[min(len(blocks) - 1, max(0, int(at * len(blocks))))]

    def places(self, count, near=6, far=60, middle=False):
        """Beside the view of the middle, or anywhere."""
        for _ in range(count):
            z = near + (far - near) * self.random.random() ** 1.3
            half = min(SIDE - 4, 8 + 0.85 * z)
            free = 0 if middle else 3.5 + 0.2 * z
            yield int(self.random.choice((-1, 1)) * self.random.uniform(free, max(free + 1, half))), int(z)

    def top(self, x, z):
        return self.heights[max(-SIDE, min(SIDE, x)), max(NEAR, min(FAR, z))]

    def rocks(self, count, blocks, size=(1.5, 4.0), tall=1.0, far=60):
        for x, z in self.places(count, near=8, far=far):
            self.rock(x, self.top(x, z), z, self.random.uniform(*size), blocks, tall)

    def rock(self, x, y, z, radius, blocks, tall=1.0):
        reach = math.ceil(radius)
        for a in range(-reach, reach + 1):
            for b in range(-reach, reach + 1):
                rest = 1 - (a * a + b * b) / (radius * radius) + self.random.uniform(-0.18, 0.1)
                if rest > 0:
                    high = round(y + radius * tall * math.sqrt(rest))
                    if (x + a, z + b) in self.heights and high >= y:
                        self.add(f'fill {x + a} {y - 2} {z + b} {x + a} {high} {z + b} {self.random.choice(blocks)}')
                        self.heights[x + a, z + b] = max(high, self.heights[x + a, z + b])

    def grass(self, count, tall=0.3, far=50):
        for x, z in self.places(count, near=3, far=far, middle=True):
            y = self.top(x, z) + 1
            if self.random.random() < tall:
                self.add(f'setblock {x} {y} {z} tall_seagrass[half=lower]', f'setblock {x} {y + 1} {z} tall_seagrass[half=upper]')
            else:
                self.add(f'setblock {x} {y} {z} seagrass')

    def kelp(self, count, low, high, near=7, far=55):
        for x, z in self.places(count, near=near, far=far):
            y = self.top(x, z) + 1
            end = min(self.surface - 1, y + self.random.randint(low, high))
            if end > y:
                self.add(f'fill {x} {y} {z} {x} {end - 1} {z} kelp_plant', f'setblock {x} {end} {z} kelp[age=25]')

    def trunks(self, count, log, thick=1, roots=None, near=11, far=55):
        for x, z in self.places(count, near=near, far=far):
            self.add(f'fill {x} {self.top(x, z) - 1} {z} {x + thick} {self.surface + 12} {z + thick} {log}')
            for _ in range(7 if roots else 0):
                a, b = x + self.random.randint(-2, thick + 2), z + self.random.randint(-2, thick + 2)
                self.add(f'fill {a} {self.top(a, b)} {b} {a} {self.top(a, b) + self.random.randint(1, 5)} {b} {roots} keep',
                         f'fill {a} {self.top(a, b)} {b} {a} {self.top(a, b) + self.random.randint(1, 5)} {b} {roots} replace water')

    def fallen(self, count, log):
        for x, z in self.places(count, near=9, far=35):
            length = self.random.randint(5, 10)
            # Away from the middle, or it would lie across the view.
            across = self.random.random() < 0.6
            a, b = (x + length * (1 if x > 0 else -1), z) if across else (x, z + length)
            # Half buried rather than hanging over a hollow.
            y = 1 + min(self.top(i, j) for i in range(min(x, a), max(x, a) + 1) for j in range(z, b + 1))
            self.add(f'fill {x} {y} {z} {a} {y} {b} {log}[axis={"x" if across else "z"}]')

    def corals(self, count, size=(1.5, 3.5), kinds=CORALS, far=55):
        for x, z in self.places(count, near=8, far=far):
            kind = self.random.choice(kinds)
            self.rock(x, self.top(x, z), z, self.random.uniform(*size), [f'{kind}_coral_block'], self.random.uniform(0.8, 1.7))
        for x, z in self.places(count * 9, near=5, far=far):
            kind = self.random.choice(kinds)
            self.add(f'setblock {x} {self.top(x, z) + 1} {z} {self.random.choice((kind + "_coral", kind + "_coral_fan"))}')

    def scatter(self, count, block, near=6, far=45, middle=False):
        for x, z in self.places(count, near=near, far=far, middle=middle):
            self.add(f'setblock {x} {self.top(x, z) + 1} {z} {block}')

    def lilies(self, count):
        for x, z in self.places(count, near=4, far=40, middle=True):
            self.add(f'setblock {x} {self.surface + 1} {z} lily_pad')

    def ice(self, holes, bergs, blocks=('packed_ice', 'ice', 'blue_ice')):
        """A cover with holes in it, and what hangs below."""
        self.add(f'fill {-SIDE} {self.surface} {NEAR} {SIDE} {self.surface} {FAR} ice')
        for x, z in self.places(holes, near=4, far=60, middle=True):
            self.add(f'fill {x - self.random.randint(1, 5)} {self.surface} {z - 2} {x + self.random.randint(1, 5)} {self.surface} {z + self.random.randint(1, 4)} water')
        for x, z in self.places(bergs, near=12, far=60):
            for _ in range(5):
                a, b, wide = x + self.random.randint(-3, 3), z + self.random.randint(-3, 3), self.random.randint(1, 3)
                self.add(f'fill {a} {self.surface - self.random.randint(2, 7)} {b} {a + wide} {self.surface + 2} {b + wide} {self.random.choice(blocks)}')

    def lights(self, count, level, near=6, far=45):
        for x, z in self.places(count, near=near, far=far):
            self.add(f'setblock {x} {self.top(x, z) + 3} {z} light[level={level},waterlogged=true]')


def river(name, biome, ground, stones, log, **more):
    scene = Scene(name, biome, ground, **more)
    scene.rocks(22, stones)
    scene.fallen(4, log)
    return scene


def europe():
    scene = river('europe', 'river', ['gravel', 'dirt', 'sand', 'gravel'], ['mossy_cobblestone', 'cobblestone', 'stone'], 'oak_log')
    scene.grass(420, 0.45)
    scene.lilies(60)
    return scene


def siberia():
    scene = river('siberia', 'frozen_river', ['gravel', 'cobblestone', 'gravel', 'coarse_dirt'], ['stone', 'cobblestone', 'andesite', 'tuff'], 'spruce_log')
    scene.ice(70, 0)
    scene.grass(90, 0.1)
    return scene


def east_asia():
    scene = river('east_asia', 'jungle', ['clay', 'mud', 'gravel', 'moss_block'], ['mossy_cobblestone', 'moss_block', 'mossy_stone_bricks', 'stone'], 'cherry_log', depth=13)
    scene.grass(300, 0.5)
    scene.lilies(110)
    for x, z in scene.places(26, near=8, far=35):
        y, high = scene.top(x, z) + 1, scene.random.randint(2, 6)
        scene.add(f'fill {x} {y} {z} {x} {y + high - 1} {z} big_dripleaf_stem[waterlogged=true]', f'setblock {x} {y + high} {z} big_dripleaf[waterlogged=true]')
    return scene


def south_asia():
    scene = Scene('south_asia', 'mangrove_swamp', ['mud', 'mud', 'muddy_mangrove_roots', 'clay'], depth=13)
    scene.trunks(26, 'mangrove_log', 0, 'mangrove_roots[waterlogged=true]', near=9)
    scene.fallen(4, 'mangrove_log')
    scene.grass(260, 0.3)
    return scene


def southeast_asia():
    """Peat water as brown as tea, under bamboo and tall trees."""
    scene = Scene('southeast_asia', 'bamboo_jungle', ['podzol', 'mud', 'rooted_dirt', 'packed_mud'], depth=13)
    scene.trunks(16, 'jungle_log', 1, 'jungle_wood', near=13)
    scene.fallen(5, 'jungle_log')
    for x, z in scene.places(60, near=11, far=45):
        scene.add(f'fill {x} {scene.top(x, z)} {z} {x} {scene.top(x, z) + scene.random.randint(3, 16)} {z} bamboo_block')
    scene.grass(280, 0.6)
    scene.lilies(90)
    return scene


def eastern_north_america():
    scene = Scene('eastern_north_america', 'swamp', ['dirt', 'mud', 'clay', 'coarse_dirt'], depth=13)
    scene.trunks(16, 'dark_oak_log', 1, 'dark_oak_wood', near=12)
    scene.fallen(6, 'dark_oak_log')
    scene.grass(380, 0.5)
    scene.lilies(120)
    return scene


def western_north_america():
    scene = river('western_north_america', 'river', ['gravel', 'stone', 'andesite', 'gravel'], ['stone', 'andesite', 'granite', 'cobblestone'], 'spruce_log', hills=3.0)
    scene.rocks(10, ['stone', 'andesite'], (3.0, 5.5), 1.2)
    scene.grass(70, 0.2)
    return scene


def central_america():
    """A spring in limestone, as clear as in Yucatan."""
    scene = Scene('central_america', 'jungle', ['calcite', 'sand', 'diorite', 'calcite'], hills=3.0, depth=16)
    scene.rocks(34, ['calcite', 'diorite', 'calcite', 'stone', 'mossy_cobblestone'], (2.0, 5.5), 1.4)
    scene.fallen(4, 'jungle_log')
    for x, z in scene.places(70, near=8, far=45):
        # Roots of the trees on the rim, which hang down to the water.
        scene.add(f'fill {x} {scene.surface - scene.random.randint(2, 9)} {z} {x} {scene.surface} {z} mangrove_roots[waterlogged=true] replace water')
    scene.grass(170, 0.3)
    scene.lilies(60)
    return scene


def south_america():
    scene = Scene('south_america', 'jungle', ['podzol', 'coarse_dirt', 'mud', 'rooted_dirt'], depth=14)
    scene.trunks(20, 'jungle_log', 1, 'jungle_wood', near=11)
    scene.trunks(16, 'mangrove_log', 0, 'mangrove_roots[waterlogged=true]', near=10)
    scene.fallen(5, 'jungle_log')
    scene.grass(330, 0.5)
    return scene


def africa():
    scene = river('africa', 'savanna', ['sand', 'coarse_dirt', 'red_sand', 'sand'], ['granite', 'cut_sandstone', 'granite', 'brown_terracotta'], 'acacia_log')
    scene.grass(330, 0.5)
    scene.lilies(40)
    return scene


def east_africa():
    scene = Scene('east_africa', 'lukewarm_ocean', ['sand', 'sand', 'gravel'], hills=2.5)
    scene.rocks(46, ['stone', 'andesite', 'tuff', 'cobblestone'], (2.0, 5.5), 1.25)
    scene.grass(130, 0.2)
    return scene


def oceania():
    scene = river('oceania', 'lukewarm_ocean', ['red_sand', 'sand', 'red_sand', 'terracotta'], ['red_sandstone', 'orange_terracotta', 'granite', 'smooth_red_sandstone'], 'stripped_oak_log')
    scene.grass(260, 0.4)
    scene.lilies(30)
    return scene


def eastern_atlantic():
    scene = Scene('eastern_atlantic', 'cold_ocean', ['gravel', 'sand', 'stone', 'gravel'])
    scene.rocks(24, ['stone', 'cobblestone', 'mossy_cobblestone'], (2.0, 4.5))
    scene.kelp(90, 4, 11)
    scene.grass(150, 0.2)
    return scene


def mediterranean():
    scene = Scene('mediterranean', 'lukewarm_ocean', ['sand', 'sand', 'sand', 'gravel'])
    scene.rocks(26, ['calcite', 'diorite', 'stone', 'diorite'], (2.0, 5.0), 1.2)
    scene.grass(900, 0.6)
    return scene


def western_atlantic():
    scene = Scene('western_atlantic', 'warm_ocean', ['sand'], hills=1.5)
    scene.corals(22, (1.2, 3.0), ('horn', 'brain', 'fire', 'tube'))
    scene.scatter(26, 'wet_sponge')
    scene.scatter(120, 'horn_coral_fan')
    scene.grass(260, 0.2)
    return scene


def red_sea():
    scene = Scene('red_sea', 'warm_ocean', ['sand', 'sandstone', 'sand'], hills=4.0)
    scene.rocks(14, ['sandstone', 'smooth_sandstone'], (2.5, 5.0), 1.5)
    scene.corals(44, (1.5, 3.5), ('fire', 'bubble', 'fire', 'horn', 'tube'))
    return scene


def indian_ocean():
    """The lagoon of an atoll: white sand and single heads of massive coral."""
    scene = Scene('indian_ocean', 'warm_ocean', ['sand'], hills=1.5, depth=13)
    scene.corals(20, (2.0, 5.0), ('brain', 'tube', 'brain', 'horn', 'bubble'))
    scene.rocks(8, ['dead_brain_coral_block', 'dead_horn_coral_block'], (1.5, 3.0))
    scene.grass(150, 0.1)
    return scene


def western_pacific():
    scene = Scene('western_pacific', 'warm_ocean', ['sand'], hills=2.5)
    scene.corals(62, (1.5, 4.5))
    scene.scatter(80, 'sea_pickle[pickles=3,waterlogged=true]')
    scene.grass(120, 0.2)
    return scene


def eastern_pacific():
    scene = Scene('eastern_pacific', 'ocean', ['sand', 'gravel', 'stone', 'sand'], depth=20)
    scene.rocks(20, ['stone', 'andesite', 'granite'], (2.0, 4.5))
    scene.kelp(330, 13, 19, near=9, far=60)
    scene.grass(120, 0.1)
    return scene


def northwest_pacific():
    scene = Scene('northwest_pacific', 'cold_ocean', ['gravel', 'tuff', 'smooth_basalt', 'gravel'], hills=3.0)
    scene.rocks(30, ['smooth_basalt', 'tuff', 'andesite', 'deepslate'], (2.0, 5.0), 1.3)
    scene.kelp(130, 4, 12)
    return scene


def southern_australia():
    scene = Scene('southern_australia', 'ocean', ['sand', 'sand', 'granite'], hills=2.5)
    scene.rocks(24, ['granite', 'polished_granite', 'stone'], (2.0, 5.0), 1.2)
    scene.scatter(70, 'wet_sponge')
    scene.scatter(60, 'fire_coral_fan')
    scene.kelp(60, 5, 13)
    scene.grass(480, 0.5)
    return scene


def southern_south_america():
    """The fjords of Patagonia and the cold coast of Chile."""
    scene = Scene('southern_south_america', 'cold_ocean', ['gravel', 'stone', 'deepslate', 'sand'], hills=3.5, depth=18)
    scene.rocks(28, ['deepslate', 'basalt', 'stone', 'mossy_cobblestone'], (2.0, 5.5), 1.3)
    scene.kelp(190, 8, 17, near=9)
    scene.scatter(50, 'tube_coral_fan')
    scene.scatter(24, 'sea_pickle[pickles=2,waterlogged=true]')
    scene.grass(90, 0.1)
    return scene


def arctic():
    scene = Scene('arctic', 'frozen_ocean', ['gravel', 'stone', 'gravel', 'clay'])
    scene.rocks(16, ['stone', 'cobblestone', 'andesite'], (1.5, 3.5))
    scene.ice(45, 14)
    scene.kelp(26, 2, 6)
    return scene


def southern_ocean():
    scene = Scene('southern_ocean', 'deep_frozen_ocean', ['stone', 'tuff', 'gravel', 'deepslate'], hills=3.0, depth=18)
    scene.rocks(20, ['tuff', 'deepslate', 'stone'], (2.0, 4.5))
    scene.ice(110, 20, ('blue_ice', 'packed_ice', 'blue_ice'))
    scene.scatter(26, 'wet_sponge')
    return scene


def deep_sea():
    scene = Scene('deep_sea', 'deep_ocean', ['smooth_basalt', 'deepslate', 'tuff', 'gravel'], hills=3.5, depth=30, time='midnight')
    scene.rocks(26, ['basalt', 'blackstone', 'smooth_basalt', 'deepslate'], (1.5, 4.0), 2.2)
    for x, z in list(scene.places(9, near=14, far=40)):
        scene.add(f'fill {x} {scene.top(x, z)} {z} {x + 1} {scene.top(x, z)} {z + 1} magma_block')
    scene.scatter(46, 'sea_pickle[pickles=2,waterlogged=true]')
    scene.lights(60, 9)
    return scene


def cave():
    scene = Scene('cave', 'dripstone_caves', ['stone', 'dripstone_block', 'gravel', 'deepslate'], hills=3.0, depth=16, time='midnight', wall='stone')
    scene.rocks(22, ['dripstone_block', 'stone', 'tuff'], (2.0, 4.5), 1.4)
    scene.add(f'fill {-SIDE} {scene.surface - 2} {NEAR} {SIDE} {scene.surface + 6} {FAR} stone')
    for x, z in scene.places(150, near=6, far=50, middle=True):
        length = scene.random.randint(1, 7)
        for i in range(length):
            part = 'tip' if i == length - 1 else 'frustum' if i == length - 2 else 'base' if i == 0 else 'middle'
            scene.add(f'setblock {x} {scene.surface - 3 - i} {z} pointed_dripstone[vertical_direction=down,thickness={part},waterlogged=true]')
    scene.lights(70, 11)
    scene.scatter(20, 'glow_lichen[down=true,waterlogged=true]')
    return scene


SCENES = {scene.__name__: scene for scene in (europe, siberia, east_asia, south_asia, southeast_asia, eastern_north_america, western_north_america, central_america, south_america, africa,
                                              east_africa, oceania, eastern_atlantic, mediterranean, western_atlantic, indian_ocean, red_sea, western_pacific, northwest_pacific,
                                              eastern_pacific, southern_australia, southern_south_america, arctic, southern_ocean, deep_sea, cave)}


def window_size(client):
    return client['window']['width'], client['window']['height']


def fill_screen(bridge, wanted=None):
    """The size of the largest screen, once the game covers it with no menu open. Somebody at the computer may have changed that since the last photo."""
    for _ in range(5):
        client = bridge.call('state', post=False)['client']
        if client['screen'] is None and window_size(client) == wanted:
            return wanted
        if window_size(client) != wanted:
            wanted = window_size({'window': bridge.call('action', name='waterwildlife.full_screen')['result']})
        bridge.call('action', name='waterwildlife.close_screen')
        bridge.wait(60)
    raise SystemExit(f'the game does not fill the screen: {client["window"]}')


def photograph(names, folder, wait):
    sys.path.insert(0, str(ROOT / '.claude/skills/add-species/scripts'))
    from bridge import PORT, Bridge
    bridge = Bridge(PORT)
    bridge.ready()
    bridge.world(preset='flat')
    size = fill_screen(bridge)
    world = max((bridge.run / 'saves').iterdir(), key=lambda path: path.stat().st_mtime)
    functions = world / 'datapacks/scenery/data/scenery/function'
    functions.mkdir(parents=True, exist_ok=True)
    (functions.parents[2] / 'pack.mcmeta').write_text('{"pack": {"pack_format": 48, "description": "Scenes for the field guide"}}')
    for name in names:
        (functions / f'{name}.mcfunction').write_text('\n'.join(SCENES[name]().commands + ['kill @e[type=item]']), encoding='utf-8')
    bridge.command('gamerule commandModificationBlockLimit 2000000', 'gamerule maxCommandChainLength 1000000', 'gamerule doMobSpawning false', 'gamerule doTileDrops false', 'gamerule randomTickSpeed 0', 'gamerule sendCommandFeedback false',
                   'gamemode spectator', 'effect give @s night_vision infinite 0 true', f'forceload add {-SIDE - 2} {NEAR - 2} {SIDE + 2} {FAR + 2}', 'reload')
    bridge.wait(100)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        bridge.command(f'tp @s 0 {FLOOR + 40} 0 0 0', f'function scenery:{name}', f'time set {"14000" if name in ("deep_sea", "cave") else "noon"}')
        # In the middle of the picture, a little above the ground, looking slightly down.
        bridge.command(f'tp @s 0.5 {FLOOR + 7.5 - EYES} 0.5 0 4')
        bridge.wait(wait)
        file = f'{name}.png'
        fill_screen(bridge, size)
        bridge.shot(file)
        shutil.copy(max(bridge.run.rglob(f'screenshots/{file}'), key=lambda path: path.stat().st_mtime), folder / file)
        print(name)


def prepare(textures):
    """Before the client starts, for it reads this only then."""
    game = ROOT / 'neoforge-1.21.1/run'
    for folder in ('bridge/shaderpacks', 'bridge/config'):
        (game / folder).mkdir(parents=True, exist_ok=True)
    if not (game / 'bridge/shaderpacks' / SHADER).exists():
        shutil.copy(game / 'shaderpacks' / SHADER, game / 'bridge/shaderpacks')
    (game / 'bridge/shaderpacks' / f'{SHADER}.txt').write_text('\n'.join(f'{name}={value}' for name, value in SHADER_OPTIONS.items()) + '\n')
    (game / 'bridge/config/iris.properties').write_text(f'enableShaders=true\nshaderPack={SHADER}\ndisableUpdateMessage=true\n')
    # Without the specks that drift in the water, which are large squares close by, and the hints for beginners.
    changes = {'particles': '2', 'tutorialStep': 'none'}
    if textures:
        (game / 'bridge/resourcepacks').mkdir(exist_ok=True)
        shutil.copy(textures, game / 'bridge/resourcepacks')
        chosen = json.dumps([f'file/{textures.name}'])
        changes |= {'resourcePacks': chosen, 'incompatibleResourcePacks': chosen}
    file = game / 'bridge/options.txt'
    lines = file.read_text(encoding='utf-8').splitlines() if file.exists() else []
    file.write_text('\n'.join([line for line in lines if line.split(':')[0] not in changes] + [f'{name}:{value}' for name, value in changes.items()]) + '\n', encoding='utf-8')


def developed(photo, name):
    """Lit and coloured like the others."""
    from PIL import Image, ImageEnhance, ImageOps, ImageStat
    # Quieter than the animal before it, but not dull.
    photo = Image.blend(photo, ImageOps.autocontrast(photo, cutoff=(0.5, 0.5), preserve_tone=True), 0.55)
    photo = ImageEnhance.Color(photo).enhance(0.8)
    mean = ImageStat.Stat(photo.convert('L')).mean[0] / 255
    gamma = max(0.4, min(1.6, math.log(BRIGHTNESS.get(name, 95) / 255) / math.log(mean)))
    photo = photo.point([round(255 * (value / 255) ** gamma) for value in range(256)] * 3)
    if name not in TINTS:
        return photo
    # As bright as before, and still half in its own colours.
    grey = ImageOps.colorize(photo.convert('L'), (0, 0, 0), (255, 255, 255), mid=TINTS[name], midpoint=165)
    return Image.blend(photo, grey, 0.5)


def pack(names, folder):
    """Small and out of focus, so that the animal stands out. Few colours, which nobody sees in a blurred picture, make the file a third as large."""
    from PIL import Image, ImageFilter, ImageOps
    PICTURES.mkdir(parents=True, exist_ok=True)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    for name in names:
        photo = Image.open(folder / f'{name}.png').convert('RGB')
        developed(ImageOps.fit(photo, PHOTO_SIZE, Image.LANCZOS), name).save(PHOTOS / f'{name}.webp', quality=82, method=4)
        photo = developed(ImageOps.fit(photo, SIZE, Image.LANCZOS), name)
        photo = photo.filter(ImageFilter.GaussianBlur(BLUR))
        # Only with a palette given beforehand are the colours in between mixed from dots. Without them the water would have edges.
        photo.quantize(palette=photo.quantize(256), dither=Image.Dither.FLOYDSTEINBERG).save(PICTURES / f'{name}.png', optimize=True)
        # The game would otherwise show large pixels.
        (PICTURES / f'{name}.png.mcmeta').write_text('{\n  "texture": {\n    "blur": true,\n    "clamp": true\n  }\n}\n', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='where the photos are or go; outside the repository')
    parser.add_argument('--only', type=lambda names: names.split(','), default=list(SCENES), help='just these')
    parser.add_argument('--prepare', action='store_true', help='set up the shader, before the client starts')
    parser.add_argument('--textures', type=Path, help='with --prepare: the zip file of a texture pack')
    parser.add_argument('--pack', action='store_true', help='make the pictures of the mod and of the browser version from the photos')
    parser.add_argument('--wait', type=int, default=120, help='ticks until the shader has settled')
    options = parser.parse_args()
    if options.prepare:
        prepare(options.textures)
    elif options.pack:
        pack(options.only, options.folder)
    else:
        photograph(options.only, options.folder, options.wait)


if __name__ == '__main__':
    main()
