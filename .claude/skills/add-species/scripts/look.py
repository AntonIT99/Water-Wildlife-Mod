"""Photographs a species in a tank: side, front, from behind and above, young in colours of their own, sizes, shoal, on land. Then its pages in the field guide."""
import argparse
import json
import shutil
from statistics import median
from pathlib import Path

from bridge import MODULES, ROOT, Bridge, facts

STILL = 'NoAI:1b,NoGravity:1b,Invulnerable:1b,PersistenceRequired:1b'
EYES = 1.62
PARTS = ('single', 'young', 'hitboxes', 'sizes', 'shoal', 'land', 'guide')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int, choices=MODULES)
    parser.add_argument('species', type=lambda names: names.split(','), help='for example saddled_seabream; several with commas are taken in the same world')
    parser.add_argument('folder', type=Path, help='where the pictures go; outside the repository')
    parser.add_argument('--only', type=lambda names: set(names.split(',')), help=f'just these, to look again at what was corrected: {",".join(PARTS)}')
    options = parser.parse_args()
    wanted = options.only or set(PARTS)
    if wanted - set(PARTS):
        parser.error(f'--only knows {",".join(PARTS)}')
    options.folder.mkdir(parents=True, exist_ok=True)
    # A wrong name is told before the first picture is taken.
    every = {species: facts(species) for species in options.species}
    bridge = Bridge(options.port)
    bridge.world(preset='flat')
    # Wide and deep enough for the row of sizes. The usual tank is enough for all but giants.
    longest = max(of[3] for of in every.values()) / 100
    wide, back, top = 14, 14, -53
    if longest > 5:
        wide, back, top = int(1.6 * longest + 8), int(2.3 * longest + 8), int(-52 + 0.4 * longest)
        bridge.command('gamerule commandModificationBlockLimit 2000000', f'forceload add {-wide - 1} {-back - 1} {wide + 1} {back + 1}')
        bridge.wait(100)
    bridge.command('gamerule doMobSpawning false', 'gamerule doMobLoot false', 'effect give @s minecraft:night_vision infinite 0 true',
                   f'fill {-wide - 1} -61 {-back - 1} {wide + 1} {top} {back + 1} minecraft:stone', f'fill {-wide} -60 {-back} {wide} {top} {back} minecraft:water',
                   f'fill {-wide} -61 {-back} {wide} -61 {back} minecraft:sand', 'fill -8 -60 8 8 -60 10 minecraft:seagrass replace minecraft:water')
    bridge.wait(60)
    for species, of in every.items():
        look(bridge, species, of, options.folder, wanted, top, back)


def look(bridge, species, of, folder, wanted, top=-53, back=14):
    latin, model, smallest, largest, shoal, mouth, hanging, young = of
    kind = 'waterwildlife:' + species

    def photo(name, x, y, z, yaw, pitch):
        """Puts the camera, not the feet, at the place."""
        # The answers to commands, or a menu that a key at the computer opened, would lie over the picture.
        bridge.call('action', name='waterwildlife.close_screen')
        bridge.command(f'tp @s {x} {y - EYES} {z} {yaw} {pitch}')
        bridge.wait(12)
        save(name)

    def save(name):
        file = f'{bridge.name}_{species}_{name}.png'
        bridge.shot(file)
        taken = max(bridge.run.rglob(file), key=lambda path: path.stat().st_mtime)
        print(shutil.copy(taken, folder / file), flush=True)

    def still(x, z, length, of=kind, y=-57):
        answer = bridge.command(f'summon {of} {x:.4f} {y} {z:.4f} {{{STILL},Length:{length}d,Rotation:[90f,0f]}}')
        if not (isinstance(answer, dict) and answer.get('ok')):
            raise SystemExit(f'could not summon {of}: {answer}')

    def clear():
        # Far above, where nobody sees their smoke, which would take some seconds to vanish.
        bridge.command('execute as @e[type=!player] at @s run tp @s ~ 310 ~')
        bridge.wait(5)
        bridge.command('kill @e[type=!player]')
        bridge.wait(5)

    bridge.command('gamerule sendCommandFeedback false', 'gamemode spectator', f'fill -3 {top + 1} -3 3 {top + 1} 3 minecraft:air')
    clear()

    size = model / 100
    # A fish with long fins below the belly floats high above its feet.
    middle = -57 + size * max(0.2, mouth)
    # Back from a high fish, and never so close to a tiny one that the game cuts its near side away.
    away = max(size * max(1.0, mouth / 0.35), 0.14)
    if 'single' in wanted:
        still(0.5, 0.5, model)
        bridge.wait(20)
        photo('side', 0.5, middle, 0.5 - 0.8 * away, 0, 0)
        photo('front', 0.5 - 0.6 * away, middle + 0.2 * away, 0.5 - 0.6 * away, -45, 13)
        photo('above', 0.5 + 0.55 * away, middle + 0.6 * away, 0.5 - 0.6 * away, 42, 36)
        if hanging:
            tall = size * (hanging + 0.6)
            photo('whole', 0.5, -57 + size * 0.6 - tall / 2, 0.5 - max(tall, 1.5 * size), 0, 0)
        clear()

    if 'young' in wanted and young:
        # Just before and just after the change, then the smallest close by.
        small, until = young
        for x, length in ((0.5 + 0.7 * until / 100, 0.95 * until), (0.5 - 0.7 * until / 100, 1.05 * until)):
            still(x, 0.5, length)
        bridge.wait(20)
        photo('young_change', 0.5, -57 + until / 100 * max(0.2, mouth), 0.5 - 1.6 * until / 100, 0, 0)
        clear()
        still(0.5, 0.5, 0.95 * until)
        bridge.wait(20)
        near = max(until / 100, 0.14)
        photo('young_side', 0.5, -57 + until / 100 * max(0.2, mouth), 0.5 - 0.8 * near, 0, 0)
        photo('young_front', 0.5 - 0.6 * near, -57 + until / 100 * max(0.2, mouth) + 0.2 * near, 0.5 - 0.6 * near, -45, 13)
        clear()
        # As they live: a young one or two in a group of the usual size.
        for number, length in enumerate((model, small, 0.9 * model, until * 0.95, 1.1 * model)):
            still(0.5 + (number - 2) * 0.24, 2.0 + number % 2 * 0.2, length, y=-57 + number % 3 * 0.1)
        bridge.wait(20)
        photo('young_among', 0.5, -56.85, 1.1, 0, 0)
        clear()

    if 'hitboxes' in wanted:
        # Three headings under visible hitboxes: along each axis and between them.
        bridge.call('action', name='waterwildlife.hitboxes', shown='true')
        for number, turn in enumerate((90, 135, 180)):
            x = 0.5 + (1 - number) * 1.1 * size
            bridge.command(f'summon {kind} {x:.4f} -57 2.5 {{{STILL},Length:{model}d,Rotation:[{turn}f,0f]}}')
        bridge.wait(20)
        photo('hitboxes', 0.5, middle + 0.9 * size, 2.5 - 1.6 * size, 0, 28)
        bridge.call('action', name='waterwildlife.hitboxes', shown='false')
        clear()

    if 'sizes' in wanted:
        # Beside a perch of 25 cm and vanilla's cod, which is far larger than it looks.
        row = [(smallest, kind), (model, kind), (largest, kind), (25.0, 'waterwildlife:european_perch')]
        width = sum(length for length, _ in row) / 100 * 1.25 + 1.3
        x = 0.5 + width / 2
        for length, of in row:
            x -= length / 100 * 0.625
            still(x, 1.5 + width * 0.5, length, of)
            x -= length / 100 * 0.625
        bridge.command(f'summon minecraft:cod {x - 0.85:.4f} -57 {1.5 + width * 0.5:.4f} {{{STILL},Rotation:[90f,0f]}}')
        bridge.wait(20)
        photo('sizes', 0.5, -56.95, 1.5, 0, 0)
        clear()

    if 'shoal' in wanted:
        for number in range(min(shoal, 20)):
            bridge.command(f'summon {kind} {number % 5 * 0.4 - 0.3} {-57.6 + number % 4 * 0.25} {2 + number // 5 * 0.45} {{Length:{model * (0.9 + number * 0.01)}d}}')
        bridge.pass_time(300)
        bridge.command('gamerule sendCommandFeedback false')
        fish = bridge.state()['fish']
        centre = [median(one['position'][axis] for one in fish) for axis in range(3)]
        # For a fish of two metres that distance would lie beyond the wall.
        photo('shoal' if shoal > 1 else 'swimming', centre[0], centre[1] + 0.2, max(centre[2] - (6 + hanging) * size, 0.5 - back), 0, 5)
        clear()

    if 'land' in wanted:
        bridge.command(f'fill -3 {top + 1} -3 3 {top + 1} 3 minecraft:smooth_sandstone')
        still(0.5, 0.5, largest, y=top + 2)
        bridge.wait(20)
        photo('land', 0.5, top + 2 + 0.9 * largest / 100, 0.5 - 0.7 * largest / 100, 0, 50)
        clear()

    if 'guide' in wanted:
        # Only creative mode has the search. English is enough: the texts of the other languages are checked without the game.
        bridge.command('gamemode creative')
        bridge.wait(10)
        texts = json.loads((ROOT / 'common/src/main/resources/assets/waterwildlife/lang/en_us.json').read_text(encoding='utf-8'))
        items = {texts[f'item.waterwildlife.{species}{of}'] for of in ('', '_spawn_egg')}
        for text in (texts[f'entity.waterwildlife.{species}'], latin):
            found = bridge.call('action', name='waterwildlife.creative_search', text=text)
            print(bridge.name, text, 'found' if items & set(found.get('result', {}).get('found', [])) else f'NOT FOUND: {found}', flush=True)
        # Caught, because then the pages hold the most text.
        bridge.call('action', name='waterwildlife.guide', species=species, length=largest)
        bridge.wait(10)
        save('guide')
        # Left open, it would hide whatever is photographed next.
        bridge.call('action', name='waterwildlife.close_screen')


if __name__ == '__main__':
    main()
