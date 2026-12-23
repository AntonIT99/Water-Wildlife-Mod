"""Photographs a species in a tank: side, front, from behind and above, sizes, shoal, on land. Then its pages in the field guide."""
import argparse
import json
import shutil
from statistics import median
from pathlib import Path

from bridge import MODULES, ROOT, Bridge, facts

STILL = 'NoAI:1b,NoGravity:1b,Invulnerable:1b,PersistenceRequired:1b'
EYES = 1.62


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int, choices=MODULES)
    parser.add_argument('species', help='for example saddled_seabream')
    parser.add_argument('folder', type=Path, help='where the pictures go; outside the repository')
    options = parser.parse_args()
    latin, model, smallest, largest, shoal, mouth = facts(options.species)
    options.folder.mkdir(parents=True, exist_ok=True)
    bridge = Bridge(options.port)
    kind = 'waterwildlife:' + options.species

    def photo(name, x, y, z, yaw, pitch):
        """Puts the camera, not the feet, at the place."""
        bridge.command(f'tp @s {x} {y - EYES} {z} {yaw} {pitch}')
        bridge.wait(12)
        save(name)

    def guide(name, length):
        bridge.call('action', name='waterwildlife.guide', species=options.species, length=length)
        bridge.wait(10)
        save(name)

    def save(name):
        file = f'{bridge.name}_{options.species}_{name}.png'
        bridge.shot(file)
        taken = max(bridge.run.rglob(file), key=lambda path: path.stat().st_mtime)
        print(shutil.copy(taken, options.folder / file), flush=True)

    def still(x, z, length, of=kind, y=-57):
        answer = bridge.command(f'summon {of} {x:.4f} {y} {z:.4f} {{{STILL},Length:{length}d,Rotation:[90f,0f]}}')
        if not (isinstance(answer, dict) and answer.get('ok')):
            raise SystemExit(f'could not summon {of}: {answer}')

    def clear():
        bridge.command('kill @e[type=!player]')
        # Until the smoke of the removed ones is gone too.
        bridge.wait(70)

    bridge.world(preset='flat')
    bridge.command('gamerule doMobSpawning false', 'gamerule doMobLoot false', 'gamerule sendCommandFeedback false', 'gamemode spectator', 'effect give @s minecraft:night_vision infinite 0 true',
                   'fill -15 -61 -15 15 -53 15 minecraft:stone', 'fill -14 -60 -14 14 -53 14 minecraft:water', 'fill -14 -61 -14 14 -61 14 minecraft:sand',
                   'fill -8 -60 8 8 -60 10 minecraft:seagrass replace minecraft:water')
    clear()
    bridge.wait(200)

    size = model / 100
    # A fish with long fins below the belly floats high above its feet.
    middle = -57 + size * max(0.2, mouth)
    # Back from a high fish, and never so close to a tiny one that the game cuts its near side away.
    away = max(size * max(1.0, mouth / 0.35), 0.14)
    still(0.5, 0.5, model)
    bridge.wait(20)
    photo('side', 0.5, middle, 0.5 - 0.8 * away, 0, 0)
    photo('front', 0.5 - 0.6 * away, middle + 0.2 * away, 0.5 - 0.6 * away, -45, 13)
    photo('above', 0.5 + 0.55 * away, middle + 0.6 * away, 0.5 - 0.6 * away, 42, 36)
    clear()

    # Three headings under visible hitboxes: along each axis and between them.
    bridge.call('action', name='waterwildlife.hitboxes', shown='true')
    for number, turn in enumerate((90, 135, 180)):
        x = 0.5 + (1 - number) * 1.1 * size
        bridge.command(f'summon {kind} {x:.4f} -57 2.5 {{{STILL},Length:{model}d,Rotation:[{turn}f,0f]}}')
    bridge.wait(20)
    photo('hitboxes', 0.5, middle + 0.9 * size, 2.5 - 1.6 * size, 0, 28)
    bridge.call('action', name='waterwildlife.hitboxes', shown='false')
    clear()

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

    for number in range(min(shoal, 20)):
        bridge.command(f'summon {kind} {number % 5 * 0.4 - 0.3} {-57.6 + number % 4 * 0.25} {2 + number // 5 * 0.45} {{Length:{model * (0.9 + number * 0.01)}d}}')
    bridge.wait(300)
    fish = bridge.state()['fish']
    centre = [median(one['position'][axis] for one in fish) for axis in range(3)]
    photo('shoal' if shoal > 1 else 'swimming', centre[0], centre[1] + 0.2, centre[2] - 6 * size, 0, 5)
    clear()

    bridge.command('fill -3 -52 -3 3 -52 3 minecraft:smooth_sandstone')
    still(0.5, 0.5, largest, y=-51)
    bridge.wait(20)
    photo('land', 0.5, -51 + 0.9 * largest / 100, 0.5 - 0.7 * largest / 100, 0, 50)
    clear()

    # Only creative mode has the search.
    bridge.command('gamemode creative')
    bridge.wait(10)
    try:
        for language in ('en_us', 'de_de', 'fr_fr'):
            texts = json.loads((ROOT / f'common/src/main/resources/assets/waterwildlife/lang/{language}.json').read_text(encoding='utf-8'))
            # A German egg joins the words of the name with hyphens, so that the name with its space finds only the fish.
            items = {texts[f'item.waterwildlife.{options.species}{of}'] for of in ('', '_spawn_egg')}
            bridge.call('action', name='waterwildlife.language', code=language)
            bridge.wait(160)
            for text in (texts[f'entity.waterwildlife.{options.species}'], latin):
                found = bridge.call('action', name='waterwildlife.creative_search', text=text)
                print(bridge.name, language, text, 'found' if items & set(found.get('result', {}).get('found', [])) else f'NOT FOUND: {found}', flush=True)
            # Caught, because then the pages hold the most text.
            guide(f'guide_{language}', largest)
        guide('guide_unseen', 0)
    finally:
        bridge.call('action', name='waterwildlife.language', code='en_us')
        # A world opened while the texts still load makes the client wait for ever.
        bridge.wait(160)


if __name__ == '__main__':
    main()
