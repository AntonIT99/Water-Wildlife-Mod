"""Visits waters and reports which species settle there, by day and in the last one also at night."""
import argparse
import re

from bridge import MODULES, Bridge

ORIGINS = ((0, 0), (6500, 1000), (12000, 6000), (-9000, 6000), (-9000, -9000), (9000, -9000), (0, 12000))


def find(bridge, biome):
    """The client may run in any language, so only the biome's name and the coordinates are read."""
    for x, z in ORIGINS:
        before = len(bridge.log())
        bridge.command(f'tp @s {x} 120 {z}')
        bridge.wait(5)
        bridge.command(f'locate biome {biome}')
        for _ in range(8):
            bridge.wait(15)
            answer = [line for line in bridge.log()[before:].splitlines() if 'CHAT' in line and biome in line]
            place = re.search(r'\[(-?\d+), [^,\]]+, (-?\d+)\]', answer[-1].split('CHAT', 1)[1]) if answer else None
            if place:
                return int(place[1]), int(place[2])
            if answer:
                break
    return None


def report(bridge, label, species):
    state = bridge.state()
    water = state.get('waters', {})
    counts = ', '.join(f"{name} {water.get('counts', {}).get(name, 0)} of {water.get('limits', {}).get(name, 0)}" for name in species)
    print(f"{bridge.name} | {label} | {counts}"
          f" | belongs {water.get('belongs')} | community {({key: round(share, 2) for key, share in water.get('community', {}).items()})}"
          f" | regions {water.get('realms')}"
          f" | nearby {({name.split(':')[1]: number for name, number in state['creatures'].items()})}"
          f" | area {water.get('area')} | land {water.get('landTemperature', 0):.2f}, sea {water.get('seaTemperature', 0):.2f}"
          f" | {water.get('spawnerMicros', 0):.0f} µs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int, choices=MODULES)
    parser.add_argument('species', type=lambda names: names.split(','), help='for example saddled_seabream; several with commas are checked in the same visit')
    parser.add_argument('--biomes', default='', help='comma-separated, visited first')
    parser.add_argument('--at', action='append', default=[], metavar='X,Z', help='a place to visit, may be repeated; write --at=-32,10976 for negative numbers')
    parser.add_argument('--region', help='gives the visited waters this realm, for example europe or indo_pacific')
    parser.add_argument('--seed', default='1')
    options = parser.parse_args()
    bridge = Bridge(options.port)
    # Creative from the start: a spectator who arrives somewhere new gets no spawns.
    bridge.world(preset='normal', seed=options.seed)
    bridge.command('gamerule sendCommandFeedback true')
    there = False
    targets = [biome if ':' in biome else 'minecraft:' + biome for biome in options.biomes.split(',') if biome]
    for target in targets + [tuple(int(number) for number in at.split(',')) for at in options.at]:
        place = find(bridge, target) if isinstance(target, str) else target
        if place is None:
            print(f'{bridge.name} | {target} | not found')
            continue
        there = True
        biome = target if isinstance(target, str) else 'place'
        bridge.command('effect give @s minecraft:slow_falling 60 0 true', f'tp @s {place[0]} 75 {place[1]}')
        if options.region:
            # What settled on arrival under the old one goes again.
            bridge.command(f'waterwildlife region set {options.region}')
        bridge.wait(200)
        report(bridge, f'{biome} at {place[0]} {place[1]}', options.species)
    if there:
        bridge.command('time set midnight')
        bridge.wait(300)
        report(bridge, 'midnight', options.species)
        nearest = bridge.state()['fish']
        for species in options.species:
            goals = [fish.get('goal') for fish in nearest if fish['species'].endswith(':' + species)]
            print(f'{bridge.name} | goals of the nearest {species} at midnight: {({goal: goals.count(goal) for goal in goals})}')
    # Minecraft can hang for ever while saving if one leaves a world whose terrain is still being generated.
    bridge.wait(400)


if __name__ == '__main__':
    main()
