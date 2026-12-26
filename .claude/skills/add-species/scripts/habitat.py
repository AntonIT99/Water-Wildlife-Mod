"""Visits waters and reports which species settle there, by day and in the last one also at night.

    habitat.py 9896 tench,zander --region europe --biomes swamp --at 3000,3032 --at=-3840,2852 --pond savanna_plateau

checks two species in a swamp, at two places and in a pond that is dug in a savanna, all in one world. For animals of caves,
--cave plains digs a flooded hall far below the plains and visits that.
"""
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
        # With other mods' biomes the search can take many seconds.
        for _ in range(40):
            bridge.wait(15)
            answer = [line for line in bridge.log()[before:].splitlines() if 'CHAT' in line and biome in line]
            place = re.search(r'\[(-?\d+), [^,\]]+, (-?\d+)\]', answer[-1].split('CHAT', 1)[1]) if answer else None
            if place:
                return int(place[1]), int(place[2])
            if answer:
                break
    return None


def settle_in(bridge):
    """Lets fish come once the land around is there. How long that takes depends on the computer, so it cannot be hurried."""
    areas = []
    # The water is measured again only every few seconds, so it has to stay the same for longer than that.
    while len(areas) < 20 and not (len(areas) > 6 and areas[-1] and all(area == areas[-1] for area in areas[-7:])):
        bridge.wait(20)
        areas.append(bridge.state().get('waters', {}).get('area'))
    bridge.pass_time(400)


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


def dig(bridge, x, z):
    """Still water for climates in which the seed has none that is known. Below sea level, so that it does not matter how high the land is."""
    bridge.command(f'fill {x - 26} 52 {z - 26} {x + 26} 62 {z + 26} sand', f'fill {x - 25} 54 {z - 25} {x + 25} 62 {z + 25} water',
                   *(f'fill {x - 26} {y} {z - 26} {x + 26} {y + 10} {z + 26} air' for y in (63, 74, 85)))


def dig_cave(bridge, x, z):
    """A hall with a lake in it, 41 by 41 blocks, whose surface is at 0. Lit, or the pictures would show nothing."""
    bridge.command(f'fill {x - 21} -6 {z - 21} {x + 21} 0 {z + 21} stone', f'fill {x - 20} -5 {z - 20} {x + 20} -1 {z + 20} water',
                   f'fill {x - 21} 0 {z - 21} {x + 21} 8 {z + 21} stone', f'fill {x - 20} 0 {z - 20} {x + 20} 7 {z + 20} air',
                   f'fill {x - 1} 0 {z - 1} {x + 1} 0 {z + 1} glowstone', f'tp @s {x} 1 {z}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('port', type=int, choices=MODULES)
    parser.add_argument('species', type=lambda names: names.split(','), help='for example saddled_seabream; several with commas are checked in the same visit')
    parser.add_argument('--biomes', default='', help='comma-separated, visited first')
    parser.add_argument('--at', action='append', default=[], metavar='X,Z', help='a place to visit, may be repeated; write --at=-32,10976 for negative numbers')
    parser.add_argument('--pond', action='append', default=[], metavar='BIOME', help='digs a pond of 51 by 51 blocks, 9 deep, in this biome and visits it; may be repeated')
    parser.add_argument('--cave', action='append', default=[], metavar='BIOME', help='digs a flooded hall under this biome and visits it; may be repeated')
    parser.add_argument('--region', help='gives the visited waters this realm, for example europe or western_pacific')
    parser.add_argument('--seed', default='1')
    options = parser.parse_args()
    bridge = Bridge(options.port)
    # Creative from the start: a spectator who arrives somewhere new gets no spawns.
    bridge.world(preset='normal', seed=options.seed)
    bridge.command('gamerule sendCommandFeedback true')
    there = False
    def full(biome):
        return biome if ':' in biome else 'minecraft:' + biome

    targets = [(full(biome), None) for biome in options.biomes.split(',') if biome]
    targets += [(tuple(int(number) for number in at.split(',')), None) for at in options.at]
    targets += [(full(biome), dig) for biome in options.pond]
    targets += [(full(biome), dig_cave) for biome in options.cave]
    for target, digger in targets:
        place = find(bridge, target) if isinstance(target, str) else target
        if place is None:
            print(f'{bridge.name} | {target} | not found')
            continue
        there = True
        biome = {dig: 'pond in ', dig_cave: 'cave under '}.get(digger, '') + target if isinstance(target, str) else 'place'
        bridge.command('effect give @s minecraft:slow_falling 60 0 true', f'tp @s {place[0]} 75 {place[1]}')
        if digger:
            # Nothing is dug where the land is still being generated.
            for _ in range(6):
                bridge.wait(100)
                digger(bridge, *place)
                bridge.wait(60)
                if sum(bridge.state().get('waters', {}).get('area', {}).values()) > 400:
                    break
                # The spawner remembers for this long how dry the place was before the water came.
                bridge.pass_time(6000)
            bridge.command('time set noon')
            # The chunks around are new, and fish settle group by group.
            bridge.pass_time(400)
        if options.region:
            # What settled on arrival under the old one goes again.
            bridge.command(f'waterwildlife region set {options.region}')
        if digger:
            # Only who has just arrived finds fish as near as the banks of a pond are. Away and back again counts as that.
            bridge.command(f'tp @s {place[0]} 140 {place[1]}')
            bridge.wait(60)
            bridge.command(f'tp @s {place[0]} {1 if digger is dig_cave else 62} {place[1]}')
        settle_in(bridge)
        report(bridge, f'{biome} at {place[0]} {place[1]}', options.species)
    if there:
        bridge.command('time set midnight')
        bridge.pass_time(300)
        report(bridge, 'midnight', options.species)
        nearest = bridge.state()['fish']
        for species in options.species:
            goals = [fish.get('goal') for fish in nearest if fish['species'].endswith(':' + species)]
            print(f'{bridge.name} | goals of the nearest {species} at midnight: {({goal: goals.count(goal) for goal in goals})}')
    # Minecraft can hang for ever while saving if one leaves a world whose terrain is still being generated.
    bridge.wait(400)


if __name__ == '__main__':
    main()
