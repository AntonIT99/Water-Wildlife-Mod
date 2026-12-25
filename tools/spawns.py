"""Measures how many animals a diver sees, on servers without a client.

    python tools/spawns.py                      measures, prints the averages and keeps them as "now"
    python tools/spawns.py --name before        keeps them under a name
    python tools/spawns.py --compare before now only prints two that were measured, side by side

Four worlds with fixed seeds run side by side, each with a diver in each of 13 kinds of water (dev/SpawnBenchmark). The first run makes their
land and takes about six minutes, later ones three. Animals move by chance, so differences below a quarter say nothing.

    around      within 96 blocks
    48, 32, 16  within so many blocks
    visible     within 32 blocks and with nothing but water between

A school is at least 6 fish that follow one leader and are visible, a large one 15. Animals at an event are left out.
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = 'neoforge-1.21.1'
FOLDER = ROOT / MODULE / 'run/benchmark'
SEEDS = (1, 2, 3, 4)
GUILDS = ('small_fish', 'bottom_dweller', 'large_fish', 'predator', 'drifter', 'giant', 'shark')
RANGES = ('around', '48', '32', '16', 'visible')


def measure(name):
    gradle = str(ROOT / ('gradlew.bat' if sys.platform == 'win32' else 'gradlew'))
    log = FOLDER / 'run.log'
    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(log, 'w', encoding='utf-8') as out:
        subprocess.run([gradle, *(f':{MODULE}:runSpawnBenchmark{seed}' for seed in SEEDS), '--parallel', '--continue', '--console=plain'], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    divers = []
    for seed in SEEDS:
        # Gradle reports success even if a server never started.
        result = FOLDER / str(seed) / 'result.json'
        if not result.exists():
            raise SystemExit(f'the server with seed {seed} brought no result, see {log}')
        divers += [diver | {'seed': seed} for diver in json.loads(result.read_text(encoding='utf-8'))]
    (FOLDER / f'{name}.json').write_text(json.dumps(divers), encoding='utf-8')


def average(divers, value):
    return sum(map(value, divers)) / len(divers)


def show(names):
    runs = {name: json.loads((FOLDER / f'{name}.json').read_text(encoding='utf-8')) for name in names}
    for seen, title in (('seen', 'waiting in one place'), ('seenSwimming', 'swimming on')):
        print(f'\nanimals per diver, {title}')
        print(f'{"":22}' + ''.join(f'{guild[:10]:>12}' for guild in GUILDS) + f'{"all":>12}')
        for within in RANGES:
            for name, divers in runs.items():
                numbers = [average(divers, lambda diver: diver[seen].get(f'{within}/{guild}', 0.0)) for guild in GUILDS]
                print(f'{within:8}{name[:13]:14}' + ''.join(f'{number:12.1f}' for number in (*numbers, sum(numbers))))
    print('\nby water: small fish and bottom dwellers visible, species seen, animals that the water would hold and that settled')
    waters = sorted({diver['water'] for divers in runs.values() for diver in divers})
    for water in waters:
        for name, divers in runs.items():
            here = [diver for diver in divers if diver['water'] == water]
            if here:
                print(f'{water:18}{name[:13]:14}' + ''.join(f'{average(here, value):10.1f}' for value in (
                    lambda diver: diver['seen'].get('visible/small_fish', 0.0), lambda diver: diver['seen'].get('visible/bottom_dweller', 0.0), lambda diver: len(diver['seenSpecies']),
                    lambda diver: sum(diver['belongs'].values()), lambda diver: sum(diver['counts'].values()))) + f'   {len(here)} divers')
    for seen, title in (('seen', 'waiting in one place'), ('seenSwimming', 'swimming on')):
        print(f'\nschools visible, {title}: all, large ones, fish in the largest, part of the time with none')
        for water in (*waters, 'everywhere'):
            for name, divers in runs.items():
                here = [diver for diver in divers if water in (diver['water'], 'everywhere') and 'schools/any' in diver[seen]]
                if here:
                    print(f'{water:18}{name[:13]:14}' + ''.join(f'{average(here, lambda diver: diver[seen][f"schools/{value}"]):10.2f}' for value in ('any', 'large', 'largest', 'none')))
    for name, divers in runs.items():
        settled = collections.Counter(species for diver in divers for species in diver['seenSpecies'])
        print(f'\n{name}: {len(settled)} species seen by {len(divers)} divers, {average(divers, lambda diver: diver["millisPerTick"]):.1f} ms per tick for these divers and their land,',
              f'{average(divers, lambda diver: diver["spawnerMicros"]):.0f} µs per round of the spawner')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', default='now', help='under which the result is kept')
    parser.add_argument('--compare', nargs='+', metavar='NAME', help='measure nothing')
    options = parser.parse_args()
    if not options.compare:
        measure(options.name)
    show(options.compare or [options.name])
