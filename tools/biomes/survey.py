"""Lists how this mod sees the biomes of other mods, from the jars that syncBiomeMods has fetched.

    ./gradlew syncBiomeMods -PbiomeMods=biomes-o-plenty,terralith
    python tools/biomes/survey.py

Each biome gets its own temperature, the climate that this mod's tags give it instead, the kind of water, and
the climate tags of the loaders and mods, so that a misfit stands out. Reading a jar runs nothing of it.
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
OURS = ROOT / 'common/src/main/resources/data/waterwildlife/tags/worldgen/biome'
TAG = re.compile(r'^data/([^/]+)/tags/worldgen/biome/(.+)\.json$')
BIOME = re.compile(r'^data/([^/]+)/worldgen/biome/(.+)\.json$')
HINTS = re.compile(r'^(c|forge):.*(hot|cold|warm|temperate|swamp|snowy|icy|wet|dry|tropical|ocean|aquatic|river|cave|underground)')


def parse(text):
    """Minecraft overlooks comments, and some mods rely on it. They stand on lines of their own."""
    if isinstance(text, bytes):
        text = text.decode('utf-8-sig')
    return json.loads(re.sub(r'(?m)^\s*//.*$', '', text))


def read(module):
    """The biomes and tags of a module's mods, with this mod's own tags on top."""
    biomes, tags = {}, {}

    def add(name, text):
        for value in parse(text)['values']:
            tags.setdefault(name, set()).add(value if isinstance(value, str) else value['id'])

    for jar in sorted((ROOT / module / 'build/biome-mods-maven').rglob('*.jar')):
        with zipfile.ZipFile(jar) as archive:
            for entry in archive.namelist():
                if found := TAG.match(entry):
                    add(f'{found[1]}:{found[2]}', archive.read(entry))
                elif found := BIOME.match(entry):
                    biomes[f'{found[1]}:{found[2]}'] = (jar.parent.parent.name, parse(archive.read(entry)))
    for file in OURS.rglob('*.json'):
        add('waterwildlife:' + file.relative_to(OURS).with_suffix('').as_posix(), file.read_text(encoding='utf-8'))
    return biomes, tags


def members(tags, name, seen=()):
    found = set()
    for value in tags.get(name, ()):
        if value.startswith('#'):
            if value[1:] not in seen:
                found |= members(tags, value[1:], (*seen, name))
        else:
            found.add(value)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('module', nargs='*', default=['neoforge-1.21.1', 'forge-1.20.1'])
    for module in parser.parse_args().module:
        biomes, tags = read(module)
        resolved = {name: members(tags, name) for name in tags}
        # Mods list their biomes for the other loader's tags too, which this module's game never reads as such.
        for name, (mod, data) in sorted(biomes.items(), key=lambda item: (item[1][0], item[0])):
            own = sorted(tag for tag, those in resolved.items() if name in those)
            if any(tag in own for tag in ('minecraft:is_nether', 'minecraft:is_end')):
                continue
            water = [tag.split(':')[1] for tag in own if tag in ('minecraft:is_river', 'minecraft:is_ocean', 'minecraft:is_deep_ocean', 'minecraft:is_beach', 'waterwildlife:is_swamp')]
            # How warm the sea is matters only where there is one, though the loaders' tags name land too.
            ours = [tag.split(':')[1] for tag in own if tag.startswith('waterwildlife:') and tag != 'waterwildlife:is_swamp' and ('sea/' not in tag or 'is_ocean' in ' '.join(water) or 'waterwildlife:above_deep_sea' in own)]
            hints = [tag for tag in own if HINTS.match(tag)]
            print(module.split('-')[0], mod, name, f"{data['temperature']:.2f}", '+'.join(water) or '-', '+'.join(ours) or '-', ' '.join(hints), sep=' | ')


if __name__ == '__main__':
    main()
