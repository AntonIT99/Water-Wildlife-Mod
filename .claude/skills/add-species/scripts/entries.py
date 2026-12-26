"""Enters new species in every list of the project: registries, spawn eggs, renderers, names, guide texts and tables.

    python .claude/skills/add-species/scripts/entries.py --example > <scratch>/batch.toml
    python .claude/skills/add-species/scripts/entries.py <scratch>/batch.toml

What needs thought stays with you: the facts in the file, tests, changelogs/ and whatever is special about a species. The
script adds, and never changes: a species that has an entity class already is refused. Run Spotless and read the diff.
"""
import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
JAVA = ROOT / 'common/src/main/java/com/wolffsmod/waterwildlife'
ASSETS = ROOT / 'common/src/main/resources/assets/waterwildlife'
LANGUAGES = {'en': 'en_us', 'de': 'de_de', 'fr': 'fr_fr'}

EXAMPLE = '''# One [[species]] for each.
[[species]]
id = "tench"
about = "Tench, Schleie, tanche. Roots in the mud of weedy waters after dark."  # comment of the entity class; the first name also goes into the tables
box = [0.26, 0.14]                  # estimates, until the model is there
egg = [0x6B6A2C, 0xB8792E]
# base = "WildWalker"               # only for one that walks; all others swim
# With its comments, as in Species.java. The names have to be TENCH, TENCH_HABITAT and TENCH_NOTES.
java = """
    /** Sources and estimates. */
    public static final FishBiology TENCH = new FishBiology("Tinca tinca", ...);

    /** Where it lives. */
    public static final Habitat TENCH_HABITAT = new Habitat(...).nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes TENCH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.MOLLUSCS);
"""
# How it breeds: published, estimated (only the place is known) or guessed (neither); PLANTS, BOTTOM, ROCK, OPEN_WATER or LAND;
# age at maturity in years; the source.
breeding = ["published", "PLANTS", 3.8, "FishBase: males 2-3, females 3-7."]
readme = "Lakes, ponds, swamps and slow rivers of temperate climates | 15–65 cm, rarely to 70, mostly around 32 | Alone or in twos and threes"
modpage = "Temperate lakes, swamps and rivers, near the bottom, at night | 15–65 cm"
en = { name = "Tench", guide = "Olive gold, with tiny scales." }
de = { name = "Schleie", stem = "Schleien", guide = "Olivgold, mit winzigen Schuppen." }  # Schleien-Eimer, Schleien-Spawn-Ei; without a stem it is the name with hyphens
fr = { name = "Tanche", of = "de tanche", guide = "Olive dorée, petites écailles." }      # Seau de tanche
'''

ENTITY = '''package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** %(about)s */
public class %(type)s extends %(base)s
{
    public %(type)s(EntityType<? extends %(type)s> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.%(constant)s;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.%(id)s.";
    }
}
'''


def size(blocks):
    """Two digits that count, also for a fish of three centimetres."""
    return f"{blocks:.{2 if blocks >= 0.1 else 3 if blocks >= 0.02 else 4}f}"


def read(path):
    return path.read_bytes().decode('utf-8').replace('\r\n', '\n')


def write(path, text):
    path.write_bytes(text.encode('utf-8'))


def after_last(path, pattern, added):
    """Behind the last line that looks like this."""
    text = read(path)
    found = list(re.finditer(pattern, text, re.M))
    if not found:
        sys.exit(f'{path}: nothing looks like {pattern}')
    write(path, text[:found[-1].end()] + added + text[found[-1].end():])


def after_table(path, heading, rows):
    text = read(path)
    found = re.search(rf'^{re.escape(heading)}.*\n(\|.*\n)+', text, re.M)
    if not found:
        sys.exit(f'{path}: no table that starts with {heading}')
    write(path, text[:found.end()] + rows + text[found.end():])


def names(one, language):
    text = one[language]
    name = text['name']
    text.setdefault('stem', name.replace(' ', '-'))
    bucket, egg = {'en': lambda: (f'Bucket of {name}', f'{name} Spawn Egg'), 'de': lambda: (f"{text['stem']}-Eimer", f"{text['stem']}-Spawn-Ei"),
                   'fr': lambda: (f"Seau {text['of']}", f"Oeuf d'apparition {text['of']}")}[language]()
    of = 'waterwildlife.' + one['id']
    return {f'entity.{of}': name, f'item.{of}': name, f'item.{of}_bucket': bucket, f'item.{of}_spawn_egg': egg, f'guide.{of}': text['guide']}


def check(species):
    for one in species:
        one.setdefault('base', 'WildFish')
        one['constant'] = one['id'].upper()
        one['type'] = ''.join(word.capitalize() for word in one['id'].split('_'))
        if (JAVA / f"entity/{one['type']}.java").exists():
            sys.exit(f"{one['id']} is entered already")
        for constant in (one['constant'], one['constant'] + '_HABITAT', one['constant'] + '_NOTES'):
            if f' {constant} =' not in one['java']:
                sys.exit(f"{one['id']}: java does not declare {constant}")
        known, place, years, _ = one['breeding']
        if known not in ('published', 'estimated', 'guessed') or place not in ('PLANTS', 'BOTTOM', 'ROCK', 'OPEN_WATER', 'LAND') or years <= 0:
            sys.exit(f"{one['id']}: breeding is not understood")
        one['latin'] = re.search(r'new FishBiology\("([^"]+)"', one['java'])[1]
        for language in LANGUAGES:
            names(one, language)
            if len(one[language]['guide']) > 112:
                print(f"{one['id']}: the {language} guide text has {len(one[language]['guide'])} characters, look at its page")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('batch', type=Path, nargs='?')
    parser.add_argument('--example', action='store_true', help='print a file to start from')
    options = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if options.example or not options.batch:
        print(EXAMPLE)
        return
    species = tomllib.loads(options.batch.read_text(encoding='utf-8'))['species']
    # All of it first, so that a mistake in the last one leaves nothing half done.
    check(species)

    def lines(template):
        return ''.join(template % one for one in species)

    # The part of biology/Species that still has room.
    facts = JAVA / 'biology/LaterSpecies.java'
    write(facts, read(facts).replace('\n    LaterSpecies()', '\n' + '\n'.join(one['java'].strip('\n') + '\n' for one in species) + '\n    LaterSpecies()', 1))

    after_last(JAVA / 'biology/Broods.java', r'^        \w+\(broods, .*\);\n',
               ''.join('        // {3}\n        {0}(broods, "{id}", SpawningPlace.{1}, {2:.2f});\n'.format(*one['breeding'], id=one['id']) for one in species))

    entities = JAVA / 'registry/WildlifeEntities.java'
    after_last(entities, r'^import com\.wolffsmod\.waterwildlife\.entity\..*\n', lines('import com.wolffsmod.waterwildlife.entity.%(type)s;\n'))
    after_last(entities, r'^    public static final Supplier<EntityType<.* = fish\(.*;\n',
               ''.join(f"    public static final Supplier<EntityType<{one['type']}>> {one['constant']} = fish(\"{one['id']}\", {one['type']}::new, {size(one['box'][0])}F, {size(one['box'][1])}F);\n" for one in species))
    after_last(entities, r'new WildSpecies\("[^)]*\)', lines(',\n        new WildSpecies("%(id)s", %(constant)s, Species.%(constant)s, Species.%(constant)s_HABITAT, Species.%(constant)s_NOTES)'))
    after_last(entities, r'^        sink\.register\(.*canSpawn\);\n', lines('        sink.register(%(constant)s.get(), OpenWater::canSpawn);\n'))

    items = JAVA / 'registry/WildlifeItems.java'
    after_last(items, r'^    public static final Supplier<Item> \w+_SPAWN_EGG =[^;]*;\n', ''.join(
        f"\n    public static final Supplier<Item> {one['constant']}_SPAWN_EGG = ItemRegistry.spawnEgg(\"{one['id']}_spawn_egg\", WildlifeEntities.{one['constant']}, "
        f"Species.{one['constant']}.scientificName(), 0x{one['egg'][0]:06X}, 0x{one['egg'][1]:06X});\n" for one in species))
    after_last(items, r'_SPAWN_EGG(?=\);\n    \})', lines(', %(constant)s_SPAWN_EGG'))
    after_last(JAVA / 'client/WildlifeClient.java', r'^        sink\.register\(WildlifeEntities\..*\n',
               lines('        sink.register(WildlifeEntities.%(constant)s.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("%(id)s")));\n'))

    egg = read(next((ASSETS / 'models/item').glob('*_spawn_egg.json')))
    for one in species:
        write(JAVA / f"entity/{one['type']}.java", ENTITY % one)
        write(ASSETS / f"models/item/{one['id']}_spawn_egg.json", egg)
    for language, file in LANGUAGES.items():
        path = ASSETS / f'lang/{file}.json'
        text = read(path)
        entries = json.loads(text)
        for one in species:
            entries.update(names(one, language))
        write(path, json.dumps(dict(sorted(entries.items())), indent=2, ensure_ascii=False) + ('\n' if text.endswith('\n') else ''))

    for path, heading, key in ((ROOT / 'docs/species.md', '| Species | Lives in', 'readme'), (ROOT / 'docs/mod-page.md', '| Species | Where', 'modpage')):
        after_table(path, heading, ''.join(f"| {one['about'].split(',')[0]}, *{one['latin']}* | {one[key]} |\n" for one in species))
    print(f'{len(species)} species entered. Still yours: tests, changelogs/, then Spotless and the build.')


if __name__ == '__main__':
    main()
