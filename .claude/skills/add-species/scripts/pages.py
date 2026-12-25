"""Checks without the game whether the field guide's pages of a species have room for their text in every language, and its table of contents for the regions.

It breaks the lines as client/guide/Print does, with the letters of the game's own font, which the build has unpacked."""
import argparse
import io
import functools
import json
import re
import zipfile

from bridge import ROOT

# Needs Pillow, as references.py does.
from PIL import Image

CODE = ROOT / 'common/src/main/java/com/wolffsmod/waterwildlife'
# As in ecology/WaterEvent, in its order.
EVENTS = ('EEL_NIGHT', 'GATHERING', 'BLOOM', 'BAIT_BALL', 'WHALE_FALL', 'VISITOR')
# Print.fit makes the letters of a full right page smaller. Below this they get hard to read.
SMALLER = 0.8
LANGUAGES = ('en_us', 'de_de', 'fr_fr')
KEY = 'guide.waterwildlife.'
FONT = 'assets/minecraft/'
# The weight from which FishStacks shows no decimal, and the styles that lie in wait for prey.
WHOLE = {'grams': 10, 'kilograms': 100}
WAITING = ('LURKING', 'RESTING')


def constant(file, name):
    return int(re.search(rf'\b{name} = (\d+);', (CODE / 'client/guide' / file).read_text(encoding='utf-8'))[1])


def advances():
    """How far each letter moves the next one, as the game reads it from the pictures of its font."""
    jars = sorted((ROOT / 'neoforge-1.21.1/build/moddev/artifacts').glob('*minecraft-resources.jar'))
    if not jars:
        raise SystemExit('the font is missing: run ./gradlew build first')
    widths = {' ': 4, '\u00a0': 4}
    with zipfile.ZipFile(jars[-1]) as jar:
        for provider in json.loads(jar.read(FONT + 'font/include/default.json'))['providers']:
            if provider['type'] != 'bitmap':
                continue
            picture = Image.open(io.BytesIO(jar.read(FONT + 'textures/' + provider['file'].split(':')[1]))).convert('RGBA').getchannel('A')
            rows = provider['chars']
            wide, high = picture.width // len(rows[0]), picture.height // len(rows)
            scale = provider.get('height', 8) / high
            for row, letters in enumerate(rows):
                for column, letter in enumerate(letters):
                    box = picture.crop((column * wide, row * high, (column + 1) * wide, (row + 1) * high)).getbbox()
                    if letter != '\0':
                        widths.setdefault(letter, int(0.5 + (box[2] if box else 0) * scale) + 1)
    return widths


class Page:
    def __init__(self, widths, width, scale=1):
        self.widths, self.width, self.scale, self.used = widths, width, scale, 0

    def measure(self, text, bold=False):
        # Letters outside the picture fonts come from Unifont, at most 9 wide.
        return sum(self.widths.get(letter, 9) + bold for letter in text)

    def write(self, text, indent=0, bold=False):
        """Breaks at spaces, or else in the middle of a word."""
        lines = 1
        room = int((self.width - indent) / self.scale)
        while self.measure(text, bold) > room:
            end = next(end for end in range(len(text) + 1) if self.measure(text[:end], bold) > room) - 1
            space = text.rfind(' ', 0, end + 1)
            text = text[space + 1:] if space >= 0 else text[max(end, 1):]
            lines += 1
        self.used += lines * 9 * self.scale

    def heading(self, text):
        """Never smaller."""
        scale, self.scale = self.scale, 1
        self.write(text)
        self.scale = scale

    def name(self, text):
        """In bold, and broken after hyphens too."""
        line = ''
        for part in re.split(r'(?<=[ -])', text):
            if line and self.measure((line + part).rstrip(), True) > self.width:
                self.write(line.rstrip(), bold=True)
                line = ''
            line += part
        self.write(line.rstrip(), bold=True)


def fill(text, *values):
    """Both %s and %1$s."""
    rest = iter(values)
    return re.sub(r'%(?:(\d)\$)?s', lambda match: str(values[int(match[1]) - 1]) if match[1] else str(next(rest)), text)


def split(arguments):
    """At the commas outside brackets."""
    return [part.strip() for part in re.split(r',(?![^()]*\))', arguments)]


@functools.cache
def facts():
    """The code of biology/Species, all parts of it."""
    return '\n'.join(part.read_text(encoding='utf-8') for part in sorted((CODE / 'biology').glob('*Species.java')))


def constants():
    """The arguments of every constant in biology/Species."""
    text = facts()
    return {match[1]: split(' '.join(match[2].split())) for match in re.finditer(r'(\w+)\s*=\s*new \w+\((.*?)\)(?:\s*\.(?:nativeTo|over|climbingIn|takingPartIn|in[A-Z]\w+|with\w+)\((?:[^()]|\([^()]*\))*\))*;', text, re.S)}


def giants():
    """How long the rare giants of a species grow, in cm."""
    text = facts()
    return {name: float(longest) for name, longest in re.findall(r'FishBiology (\w+) = [^;]*?\.withGiants\(([\d.]+)\)', text)}


def stings():
    """What the tentacles of each jellyfish do."""
    text = facts()
    return {name: sting.lower() for name, sting in re.findall(r'FishBiology (\w+) = [^;]*?\.withTentacles\([\d.]+, Sting\.(\w+)\)', text)}


@functools.cache
def turtles():
    """These hunt crabs, of which the food tells already."""
    text = facts()
    return re.findall(r'FishBiology (\w+) = [^;]*?\.withBody\(BodyPlan\.TURTLE\)', text)


@functools.cache
def broods():
    """What each species spawns on, where that is published."""
    text = (CODE / 'biology/Broods.java').read_text(encoding='utf-8')
    return {name: place.lower() for name, place in re.findall(r'(?:published|estimated)\(broods, "(\w+)", SpawningPlace\.(\w+)', text)}


@functools.cache
def ashore():
    """When a species leaves the water by itself."""
    text = facts()
    return {name: habit.lower() for name, habit in re.findall(r'FishBiology (\w+) = [^;]*?\.withAshore\(Ashore\.(\w+)\)', text)}


@functools.cache
def ways():
    """What each habitat says beyond its arguments: its run, and whether it enters river mouths."""
    return dict(re.findall(r'Habitat (\w+)_HABITAT = new Habitat\((.*?);', facts(), re.S))


def climates(low, high, salt):
    text = (CODE / 'ecology/Climate.java').read_text(encoding='utf-8')
    values = re.findall(r'([A-Z]+)\((Double\.NaN|[\d.]+), (Double\.NaN|[\d.]+)\)', text)
    return [name.lower() for name, land, sea in values if 'NaN' not in (value := sea if salt else land) and low <= float(value) <= high]


def pages(species, facts, texts, widths, width, scale):
    """The left and the right page of a species that was caught, written to the end."""
    fish, habitat, notes = (facts[species.upper() + suffix] for suffix in ('', '_HABITAT', '_NOTES'))

    def say(key, *values):
        return fill(texts[KEY + key], *values)

    def size(length):
        grams = float(fish[5]) * length ** float(fish[6])
        if round(grams / 1000) >= 1000:
            metres, tonnes = f'{float(length) / 100:.1f}'.split('.'), grams / 1000000
            if tonnes >= 100:
                return fill(texts['tooltip.waterwildlife.size_in_whole_tonnes'], *metres, round(tonnes))
            return fill(texts['tooltip.waterwildlife.size_in_tonnes'], *metres, *f'{tonnes:.1f}'.split('.'))
        unit, weight = ('kilograms', grams / 1000) if round(grams) >= 1000 else ('grams', grams)
        if weight >= WHOLE[unit]:
            return fill(texts[f'tooltip.waterwildlife.size_in_whole_{unit}'], length, round(weight))
        return fill(texts[f'tooltip.waterwildlife.size_in_{unit}'], length, *f'{weight:.1f}'.split('.'))

    left, right = Page(widths, width), Page(widths, width, scale)
    left.used = constant('SpeciesPages.java', 'PICTURE_HEIGHT') + 3
    left.name(texts['entity.waterwildlife.' + species])
    left.write(fish[0].strip('"'))
    left.used += 3
    left.write(say(species))
    # At the foot, with the longest catch in two lines.
    style, sting = fish[13].split('.')[-1], stings().get(species.upper())
    left.write(say('size' if not sting else 'size.float' if style == 'FLOATING' else 'size.bell'))
    left.write(say('size.common', size(round(float(fish[2])))), 4)
    left.write(say('size.large', size(round(giants().get(species.upper(), float(fish[4]))))), 4)
    left.used += 2 * 9

    right.heading(say('lives_in'))
    kinds = [kind for kind in ('river', 'still', 'swamp', 'coast', 'sea', 'deep_sea', 'cave') if f'WaterKind.{kind.upper()},' in habitat[1]]
    way = ways()[species.upper()]
    mouths = ['estuary'] if '.inMouths(' in way else []
    # In the order of WaterKind, where the mouths come last.
    right.write(', '.join(say('water.' + kind) for kind in kinds + mouths), 4)
    if notes[1] != 'FieldNotes.UNKNOWN_DEPTH':
        right.write(say('depth.down_to', notes[1]) if notes[0] == '0' else say('depth.range', *notes[:2]), 4)
    found = climates(float(habitat[3]), float(habitat[4]), bool({'coast', 'sea', 'deep_sea'} & set(kinds)))
    named = [say('climate.' + climate) for climate in found]
    right.write(say('climate', say('climate.range', named[0], named[-1]) if len(named) > 1 else ''.join(named)), 4)
    right.used += 4
    right.heading(say('way_of_life'))
    # Of company, the longest text that can apply.
    solitary, least, shoal = fish[9], float(fish[3]), int(fish[10])
    if 'NEVER_SOLITARY' in solitary:
        company = 'swarm' if sting else 'pair' if shoal <= 2 else 'small_group' if shoal <= 5 else 'shoal'
    else:
        company = 'alone' if float(solitary) <= least else 'shoal_when_young'
    right.write(say('company.' + company), 4)
    right.write(say('active.' + fish[11].split('.')[-1].lower()), 4)
    style = fish[13].split('.')[-1]
    right.write(say('level.' + {'RESTING': 'on_bottom', 'CRAWLING': 'crawling', 'BURROWING': 'burrowing', 'WALKING': 'walking', 'FLOATING': 'floating'}.get(style, fish[12].split('.')[-1].lower())), 4)
    if species.upper() in ashore():
        right.write(say('ashore.' + ashore()[species.upper()]), 4)
    if sting:
        right.write(say('sting.' + sting), 4)
    # As WildSpecies.huntsFish: those that live on shells and urchins leave fish alone.
    hunts_fish = not notes[2:] or 'Food.FISH' in notes[2:] or 'Food.CEPHALOPODS' in notes[2:]
    if fish[17] != 'null' and hunts_fish and 'Food.FISH' not in notes[3:] and species.upper() not in turtles():
        right.write(say('hunts.lurking' if style in WAITING else 'hunts'), 4)
    if notes[2:]:
        right.write(say('eats', ', '.join(say('food.' + food.split('.')[-1].lower()) for food in notes[2:])), 4)
    if run := re.search(r'\.climbingIn\(Run\.(\w+)\)', way):
        right.write(say('run.' + run[1].lower()), 4)
    if species in broods():
        right.write(say('spawns.' + broods()[species]), 4)
    for event in EVENTS:
        if re.search(rf'WaterEvent\.{event}\b', way):
            right.write(say('event.' + event.lower() + ('.hunter' if event == 'BAIT_BALL' and habitat[0] != 'Guild.SMALL_FISH' else '')), 4)
    return left, right


def contents(texts, widths, width):
    """What does not fit into the table of contents, as client/guide/RegionRow writes it."""
    code = (CODE / 'ecology/Realm.java').read_text(encoding='utf-8')
    realms = re.findall(r'^    ([A-Z_]+)(?:\(.*\))?[,;]$', code, re.M)
    fresh = realms.index('EASTERN_ATLANTIC')
    row, print_height = constant('RegionRow.java', 'HEIGHT'), constant('Print.java', 'PRINT_HEIGHT')
    begin = constant('GuideScreen.java', 'CONTENTS_TOP') - constant('GuideScreen.java', 'TOP')
    # Below the fresh waters stand the search field and three lines, the last below the foot, below the seas the map.
    if begin + fresh * row > constant('GuideScreen.java', 'SEARCH_TOP') - constant('GuideScreen.java', 'TOP') or begin + (len(realms) - fresh) * row > print_height - constant('RangeMap.java', 'HEIGHT'):
        yield 'there are more regions than the table of contents has room for'
    page = Page(widths, width)
    room = width - constant('RegionRow.java', 'MARGIN') - constant('RegionRow.java', 'RIGHT_MARGIN') - page.measure('10/10')
    for language in LANGUAGES:
        for realm in realms:
            if (over := page.measure(texts[language][KEY + 'realm.' + realm.lower()]) - room) > 0:
                yield f'{language} {realm.lower()}: the name of the region is {over} pixel(s) too long for the table of contents'
        if (over := page.measure(fill(texts[language][KEY + 'events'], len(EVENTS), len(EVENTS))) - width) > 0:
            yield f'{language} events: {over} pixel(s) too long'
        for name, room_for in (('search', width - 6), *((f'filter.{one}', constant('FilterButton.java', 'WIDTH') - 10) for one in ('all', 'seen', 'unseen', 'uncaught'))):
            if (over := page.measure(texts[language][KEY + name]) - room_for) > 0:
                yield f'{language} {name}: {over} pixel(s) too long'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('species', nargs='*', help='for example saddled_seabream; all species if none is named')
    options = parser.parse_args()
    texts = {language: json.loads((ROOT / f'common/src/main/resources/assets/waterwildlife/lang/{language}.json').read_text(encoding='utf-8')) for language in LANGUAGES}
    names = options.species or [key.rsplit('.', 1)[1] for key in texts['en_us'] if key.startswith('entity.waterwildlife.')]
    facts, widths = constants(), advances()
    width, height = constant('GuideScreen.java', 'PRINT_WIDTH'), constant('Print.java', 'PRINT_HEIGHT')
    # The map stands at the foot of the right page.
    world = constant('RangeMap.java', 'HEIGHT')
    full = 0
    for fault in contents(texts, widths, width):
        full += 1
        print(fault)
    for species in names:
        for language in LANGUAGES:
            left, right = pages(species, facts, texts[language], widths, width, SMALLER)
            for side, over in (('left', left.used - height), ('right', right.used - (height - world))):
                if over > 0:
                    full += 1
                    print(f'{language} {species}: the {side} page is {-(-over // 9)} line(s) too long')
    print(f'{len(names)} species in {len(LANGUAGES)} languages checked, {full} pages too long')
    raise SystemExit(1 if full else 0)


if __name__ == '__main__':
    main()
