"""Makes the contents of the field guide's browser version from the mod: texts, models, movements, textures and backgrounds.

    ./gradlew :neoforge-1.21.1:runClientBridge -PbridgePort=<port of this checkout>
    python tools/browser_guide.py <folder for the zip file>

The page that shows them is in the web server's repository. .github/workflows/browser-guide.yml runs this for every release and
adds the zip file to it, where the web server finds it by itself. Nothing in it is written by hand: the running game gives the
texts and what its viewer would show (client/guide/GuideExport), the rest are the mod's files in forms that a browser loads quickly.

The backgrounds are the photos in tools/photos. A region without one gets the small picture of the mod, so a new region never
keeps a release from being shown.
"""
import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

import scenery

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'common/src/main/resources/assets/waterwildlife'
# Part of the file's name, for the web server only takes contents that its page can read. Raise it, here and there, when the page
# has to change for them: not for new species, regions, looks or movements, which it takes as they come.
FORMAT = 1
LANGUAGES = {'en': 'en_us', 'de': 'de_de', 'fr': 'fr_fr'}
CHANNELS = 'rotation', 'position', 'scale'
# Models at real size have their smallest details at a few thousandths of a unit.
DIGITS = 4
ICON = 32
ICONS_IN_ROW = 32
# For screens with many pixels, for all others, and for the list of regions.
BACKGROUNDS = {'': (3840, 2160), '-medium': (1920, 1080), '-small': (480, 270)}
PROCESSES = 6


def export(file):
    """Lets the running game write the guide."""
    sys.path.insert(0, str(ROOT / '.claude/skills/add-species/scripts'))
    from bridge import Bridge, PORT
    bridge = Bridge(PORT)
    bridge.world()
    answer = bridge.call('action', name='waterwildlife.export_guide', file=str(file))
    if not answer.get('ok'):
        raise SystemExit(answer)
    return json.loads(file.read_text(encoding='utf-8'))


def shortened(number):
    number = round(number, DIGITS)
    return int(number) if number == int(number) else number


def write(file, data):
    """Compressed beside it too, so that the server need not do it for every visitor."""
    text = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()
    file.write_bytes(text)
    Path(f'{file}.gz').write_bytes(gzip.compress(text, 9, mtime=0))


def model(species):
    """Bones with their faces, and every movement. What is only drawn from afar is left out. Axes are those of the game: X runs the other way than in the files."""
    geometry = json.loads((ASSETS / f'geo/entity/{species}.geo.json').read_text(encoding='utf-8'))['minecraft:geometry'][0]
    of_males = {bone['parent'] for bone in geometry['bones'] if bone['name'].endswith('_male')}
    bones, places = [], {}
    for bone in geometry['bones']:
        name = bone['name']
        if name.endswith('_far'):
            continue
        if bone.get('cubes') or bone.get('inflate') or bone.get('mirror'):
            raise SystemExit(f'{species}: bone {name} has cubes, which the browser version does not draw')
        pivot, turned = bone['pivot'], bone.get('rotation', (0, 0, 0))
        one = {'parent': places.get(bone.get('parent'), -1), 'pivot': [shortened(-pivot[0]), shortened(pivot[1]), shortened(pivot[2])]}
        if any(turned):
            one['rotation'] = [math.radians(-turned[0]), math.radians(-turned[1]), math.radians(turned[2])]
        if name.endswith('_male'):
            one['only'] = 'male'
        elif name in of_males:
            one['only'] = 'female'
        if name.endswith('_clear'):
            one['clear'] = True
        if 'poly_mesh' in bone:
            one.update(mesh(bone['poly_mesh'], species))
        places[name] = len(bones)
        bones.append(one)
    file = json.loads((ASSETS / f'animations/entity/{species}.animation.json').read_text(encoding='utf-8'))
    clips = {name.rsplit('.', 1)[1]: clip(movement, places) for name, movement in file['animations'].items()}
    clips.pop('book', None)
    return {'bones': bones, 'clips': clips}


def mesh(poly_mesh, species):
    """Corners that share a place and a point of the texture, five numbers each, and four of them for every face."""
    if not poly_mesh.get('normalized_uvs'):
        raise SystemExit(f'{species}: texture coordinates in pixels')
    corners, numbers, faces = {}, [], []
    for polygon in poly_mesh['polys']:
        for position, _, uv in (polygon[min(i, len(polygon) - 1)] for i in range(4)):
            if (position, uv) not in corners:
                corners[position, uv] = len(corners)
                x, y, z = poly_mesh['positions'][position]
                u, v = poly_mesh['uvs'][uv]
                numbers += [shortened(-x), shortened(y), shortened(z), round(u, 5), round(1 - v, 5)]
            faces.append(corners[position, uv])
    return {'corners': numbers, 'faces': faces}


def clip(movement, places):
    """As animation/Clip reads it: a track is the bone, the channel, its times, and three numbers for each of them."""
    tracks, last = [], 0.0
    for bone, channels in movement['bones'].items():
        for channel, keys in channels.items():
            if bone not in places and not bone.endswith('_far'):
                raise SystemExit(f'an animation moves {bone}, which the model lacks')
            if bone not in places:
                continue
            constant = not isinstance(keys, dict) or 'vector' in keys
            frames = [(0.0, keys)] if constant else sorted((float(time), value) for time, value in keys.items())
            values = []
            for _, value in frames:
                if isinstance(value, dict):
                    value = value.get('vector', value.get('post'))
                x, y, z = value if isinstance(value, list) else (value,) * 3
                values += [shortened(math.radians(-x)), shortened(math.radians(-y)), shortened(math.radians(z))] if channel == 'rotation' else [shortened(one) for one in (-x if channel == 'position' else x, y, z)]
            tracks.append([places[bone], CHANNELS.index(channel), [time for time, _ in frames], values])
            last = max(last, frames[-1][0])
    return {'length': movement.get('animation_length', last) or 1, 'tracks': tracks}


def texture(job):
    source, target = job
    Image.open(source).convert('RGBA').save(target, 'WEBP', lossless=True, quality=60, method=4)


def background(job):
    source, folder = job
    photo = Image.open(source).convert('RGB')
    for ending, size in BACKGROUNDS.items():
        target = folder / f'{source.stem}{ending}.webp'
        if source.suffix == target.suffix and photo.size == size:
            shutil.copy(source, target)
        else:
            # The page asks for each size. One that would have to be enlarged is the picture as it is.
            ImageOps.fit(photo, min(size, photo.size), Image.LANCZOS).save(target, quality=82, method=4)


def photo_of(name):
    large, small = scenery.PHOTOS / f'{name}.webp', scenery.PICTURES / f'{name}.png'
    if large.exists():
        return large
    if small.exists():
        print(f'{name} has no large photo yet, so its small picture is shown')
        return small
    raise SystemExit(f'{name} has no picture, neither {large} nor {small}')


def icons(species, target):
    """All on one picture, in the order of the guide."""
    sheet = Image.new('RGBA', (ICONS_IN_ROW * ICON, math.ceil(len(species) / ICONS_IN_ROW) * ICON))
    for i, one in enumerate(species):
        sheet.paste(Image.open(ASSETS / f"textures/item/{one['id']}.png").convert('RGBA'), (i % ICONS_IN_ROW * ICON, i // ICONS_IN_ROW * ICON))
    sheet.save(target, 'WEBP', lossless=True, method=6)


def texts(species, language):
    """What the guide can say, and the names of its animals."""
    known = json.loads((ASSETS / f'lang/{language}.json').read_text(encoding='utf-8'))
    names = {f"entity.waterwildlife.{one['id']}" for one in species}
    missing = names - known.keys()
    if missing:
        raise SystemExit(f'{language} has no name for {sorted(missing)}')
    return {key: text for key, text in known.items() if key in names or key.startswith(('guide.waterwildlife.', 'tooltip.waterwildlife.size_', 'item.waterwildlife.field_guide'))}


def version():
    return re.search(r'^mod_version=(.+)$', (ROOT / 'gradle.properties').read_text(encoding='utf-8'), re.M)[1].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='where the zip file goes')
    target = parser.parse_args().folder.resolve() / f'waterwildlife-{version()}-browser-guide-format{FORMAT}.zip'

    with tempfile.TemporaryDirectory() as scratch:
        guide = export(Path(scratch) / 'guide.json')
        species = guide['species']
        photos = [photo_of(name) for name in sorted({name for one in species for name in one['sceneries']} | set(guide['realms']))]

        new = Path(scratch) / 'new'
        for part in 'lang', 'models', 'textures', 'sceneries':
            (new / part).mkdir(parents=True)
        for one in species:
            shape = model(one['id'])
            missing = {*one['movements'], *(['gape'] if one['mouth'] else [])} - shape['clips'].keys()
            if missing:
                raise SystemExit(f"{one['id']} lacks the movements {sorted(missing)}")
            write(new / f"models/{one['id']}.json", shape)
        for short, language in LANGUAGES.items():
            write(new / f'lang/{short}.json', texts(species, language))
        icons(species, new / 'icons.webp')
        shutil.copy(ASSETS / 'textures/gui/world_map.png', new / 'world_map.png')
        textures = sorted({look['texture'] for one in species for look in one['looks']})
        with ProcessPoolExecutor(PROCESSES) as pool:
            list(pool.map(texture, [(ASSETS / f'textures/entity/{name}.png', new / f'textures/{name}.webp') for name in textures], chunksize=20))
            list(pool.map(background, [(photo, new / 'sceneries') for photo in photos]))

        # The page asks for every file with this behind its name, so a browser may keep them until something changes.
        stamp = hashlib.sha256()
        for file in sorted(new.rglob('*')):
            if file.is_file():
                stamp.update(file.relative_to(new).as_posix().encode() + file.read_bytes())
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        write(new / 'guide.json', {'format': FORMAT, 'version': version(), 'commit': commit, 'stamp': stamp.hexdigest()[:12], 'icons': [ICON, ICONS_IN_ROW], **guide})

        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(new.rglob('*')):
                if file.is_file():
                    archive.write(file, file.relative_to(new).as_posix())
    print(f'{len(species)} animals, {len(textures)} textures and {len(photos)} backgrounds, {target.stat().st_size / 1e6:.0f} MB in {target}')


if __name__ == '__main__':
    main()
