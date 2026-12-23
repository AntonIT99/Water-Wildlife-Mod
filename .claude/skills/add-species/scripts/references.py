"""Collects facts and reference photos of a species: Wikipedia, FishBase, Wikimedia Commons and iNaturalist."""
import argparse
import html
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
AGENT = {'User-Agent': 'species-reference-fetch/1.0'}
# Commons makes thumbnails for scripts only in its standard sizes.
WIDTHS = (960, 500, 330, 250)
NOT_A_PHOTO = re.compile(r'\.(ogg|ogv|webm|svg|pdf|tiff?|gif|stl)$|distribution|range ?map|\bmap\b', re.I)


def get(url):
    for pause in (3, 8, 20, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=25).read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or pause is None:
                raise
            time.sleep(pause)


def api(host, **query):
    return json.loads(get(f'https://{host}/w/api.php?' + urllib.parse.urlencode({**query, 'action': 'query', 'format': 'json', 'redirects': 1})))


def wikipedia(latin):
    page = next(iter(api('en.wikipedia.org', prop='extracts', explaintext=1, titles=latin)['query']['pages'].values()))
    print(f"## Wikipedia: {page['title']}")
    for number, section in enumerate(re.split(r'\n(?=== )', page.get('extract', 'no article'))):
        title = section.split('\n', 1)[0].strip('= ') if number else ''
        if re.search(r'references|see also|external|further reading|taxonomy|etymology|cuisine|culture', title, re.I):
            continue
        print(section.strip()[:2500] + (' [… cut]' if len(section) > 2500 else ''), '\n')
    for language in ('de', 'fr'):
        found = next(iter(api('en.wikipedia.org', prop='langlinks', lllang=language, titles=latin)['query']['pages'].values()))
        print(f"{language}: {[link['*'] for link in found.get('langlinks', [])]}")


def fishbase(latin):
    text = get(f"https://www.fishbase.se/summary/{latin.replace(' ', '-')}.html").decode('utf-8', 'replace')
    text = html.unescape(re.sub(r'<[^>]+>', ' ', re.sub(r'(?s)<(script|style).*?</\1>', '', text)))
    text = re.sub(r'\s+', ' ', text)
    print('\n## FishBase')
    for key, length in (('Environment: milieu', 500), ('Length at first maturity /', 450), ('Short description', 700), ('Biology Glossary', 900), ('Bayesian length-weight', 180)):
        at = text.find(key)
        if at >= 0:
            print('-', text[at:at + length])


def sizes(titles, width):
    pages = api('commons.wikimedia.org', titles='|'.join(titles), prop='imageinfo', iiprop='url|size|extmetadata', iiurlwidth=width)['query']['pages']
    return {page['title']: page['imageinfo'][0] for page in pages.values() if 'imageinfo' in page}


def photos(latin, folder, most):
    listed = api('commons.wikimedia.org', list='categorymembers', cmtitle='Category:' + latin.replace(' ', '_'), cmlimit=500, cmtype='file')
    titles = [member['title'] for member in listed['query']['categorymembers'] if not NOT_A_PHOTO.search(member['title'])]
    print(f'\n## Commons: {len(titles)} photos, taking at most {most}')
    # Spread over the whole list, which is sorted by name and so by photographer.
    titles = titles[::max(1, -(-len(titles) // most))]
    info = {}
    for old in folder.glob('[0-9][0-9]*.jpg'):
        old.unlink()
    for start in range(0, len(titles), 24):
        info.update(sizes(titles[start:start + 24], WIDTHS[0]))
    # Of a photo narrower than that, Commons names the original instead, which it refuses to scripts.
    for width in WIDTHS[1:]:
        narrow = [title for title, data in info.items() if data.get('thumburl') == data['url'] and data['width'] > width]
        for start in range(0, len(narrow), 24):
            info.update(sizes(narrow[start:start + 24], width))

    def load(numbered):
        number, (title, data) = numbered
        try:
            image = Image.open(io.BytesIO(get(data.get('thumburl') or data['url']))).convert('RGB')
            image.save(folder / f'{number:02d}.jpg')
            return number, title, image, data
        except Exception as error:
            return number, title, None, error

    # Few at a time: Commons refuses eager clients.
    with ThreadPoolExecutor(2) as pool:
        loaded = list(pool.map(load, enumerate(sorted(info.items()))))
    for number, title, image, data in loaded:
        if image is None:
            print(number, title, 'FAILED', data)
        else:
            print(number, title[5:], data['extmetadata'].get('LicenseShortName', {}).get('value'), data['url'], sep=' | ')
    contact_sheet([(f'{number:02d}', image) for number, _, image, _ in loaded], folder / 'sheet.png')


def contact_sheet(images, path):
    across = 6
    sheet = Image.new('RGB', (across * 260, (max(len(images) - 1, 0) // across + 1) * 190))
    draw = ImageDraw.Draw(sheet)
    for index, (name, image) in enumerate(images):
        if image is None:
            continue
        image = image.copy()
        image.thumbnail((256, 186))
        place = (index % across * 260, index // across * 190)
        sheet.paste(image, place)
        draw.text((place[0] + 4, place[1] + 4), name, fill=(255, 0, 0), stroke_width=2, stroke_fill=(255, 255, 255))
    sheet.save(path)
    print('contact sheet:', path)


def inaturalist(latin, folder, most):
    """Observers' photos, best liked first: often living fish in hand or in water, where Commons has few."""
    # By id, because a search by name also finds synonyms and similar names: "Tinca tinca" brought Symphodus tinca.
    taxa = json.loads(get('https://api.inaturalist.org/v1/taxa?' + urllib.parse.urlencode({'q': latin, 'rank': 'species'})))['results']
    taxon = next((taxon['id'] for taxon in taxa if taxon['name'].lower() == latin.lower()), None)
    if taxon is None:
        print('\n## iNaturalist: no species of exactly this name, only', ', '.join(taxon['name'] for taxon in taxa) or 'nothing')
        return
    query = urllib.parse.urlencode({'taxon_id': taxon, 'quality_grade': 'research', 'photos': 'true', 'photo_license': 'cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa',
        'order_by': 'votes', 'per_page': most})
    found = json.loads(get('https://api.inaturalist.org/v1/observations?' + query))['results']
    print(f'\n## iNaturalist: {len(found)} observations')
    for old in folder.glob('i[0-9][0-9].jpg'):
        old.unlink()
    images = []
    for observation in found:
        photo = observation['photos'][0]
        name = f'i{len(images):02d}'
        try:
            image = Image.open(io.BytesIO(get(photo['url'].replace('/square.', '/large.')))).convert('RGB')
        except Exception as error:
            print(name, 'FAILED', error)
            continue
        image.save(folder / f'{name}.jpg')
        images.append((name, image))
        print(name, photo.get('license_code'), f"https://www.inaturalist.org/observations/{observation['id']}", sep=' | ')
        time.sleep(0.5)
    if images:
        contact_sheet(images, folder / 'sheet_inaturalist.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('latin', help='scientific name, for example "Oblada melanura"')
    parser.add_argument('folder', type=Path, help='where the photos go; outside the repository')
    parser.add_argument('--most', type=int, default=48, help='most photos to load from each source')
    parser.add_argument('--only-inaturalist', action='store_true', help='add these photos to a folder that has the rest already')
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    steps = [lambda: wikipedia(options.latin), lambda: fishbase(options.latin), lambda: photos(options.latin, options.folder, options.most)]
    for step in ([] if options.only_inaturalist else steps) + [lambda: inaturalist(options.latin, options.folder, options.most)]:
        try:
            step()
        except Exception as error:  # one missing source must not cost the others
            print('FAILED:', error)


if __name__ == '__main__':
    main()
