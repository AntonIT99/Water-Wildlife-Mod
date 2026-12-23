"""Collects facts and reference photos of a species: Wikipedia, FishBase and Wikimedia Commons."""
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
    across = 6
    sheet = Image.new('RGB', (across * 260, (max(len(loaded) - 1, 0) // across + 1) * 190))
    draw = ImageDraw.Draw(sheet)
    for number, title, image, data in loaded:
        if image is None:
            print(number, title, 'FAILED', data)
            continue
        print(number, title[5:], data['extmetadata'].get('LicenseShortName', {}).get('value'), data['url'], sep=' | ')
        image.thumbnail((256, 186))
        place = (number % across * 260, number // across * 190)
        sheet.paste(image, place)
        draw.text((place[0] + 4, place[1] + 4), str(number), fill=(255, 0, 0), stroke_width=2, stroke_fill=(255, 255, 255))
    sheet.save(folder / 'sheet.png')
    print('contact sheet:', folder / 'sheet.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('latin', help='scientific name, for example "Oblada melanura"')
    parser.add_argument('folder', type=Path, help='where the photos go; outside the repository')
    parser.add_argument('--most', type=int, default=48, help='most photos to load')
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    for step in (lambda: wikipedia(options.latin), lambda: fishbase(options.latin), lambda: photos(options.latin, options.folder, options.most)):
        try:
            step()
        except Exception as error:  # one missing source must not cost the others
            print('FAILED:', error)


if __name__ == '__main__':
    main()
