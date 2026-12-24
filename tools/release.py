"""Publishes mod_version on GitHub, CurseForge and Modrinth. Made for .github/workflows/release.yml.

    python tools/release.py check      is everything there that the release needs, and does it have to be built?
    python tools/release.py publish    the GitHub release with both jars, then the uploads that were asked for

It takes its settings from the environment: GITHUB_REPOSITORY, GITHUB_SHA, DRY_RUN, CURSEFORGE, MODRINTH, RETRY_UNCONFIRMED and
the tokens CURSEFORGE_API_TOKEN and MODRINTH_API_TOKEN. Without DRY_RUN=false it only shows what it would do. Needs an
authenticated gh.

The jars go to GitHub first, and the other sites get them from there if a run is repeated: all three have the same files.
Neither site can be asked safely whether a file has arrived, so every upload is noted as a status of the released commit.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('neoforge-1.21.1', 'forge-1.20.1')
LOADERS = {'neoforge': 'NeoForge', 'forge': 'Forge'}
# What CurseForge shows as fitting: the Java of that Minecraft, and for 1.20.1 also the newer one that many use.
JAVA = {'1.21.1': ['Java 21'], '1.20.1': ['Java 17', 'Java 21']}
GECKOLIB_ON_CURSEFORGE = 'geckolib'
GECKOLIB_ON_MODRINTH = '8BmcQJ2H'
SITES = {'curseforge': 'CurseForge', 'modrinth': 'Modrinth'}
PROJECT_ID = {'curseforge': r'[1-9]\d*', 'modrinth': r'[A-Za-z0-9]{8}'}


class Failure(Exception):
    """Something the person who releases has to settle."""


class Rejected(Failure):
    """The site has refused the file, so it is certain that it is not there."""


def properties(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    return dict((part.strip() for part in line.split('=', 1)) for line in lines if '=' in line and not line.startswith('#'))


def switched_on(name, default='false'):
    return os.environ.get(name, default) == 'true'


def gh(*arguments, missing_is_none=False):
    done = subprocess.run(['gh', *arguments], capture_output=True, text=True, encoding='utf-8')
    if done.returncode:
        if missing_is_none and 'HTTP 404' in done.stderr:
            return None
        raise Failure(f'gh {arguments[0]} {arguments[1]}: {done.stderr.strip()}')
    return done.stdout


def changelog(version):
    """The notes of this version, all of changelogs/<version>.md."""
    file = ROOT / 'changelogs' / f'{version}.md'
    if not file.is_file():
        raise Failure(f'changelogs/{version}.md is missing.')
    text = file.read_text(encoding='utf-8').strip()
    heading, _, notes = text.partition('\n')
    if not heading.startswith('# ') or not heading.endswith(f' {version}') or not notes.strip():
        raise Failure(f'changelogs/{version}.md has to begin with a heading that ends in {version}, with the notes below it.')
    # The sites show a wrapped line as a line break, so each paragraph and each point becomes one line.
    return re.sub(r'(?<!\n)\n[ ]*(?![\s*#|>-])', ' ', text) + '\n'


class Jar:
    def __init__(self, module, mod):
        facts = properties(ROOT / module / 'gradle.properties')
        self.minecraft = facts['minecraft_version']
        self.loader = facts['loader_name']
        self.name = f"{mod['mod_id']}-{self.loader}-{self.minecraft}-{mod['mod_version']}.jar"
        self.built = ROOT / module / 'build/libs' / self.name


def curseforge_request(jar, mod, notes):
    metadata = {
        'changelog': notes,
        'changelogType': 'markdown',
        'displayName': f"[{jar.minecraft}] {mod['mod_display_name']} {mod['mod_version']}",
        'gameVersionNames': [jar.minecraft, LOADERS[jar.loader], 'Client', 'Server', *JAVA[jar.minecraft]],
        'releaseType': 'release',
        'relations': {'projects': [{'slug': GECKOLIB_ON_CURSEFORGE, 'type': 'requiredDependency'}]},
    }
    url = f"https://minecraft.curseforge.com/api/projects/{mod['curseforge_project_id']}/upload-file"
    return url, 'X-Api-Token', 'metadata', metadata


def modrinth_request(jar, mod, notes):
    metadata = {
        'name': f"{mod['mod_display_name']} {mod['mod_version']}",
        # One project holds both Minecraft versions, so the number names them.
        'version_number': f"{jar.minecraft}-{mod['mod_version']}",
        'changelog': notes,
        'dependencies': [{'project_id': GECKOLIB_ON_MODRINTH, 'dependency_type': 'required'}],
        'game_versions': [jar.minecraft],
        'version_type': 'release',
        'loaders': [jar.loader],
        'featured': False,
        'status': 'listed',
        'project_id': mod['modrinth_project_id'],
        'file_parts': ['file'],
        'primary_file': 'file',
    }
    return 'https://api.modrinth.com/v2/version', 'Authorization', 'data', metadata


REQUESTS = {'curseforge': curseforge_request, 'modrinth': modrinth_request}


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would take the token along to another address."""

    def redirect_request(self, *_):
        return None


def send(site, jar, content, mod, notes, token):
    """Uploads one file and returns the id it got. Neither the answer nor the error text is printed: they could hold the token."""
    url, token_header, part, metadata = REQUESTS[site](jar, mod, notes)
    boundary = uuid.uuid4().hex
    body = b''.join((
        f'--{boundary}\r\nContent-Disposition: form-data; name="{part}"\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'.encode(),
        json.dumps(metadata).encode(),
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{jar.name}"\r\n'
        'Content-Type: application/java-archive\r\n\r\n'.encode(),
        content,
        f'\r\n--{boundary}--\r\n'.encode(),
    ))
    request = urllib.request.Request(url, body, method='POST', headers={
        token_header: token, 'Content-Type': f'multipart/form-data; boundary={boundary}', 'User-Agent': 'mod-release-script'})
    try:
        with urllib.request.build_opener(NoRedirects).open(request, timeout=180) as response:
            identity = json.load(response)['id']
    except urllib.error.HTTPError as error:
        problem = f'{SITES[site]} answered HTTP {error.code}'
        raise (Rejected if 400 <= error.code < 500 and error.code != 408 else Failure)(problem) from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Failure(f'{SITES[site]} gave no usable answer ({type(error).__name__})') from None
    return identity


class Release:
    def __init__(self):
        self.mod = properties(ROOT / 'gradle.properties')
        self.version = self.mod['mod_version']
        self.tag = f'v{self.version}'
        self.notes = changelog(self.version)
        self.jars = [Jar(module, self.mod) for module in MODULES]
        self.repository = os.environ['GITHUB_REPOSITORY']
        self.dry_run = switched_on('DRY_RUN', 'true')
        self.sites = [site for site in SITES if switched_on(site.upper())]
        # Drafts are not found by their tag.
        self.published = gh('api', f'repos/{self.repository}/releases/tags/{self.tag}', missing_is_none=True) is not None
        reference = gh('api', f'repos/{self.repository}/commits/{self.tag}', missing_is_none=True) if self.published else None
        self.commit = json.loads(reference)['sha'] if reference else os.environ['GITHUB_SHA']
        self.uploads = self.recorded() if self.published else {}

    def recorded(self):
        answer = json.loads(gh('api', f'repos/{self.repository}/commits/{self.commit}/status?per_page=100'))
        return {status['context']: status['state'] for status in answer['statuses']}

    def record(self, context, state, description):
        gh('api', '--silent', '--method', 'POST', f'repos/{self.repository}/statuses/{self.commit}',
           '-f', f'context={context}', '-f', f'state={state}', '-f', f'description={description}')

    def check(self):
        problems = []
        for site in self.sites:
            if not re.fullmatch(PROJECT_ID[site], self.mod.get(f'{site}_project_id', '')):
                problems.append(f'{site}_project_id in gradle.properties does not name a {SITES[site]} project.')
            if not os.environ.get(f'{site.upper()}_API_TOKEN'):
                problems.append(f'The repository secret {site.upper()}_API_TOKEN is missing.')
        if not self.published and gh('api', f'repos/{self.repository}/git/ref/tags/{self.tag}', missing_is_none=True):
            problems.append(f'The tag {self.tag} exists without a release. Delete it, or raise mod_version.')
        if self.published and all(self.uploads.get(self.context(site, jar)) == 'success' for site in self.sites for jar in self.jars):
            problems.append(f'{self.version} is already published everywhere you ticked. Raise mod_version for a new release.')
        for problem in problems:
            print(f"::{'warning' if self.dry_run else 'error'}::{problem}")
        print(f"{self.version}: {'on GitHub already, its jars are used' if self.published else 'new, will be built'}")
        if 'GITHUB_OUTPUT' in os.environ:
            with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
                output.write(f"version={self.version}\nbuild={'false' if self.published else 'true'}\n")
        return not problems or self.dry_run

    def context(self, site, jar):
        return f'release-upload/{site}/{jar.name}'

    def publish(self):
        results = []
        with tempfile.TemporaryDirectory() as directory:
            if self.published:
                gh('release', 'download', self.tag, '--repo', self.repository, '--pattern', '*.jar', '--dir', directory)
                files = {jar: Path(directory, jar.name) for jar in self.jars}
            else:
                files = {jar: jar.built for jar in self.jars}
            contents = {}
            for jar, file in files.items():
                if not file.is_file():
                    raise Failure(f'{file} is missing.')
                contents[jar] = file.read_bytes()
            results.append(('GitHub', ', '.join(jar.name for jar in self.jars), self.on_github(files)))
        for site in self.sites:
            for jar in self.jars:
                results.append((SITES[site], jar.name, self.on_site(site, jar, contents[jar])))
        self.report(results)
        return not any(result.startswith('FAILED') for _, _, result in results)

    def on_github(self, files):
        if self.published:
            return 'already there'
        if self.dry_run:
            print(f'--- Notes of {self.tag} ---\n{self.notes}')
            return 'would be released'
        with tempfile.TemporaryDirectory() as directory:
            notes = Path(directory, 'notes.md')
            notes.write_text(self.notes, encoding='utf-8')
            # gh fills a draft first and publishes it, which also creates the tag, once both jars have arrived.
            gh('release', 'create', self.tag, *map(str, files.values()), '--repo', self.repository, '--target', self.commit,
               '--title', f"{self.mod['mod_display_name']} {self.version}", '--notes-file', str(notes))
        return 'released'

    def on_site(self, site, jar, content):
        context = self.context(site, jar)
        before = self.uploads.get(context)
        if before == 'success':
            return 'already there'
        if before in ('pending', 'error') and not switched_on('RETRY_UNCONFIRMED'):
            return f'FAILED: an earlier upload may have arrived. Look on {SITES[site]}, and tick retry_unconfirmed if it is not there'
        if self.dry_run:
            url, _, _, metadata = REQUESTS[site](jar, self.mod, self.notes)
            print(f"--- {jar.name} to {url} ---\n{json.dumps({**metadata, 'changelog': '(as above)'}, indent=2)}")
            return 'would be uploaded'
        try:
            # Written first: if the runner stops in the middle, the next run knows that the file may have arrived.
            self.record(context, 'pending', 'Upload started')
            try:
                identity = send(site, jar, content, self.mod, self.notes, os.environ[f'{site.upper()}_API_TOKEN'].strip())
            except Rejected:
                self.record(context, 'failure', 'Refused by the site')
                raise
            except Failure:
                self.record(context, 'error', 'Outcome unknown, look on the site')
                raise
            self.record(context, 'success', f'Accepted as {identity}')
            return f'accepted as {identity}'
        except Failure as failure:
            # The other files can still arrive.
            return f'FAILED: {failure}'

    def report(self, results):
        lines = [f"### {self.mod['mod_display_name']} {self.version}{' (dry run)' if self.dry_run else ''}", '',
                 '| Site | File | Result |', '| --- | --- | --- |', *(f'| {" | ".join(result)} |' for result in results)]
        print('\n'.join(lines))
        if 'GITHUB_STEP_SUMMARY' in os.environ:
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
                summary.write('\n'.join(lines) + '\n')


def main():
    if sys.argv[1:] not in (['check'], ['publish']):
        raise SystemExit(__doc__)
    try:
        if not getattr(Release(), sys.argv[1])():
            raise SystemExit(1)
    except Failure as failure:
        print(f'::error::{failure}')
        raise SystemExit(1) from None


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
