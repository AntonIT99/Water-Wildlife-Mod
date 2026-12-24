"""Runs the checks that this checkout still needs, and no others.

    python tools/check.py --quick    while working: compiles NeoForge and runs its unit tests, some seconds
    python tools/check.py            before a commit: both versions build, and the game tests that the change can break
    python tools/check.py --plan     only says what that would be
    python tools/check.py --build    both versions and their unit tests, no game tests; land.py uses it after a rebase
    python tools/check.py --all      everything on both versions, whatever has passed before

What has passed is remembered for each game test by the content it depends on, in the .git folder that all worktrees share.
So a test whose code is the same is not repeated, no matter who ran it. Only what you changed yourself, compared with master, is
tested: what others brought to master is their matter, even if nobody seems to have tested it.

    what differs from everything tested so far        game tests
    rules, documents, scripts                         none, and no build either
    texts, models, textures, drawing, comments        none
    species: facts, registries, loot, recipes, tags   "species" on both versions, and those that name a changed species
    a game test or its helpers                        only the tests concerned
    other shared code                                 "species" and "behaviour" on both, "cost" on NeoForge
    code or build files of one module                 all of that module

Behaviour has chance in it. One such test that fails is run once more by itself; if it passes then, it is reported as
unstable and does not stop you. A test that fails twice is a fault.
"""
import argparse
import functools
import hashlib
import io
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = '.claude/skills/add-species/scripts/pages.py'
# PAGES reads the game's font from here, which a new worktree does not have before it has compiled.
FONT = 'neoforge-1.21.1/build/moddev/artifacts/*minecraft-resources.jar'
GRADLE = str(ROOT / ('gradlew.bat' if sys.platform == 'win32' else 'gradlew'))
NEOFORGE, FORGE = MODULES = ('neoforge-1.21.1', 'forge-1.20.1')
SPECIES, BEHAVIOUR, COST = GROUPS = ('species', 'behaviour', 'cost')
JAVA = 'common/src/main/java/com/wolffsmod/waterwildlife/'
TESTS = JAVA + 'dev/WildlifeGameTests.java'
SELECTION = JAVA + 'dev/GameTestSelection.java'
# In several parts, for a class has room for some 350 species only.
FACTS = re.compile(re.escape(JAVA) + r'biology/\w*Species\.java$')
# The lists to which each species adds. Its own small class is in entity/, beside shared code such as WildAnimal and Posture.
LISTS = re.compile(re.escape(JAVA) + r'(biology/\w*Species|registry/Wildlife(Entities|Items))\.java$')
ENTITY = re.compile(re.escape(JAVA) + r'entity/(\w+)\.java$')
# A dedicated server never loads these.
UNTESTED = re.compile(re.escape(JAVA) + r'(client/|dev/BridgeHooks\.java)')
BUILD = re.compile(r'(gradle\.properties|gradle/shared\.gradle|gradle/wrapper/.*\.properties)$')
FAILED = re.compile(r'wildlifegametests\.(\w+) failed(?: at [^!]*)?! ?(.*)', re.I)
LOG = 'build/check.log'
# Not the documents, scripts and generators: what those write is in here.
BUILT = ('common', 'gradle', '*.gradle', 'gradle.properties', PAGES, *MODULES)
DAYS_TO_REMEMBER = 30


def git(*arguments, text=None):
    return subprocess.run(['git', *arguments], cwd=ROOT, input=text, capture_output=True, text=True, encoding='utf-8', check=True).stdout


def remembered():
    return Path(git('rev-parse', '--path-format=absolute', '--git-common-dir').strip()) / 'passed-checks'


def base():
    """Where your own work begins: on a branch at master, on master itself at what is pushed."""
    ours = 'master' if git('branch', '--show-current').strip() != 'master' else 'origin/master'
    found = subprocess.run(['git', 'merge-base', 'HEAD', ours], cwd=ROOT, capture_output=True, text=True)
    return found.stdout.strip() or None


def contents(commit=None):
    """Every file that matters with the hash of what it holds: now, committed or not, or in that commit."""
    if commit:
        # The same patterns as below; ls-tree knows no "*".
        lines = (line.split('\t') for line in git('-c', 'core.quotePath=false', 'ls-tree', '-r', commit).splitlines())
        return {name: entry.split()[2] for entry, name in lines if name.startswith(tuple(f'{one}/' for one in BUILT if '*' not in one)) or name in BUILT or name.endswith('.gradle')}
    names = [name for name in git('ls-files', '-co', '--exclude-standard', '--', *BUILT).splitlines() if (ROOT / name).is_file()]
    return dict(zip(names, git('hash-object', '--stdin-paths', text='\n'.join(names) + '\n').split()))


def build_key():
    """For the build, the unit tests and the pages of the guide, which depend on every one of these files as it is."""
    return 'build-' + hashlib.sha256('\n'.join(f'{name} {content}' for name, content in sorted(contents().items())).encode()).hexdigest()[:24]


# While keys() looks at a commit, its files; otherwise those of this checkout are read.
archive = None


def read(name):
    return archive.read(name).decode('utf-8').replace('\r\n', '\n') if archive else (ROOT / name).read_text(encoding='utf-8')


@functools.lru_cache(maxsize=None)
def code_of(name):
    """Without comments, which change no result."""
    text = read(name)
    return re.sub(r'(?m)^\s*//.*$', '', re.sub(r'/\*.*?\*/', '', text, flags=re.S))


def without_species(name, species):
    """The code around the entries of a list. A statement that names a species is an entry."""
    names = set(species) | {one + '_SPAWN_EGG' for one in species} | {one.title().replace('_', '') for one in species}
    return ' '.join(' '.join(part.split()) for part in re.split(r'(?<=[;{}])', code_of(name)) if not names & set(re.findall(r'\w+', part)))


def tests():
    """Every game test with its own code and that of the helpers it calls, so that a new test does not repeat the others."""
    code = re.sub(r'(?m)^import .*\n', '', code_of(TESTS))
    method = re.compile(r'^    (?:@[^\n]*\n    )*(?:public|private) static [^\n(=;]*?(\w+)\([^\n]*\n    \{\n.*?^    \}\n', re.S | re.M)
    bodies = {}
    for found in method.finditer(code):
        bodies[found[1]] = bodies.get(found[1], '') + found[0]
    rest = method.sub('', code)

    def reached(name, seen):
        seen.add(name)
        for other in set(re.findall(r'\w+', bodies[name])) & set(bodies) - seen:
            reached(other, seen)
        return seen

    return {name: ' '.join((rest + ''.join(bodies[one] for one in sorted(reached(name, set())))).split()) for name, body in bodies.items() if '@GameTest(' in body}


def groups():
    selection = read(SELECTION)
    return {group: set(re.findall(r'"(\w+)"', selection.split(f'{name} = ')[1].split(';')[0])) for group, name in ((SPECIES, 'OF_SPECIES'), (COST, 'OF_COST'))}


def keys_at(commit):
    """The same for a commit. Without one, or before these tests existed, nothing."""
    global archive
    if not commit or SELECTION not in contents(commit):
        return {}
    data = subprocess.run(['git', 'archive', '--format=zip', commit, 'common/src/main/java', *(f'{module}/src/main/java' for module in MODULES)], cwd=ROOT, capture_output=True, check=True).stdout
    archive = zipfile.ZipFile(io.BytesIO(data))
    try:
        return keys(commit)
    finally:
        archive = None
        code_of.cache_clear()


def keys(commit=None):
    """For each game test of each module a name for the content it depends on."""
    code_of.cache_clear()
    files = contents(commit)
    facts = '\n'.join(code_of(name) for name in sorted(files) if FACTS.match(name))
    species = re.findall(r'public static final FishBiology ([A-Z_]+)\s*=', facts)
    of_species, of_cost = (groups()[group] for group in (SPECIES, COST))

    def those(choose):
        return '\n'.join(f'{name} ' + (hashlib.sha256(' '.join(code_of(name).split()).encode()).hexdigest() if name.endswith('.java') else content) for name, content in sorted(files.items()) if choose(name))

    classes = {one.title().replace('_', '') for one in species}
    lists = [name for name in files if LISTS.match(name) or (found := ENTITY.match(name)) and found[1] in classes]
    shared = those(lambda name: name.startswith(JAVA) and name not in lists and name not in (TESTS, SELECTION) and not UNTESTED.match(name))
    # The class of a single species is an entry as a whole.
    shared += ''.join(without_species(name, species) for name in sorted(lists) if '/entity/' not in name)
    build = those(BUILD.search)
    entries = those(lambda name: name in lists or name.startswith('common/src/main/resources/data/'))

    def named_species(code):
        """The facts and classes of the species that a test names: changing those can change the result."""
        parts = []
        for name in sorted(set(re.findall(r'"([a-z]+(?:_[a-z]+)*)"', code))):
            found = re.search(rf'\b{name.upper()}\s*=\s*(new .*?);', facts, re.S)
            if found:
                own = f'{JAVA}entity/{name.title().replace("_", "")}.java'
                parts.append(' '.join(found[1].split()) + (code_of(own) if own in files else ''))
        return '\n'.join(parts)

    result = {}
    for module in MODULES:
        own = those(lambda name: name.startswith((f'{module}/src/main/java/', f'{module}/build.gradle', f'{module}/gradle.properties'))) + build
        data = those(lambda name: name.startswith(f'{module}/src/main/resources/data/'))
        for test, code in tests().items():
            parts = [module, test, own]
            # One of our animals costs as much in cod on both versions, so shared code is measured on one.
            if test not in of_cost or module == NEOFORGE:
                parts += [shared, code, named_species(code)]
            if test in of_species:
                parts += [entries, data]
            result[module, test] = hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:24]
    return result


def gradle(*arguments):
    """Returns whether it succeeded. What went wrong is printed, the rest is in the file."""
    log = ROOT / LOG
    log.parent.mkdir(exist_ok=True)
    with open(log, 'w', encoding='utf-8') as out:
        done = subprocess.run([GRADLE, *arguments, '--parallel', '--continue', '--console=plain'], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if done.returncode:
        lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
        if any('stop command received' in line for line in lines):
            print('Gradle was stopped from outside: run this again')
        print('\n'.join(line[:300] for line in lines if re.search(r'error:|Fehler:|FAILED$|went wrong|^> (?!Task |Run with|Get more|Process )|^\s+.*(expected|Error)', line))[-4000:], f'\nall of it: {log}')
    return done.returncode == 0


def failures(module, since):
    """By name, from the log: Gradle reports success even if the server never started."""
    log = ROOT / module / 'run/gametest/logs/latest.log'
    text = log.read_text(encoding='utf-8', errors='replace') if log.exists() and log.stat().st_mtime >= since else ''
    if not re.search(r'All \d+ required tests passed|\d+ required tests failed', text):
        raise SystemExit(f'{module}: the game tests did not run to their end, see {log}')
    for cost in re.findall(r'\d+ animals around .*', text):
        print(f'{module}: {cost}')
    return {name.lower(): why for name, why in FAILED.findall(text)}


def run(selection, *others):
    """Runs the tests side by side on both versions. Returns whether all other tasks succeeded, and the failed tests by module."""
    since = time.time() - 1
    chosen = [part for module, names in selection.items() for part in (f':{module}:runGameTestServer', f'-PgameTests.{module}={",".join(sorted(names))}')]
    succeeded = gradle(*others, *chosen)
    log = (ROOT / LOG).read_text(encoding='utf-8', errors='replace')
    built = succeeded or not [task for task in re.findall(r'^> Task (\S+) FAILED', log, re.M) if not task.endswith(':runGameTestServer')]
    if not succeeded and ':runGameTestServer' not in log:
        raise SystemExit(1)
    return built, {module: found for module in selection if (found := failures(module, since))}


def describe(needed, before):
    known = groups()
    for module, names in needed.items():
        of = {group: names & known[group] for group in known}
        of[BEHAVIOUR] = names - of[SPECIES] - of[COST]
        print(f'{module}: {len(names)} of {sum(one == module for one, _ in before)} game tests needed', ', '.join(f'{len(of[group])} {group}' for group in GROUPS if of[group]))
    if not needed:
        print('no game tests needed: you changed nothing they test, or it has passed them before')
    sys.stdout.flush()


def pages():
    """Some seconds for the field guide in all languages."""
    done = subprocess.run([sys.executable, PAGES], cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    if done.returncode or ' 0 pages too long' not in done.stdout:
        raise SystemExit(done.stdout + done.stderr)


def build_only():
    folder = remembered()
    if (folder / build_key()).exists():
        print('this was built and tested before')
        return
    if not gradle('spotlessApply', *without_font()):
        raise SystemExit(1)
    build = build_key()
    pages()
    if not gradle('build'):
        raise SystemExit('the build or its unit tests failed')
    folder.mkdir(exist_ok=True)
    (folder / build).touch()
    print('build and unit tests of both versions passed')


def without_font():
    return [] if any(ROOT.glob(FONT)) else [f':{NEOFORGE}:classes']


def check(everything, plan):
    folder = remembered()
    is_built = not everything and (folder / build_key()).exists()
    if not plan and not is_built and not gradle('spotlessApply', *without_font()):
        raise SystemExit(1)
    before = keys()
    others = {} if everything else keys_at(base())
    needed = {
        module: {test for one, test in before if one == module and (everything or before[one, test] != others.get((one, test)) and not (folder / before[one, test]).exists())}
        for module in MODULES}
    needed = {module: names for module, names in needed.items() if names}
    describe(needed, before)
    if is_built and not needed:
        print('and no build: only what no build reads has changed')
        return
    if plan:
        return
    build = build_key()
    pages()
    built, failed = run(needed, 'build') if needed else (gradle('build'), {})
    if keys() != before or build_key() != build:
        raise SystemExit('files were changed meanwhile: run this again')
    folder.mkdir(exist_ok=True)
    if built:
        (folder / build).touch()
    for module, names in needed.items():
        for test in names:
            if test.lower() not in failed.get(module, {}):
                (folder / before[module, test]).touch()
    for old in folder.iterdir():
        if old.stat().st_mtime < time.time() - DAYS_TO_REMEMBER * 86400:
            old.unlink(missing_ok=True)
    for module, found in failed.items():
        print('\n'.join(f'{module}: {name} failed: {why}' for name, why in found.items()), flush=True)
    # The facts of a species are right or wrong, so those tests get no second try.
    certain = {name.lower() for name in groups()[SPECIES]}
    if not built or any(certain & set(found) for found in failed.values()):
        raise SystemExit('the build or its unit tests failed' if not built else 1)
    if failed:
        again = run({module: list(found) for module, found in failed.items()})[1]
        if again:
            raise SystemExit(f'failed twice, so this is a fault: {again}')
        for module, found in failed.items():
            for test in needed[module]:
                if test.lower() in found:
                    (folder / before[module, test]).touch()
        print('UNSTABLE, passed alone at the second try. Report it, and mend the test if your change concerns it:', ', '.join(sorted({name for found in failed.values() for name in found})))
    print(('build, unit tests and the needed game tests' if needed else 'build and unit tests') + ' of both versions passed')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--quick', action='store_true', help='only NeoForge, without the game')
    parser.add_argument('--all', action='store_true', help='also what has passed before')
    parser.add_argument('--build', action='store_true', help='both versions, without the game')
    parser.add_argument('--plan', action='store_true', help='run nothing')
    options = parser.parse_args()
    if options.quick:
        if not gradle(f':{NEOFORGE}:test'):
            raise SystemExit(1)
        print('NeoForge compiles and its unit tests passed; both versions are still to be checked before the commit')
    elif options.build:
        build_only()
    else:
        check(options.all, options.plan)
