"""Shows which sessions work on this project and gives each a port of its own.

Every worktree has one small file in the shared .git folder, which it alone writes:

  join    before the first agent starts: says what you add, refuses species another session has, gives you a port
  list    who works on what
  leave   when your work is given up; land.py does it after landing
"""
import argparse
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FIRST_PORT = 9896


def git(*arguments):
    return subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', check=True).stdout.strip()


def folder():
    return Path(git('rev-parse', '--path-format=absolute', '--git-common-dir')) / 'species-sessions'


def everyone():
    """Those whose worktree is still there."""
    found = []
    for file in sorted(folder().glob('*.json')):
        entry = json.loads(file.read_text(encoding='utf-8'))
        if Path(entry['path']).exists():
            found.append(entry)
        else:
            file.unlink(missing_ok=True)
    return sorted(found, key=lambda entry: entry['path'])


def mine(entries):
    return next((entry for entry in entries if Path(entry['path']) == ROOT), None)


def write(entry):
    folder().mkdir(exist_ok=True)
    name = re.sub(r'\W+', '-', entry['path']).strip('-')
    # In one go, so that nobody reads half a file.
    new = folder() / (name + '.new')
    new.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding='utf-8')
    new.replace(folder() / (name + '.json'))


def port():
    """The one this worktree was given, or the usual one for a session that works alone."""
    entry = mine(everyone())
    return entry['port'] if entry else FIRST_PORT


def free(number):
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(('127.0.0.1', number)) != 0


def join(about, species, shared):
    others = [entry for entry in everyone() if Path(entry['path']) != ROOT]
    # On master, because a worktree that joins late has its own species already.
    there = {Path(name).name.split('.')[0] for name in git('ls-tree', '--name-only', 'master', 'common/src/main/resources/assets/waterwildlife/geo/entity/').splitlines()}
    old = mine(everyone())
    for name in species:
        for other in others:
            if name in other['species']:
                raise SystemExit(f"{name} is being added by \"{other['about']}\" in {other['path']}: choose another species, or ask that session")
        if name in there:
            raise SystemExit(f'{name} is in the mod already')
    main = Path(git('worktree', 'list', '--porcelain').splitlines()[0].removeprefix('worktree ')) == ROOT
    if main and others:
        raise SystemExit('other sessions are at work, so take a worktree of your own; unfinished work in the main checkout could keep them from landing:\n' + '\n'.join(map(describe, others)))
    taken = {entry['port'] for entry in others}
    number = old['port'] if old else next(number for number in range(FIRST_PORT, FIRST_PORT + 100, 2) if number not in taken and free(number) and free(number + 1))
    # "turn" is for worktrees that still have the version of this script with a queue.
    write({'path': str(ROOT), 'about': about, 'species': species, 'shared': shared, 'port': number, 'turn': None})
    print(f'your port is {number}, Forge {number + 1}; the scripts take it by themselves')
    show()


def describe(entry):
    shared = f" | also changes: {entry['shared']}" if entry['shared'] else ''
    return f"- {entry['about']}: {', '.join(entry['species'])}{shared} | port {entry['port']} | {entry['path']}"


def show():
    entries = everyone()
    print('\n'.join(map(describe, entries)) or 'nobody has joined')
    known = {Path(entry['path']) for entry in entries}
    for line in git('worktree', 'list').splitlines()[1:]:
        if Path(line.split('  ')[0].strip()) not in known:
            print('- has not joined:', line)


def leave():
    for file in folder().glob('*.json'):
        if Path(json.loads(file.read_text(encoding='utf-8'))['path']) == ROOT:
            file.unlink()
    show()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('join', 'list', 'leave'))
    parser.add_argument('--about', default='', help='for join: a few words, such as "European fresh water"')
    parser.add_argument('--species', default='', type=lambda names: [name for name in names.split(',') if name], help='for join: the ids, comma-separated')
    parser.add_argument('--shared', default='', help='for join: shared code you change, such as "fish that rest at night"; join again when that changes')
    options = parser.parse_args()
    if options.action == 'join' and not options.about:
        parser.error('join needs --about')
    {'join': lambda: join(options.about, options.species, options.shared), 'list': show, 'leave': leave}[options.action]()
