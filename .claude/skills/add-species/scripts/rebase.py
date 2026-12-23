"""Rebases this branch onto master and settles the conflicts of lists to which both sides only added.

Every batch adds to the same registries, language files, tests and tables, so each landing meets a dozen such conflicts.
Where both sides added lines, both stay, master's first. Generated files are written anew. What is left, such as a sentence
both sides changed, is named: settle it by hand, "git add" the file, and run this again to go on.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
# What tools/items.py writes and more than one species shares.
GENERATED = re.compile(r'^(neoforge|forge)-[^/]+/src/main/resources/data/')
LANGUAGE = re.compile(r'/lang/\w+\.json$')
# With the common ancestor. Without it git moves lines that both additions share, such as a closing bracket, out of the conflict.
CONFLICT = re.compile(r'<<<<<<< [^\n]*\n(.*?)\|\|\|\|\|\|\| [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n', re.S)


def git(*arguments, check=True):
    done = subprocess.run(['git', '-c', 'merge.conflictStyle=diff3', '-c', 'core.editor=true', *arguments], cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    if check and done.returncode:
        raise SystemExit(done.stdout + done.stderr)
    return done.stdout


def rebasing():
    return any(Path(git('rev-parse', '--path-format=absolute', '--git-path', name).strip()).exists() for name in ('rebase-merge', 'rebase-apply'))


def keep_both(match):
    ours, base, theirs = match.groups()
    if not base.strip():
        return ours + theirs
    # An enumeration that got longer: "a, b);" became "a, b, c);" and "a, b, d);". Some of the brackets may belong to the
    # last entry. One side may have changed more than its end, as long as the other only added there.
    brackets = len(re.search(r'[)\]};]*\s*$', base)[0].rstrip())
    for own in range(brackets):
        cut = len(base.rstrip()) - brackets + own
        stem, end = base[:cut], base[cut:]
        for longer, other in ((theirs, ours), (ours, theirs)):
            new = added(stem, longer, end)
            if new and other.endswith(end):
                return other[:-len(end)] + new + end
    return match[0]


def added(stem, side, end):
    """What a side put between the old entries and the closing brackets. Lines may be wrapped anew; Spotless does it again later."""
    same = re.match(r'\s*' + r'\s+'.join(re.escape(word) for word in stem.split()) + '(?=,)', side)
    return side[same.end():-len(end)] if same and side.endswith(end) else None


def language(text):
    """Both sides, sorted within the conflict, as the files are; the comma after the last entry of all has to go."""

    def both(match):
        ours, base, theirs = ([line.strip().rstrip(',') for line in side.splitlines() if line.strip()] for side in match.groups())
        # A text one side has changed or removed is a decision, unless both kept what was there.
        if not set(base) <= set(ours) & set(theirs):
            return match[0]
        return ''.join(f'  {line},\n' for line in sorted(set(ours + theirs), key=lambda line: line.split('"')[1]))

    text = re.sub(r',(\s*})', r'\1', CONFLICT.sub(both, text))
    if '<<<<<<<' not in text:
        keys = [key for key, _ in json.loads(text, object_pairs_hook=lambda pairs: pairs)]
        twice = sorted({key for key in keys if keys.count(key) > 1})
        if twice:
            raise SystemExit(f'both sides added {twice}')
    return text


def settle():
    """Returns what is left for a person."""
    left = []
    for line in git('status', '--porcelain').splitlines():
        kind, name = line[:2], line[3:]
        if 'U' not in kind and kind not in ('AA', 'DD'):
            continue
        file = ROOT / name
        if GENERATED.match(name):
            git('checkout', '--ours', '--', name)
        elif kind not in ('UU', 'AA') or b'\0' in file.read_bytes():
            left.append(f'{name}: changed on one side and removed on the other, or no text')
            continue
        else:
            text = file.read_bytes().decode('utf-8')
            text = language(text) if LANGUAGE.search(name) else CONFLICT.sub(keep_both, text)
            file.write_bytes(text.encode('utf-8'))
            lines = [str(number) for number, part in enumerate(text.splitlines(), 1) if part.startswith('<<<<<<<')]
            if lines:
                left.append(f"{name}: line {', '.join(lines)}")
                continue
            print('kept both sides in', name)
        git('add', '--', name)
    if not left:
        items()
        git('add', '--', 'common/src/main/resources', 'neoforge-1.21.1/src/main/resources', 'forge-1.20.1/src/main/resources')
    return left


def items():
    subprocess.run([sys.executable, 'tools/items.py', '--names'], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onto', default='master')
    options = parser.parse_args()
    if not rebasing():
        if git('status', '--porcelain'):
            raise SystemExit('commit your changes first')
        git('rebase', options.onto, check=False)
    while rebasing():
        left = settle()
        if left:
            raise SystemExit('settle by hand, "git add", and run this again:\n' + '\n'.join(left))
        before = git('rev-parse', 'HEAD')
        error = git('rebase', '--continue', check=False)
        if rebasing() and git('rev-parse', 'HEAD') == before and not re.search(r'^(U.|.U|AA|DD) ', git('status', '--porcelain'), re.M):
            raise SystemExit('git does not go on: ' + error)
    items()
    changed = git('status', '--porcelain')
    print('\n' + git('log', '--oneline', f'{options.onto}..HEAD'))
    print(('written anew by tools/items.py, commit it:\n' + changed) if changed else 'nothing left to commit')
    print('now read "git diff ' + options.onto + ' --stat", run spotlessApply, for joined lists may be too long, then the build and the game tests on both versions')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    main()
