"""Brings the branch of this worktree to master: check, rebase, fast-forward. Run it in the background.

Whoever is finished lands, and never waits for one who is not. Your own work is tested once. If others landed meanwhile, the
result is only built, with its unit tests; no game test is repeated for that, and their work is not tested here. If the main checkout has unfinished
changes in the same files, they get a branch of their own there. No file changes by that, and whoever works there runs this
script when they are finished, like everybody else. It stops only where you have to decide yourself; settle that and run it again.
Not for a checkout on master, where a commit is on master already.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools'))
from check import BUILT  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
MOST_ROUNDS = 6
# Whoever commits there reads this name in git's answer.
SET_ASIDE = 'unfinished-land-with-land.py'


def git(*arguments, at=ROOT, check=True):
    done = subprocess.run(['git', *arguments], cwd=at, capture_output=True, text=True, encoding='utf-8')
    if check and done.returncode:
        raise SystemExit(done.stdout + done.stderr)
    return done.stdout.strip()


def step(*command):
    if subprocess.run([sys.executable, *map(str, command)], cwd=ROOT).returncode:
        raise SystemExit('not landed; run this again when that is settled')


def include_changes():
    """What Spotless wrapped anew and tools/items.py wrote belongs to the commit it follows from."""
    if git('status', '--porcelain'):
        git('add', '-A')
        git('commit', '-q', '--amend', '--no-edit')


def checkout_of_master():
    for block in git('worktree', 'list', '--porcelain').split('\n\n'):
        lines = block.splitlines()
        if 'branch refs/heads/master' in lines:
            return Path(lines[0].removeprefix('worktree '))
    return None


def move_master(branch):
    checkout = checkout_of_master()
    if checkout is None:
        git('push', '-q', '.', f'{branch}:master')
        return
    merge = ['git', 'merge', '--ff-only', branch]
    done = subprocess.run(merge, cwd=checkout, capture_output=True, text=True, encoding='utf-8')
    if done.returncode and 'would be overwritten' in done.stderr:
        # A new branch at the same commit leaves the files and the index there as they are.
        name = next(name for name in (SET_ASIDE, *(f'{SET_ASIDE}-{i}' for i in range(2, 100))) if not git('branch', '--list', name))
        git('switch', '-q', '-c', name, at=checkout)
        git('push', '-q', '.', f'{branch}:master')
        print(f'{checkout} has unfinished changes in the same files. They are untouched, and now on the branch {name}.\n'
              'Whoever works there commits as usual and then runs land.py. Say so in your report, and to that session if you know it.')
    elif done.returncode:
        raise SystemExit(f'not landed:\n{done.stderr}')


def back_to_master(branch):
    """The main checkout stays, so it goes back to master, which now has all of the branch."""
    main_checkout = Path(git('worktree', 'list', '--porcelain').splitlines()[0].removeprefix('worktree '))
    if main_checkout == ROOT and checkout_of_master() is None:
        git('switch', '-q', 'master')
        git('branch', '-d', branch)


def changes_what_is_built():
    return bool(git('diff', '--name-only', git('merge-base', 'HEAD', 'master'), 'HEAD', '--', *BUILT))


def main():
    branch = git('branch', '--show-current')
    if branch == 'master':
        raise SystemExit('this is master already')
    # Your own work is tested once, before anything of others is mixed in. An unfinished rebase has no branch, and in that case
    # this was done before it began.
    if branch:
        if git('status', '--porcelain'):
            raise SystemExit('commit your changes first')
        if changes_what_is_built():
            step(ROOT / 'tools/check.py')
            include_changes()
    for _ in range(MOST_ROUNDS):
        if not branch or git('merge-base', 'HEAD', 'master') != git('rev-parse', 'master'):
            step(SCRIPTS / 'rebase.py')
            branch = git('branch', '--show-current')
            include_changes()
            # Together with what others landed it has to compile and pass the unit tests. The game tests are not run again.
            if changes_what_is_built():
                step(ROOT / 'tools/check.py', '--build')
                include_changes()
        if not git('log', '--oneline', 'master..HEAD'):
            raise SystemExit('nothing to land')
        if git('merge-base', 'HEAD', 'master') != git('rev-parse', 'master'):
            print('another session has landed meanwhile, once more', flush=True)
            continue
        move_master(branch)
        back_to_master(branch)
        print('landed on master:\n' + git('log', '--oneline', '-5', 'master'))
        subprocess.run([sys.executable, str(SCRIPTS / 'sessions.py'), 'leave'], cwd=ROOT)
        return
    raise SystemExit('others landed again and again; run this once more')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if len(sys.argv) > 1:
        raise SystemExit(__doc__)
    main()
