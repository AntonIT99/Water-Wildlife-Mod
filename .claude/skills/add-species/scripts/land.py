"""Brings the branch of this worktree to master: rebase, check, fast-forward. Run it in the background.

There is no queue. If another session lands while this one is checking, it starts over, and that is short: tools/check.py
repeats only what the other's change concerns. It stops where a person has to decide; settle that and run it again.
Not for the main checkout on master, where a commit is on master already.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parent
MOST_ROUNDS = 6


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


def main():
    branch = git('branch', '--show-current')
    if branch == 'master':
        raise SystemExit('this is master already')
    for _ in range(MOST_ROUNDS):
        # An unfinished rebase has no branch, and rebase.py goes on with it.
        if not branch or git('merge-base', 'HEAD', 'master') != git('rev-parse', 'master'):
            if branch and git('status', '--porcelain'):
                raise SystemExit('commit your changes first')
            step(SCRIPTS / 'rebase.py')
            branch = git('branch', '--show-current')
            include_changes()
        elif git('status', '--porcelain'):
            raise SystemExit('commit your changes first')
        if not git('log', '--oneline', 'master..HEAD'):
            raise SystemExit('nothing to land')
        step(ROOT / 'tools/check.py')
        include_changes()
        if git('merge-base', 'HEAD', 'master') != git('rev-parse', 'master'):
            print('another session has landed meanwhile, once more', flush=True)
            continue
        main_checkout = checkout_of_master()
        if main_checkout is None:
            git('push', '.', f'{branch}:master')
        else:
            # Unfinished work of others there does no harm, as long as it is in other files: git refuses if not.
            done = subprocess.run(['git', 'merge', '--ff-only', branch], cwd=main_checkout, capture_output=True, text=True, encoding='utf-8')
            if done.returncode:
                raise SystemExit(f'not landed, because {main_checkout} has unfinished changes in the same files. Do not wait: keep the branch {branch} and tell the user.\n{done.stderr}')
        print('landed on master:\n' + git('log', '--oneline', '-5', 'master'))
        subprocess.run([sys.executable, str(SCRIPTS / 'sessions.py'), 'leave'], cwd=ROOT)
        return
    raise SystemExit('others landed again and again; run this once more')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if len(sys.argv) > 1:
        raise SystemExit(__doc__)
    main()
