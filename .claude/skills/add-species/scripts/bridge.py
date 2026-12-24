"""Talks to a client started with runClientBridge. Imported by the other scripts."""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import sessions

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = Path(__file__).resolve().parents[4]
# Sessions side by side need a port each, or one drives the other's client: sessions.py gave this worktree one. Forge takes the next.
PORT = int(os.environ.get('WILDLIFE_PORT') or sessions.port())
MODULES = {PORT: 'neoforge-1.21.1', PORT + 1: 'forge-1.20.1'}


class Bridge:
    def __init__(self, port):
        self.base = f'http://127.0.0.1:{port}/'
        self.name = MODULES[port].split('-')[0]
        self.run = ROOT / MODULES[port] / 'run' / 'bridge'

    def call(self, path, post=True, timeout=120, **query):
        url = self.base + path + ('?' + urllib.parse.urlencode(query) if query else '')
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, method='POST' if post else 'GET', data=b'' if post else None), timeout=timeout).read()
        except urllib.error.HTTPError as error:
            data = error.read()
        try:
            return json.loads(data)
        except ValueError:
            return data.decode(errors='replace')

    def is_ours(self):
        """Whether the client of this checkout answers. That of another project, or of another worktree, may hold the port."""
        try:
            log = self.log()
            return f'listening on {self.base[:-1]}' in log and 'Test Bridge stopped' not in log and 'waterwildlife' in str(self.call('sources', post=False, timeout=3))
        except OSError:
            return False

    def ready(self, seconds=180):
        for _ in range(seconds):
            try:
                if self.call('health', post=False, timeout=2).get('clientReady'):
                    if not self.is_ours():
                        raise SystemExit(f'{self.base} belongs to another project or worktree')
                    return
            except (OSError, AttributeError):
                pass
            time.sleep(1)
        raise SystemExit(f'no client at {self.base}')

    def world(self, **options):
        """A fresh creative world, once the player is in it."""
        self.ready()
        self.call('leave')
        self.call('world', gamemode='creative', difficulty='peaceful', recreate='true', **options)
        for _ in range(60):
            answer = self.command('time set noon')
            if isinstance(answer, dict) and answer.get('ok'):
                self.wait(20)
                self.command('gamerule doDaylightCycle false', 'weather clear')
                return
            time.sleep(1)
        raise SystemExit(f'no player in the world: {answer}')

    def command(self, *commands):
        for command in commands:
            answer = self.call('command', command=command)
        return answer

    def wait(self, ticks):
        self.call('wait', ticks=ticks)

    def pass_time(self, ticks):
        """Lets the game live through so many ticks, as fast as the computer can where Minecraft has /tick."""
        if self.name != 'neoforge':
            self.wait(ticks)
            return
        # The answer is only in the chat, and the chat only in the log.
        self.command('gamerule sendCommandFeedback true')
        before = len(self.log())
        self.command(f'tick sprint {ticks}')
        for _ in range(ticks // 5 + 1):
            self.wait(5)
            if 'ticks per second' in self.log()[before:]:
                break
        # Until the client has been told where everything is now.
        self.wait(10)

    def shot(self, name):
        return self.call('screenshot', name=name)

    def state(self):
        return self.call('state', post=False, sources='waterwildlife', vanilla='false')['sources']['waterwildlife']

    def log(self):
        """All the running client has written, or the last one if none runs. Not latest.log, which begins anew at midnight too: debug.log does so only with a new client."""
        return (self.run / 'logs' / 'debug.log').read_text(encoding='utf-8', errors='replace')


def facts(species):
    """Latin name, model, smallest and largest length in cm, shoal size, mouth height, how far tentacles hang below, and from what to what
    length it has the colours of the young or None, as biology/Species states them."""
    parts = sorted((ROOT / 'common/src/main/java/com/wolffsmod/waterwildlife/biology').glob('*Species.java'))
    text = '\n'.join(part.read_text(encoding='utf-8') for part in parts)
    found = re.search(r'\b' + species.upper() + r'\s*=\s*new FishBiology\((.*?)\);', text, re.S)
    if not found:
        raise SystemExit(f'{species} is not in biology/Species')
    values = [value.strip() for value in found[1].split(',')]
    hanging = re.search(r'withTentacles\(([\d.]+)', found[0])
    young = re.search(r'withYoungColours\(([\d.]+), ([\d.]+)', text[found.start():text.index('\n\n', found.start())])
    return values[0].strip('"'), float(values[1]), float(values[3]), float(values[4]), int(values[10]), float(values[15]), float(hanging[1]) if hanging else 0.0, (float(young[2]), float(young[1])) if young else None
