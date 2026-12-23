"""Compiles and starts NeoForge's bridge client, with --both also Forge's, or ends the ones it started."""
import argparse
import json
import re
import subprocess
import sys
import time

from bridge import MODULES, ROOT, Bridge

STATE = ROOT / 'build' / 'bridge-clients.json'
GRADLE = str(ROOT / 'gradlew.bat') if sys.platform == 'win32' else str(ROOT / 'gradlew')
ASSETS = (('geo', 'geo.json'), ('animations', 'animation.json'), ('textures', 'png'))


def answers(port):
    try:
        Bridge(port).call('health', post=False, timeout=2)
        return True
    except OSError:
        return False


def start(stand_in, ports, biome_mods):
    busy = [port for port in ports if answers(port)]
    if busy:
        raise SystemExit(f'ports {busy} are in use. If the client is yours, run "stop" first; if not, set WILDLIFE_PORT to another port, such as 9906')
    # Only what the game needs. Tests are for tools/check.py, and rightly fail while a model is missing.
    build = subprocess.run([GRADLE, *(f':{MODULES[port]}:classes' for port in ports), '--parallel', '--continue'], cwd=ROOT, capture_output=True, text=True, errors='replace')
    if build.returncode:
        raise SystemExit('\n'.join(line for line in (build.stdout + build.stderr).splitlines() if re.search(r'error|FAILED|expected|went wrong|>', line))[-4000:])
    started, processes = {}, {}
    for port in ports:
        module = MODULES[port]
        if stand_in:
            lend_perch(module)
        prepare(ROOT / module / 'run/bridge/options.txt')
        log = open(ROOT / module / 'build' / 'bridge-client.log', 'w')
        # Without processResources, or Gradle would take the stand-in away again.
        mods = [f'-PbiomeMods={biome_mods}'] if biome_mods else []
        process = subprocess.Popen([GRADLE, f':{module}:runClientBridge', f'-PbridgePort={port}', *mods, '-x', 'processResources'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        started[str(port)] = process.pid
        processes[port] = process
    STATE.write_text(json.dumps(started))
    for port in ports:
        while not answers(port):
            if processes[port].poll() is not None:
                raise SystemExit(f'{MODULES[port]} ended while starting, see its build/bridge-client.log')
            time.sleep(1)
        Bridge(port).ready()
        print(MODULES[port], 'is ready on', port)


def prepare(options):
    """Neither the hint on how to walk nor the menu that opens when another window comes to the front may lie over a picture."""
    lines = options.read_text(encoding='utf-8').splitlines() if options.exists() else []
    wanted = {'tutorialStep': 'none', 'pauseOnLostFocus': 'false'}
    options.parent.mkdir(parents=True, exist_ok=True)
    # The game fills in what is missing.
    options.write_text('\n'.join([line for line in lines if line.split(':')[0] not in wanted] + [f'{name}:{value}' for name, value in wanted.items()]) + '\n', encoding='utf-8')


def lend_perch(module):
    """Gives species without a model the perch's, in the build output only."""
    built = ROOT / module / 'build/resources/main/assets/waterwildlife'
    for egg in (built / 'models/item').glob('*_spawn_egg.json'):
        name = egg.name.removesuffix('_spawn_egg.json')
        targets = [built / folder / 'entity' / f'{name}.{ending}' for folder, ending in ASSETS]
        # All or none: half a model with the perch's other half would only mislead.
        if not all(target.exists() for target in targets):
            for target, (_, ending) in zip(targets, ASSETS):
                source = target.with_name(f'european_perch.{ending}').read_bytes()
                target.write_bytes(source.replace(b'european_perch', name.encode()))
            print(f'{module}: {name} borrows the perch')


def stop():
    """Asks the clients to quit. Never kills a process: it might not be ours."""
    left = []
    for port in MODULES:
        bridge = Bridge(port)
        if not answers(port):
            continue
        if not bridge.is_ours():
            print(port, 'belongs to another project, left alone')
            continue
        try:
            bridge.call('quit', timeout=20)
        except OSError:
            pass
        for _ in range(30):
            if not answers(port):
                break
            time.sleep(1)
        if answers(port):
            started = json.loads(STATE.read_text()) if STATE.exists() else {}
            left.append(f'{MODULES[port]} is STILL RUNNING, started by process {started.get(str(port))}')
        else:
            print(MODULES[port], 'has quit')
    time.sleep(3)
    if left:
        raise SystemExit('\n'.join(left))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'stop'))
    parser.add_argument('--stand-in', action='store_true', help="lend the perch's model to species that have none yet; builds without the tests")
    parser.add_argument('--both', action='store_true', help='start Forge too, for what differs between the versions')
    parser.add_argument('--biome-mods', help="other mods' biomes to load, as biome_mods in gradle.properties names them, such as biomes-o-plenty")
    options = parser.parse_args()
    start(options.stand_in, list(MODULES) if options.both else list(MODULES)[:1], options.biome_mods) if options.action == 'start' else stop()
