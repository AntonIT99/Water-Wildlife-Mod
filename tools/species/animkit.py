"""Writes Bedrock animation files for GeckoLib from functions of time.

The game interpolates linearly between keyframes, so a clip is sampled densely enough to keep a
sine round. GeckoLib searches them one by one, for every fish and frame, so those that would hardly be
missed are left out again. Rotations are in degrees in Bedrock's convention: positive X pitches the front down,
and positive Y turns what lies behind the pivot towards the animal's left (-X in the game).
"""
import numpy as np

from meshkit import write_json

# How far leaving out keyframes may move a bone: degrees, units, share of its size.
TOLERANCE = {"rotation": 0.2, "position": 0.003, "scale": 0.005}


def sparse(times, values, limit):
    """Which keyframes are enough to stay within `limit` of all of them. Takes away one at a time,
    always the one that is missed least; the first and the last stay."""
    times, values, kept = np.asarray(times, float), np.asarray(values, float), list(range(len(times)))

    def missed(i):
        a, b = kept[i - 1], kept[i + 1]
        share = ((times[a:b + 1] - times[a]) / (times[b] - times[a]))[:, None]
        return np.abs(values[a:b + 1] - values[a] - share * (values[b] - values[a])).max()

    while len(kept) > 2:
        error, i = min((missed(i), i) for i in range(1, len(kept) - 1))
        if error > limit:
            break
        del kept[i]
    return kept


class Clip:
    def __init__(self, length, steps, loop=True):
        self.length, self.loop, self.bones = length, loop, {}
        self.times = [round(length * i / steps, 4) for i in range(steps + 1)]

    def track(self, bone, channel, function):
        """Samples function(phase), phase 0..1 over the clip, and keeps the keyframes that matter. With a
        loop the last keyframe repeats the first exactly."""
        values = []
        for i, time in enumerate(self.times):
            phase = 0.0 if self.loop and i == len(self.times) - 1 else time / self.length
            values.append([round(float(v), 3) for v in function(phase)])
        kept = [(self.times[i], values[i]) for i in sparse(self.times, values, TOLERANCE[channel])]
        self.bones.setdefault(bone, {})[channel] = {f"{time:g}" if "." in f"{time:g}" else f"{time:.1f}": value for time, value in kept}
        return self

    def rotate(self, bone, function):
        return self.track(bone, "rotation", function)

    def hold(self, bone, channel, value):
        return self.track(bone, channel, lambda phase: value)

    def json(self):
        return {"loop": self.loop, "animation_length": self.length, "bones": self.bones}


def sine(phase, cycles=1.0, lag=0.0):
    """Sine of the phase of a clip; `lag` in degrees delays it."""
    return np.sin(2 * np.pi * cycles * phase - np.radians(lag))


def yaw_wave(clip, chain, cycles=1.0):
    """A wave travelling down a chain of bones: (bone, amplitude in degrees, lag in degrees)."""
    for bone, amplitude, lag in chain:
        clip.rotate(bone, lambda phase, a=amplitude, l=lag: (0, a * sine(phase, cycles, l), 0))
    return clip


def write(path, name, clips):
    write_json(path, {"format_version": "1.8.0", "animations": {f"animation.{name}.{key}": clip.json() for key, clip in clips.items()}})
