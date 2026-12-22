"""Writes Bedrock animation files for GeckoLib from functions of time.

The game interpolates linearly between keyframes, so a clip is sampled densely enough to keep a
sine round. Rotations are in degrees in Bedrock's convention: positive X pitches the front down,
and positive Y turns what lies behind the pivot towards the animal's left (-X in the game).
"""
import numpy as np

from meshkit import write_json


class Clip:
    def __init__(self, length, steps, loop=True):
        self.length, self.loop, self.bones = length, loop, {}
        self.times = [round(length * i / steps, 4) for i in range(steps + 1)]

    def track(self, bone, channel, function):
        """Samples function(phase), phase 0..1 over the clip, at every keyframe. With a loop the
        last keyframe repeats the first exactly."""
        keys = {}
        for i, time in enumerate(self.times):
            phase = 0.0 if self.loop and i == len(self.times) - 1 else time / self.length
            keys[f"{time:g}" if "." in f"{time:g}" else f"{time:.1f}"] = [round(float(v), 3) for v in function(phase)]
        self.bones.setdefault(bone, {})[channel] = keys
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
