"""Melon comb jelly (Beroe cucumis), 10 cm long: a flattened sack of milky rose jelly, nearly all of it mouth and gullet, without
tentacles or lobes. Eight rows of comb plates run from its narrow end three quarters of the way to the lips and break the
light into rainbow colours. In the dark it shines along them.

It stands upright with the mouth at the top, because it swims mouth ahead and the game tips it over into the direction in which it swims.

    python tools/species/melon_comb_jelly.py
"""
import math

import numpy as np
from PIL import Image

import animkit
import meshkit
from meshkit import Mesh
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME, HEIGHT, DENSITY = "melon_comb_jelly", 1.6, 60  # texels to the unit
WIDTH, TALL = 256, 128

# Height, half the width and half the depth of every ring, as shares of the height of the animal; the lowest is the pole.
RINGS = [(0.0, 0.0, 0.0), (0.028, 0.102, 0.084), (0.120, 0.186, 0.149), (0.315, 0.249, 0.190), (0.510, 0.274, 0.203),
         (0.665, 0.279, 0.198), (0.805, 0.267, 0.172), (0.920, 0.236, 0.108), (1.0, 0.196, 0.046)]
# Below ring 4 the body is one stiff part and above it another; above ring 6 it is two lips, hinged on the axis of the animal.
BELOW, JOINT, HINGE, LIPS = 3, 4, 6, 8
ROW_FROM, ROW_TO = 1, 6      # the rings between which a row of combs runs
FAR_RINGS = (0, 2, 3, 4, 6, 8)
INNER = [(1.0, 1.0, 1.0), (0.915, 0.90, 0.72), (0.620, 0.80, 0.62)]  # height, and the shares of width and depth of the body there
LIFT = 0.013                 # of the combs above the skin

GORE_AT, SLEEVE_AT, INNER_AT, STRIP_AT = (2, 2), (173, 2), (174, 46), (173, 96)
STRIP, STRIP_KINDS = 5, 4    # texels across a row, and how many rows differ


def measures(ring):
    """Height, half the width and half the depth of a ring, in units."""
    return np.array(RINGS[ring]) * HEIGHT


def point(ring, turn, grow=1.0, shape=None):
    """A point of the skin. `turn` counts eighths of the way round: the rows of combs lie at the halves, and at whole numbers
    the middle between two of them. The rows ride on low ribs, as on the animal."""
    height, wide, deep = measures(ring) if shape is None else shape
    a = turn * math.tau / 8
    rib = 1.0 + 0.016 * -math.cos(math.tau * turn)
    x, z = wide * grow * rib * math.sin(a), -deep * grow * rib * math.cos(a)
    # The lips are no straight cut: they sink towards the corners of the mouth and are a little wavy.
    share = max(0.0, (height / HEIGHT - 0.80) / 0.20)
    height -= HEIGHT * share * (0.050 * math.sin(a) ** 2 + 0.011 * math.sin(3 * a + 1.0))
    z += HEIGHT * share * 0.014 * math.sin(2.2 * x / (0.21 * HEIGHT))
    return np.array([x, height, z])


def gore(k):
    """How far the skin of an eighth reaches to both sides of its row at every ring, in units, and how far up its row every ring lies."""
    middle = [point(r, k + 0.5) for r in range(len(RINGS))]
    way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(middle, middle[1:])])])
    reach = [[np.linalg.norm(point(r, k + 0.5 + side / 2) - middle[r]) for side in (-1, 1)] for r in range(len(RINGS))]
    return np.array(reach), way


GORES = [gore(k) for k in range(8)]
# All eight are painted on one scale, so that a ring lies in one line on the texture.
WAY = np.mean([way for _, way in GORES], axis=0)


# The joint lies between two lines of texels, or the last one of the part below would show again above it.
GORE_AT = (GORE_AT[0], GORE_AT[1] + -(GORE_AT[1] + (WAY[-1] - WAY[JOINT]) * DENSITY) % 1)


def row_of(k, first, left):
    """The column on the texture of the row in the middle of eighth `k`, when those from `first` on lie side by side with three free texels between them."""
    sides = [reach.max(axis=0) * DENSITY for reach, _ in GORES]
    return round(left + sum(sides[i].sum() + 3 for i in range(first, k)) + sides[k][0]) + 0.5


def flat(k, ring, side, corner=None):
    """Where a point of the skin lies on the texture. Each eighth is unrolled at its true width beside its row, pole at the bottom, so that
    no texel is stretched, neither at the pole nor at the lips."""
    x, y = (row_of(k, 0, GORE_AT[0]), GORE_AT[1] + WAY[-1] * DENSITY) if corner is None else corner
    return x + (side * GORES[k][0][ring][(side + 1) // 2] * DENSITY if side else 0), y - WAY[ring] * DENSITY


def sleeve_corner(k):
    """The sleeve is the band below the joint once more; this puts its upper end at the top of its place."""
    x, y = SLEEVE_AT
    return row_of(k, k // 4 * 4, x), y + 21 * (k // 4) + WAY[JOINT] * DENSITY


def inner_uv(k, layer, side):
    x, y = INNER_AT
    half = (6.0, 7.5, 8.0)[layer]
    return x + 9 + 18 * (k % 4) + side * half, y + 1 + (0, 9, 40)[layer]


def strip_uv(k, way, side):
    """The rows lie on their side on the texture, narrow end of the animal to the left."""
    x, y = STRIP_AT
    return x + (way - WAY[ROW_FROM]) * DENSITY, y + (STRIP + 2) * (k % STRIP_KINDS) + STRIP * (0.5 + side / 2)


def bone_of(ring, k):
    """The bone that moves the skin above a ring."""
    if ring < JOINT:
        return "body"
    return "mouth" if ring < HINGE else "lip_front" if k in (0, 1, 6, 7) else "lip_back"


def build():
    model = meshkit.Model(NAME, WIDTH, TALL)
    middle, bend, hinge = (0, 0.45 * HEIGHT, 0), (0, RINGS[JOINT][0] * HEIGHT, 0), (0, RINGS[HINGE][0] * HEIGHT, 0)
    for name, parent, pivot in (("root", None, (0, 0, 0)), ("body", "root", middle), ("body_glow", "body", middle), ("mouth", "body", bend),
                                ("mouth_glow", "mouth", bend), ("lip_front", "mouth", hinge), ("lip_back", "mouth", hinge)):
        model.bone(name, parent, pivot)
        if name != "root":
            model.far[name] = Mesh()
    near, far = model.mesh, model.far

    def skin(mesh, k, low, high, sides, grow=1.0, corner=None, narrow=1.0):
        """A face of one eighth between two rings, from one side (-1, 0, 1) of its row to another. `narrow` draws its lower end inwards."""
        corners = [(low, sides[0]), (low, sides[1]), (high, sides[1]), (high, sides[0])]
        points = [point(r, k + 0.5 + s / 2, grow * (narrow if r == low else 1)) for r, s in corners]
        mesh.add(points, [flat(k, r, s, corner) for r, s in corners], inside=(0, np.mean([p[1] for p in points]), 0) if low else (0, 0.3, 0), island="skin")

    for k in range(8):
        # The pole: one quad to each eighth, bent over its row.
        ends = [(0, 0), (1, -1), (1, 0), (1, 1)]
        near("body").add([point(r, k + 0.5 + s / 2) for r, s in ends], [flat(k, r, s) for r, s in ends], inside=(0, 0.3, 0), island="skin")
        for ring in range(1, LIPS):
            for sides in ((-1, 0), (0, 1)):
                skin(near(bone_of(ring, k)), k, ring, ring + 1, sides)
        for low, high in zip(FAR_RINGS, FAR_RINGS[1:]):
            skin(far[bone_of(low, k)], k, low, high, (-1, 1), 1.03)
        # The upper part reaches down into the lower one, so that no slit opens where the animal bends. Both fade out against each
        # other over the length of this sleeve: together they are as dense as the skin elsewhere, and there is no edge to be seen. It
        # narrows downwards, so that it stays inside when the animal bends: where it came out, the game would leave out what lies behind it.
        for sides in ((-1, 0), (0, 1)):
            skin(near("mouth"), k, BELOW, JOINT, sides, 1.0, sleeve_corner(k), 0.84)
        skin(far["mouth"], k, BELOW, JOINT, (-1, 1), 1.03, sleeve_corner(k), 0.84)

        # Behind the lips the wall of the gullet goes down into the animal and is lost to sight. It bends where the lips bend: only so does
        # the game, which draws the farthest face first, take every piece of it before the skin in front.
        def inside(layer, side):
            height, wide, deep = INNER[layer]
            if not layer:
                return point(LIPS, k + 0.5 + side / 2)
            shape = (height * HEIGHT, *(share * np.interp(height, [r[0] for r in RINGS], [r[c] for r in RINGS]) * HEIGHT for c, share in ((1, wide), (2, deep))))
            return point(0, k + 0.5 + side / 2, shape=shape)

        for layer in range(2):
            for sides in ((-1, 0), (0, 1)):
                corners = [(layer, sides[0]), (layer, sides[1]), (layer + 1, sides[1]), (layer + 1, sides[0])]
                points = [inside(*c) for c in corners]
                outwards = np.mean(points, axis=0) * (1, 0, 1)
                near(bone_of(HINGE, k)).add(points, [inner_uv(k, *c) for c in corners], outward=-outwards, island="inner")

        # The rows of combs, a hair above the skin.
        for rings, meshes, grow in ((range(ROW_FROM, ROW_TO + 1), near, 1.0), ((1, 2, 3, 4, 6), far.get, 1.03)):
            for low, high in zip(rings, rings[1:]):
                a, b = (row_point(k, r, grow, meshes is not near) for r in (low, high))
                start, end = WAY[low], WAY[high]
                if low == JOINT:
                    # The upper part of a row begins a little below the joint, so that it does not break in two either.
                    down = 4 / DENSITY
                    a, start = a - (b - a) * down / (end - start), start - down
                # On the flattened body the skin beside a row does not look away from the axis.
                left, right = point(low, k + 0.25), point(low, k + 0.75)
                across = (right - left) / np.linalg.norm(right - left)
                half = across * STRIP / DENSITY / 2
                points = [a - half, a + half, b + half, b - half]
                uvs = [strip_uv(k, way, s) for way, s in ((start, -1), (start, 1), (end, 1), (end, -1))]
                meshes("body_glow" if low < JOINT else "mouth_glow").add(points, uvs, outward=(a + b) * (1, 0, 1), island="combs")
    return model


def row_point(k, ring, grow, simple):
    """The middle of a row at a ring, on the skin that is drawn, moved off it."""
    def skin(r):
        if not simple:
            return point(r, k + 0.5, grow)
        if r == ROW_FROM:  # from afar there is no such ring
            return skin(0) + (skin(2) - skin(0)) * WAY[1] / WAY[2]
        return (point(r, k, grow) + point(r, k + 1, grow)) / 2
    along = skin(min(ring + 1, ROW_TO)) - skin(ring - 1 if ring > 1 else 0)
    side = (point(ring, k + 0.75) - point(ring, k + 0.25))
    out = np.cross(along, side)
    out *= np.sign(out @ (skin(ring) * (1, 0, 1))) / np.linalg.norm(out)
    return skin(ring) + out * (LIFT + (0.008 if simple else 0))


# ---- texture

JELLY, ROSE, MILK = (236, 174, 226), (232, 146, 204), (252, 226, 246)
CANAL = (196, 44, 122)
RAINBOW = [(172, 140, 255), (116, 170, 255), (96, 224, 246), (120, 246, 200), (214, 250, 150), (255, 224, 140), (255, 160, 170), (226, 146, 236)]


def skin_map(k, corner=None):
    """For every texel: the share of the way from the row to the edge of its eighth, the way up the row in units, and whether the eighth shows it."""
    x, y = (row_of(k, 0, GORE_AT[0]), GORE_AT[1] + WAY[-1] * DENSITY) if corner is None else corner
    rows, columns = np.mgrid[0:TALL, 0:WIDTH] + 0.5
    sideways, up = (columns - x) / DENSITY, (y - rows) / DENSITY
    reach = np.where(sideways < 0, np.interp(up, WAY, GORES[k][0][:, 0]), np.interp(up, WAY, GORES[k][0][:, 1]))
    # Two texels more than it needs, or a face would show nothing at its edge.
    shown = (np.abs(sideways) < reach + 1.6 / DENSITY) & (up > -1.6 / DENSITY) & (up < WAY[-1] + 1.6 / DENSITY)
    return sideways, reach, up, shown


def branches(k, sideways, up):
    """The fine canals that leave the one under a row and wind into the jelly, forking, without ever meeting those of the next row."""
    best = np.full(up.shape, 9.0)
    draw = iter(range(10000))
    luck = lambda: cell_random(next(draw), k, 41)
    for side in (-1, 1):
        at = 0.10 + 0.05 * luck()
        while at < WAY[-1] - 0.10:
            reach = np.interp(at, WAY, GORES[k][0][:, (side + 1) // 2]) * (0.60 + 0.28 * luck())
            path = [(0.02 * side, at)]
            for i in range(1, 5):
                path.append((side * reach * i / 4, path[-1][1] + 0.10 * (luck() - 0.35)))
            best = np.minimum(best, polyline_distance(sideways, up, path)[0])
            if luck() < 0.5:
                fork = path[2]
                best = np.minimum(best, polyline_distance(sideways, up, [fork, (fork[0] + side * reach * 0.10, fork[1] - 0.06), (fork[0] + side * reach * 0.34, fork[1] - 0.09)])[0])
            at += 0.15 + 0.08 * luck()
    return best


def paint_skin(k, corner=None):
    """Colour and density (0 to 1) of one eighth of the skin, wherever it lies on the texture."""
    sideways, reach, up, shown = skin_map(k, corner)
    share = np.clip(np.abs(sideways) / np.maximum(reach, 1e-6), 0, 1)
    height = np.clip(up / WAY[-1], 0, 1)
    a = (k + 0.5 + 0.5 * np.clip(sideways / np.maximum(reach, 1e-6), -1, 1)) * math.tau / 8
    x, z = np.sin(a), np.cos(a)
    cloud = (noise(3 * x + 9, 9 * height, 1) + noise(3 * z + 9, 9 * height + 4, 2)) / 2 - 0.5
    texel = 1 / DENSITY
    off = np.abs(sideways)

    colour = mix(np.broadcast_to(np.array(JELLY, float), (*up.shape, 3)), ROSE, 0.22 * step(0.80, 1.0, height))
    colour = mix(colour, MILK, np.clip(0.22 + 0.8 * cloud + 0.4 * step(0.25, 0.05, height), 0, 1))
    dense = 0.37 + 0.12 * cloud + 0.10 * step(0.16, 0.0, height) + 0.03 * step(0.80, 0.95, height)

    fine = (branches(k, sideways, up) < 0.52 * texel) * step(1.0, 0.90, share)
    colour, dense = mix(colour, (255, 214, 238), 0.7 * fine), dense + 0.09 * fine

    # Beside a row swell the pale pillows of the gonads, and under it runs a canal, which goes on to the lips where the combs end.
    end = WAY[ROW_TO]
    pillow = step(4.6 * texel, 2.2 * texel, off) * step(0.05, 0.16, up) * step(end + 0.05, end - 0.15, up)
    knob = 0.65 + 0.35 * np.cos(math.tau * up * DENSITY / 4 + (sideways > 0) * 1.6)
    colour, dense = mix(colour, (240, 176, 218), 0.80 * pillow), dense + 0.17 * pillow * knob
    line = (off < 0.8 * texel) * step(0.02, 0.06, up) * ((corner is None) | (up > WAY[JOINT] - 4 * texel))
    beyond = step(end - 0.06, end + 0.16, up)
    colour = mix(colour, mix(np.broadcast_to(np.array(CANAL, float), colour.shape), (222, 110, 176), beyond), line * (0.95 - 0.25 * beyond))
    dense = np.where(line > 0, dense + (0.86 - 0.34 * beyond - dense) * line, dense)

    # A ring of canal follows the lips, whose thin edge catches the light.
    from_lip = (WAY[-1] - up) * DENSITY
    ring = step(1.3, 0.6, np.abs(from_lip - 3.6))
    colour, dense = mix(colour, (222, 112, 176), 0.65 * ring), dense + 0.14 * ring
    rim = step(1.9, 1.1, from_lip)
    colour, dense = mix(colour, (255, 236, 250), 0.85 * rim), dense + 0.24 * rim
    # At the pole sits the organ of balance, between two small fringed fields.
    colour, dense = mix(colour, (255, 226, 244), step(0.050, 0.020, up)), dense + 0.22 * step(0.050, 0.020, up)
    return colour, np.clip(dense, 0, 0.94), up, shown, line > 0


def paint():
    colour, alpha = np.zeros((TALL, WIDTH, 3)), np.zeros((TALL, WIDTH))
    faint = 0.115  # what the game would leave out, with a little to spare
    for k in range(8):
        for corner in (None, sleeve_corner(k)):
            shade, dense, up, shown, canal = paint_skin(k, corner)
            part = np.clip((up - WAY[BELOW]) / (WAY[JOINT] - WAY[BELOW]), 0, 1)
            lower, upper = 1 - (1 - dense) ** (1 - part), 1 - (1 - dense) ** part
            # Where one of the two is too faint to be drawn, the other does the whole.
            lower, upper = np.where(upper < faint, dense, np.where(lower < faint, 0, lower)), np.where(lower < faint, dense, np.where(upper < faint, 0, upper))
            if corner is None:
                # The canal alone does not fade, and the sleeve has but the uppermost piece of it, or one would see two of them side by side where the animal bends.
                dense = np.where((up > WAY[BELOW]) & (up < WAY[JOINT]) & ~canal, lower, dense)
            else:
                dense = upper
                shown &= (up > WAY[BELOW] - 1.2 / DENSITY) & (up < WAY[JOINT] + 1.2 / DENSITY)
            colour[shown], alpha[shown] = shade[shown], 255 * dense[shown]

    # The gullet: a veil that thins out downwards, with fine folds.
    x, y = INNER_AT
    down, across = np.mgrid[0:44, 0:72]
    share = np.clip((down - 0.5) / 42, 0, 1)
    fold = 0.5 + 0.5 * np.cos(math.tau * (across + 0.5) / 6)
    colour[y:y + 44, x:x + 72] = mix(np.zeros((44, 72, 3)) + (236, 176, 214), MILK, 0.5 * fold)
    alpha[y:y + 44, x:x + 72] = 255 * np.where(share < 0.93, 0.25 - 0.14 * share + 0.05 * fold * (1 - share), 0)
    alpha[y:y + 2, x:x + 72] = 150

    # The combs: one plate every other texel, each of them the colour of the angle from which light meets it.
    x, y = STRIP_AT
    long = int(np.ceil((WAY[ROW_TO] - WAY[ROW_FROM]) * DENSITY))
    for kind in range(STRIP_KINDS):
        down, along = np.mgrid[-1:STRIP + 1, -1:long + 1]
        off = np.abs(down + 0.5 - STRIP / 2)
        at = (along + 0.5) / long
        hue = 0.40 + 0.26 * np.sin(math.tau * (1.15 * at + 0.27 * kind)) + 0.16 * np.sin(math.tau * (2.7 * at + 0.41 * kind))
        light = ramp(hue, np.linspace(0, 1, len(RAINBOW)), RAINBOW)
        gleam = noise(at * 7, np.full(at.shape, 3.0 * kind), 9)
        light = mix(light, (250, 232, 250), 0.60 * step(0.62, 0.25, gleam))
        plate = along % 2 == 0
        half = np.interp(at, (0, 0.10, 0.80, 1), (1.1, 2.6, 2.6, 1.1))
        cover = np.where(plate, np.where(off < 0.6, 130, 150 + 60 * gleam), np.where(off < 0.6, 40, 84)) * np.where(off > 1.6, 0.80, 1.0) * np.interp(at, (0, 0.08, 0.86, 1), (0.6, 1, 1, 0.45))
        rows, columns = slice(y + kind * (STRIP + 2) - 1, y + kind * (STRIP + 2) + STRIP + 1), slice(x - 1, x + long + 1)
        colour[rows, columns], alpha[rows, columns] = light, np.where(off < half, cover, 0)
    return colour, alpha


# ---- movement

def animations():
    """It rows with its combs and not with its body, which only leans, bends and changes its shape slowly, as something soft does."""
    clips, wave = {}, animkit.sine
    for key, seconds, sway, squeeze, gape in (("idle", 9.0, 4.0, 0.060, 6.0), ("swim", 7.0, 4.5, 0.050, 4.5), ("dart", 3.6, 5.5, 0.060, 2.0), ("book", 8.0, 4.5, 0.060, 5.5)):
        clip = clips[key] = animkit.Clip(seconds, 72)
        clip.rotate("body", lambda p: (0.7 * sway * wave(p, 1, 20), 1.2 * sway * wave(p, 1, 130), 0.8 * sway * wave(p, 1, 75)))
        clip.track("body", "position", lambda p: (0.03 * wave(p, 1, 200), 0.03 * wave(p, 2, 40), 0.02 * wave(p, 1, 290)))
        # What it loses in width it gains in depth, and the mouth stretches and shrinks out of step with that.
        clip.track("body", "scale", lambda p: (1 - squeeze * wave(p, 2), 1 + 0.35 * squeeze * wave(p, 1, 60), 1 + 1.2 * squeeze * wave(p, 2)))
        clip.rotate("mouth", lambda p: (1.2 * sway * wave(p, 1, 95), 0, 1.4 * sway * wave(p, 1, 150)))
        clip.track("mouth", "scale", lambda p: (1, 1 + 0.5 * squeeze * wave(p, 2, 200), 1))
        opened = lambda p, late: gape * (0.5 + 0.38 * wave(p, 1, late) + 0.12 * wave(p, 2, late + 50))
        clip.rotate("lip_front", lambda p: (opened(p, 240), 0, 0))
        clip.rotate("lip_back", lambda p: (-0.85 * opened(p, 262), 0, 0))
        for bone, late in (("body_glow", 0), ("mouth_glow", 120)):
            # So little that nobody sees it move, but the combs play over the canal below them.
            clip.track(bone, "position", lambda p: (0, 0.009 * wave(p, 5, late), 0))
            clip.track(bone, "scale", lambda p: (1.004 + 0.007 * wave(p, 3, late), 1, 1.004 + 0.007 * wave(p, 3, late + 40)))
    # Without water to hold it the sack falls in and lies on its broad side, flat and limp.
    flop, thin = animkit.Clip(4.0, 32), 0.36
    flop.rotate("body", lambda p: (90, 0, 0))
    flop.track("body", "position", lambda p: (0, (0.212 * thin - 0.45) * HEIGHT, 0))
    flop.track("body", "scale", lambda p: (1.24 + 0.012 * wave(p), 0.98, thin + 0.012 * wave(p, 1, 180)))
    flop.rotate("mouth", lambda p: (0, 0, 6 + 0.6 * wave(p, 1, 90)))
    flop.hold("mouth", "scale", (1, 1, 1))
    flop.hold("lip_front", "rotation", (2, 0, 0)).hold("lip_back", "rotation", (-2, 0, 0))
    for bone in ("body_glow", "mouth_glow"):
        flop.hold(bone, "position", (0, 0, 0)).hold(bone, "scale", (1.004, 1, 1.004))
    clips["flop"] = flop
    return clips


def write(model, colour, alpha, clips):
    meshkit.write_json(meshkit.ASSETS / f"geo/entity/{NAME}.geo.json", model.json(bounds=(2, 2, 0)))
    animkit.write(meshkit.ASSETS / f"animations/entity/{NAME}.animation.json", NAME, clips)
    picture = np.dstack([colour, alpha])
    # The game leaves out what is fainter than a tenth.
    picture[alpha < 26] = 0
    path = meshkit.ASSETS / f"textures/entity/{NAME}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(picture), 0, 255).astype(np.uint8), "RGBA").save(path)
    print(f"{len(model.faces())} faces, {model.far_faces()} from afar, {len(model.bones)} bones")


if __name__ == "__main__":
    write(build(), *paint(), animations())
