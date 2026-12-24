"""Red sea urchin (Mesocentrotus franciscanus): model, texture and animation.

    python tools/species/red_sea_urchin.py            writes the three asset files
    python tools/species/red_sea_urchin.py --layout   writes a texture that shows the layout instead

An adult whose shell is 10 cm wide without the spines, 16 units to the block, so 1.6 units; with its spines it is about
23 cm across. The middle of the shell is over x = 0, z = 0, and the lowest spines rest on the ground, y = 0.

A dense coat needs many spines, so each is a single face: a quad from the tip over three corners at the foot, folded
along the edge from the tip to the middle one. The game draws a quad as the two triangles on both sides of just this
edge, which gives two walls of a three-sided spike. The third would never be missed, since from its side one looks into
the fold and sees the same outline. Therefore the order of the corners matters, and `spike` adds its faces itself.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Face, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "red_sea_urchin"
WIDTH, HEIGHT = 256, 128
CENTRE = np.array([0, 0.60, 0])
DENSITY = 44                                # texels to the unit
SIDES = 10                                  # two for each of the five sectors
RIM = [(0.36, 0.385), (0.64, 0.255), (0.80, 0.0), (0.50, -0.335)]  # radius and height of the shell's rings
FAR_RIM = [(0.44, 0.355), (0.80, 0.0), (0.50, -0.335)]
DISC_TOP, DISC_BELOW = (45, 45), (135, 45)  # middles of the shell's two halves on the texture
SECTORS = 5

#        height above the horizon (degrees), how many round, turned by this share of a gap, length beyond the shell,
#        width of a side, kind of colour
LONG = [(80, 5, 0.0, 0.78, 0.080, "long"), (63, 10, 0.3, 0.86, 0.084, "long"), (45, 15, 0.0, 0.95, 0.088, "long"),
        (28, 20, 0.5, 1.04, 0.090, "long"), (12, 20, 0.0, 1.10, 0.090, "long"), (-4, 20, 0.5, 1.02, 0.088, "long"),
        (-20, 15, 0.2, 0.90, 0.084, "low")]
SHORT = [(72, 10, 0.8, 0.44, 0.064, "short"), (54, 15, 0.5, 0.50, 0.064, "short"), (37, 20, 0.0, 0.54, 0.066, "short"),
         (20, 25, 0.3, 0.58, 0.066, "short"), (4, 25, 0.0, 0.56, 0.066, "short"), (-13, 25, 0.5, 0.52, 0.068, "short"),
         (-32, 25, 0.0, 0.44, 0.072, "deep"), (-52, 15, 0.5, 0.30, 0.066, "deep")]
# From afar fewer and thicker ones stand for all of them, spread as evenly.
FAR = [(77, 4, 0.0, 0.76, 0.125, "bright"), (56, 9, 0.3, 0.86, 0.130, "bright"), (36, 14, 0.0, 0.98, 0.135, "bright"),
       (18, 18, 0.5, 1.05, 0.135, "bright"), (2, 18, 0.0, 1.02, 0.135, "bright"), (-16, 14, 0.5, 0.86, 0.130, "low"),
       (-38, 8, 0.0, 0.40, 0.120, "deep")]

CELL = 8                    # texels from one painted spine to the next
STRIPS = {}                 # kind of colour -> upper left corners and heights of its painted spines
for n in range(18):
    STRIPS.setdefault("long" if n < 13 else "low", []).append((182 + n % 9 * CELL, n // 9 * 64, 64))
for n in range(22):
    STRIPS.setdefault("short" if n < 12 else "deep", []).append((2 + n * CELL, 92, 36))
STRIPS_FROM_AFAR = {"bright": [STRIPS["long"][n] for n in (0, 1, 1, 3, 4, 6)]}  # their mean is that of the whole coat


def compass(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


# ---------------------------------------------------------------------------------------------
# Model

class Spine:
    def __init__(self, row, k, n, seed, shell):
        height, count, turned, length, wide, kind = row
        luck = [cell_random(n, i, seed) for i in range(6)]
        gap = 360 / count
        self.heading = (k + turned + 0.5 * (luck[0] - 0.5)) * gap
        self.height = height + 7 * (luck[1] - 0.5)
        level = np.cos(np.radians(self.height)) * compass(self.heading)
        self.way = level + (0, np.sin(np.radians(self.height)), 0)
        # The ridge looks up, where one mostly sees it from and where light comes from.
        up = np.array([0, 1.0, 0]) if self.height < 70 else compass(180 * (self.heading % 360 < 180))
        self.ridge = up - (up @ self.way) * self.way
        self.ridge /= np.linalg.norm(self.ridge)
        across = np.cross(self.way, self.ridge)
        corners = [wide / np.sqrt(3) * (np.cos(a) * self.ridge + np.sin(a) * across) for a in np.radians((-120, 0, 120))]
        # All three corners of the foot stay below the surface, also when the spine leans.
        depth = [min(-(normal @ corner - reach) / (normal @ self.way) for normal, reach in shell if normal @ self.way > 0) for corner in corners]
        self.foot = CENTRE + (min(depth) - 0.03) * self.way
        self.feet = [self.foot + corner for corner in corners]
        self.length = max(depth) - min(depth) + 0.03 + length * (0.86 + 0.28 * luck[2])
        if self.way[1] < 0:   # the lowest rest on the ground, none reaches into it
            self.length = min(self.length, (self.foot[1] - 0.05 * luck[3]) / -self.way[1])
        strips = STRIPS_FROM_AFAR.get(kind) or STRIPS[kind]
        self.strip = strips[int(luck[4] * 0.999 * len(strips))]
        self.bone = self.group()

    def group(self):
        if self.height < -9:
            return "body"
        if self.height > 58:
            return "crown"
        sector = int(self.heading % 360 // (360 / SECTORS)) + 1
        return f"{'side' if self.height < 27 else 'upper'}_{sector}"

    def add_to(self, mesh, mirrored=False):
        points = [self.foot + self.length * self.way, *self.feet]
        x, y, rows = self.strip
        uvs = [(x + 4, y + 0.5), (x + 1, y + rows - 1), (x + 4, y + rows - 1), (x + 7, y + rows - 1)]
        if newell(points) @ self.ridge < 0:  # turned round by swapping the outer corners, so that the fold stays
            points, uvs = [points[i] for i in (0, 3, 2, 1)], [uvs[i] for i in (0, 3, 2, 1)]
        mesh.faces.append(Face(points, uvs, island="spines", mirrored=mirrored))


def planes(rim):
    """The shell as planes about its middle: unit normal and distance."""
    mesh = Mesh()
    add_shell(mesh, rim)
    normals = [newell(face.points) / np.linalg.norm(newell(face.points)) for face in mesh.faces]
    return [(normal, normal @ (face.points[0] - CENTRE)) for normal, face in zip(normals, mesh.faces)]


def spines(rows, seed, rim):
    every, shell = [], planes(rim)
    for row in rows:
        every += [Spine(row, k, len(every) + k, seed, shell) for k in range(row[1])]
    return every


def add_shell(mesh, rim, far=False):
    widest = next(i for i, (_, y) in enumerate(rim) if y == 0)
    arc = [rim[0][0]] + [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(rim, rim[1:])]

    def ring(i, middle, way):
        return [(CENTRE + rim[i][0] * compass(36 * k) + (0, rim[i][1], 0), np.array(middle) + way * DENSITY * compass(36 * k)[[0, 2]]) for k in range(SIDES)]

    def band(a, b, island):
        for k in range(SIDES):
            m = (k + 1) % SIDES
            corners = [a[k], b[k], b[m], a[m]]
            mesh.add([p for p, _ in corners], [uv for _, uv in corners], inside=CENTRE, island=island, attrs=[tuple(p - CENTRE) for p, _ in corners], mirrored=far)

    def lid(edge, island):
        for ks in ((0, 1, 2, 3), (0, 3, 4, 9), (4, 5, 8, 9), (5, 6, 7, 8)):
            mesh.add([edge[k][0] for k in ks], [edge[k][1] for k in ks], inside=CENTRE, island=island, attrs=[tuple(edge[k][0] - CENTRE) for k in ks], mirrored=far)

    top = [ring(i, DISC_TOP, sum(arc[:i + 1]) * (0.971 / sum(arc[:widest + 1]))) for i in range(widest + 1)]
    lid(top[0], "shell_top")
    for a, b in zip(top, top[1:]):
        band(a, b, "shell_top")
    below = ring(widest + 1, DISC_BELOW, rim[-1][0])
    band(ring(widest, DISC_BELOW, rim[-1][0] + arc[-1]), below, "shell_below")
    lid(below, "shell_below")


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", tuple(CENTRE))
    for name in ["crown"] + [f"{part}_{i + 1}" for part in ("upper", "side") for i in range(SECTORS)]:
        model.bone(name, "body", tuple(CENTRE))
    model.far = {name: Mesh() for name in model.bones if name != "root"}
    add_shell(model.mesh("body"), RIM)
    add_shell(model.far["body"], FAR_RIM, far=True)
    coat = spines(LONG, 3, RIM) + spines(SHORT, 4, RIM)
    for spine in coat:
        spine.add_to(model.mesh(spine.bone))
    for spine in spines(FAR, 5, FAR_RIM):
        spine.add_to(model.far[spine.bone], mirrored=True)
    return model, coat


# ---------------------------------------------------------------------------------------------
# Texture

#         foot,          shaft,          towards the tip
BRICK = [(78, 14, 22), (176, 52, 44), (214, 108, 92)]
CRIMSON = [(70, 12, 24), (152, 32, 44), (198, 82, 88)]
BURGUNDY = [(54, 9, 22), (108, 20, 42), (156, 54, 76)]
SHADED = [(48, 8, 18), (92, 18, 30), (128, 40, 48)]
KINDS = {"long": [BRICK, CRIMSON, BURGUNDY, BRICK, CRIMSON], "low": [CRIMSON, BURGUNDY], "short": [CRIMSON, BURGUNDY, BRICK], "deep": [SHADED, BURGUNDY, SHADED]}


def paint_spines(colour, painted):
    """Finely grooved along its length, the ridge a little lighter than both walls, darker at its foot in the depth of the
    coat and paler towards the tip."""
    for kind, strips in STRIPS.items():
        for n, (x0, y0, rows) in enumerate(strips):
            ys, xs = np.mgrid[y0:y0 + rows, x0:x0 + CELL]
            s = 1 - (ys - y0 + 0.5) / rows                      # 0 at the foot, 1 at the tip
            q = np.abs(xs + 0.5 - x0 - 4) / (0.5 + 3 * (1 - s))  # 0 on the ridge, 1 on the edges
            strip = ramp(s, [0.07, 0.42, 0.92], KINDS[kind][n % len(KINDS[kind])])
            light = 1 + 0.10 * (1 - np.minimum(q, 1.2) * 1.6) + 0.07 * (cell_random(xs, ys // 9, 11) - 0.5) + 0.22 * (cell_random(n, x0 + rows, 12) - 0.5)
            strip = strip * light[..., None]
            colour[y0:y0 + rows, x0:x0 + CELL], painted[y0:y0 + rows, x0:x0 + CELL] = strip, True


def fuzz(middle):
    """How much each texel belongs to one of the many small spines painted on the shell. They lie as evenly as seeds in a
    sunflower, and each points away from the middle."""
    amount, taken = np.zeros((HEIGHT, WIDTH)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    outside = np.hypot(xs + 0.5 - middle[0], ys + 0.5 - middle[1]) > 45
    for at in np.argsort(cell_random(xs, ys, 17).ravel(), kind="stable"):
        y, x = divmod(int(at), WIDTH)
        if taken[y, x] or outside[y, x]:
            continue
        taken |= np.hypot(xs - x, ys - y) < 3.4
        way = np.array([x + 0.5 - middle[0], y + 0.5 - middle[1]])
        way /= np.linalg.norm(way)
        for i in range(5):
            u, v = int(round(x + i * way[0])), int(round(y + i * way[1]))
            if 0 <= u < WIDTH and 0 <= v < HEIGHT:
                amount[v, u] = max(amount[v, u], 0.3 + 0.17 * i)
    return amount


def paint_shell(attrs, middle, below):
    x, y, z = np.moveaxis(attrs, -1, 0)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    r = np.hypot(x, z)
    colour = ramp(0.5 + 0.7 * (noise(xs / 7, ys / 7, 5) - 0.5), [0, 1], [(44, 8, 16), (70, 14, 22)])
    colour = mix(colour, (138, 34, 40), 0.9 * fuzz(middle))
    if below:
        # Five double rows of feet run from the mouth to the edge; the mouth lies in a bare skin and shows five teeth.
        turn = np.degrees(np.arctan2(x, -z)) % 72
        beside = r * np.sin(np.radians(np.minimum(turn, 72 - turn))) * DENSITY
        colour = mix(colour, (150, 44, 46), 0.7 * ((beside > 1.0) & (beside < 2.1) & (xs + ys) % 2 * (r > 0.27)))
        colour = mix(colour, (112, 40, 40), step(0.265, 0.245, r))
        colour = mix(colour, (52, 12, 18), step(0.150, 0.130, r))
        beside_tooth = r * np.sin(np.radians(np.abs(turn - 36)))
        colour = mix(colour, (228, 212, 192), (r > 0.025) & (r < 0.112) & (beside_tooth < 0.30 * r))
    else:
        # The plates round the vent, a little lighter, are nearly hidden by the spines.
        colour = mix(colour, (108, 30, 34), 0.8 * step(0.115, 0.085, r))
        colour = mix(colour, (52, 12, 18), step(0.035, 0.02, r))
    return colour


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, middle in (("shell_top", DISC_TOP), ("shell_below", DISC_BELOW)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = paint_shell(attrs, middle, island == "shell_below")[mask]
        painted |= mask
    colour, painted = paintkit.bleed(colour, painted, 1)
    paint_spines(colour, painted)
    return colour, painted


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def animations():
    """Slow waves run round the coat: in each group the tips describe a flat oval. The groups turn about the middle of the
    shell, so the feet of the spines glide a little along it and never leave it."""
    clip = animkit.Clip(9.0, 36)

    def lean(way, up, sideways, p, lag):
        """`up` degrees of lift and `sideways` degrees of turn, in the angles of an animation file."""
        lift, turn = up * sine(p, 1, lag), sideways * sine(p, 1, lag + 80)
        axis = np.cross(way, (0, 1, 0))
        return -lift * axis[0], -turn, lift * axis[2]
    for i in range(SECTORS):
        way = compass(72 * i + 36)
        clip.rotate(f"side_{i + 1}", lambda p, w=way, g=72 * i: lean(w, 3.0, 3.0, p, g))
        clip.rotate(f"upper_{i + 1}", lambda p, w=way, g=72 * i + 50: lean(w, 3.8, 3.8, p, g))
    clip.rotate("crown", lambda p: (3.6 * sine(p, 1, 20), 0, 3.6 * sine(p, 1, 110)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    urchin, coat = build()
    tips = np.array([spine.foot + spine.length * spine.way for spine in coat])
    print(f"{len(urchin.faces())} faces, {urchin.far_faces()} from afar; tips from {tips.min(axis=0).round(2)} to {tips.max(axis=0).round(2)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", urchin.json(bounds=(0.4, 0.25, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(urchin) if args.layout else paint(urchin)))
    clash = int((paintkit.coverage(urchin.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
