"""Painting a texture from the model instead of onto a flat picture.

`bake` tells, for every texel a part of the model shows, where on the animal that texel lies. A
painter is then a function of the place on the body, not of the layout of the picture, so a pattern
stays where it belongs when the mesh or the layout changes.

Colours are floats 0..255 in arrays shaped (height, width, 3); alpha ends up 0 or 255, as entity
textures are cut out, not blended.
"""
import numpy as np
from PIL import Image

from raster import fan, triangle


def bake(faces, island, width, height):
    """Mask and attribute map (height, width, n) of the texels the island's faces show."""
    mask, values = np.zeros((height, width), bool), None
    for face in faces:
        if face.island != island or face.mirrored or face.attrs is None:
            continue
        attrs, uvs = np.asarray(face.attrs, float), np.asarray(face.uvs, float)
        if values is None:
            values = np.zeros((height, width, attrs.shape[1]))
        for corners in fan(len(uvs)):
            corners = list(corners)
            hit = triangle(uvs[corners], width, height)
            if hit is not None:
                ys, xs, weights = hit
                mask[ys, xs] = True
                values[ys, xs] = weights @ attrs[corners]
    return mask, values


def coverage(faces, width, height):
    """How many islands claim each texel, and the texels any face shows. More than one is a layout mistake."""
    names = sorted({face.island for face in faces if face.island})
    count = np.zeros((height, width), int)
    for name in names:
        mask = np.zeros((height, width), bool)
        for face in faces:
            if face.island == name:
                uvs = np.asarray(face.uvs, float)
                for corners in fan(len(uvs)):
                    hit = triangle(uvs[list(corners)], width, height)
                    if hit is not None:
                        mask[hit[0], hit[1]] = True
        count += grow(mask, 1)
    return count


def grow(mask, steps):
    for _ in range(steps):
        wider = mask.copy()
        wider[1:] |= mask[:-1]
        wider[:-1] |= mask[1:]
        wider[:, 1:] |= mask[:, :-1]
        wider[:, :-1] |= mask[:, 1:]
        mask = wider
    return mask


def bleed(colour, mask, steps=3):
    """Spreads painted texels into their unpainted neighbours, so that a face sampling a hair beyond
    its edge still finds the right colour. Returns the colour and the widened mask."""
    colour, mask = colour.copy(), mask.copy()
    for _ in range(steps):
        total, weight = np.zeros_like(colour), np.zeros(mask.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            total += np.roll(colour * mask[..., None], (dy, dx), (0, 1))
            weight += np.roll(mask, (dy, dx), (0, 1))
        fresh = ~mask & (weight > 0)
        colour[fresh] = total[fresh] / weight[fresh][:, None]
        mask |= fresh
    return colour, mask


def ramp(t, stops, colours):
    """Colour gradient through the given stops."""
    colours = np.asarray(colours, float)
    return np.stack([np.interp(t, stops, colours[:, c]) for c in range(colours.shape[1])], axis=-1)


def mix(a, b, t):
    t = np.asarray(t, float)
    if t.ndim == np.ndim(a) - 1:
        t = t[..., None]
    return a * (1 - t) + np.asarray(b, float) * t


def step(edge0, edge1, x):
    """0 below edge0, 1 above edge1, straight in between; the edges may be in either order."""
    return np.clip((x - edge0) / (edge1 - edge0), 0, 1)


def cell_random(ix, iy, seed=0):
    """A repeatable random number 0..1 for every integer cell."""
    ix, iy = np.asarray(ix).astype(np.int64), np.asarray(iy).astype(np.int64)
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def noise(x, y, seed=0):
    """Smooth noise 0..1 with features about one unit wide."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = cell_random(ix, iy, seed), cell_random(ix + 1, iy, seed)
    c, d = cell_random(ix, iy + 1, seed), cell_random(ix + 1, iy + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def segment_distance(px, py, a, b):
    """Distance of points from the segment a-b, and the position 0..1 of the nearest point on it."""
    ax, ay, bx, by = *a, *b
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(px - ax - t * dx, py - ay - t * dy), t


def polyline_distance(px, py, points):
    """Distance from a polyline, and how far along it (0..1 over the whole line) the nearest point is."""
    best, where = np.full(np.shape(px), np.inf), np.zeros(np.shape(px))
    for i, (a, b) in enumerate(zip(points, points[1:])):
        dist, t = segment_distance(px, py, a, b)
        closer = dist < best
        best = np.where(closer, dist, best)
        where = np.where(closer, (i + t) / (len(points) - 1), where)
    return best, where


def inverse_bilinear(px, py, a, b, c, d):
    """Coordinates (s, t) of points in the quad a, b, c, d: a + s (b - a) + t (d - a) + s t (a - b + c - d).
    Points outside the quad get coordinates outside 0..1."""
    ex, ey = b[0] - a[0], b[1] - a[1]
    fx, fy = d[0] - a[0], d[1] - a[1]
    gx, gy = a[0] - b[0] + c[0] - d[0], a[1] - b[1] + c[1] - d[1]
    hx, hy = px - a[0], py - a[1]
    k2 = gx * fy - gy * fx
    k1 = ex * fy - ey * fx + hx * gy - hy * gx
    k0 = hx * ey - hy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(k2) < 1e-9:
            t = -k0 / k1
        else:
            root = np.sqrt(np.maximum(k1 * k1 - 4 * k0 * k2, 0))
            t1, t2 = (-k1 - root) / (2 * k2), (-k1 + root) / (2 * k2)
            t = np.where(np.abs(t1 - 0.5) < np.abs(t2 - 0.5), t1, t2)
        denominator_x, denominator_y = ex + gx * t, ey + gy * t
        s = np.where(np.abs(denominator_x) > np.abs(denominator_y), (hx - fx * t) / denominator_x, (hy - fy * t) / denominator_y)
    return np.nan_to_num(s, nan=-9.0), np.nan_to_num(t, nan=-9.0)


class FinMap:
    """Where each point of a fin lies between its rays.

    cell   index of the ray on the near side, -1 outside the fin's fan
    across 0..1 from that ray to the next
    along  0 at the base, 1 at the line joining the tips
    ray    distance to the nearest ray, in model units
    gap    width of the membrane between the two rays there, in model units
    """

    def __init__(self, p, q, rays):
        rays = np.asarray(rays, float)
        self.count = len(rays)
        self.cell = np.full(p.shape, -1)
        self.across, self.along = np.zeros(p.shape), np.zeros(p.shape)
        self.ray, self.gap = np.full(p.shape, np.inf), np.ones(p.shape)
        for i in range(len(rays) - 1):
            (a, d), (b, c) = rays[i], rays[i + 1]
            s, t = inverse_bilinear(p, q, a, b, c, d)
            inside = (s >= 0) & (s <= 1) & (t >= -0.15) & (t <= 1.6) & (self.cell < 0)
            self.cell[inside], self.across[inside], self.along[inside] = i, s[inside], t[inside]
            width = np.hypot(*((b + (c - b) * np.clip(t, 0, 1)[..., None]) - (a + (d - a) * np.clip(t, 0, 1)[..., None])).transpose(2, 0, 1))
            self.gap[inside] = width[inside]
        for base, tip in rays:
            self.ray = np.minimum(self.ray, segment_distance(p, q, base, tip)[0])
        self.inside = self.cell >= 0
        self.position = (self.cell + self.across) / (self.count - 1)  # 0 at the first ray, 1 at the last


def save(path, colour, alpha):
    picture = np.dstack([np.clip(np.rint(colour), 0, 255), np.where(alpha, 255, 0)]).astype(np.uint8)
    picture[~alpha] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture, "RGBA").save(path)
